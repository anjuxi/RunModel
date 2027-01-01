"""Interactive terminal chat on top of the engine."""

import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .box import edit_box
from .console import bold, cyan, dim, green, paint, red, yellow
from .engine import ChatMessage, Engine
from .progress import bar_percent, paint_bar
from .settings import load_settings


_THINK_PROMPT = "是否开启思考（1=开启，0/回车=不开启）："
_SPLIT_PROMPT = "上下文档位细粒度（输入 n=每档折 1/2^n，回车=6 即 1/64）："


def _parse_split(text: str) -> int:
    """把用户输入的 n 解析成细粒度挡位；空/非法输入回落到默认 6（1/64）。"""
    from .estimate import _V_DEFAULT_SPLIT, _V_SPLIT_RANGE

    text = (text or "").strip()
    if not text.isdigit():
        return _V_DEFAULT_SPLIT
    n = int(text)
    low, high = _V_SPLIT_RANGE
    return min(high, max(low, n))

_V_HELP = (
    ("help", "显示命令列表"),
    ("stats [on|off]", "上次回复的 token、速度与上下文占用；on/off 开关每轮自动显示"),
    ("system [TEXT]", "设置系统提示词；留空则清除"),
    ("save [FILE]", "把对话导出到文本文件（唯一会写文件的命令）"),
    ("load [FILE]", "载入 /save 保存的对话记录继续聊天；不带参数列出最近记录"),
    ("box [TEXT]", "打开记事本编辑大段提示词，保存并关闭后整段发出"),
    ("file [FILE]", "读取 UTF-8 文本文件，整份内容作为一条消息发出"),
    ("clip", "读取 Windows 剪贴板内容作为一条消息发出（不受控制台行长限制）"),
    ("clear", "清空内存中的对话记录"),
    ("model", "列出模型并切换"),
    ("quit", "退出聊天"),
)


def _print_help() -> None:
    """Print every slash command with a short description of what it does."""
    print(bold(cyan("\n可用命令：")))
    for name, detail in _V_HELP:
        print(f"    {yellow('/' + name):<18} {dim(detail)}")
    print()


def _print_models(engine: Engine, models=None) -> list:
    if models is None:
        models = engine.models()
    if not models:
        print(red(f"未在 {engine.model_dir or '（默认模型目录）'} 找到 GGUF 模型文件"))
        return models
    print(bold(cyan("\n可用模型：")))
    for index, item in enumerate(models, 1):
        parts = item.summary().split("  ")
        name, rest = parts[0], "  ".join(parts[1:])
        print(f"  {yellow(f'[{index}]')} {bold(name)}  {dim(rest)}")
    print()
    return models


def _print_stats(engine: Engine, last_seconds: float, *, title: str = "上次回复") -> None:
    """Report token counts, generation speed and how full the context is."""
    usage = engine.last_usage
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    speed = float(usage.get("predicted_per_second") or 0)
    if not completion and not prompt:
        print(dim("（还没有回复，首次回答后才会显示统计）"))
        return
    if not speed and completion and last_seconds > 0:
        speed = completion / last_seconds
    print(bold(cyan(f"\n{title}：")))
    print(f"    {dim('输入 token  ：')} {prompt}")
    print(f"    {dim('输出 token  ：')} {completion}")
    print(f"    {dim('生成速度    ：')} {yellow(f'{speed:.1f} tok/s')}")
    context = engine.context_size
    used = prompt + completion
    if context > 0:
        percent = bar_percent(used, context)
        print(
            f"    {dim('上下文占用  ：')} {used}/{context} tokens "
            f"{paint_bar(percent)} "
            f"（占 {green(engine.kv_type)} 缓存的 {yellow(f'{percent:.0f}%')}）！"
        )
    else:
        print(f"    {dim('上下文占用  ：')} {used} tokens（窗口大小未知）！")
    print()


def _save_chat(path: Path, model_id: str, system_prompt: str | None, history: list[ChatMessage]) -> bool:
    """Write the whole conversation to a UTF-8 text file and report success."""
    lines = [
        "# RunModel 对话记录",
        f"# 模型：{model_id}",
        f"# 保存时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    if system_prompt:
        lines += ["", "[system]", system_prompt]
    for message in history:
        label = "I" if message.role == "user" else model_id
        lines += ["", f"[{label}]", message.content]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"{red('保存失败：')} {exc}")
        return False
    print(f"{green('已保存')} {len(history)} 条消息到 {bold(str(path))}。")
    print(dim(f"    （可用 /load {path} 继续这段对话）"))
    return True


@dataclass(frozen=True)
class ChatLog:
    """A parsed /save transcript."""

    model: str | None
    system_prompt: str | None
    history: list[ChatMessage]


def _read_chat(path: Path) -> ChatLog:
    """Parse the transcript written by _save_chat; raises on unreadable input."""
    lines = path.read_text(encoding="utf-8").splitlines()
    model = next(
        (line.split("：", 1)[1].strip() for line in lines if line.startswith("# 模型：")),
        None,
    )
    # "我"/"助手" are the labels used by older saves; keep them readable.
    known = {"I", "system", "我", "助手"}
    if model:
        known.add(model)
    # A label line only starts a message when it follows a blank line; this
    # keeps Markdown-looking lines inside a reply from being split by accident.
    marks: list[tuple[int, str]] = []
    for index, line in enumerate(lines):
        if len(line) < 3 or line[0] != "[" or line[-1] != "]":
            continue
        label = line[1:-1]
        if label in known or (model is None and label):
            if index == 0 or not lines[index - 1].strip():
                marks.append((index, label))
    system_prompt: str | None = None
    history: list[ChatMessage] = []
    for number, (start, label) in enumerate(marks):
        end = marks[number + 1][0] if number + 1 < len(marks) else len(lines)
        body = lines[start + 1:end]
        while body and not body[-1].strip():
            body.pop()
        content = "\n".join(body)
        if label == "system":
            system_prompt = content or None
        elif label in ("I", "我"):
            history.append(ChatMessage("user", content))
        else:
            history.append(ChatMessage("assistant", content))
    return ChatLog(model, system_prompt, history)


def _report_load(path: Path, log: ChatLog, current_model: str | None) -> None:
    print(f"{green('已载入')} {len(log.history)} 条消息，来自 {bold(str(path))}。")
    print(dim("    （已替换当前对话记录，直接输入即可接着聊）"))
    if log.system_prompt:
        print(dim(f"    （已恢复系统提示词：{log.system_prompt}）"))
    if log.model and current_model and log.model != current_model:
        print(
            yellow(
                f"    ! 文件记录的模型是 {log.model}，当前是 {current_model}；"
                f"如需沿用原模型，退出后用 python main.py chat -m {log.model} --load {path}"
            )
        )


def _require_chat(path: Path) -> ChatLog | None:
    """Read and validate a transcript, printing the reason on failure."""
    try:
        log = _read_chat(path)
    except (OSError, UnicodeError) as exc:
        print(f"{red('载入失败：')} {exc}")
        return None
    if not log.history and not log.system_prompt:
        print(red(f"载入失败：{path} 里没有可载入的消息（不是 /save 保存的格式？）"))
        return None
    return log


def _load_chat(path: Path, current_model: str | None = None) -> ChatLog | None:
    """Read a saved chat, report the outcome and return it (None on failure)."""
    log = _require_chat(path)
    if log is None:
        return None
    _report_load(path, log, current_model)
    return log


def _list_chat_files(limit: int = 10) -> list[Path]:
    """Recently saved transcripts in the working directory, newest first."""
    try:
        files = [item for item in Path.cwd().glob("chat-*.txt") if item.is_file()]
        files.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    except OSError:
        return []
    return files[:limit]


def _print_chat_files() -> None:
    files = _list_chat_files()
    if not files:
        print(dim("（当前目录没有 chat-*.txt 记录；用 /load 路径 指定文件）"))
        return
    print(bold(cyan("\n可载入的对话记录：")))
    for index, item in enumerate(files, 1):
        try:
            log = _read_chat(item)
            count = len(log.history)
        except (OSError, UnicodeError):
            count = 0
        stamp = datetime.fromtimestamp(item.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        print(f"    {yellow(f'[{index}]')} {bold(item.name)}  {dim(f'{count} 条消息  {stamp}')}")
    print(dim("    （用 /load 序号 或 /load 文件名 载入）\n"))


def _read_clipboard() -> str | None:
    """Windows CF_UNICODETEXT as a str; None when unavailable or not Windows."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.GetClipboardData.argtypes = [wintypes.UINT]
        user32.GetClipboardData.restype = wintypes.HANDLE
        user32.CloseClipboard.restype = wintypes.BOOL
        kernel32.GlobalLock.argtypes = [wintypes.HANDLE]
        kernel32.GlobalLock.restype = wintypes.LPVOID
        kernel32.GlobalUnlock.argtypes = [wintypes.HANDLE]
        if not user32.OpenClipboard(None):
            return None
        try:
            handle = user32.GetClipboardData(13)  # CF_UNICODETEXT
            if not handle:
                return None
            pointer = kernel32.GlobalLock(handle)
            if not pointer:
                return None
            try:
                return ctypes.cast(ctypes.c_void_p(pointer), ctypes.c_wchar_p).value
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()
    except Exception:
        return None


def _default_save_path() -> Path:
    """Build a timestamped chat log name in the current working directory."""
    return Path(f"chat-{datetime.now().strftime('%Y%m%d-%H%M%S')}.txt")


def _stream_reply(engine: Engine, messages: list[ChatMessage], max_tokens: int) -> str:
    """Print tokens as they arrive and return the full answer text.

    思考内容（reasoning_content）以暗色实时打印，但不计入返回的正文，
    也不写入聊天记录；只有正文会进入 history / /save。
    """
    pieces: list[str] = []
    thinking = False
    thought_shown = False
    for event in engine.chat(messages, stream=True, max_tokens=max_tokens):
        try:
            delta = event["choices"][0].get("delta", {})
            thought = delta.get("reasoning_content") or ""
            token = delta.get("content") or ""
        except (KeyError, IndexError, TypeError):
            continue
        if thought:
            if not thought_shown:
                sys.stdout.write(dim("〔思考〕"))
                thought_shown = True
                thinking = True
            sys.stdout.write(dim(thought))
            sys.stdout.flush()
        if token:
            if thinking:
                sys.stdout.write(dim("\n〔思考完毕〕\n"))
                sys.stdout.flush()
                thinking = False
            pieces.append(token)
            sys.stdout.write(token)
            sys.stdout.flush()
    print()
    return "".join(pieces)


def _device_note(engine: Engine) -> str:
    """用中文说明实际运行设备，避免 CPU 模式被显卡信息误导。"""
    status = engine.device_status
    if status is None or status.kind != "cpu":
        return ""
    preset = getattr(engine, "_preset", None)
    threads = int(getattr(preset, "threads", 0) or 0)
    build = "CPU 专用程序" if status.backend == "cpu" else "已关闭 GPU 卸载"
    return dim(f"（{build}，{threads} 线程，未使用显卡）")


def run(argv: list[str] | None = None) -> int:
    """Entry point for the interactive CLI."""
    argv = list(sys.argv[1:] if argv is None else argv)

    defaults = load_settings()
    model_key: str | None = defaults.model or None
    max_tokens = defaults.max_tokens
    load_path: Path | None = None
    prompt_path: Path | None = None

    def split_option(token: str) -> tuple[str, str | None]:
        if token.startswith("--") and "=" in token:
            key, value = token.split("=", 1)
            return key, value
        return token, None

    def value_of(key: str, inline: str | None) -> str:
        nonlocal index
        if inline is not None:
            return inline
        index += 1
        if index >= len(argv):
            raise ValueError(f"参数 {key} 缺少取值")
        return argv[index]

    def number_of(key: str, inline: str | None) -> int:
        raw = value_of(key, inline)
        try:
            return int(raw)
        except ValueError:
            raise ValueError(f"参数 {key} 需要整数，收到：{raw}") from None

    index = 0
    try:
        while index < len(argv):
            key, inline = split_option(argv[index])
            if key in ("-m", "--model"):
                model_key = value_of(key, inline)
            elif key == "--max-tokens":
                max_tokens = number_of(key, inline)
            elif key == "--load":
                load_path = Path(value_of(key, inline))
            elif key == "--prompt-file":
                prompt_path = Path(value_of(key, inline))
            elif key in ("-d", "--device", "-c", "--context", "--kv", "--threads"):
                print(red("运行模式由系统按模型自动选择最优配置，不能手动指定；只需选择 chat 或 serve。"))
                return 2
            elif key in ("-h", "--help"):
                print(cyan("用法：runmodel chat [-m MODEL] [--max-tokens N] [--load FILE] [--prompt-file FILE]　（运行模式自动选择）"))
                return 0
            index += 1
    except ValueError as exc:
        print(red(str(exc)))
        print(cyan("用法：runmodel chat [-m MODEL] [--max-tokens N] [--load FILE] [--prompt-file FILE]　（运行模式自动选择）"))
        return 2

    # Read the transcript before loading a model: its recorded model can be
    # used as the default, so `chat --load file` resumes in one step.
    load_log: ChatLog | None = None
    if load_path is not None:
        load_log = _require_chat(load_path)
        if load_log is None:
            return 1
        if model_key is None and load_log.model:
            model_key = load_log.model
            print(dim(f"    （按记录里的模型 {model_key} 继续）"))
    prompt_text: str | None = None
    if prompt_path is not None:
        try:
            prompt_text = prompt_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            print(f"{red('读取失败：')} {exc}")
            return 1

    engine = Engine()
    print(cyan(engine.gpu().summary()))

    if model_key is None:
        models = _print_models(engine)
        if not models:
            return 1
        try:
            choice = input("选择模型（序号或名称）[1]：").strip() or "1"
            think = input(_THINK_PROMPT).strip()
            split = input(_SPLIT_PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        model_key = choice
        engine.think = think == "1"
        engine.split = _parse_split(split)

    try:
        model = engine.load(model_key)
    except KeyboardInterrupt:
        print()
        engine.close()
        return 0
    except (FileNotFoundError, ValueError, IndexError, RuntimeError) as exc:
        print(red(f"无法加载模型：{exc}"))
        return 1
    print(
        f"{green('已加载')} {bold(model.id)}；运行于 {cyan(engine.running_on)}{_device_note(engine)}，"
        f"KV {cyan(engine.kv_type)}，上下文 {cyan(str(engine.context_size))}。"
        f"{dim('输入 /help 查看命令，/quit 退出。')}\n"
    )

    history: list[ChatMessage] = []
    system_prompt: str | None = None
    if load_log is not None:
        assert load_path is not None
        history.extend(load_log.history)
        system_prompt = load_log.system_prompt
        _report_load(load_path, load_log, model.id)
    last_seconds = 0.0
    # Show the /stats readout after every reply by default. /stats off turns
    # it off for the rest of the session; /stats still works on demand.
    auto_stats = True

    def send(text: str) -> None:
        """Send one user message (possibly very long or multi-line)."""
        nonlocal last_seconds
        messages = ([ChatMessage("system", system_prompt)] if system_prompt else []) + history
        messages.append(ChatMessage("user", text))
        print(paint(f"{model.id}> ", "bold", "green"), end="", flush=True)
        started = time.perf_counter()
        try:
            reply = _stream_reply(engine, messages, max_tokens)
        except Exception as exc:
            print(f"\n{red('[错误]')} {exc}")
            return
        last_seconds = time.perf_counter() - started
        if auto_stats:
            _print_stats(engine, last_seconds, title="本次回复")
        engine.guard_slow_gpu()
        history.append(ChatMessage("user", text))
        history.append(ChatMessage("assistant", reply))

    if prompt_text and prompt_text.strip():
        print(dim(f"    （已读取 {len(prompt_text)} 字符，来自 {prompt_path}）"))
        send(prompt_text)
    try:
        while True:
            try:
                line = input(paint("I> ", "bold", "cyan")).strip()
            except EOFError:
                break
            except KeyboardInterrupt:
                print()
                break
            if not line:
                continue
            lowered = line.lower()
            if lowered in ("/quit", "/exit"):
                break
            if lowered == "/help":
                _print_help()
                continue
            if lowered == "/stats" or lowered.startswith("/stats "):
                option = line[len("/stats"):].strip().lower()
                if option in ("on", "off"):
                    auto_stats = option == "on"
                    print(dim(f"（已{'开启' if auto_stats else '关闭'}每轮自动显示统计）"))
                else:
                    _print_stats(engine, last_seconds)
                continue
            if lowered == "/clear":
                history.clear()
                print(dim("（已清空对话记录）"))
                continue
            if lowered == "/system" or lowered.startswith("/system "):
                system_prompt = line[len("/system"):].strip() or None
                if system_prompt:
                    print(green(f"已设置系统提示词：{system_prompt}"))
                else:
                    print(dim("（已清除系统提示词）"))
                continue
            if lowered == "/save" or lowered.startswith("/save "):
                raw = line[len("/save"):].strip()
                target = Path(raw) if raw else _default_save_path()
                _save_chat(target, model.id, system_prompt, history)
                continue
            if lowered == "/load" or lowered.startswith("/load "):
                raw = line[len("/load"):].strip().strip('"').strip("'")
                if not raw:
                    _print_chat_files()
                    continue
                if raw.isdigit():
                    files = _list_chat_files()
                    number = int(raw)
                    if not 1 <= number <= len(files):
                        print(red(f"载入失败：序号 {number} 不在列表里（先运行 /load 查看）"))
                        continue
                    target = files[number - 1]
                else:
                    target = Path(raw)
                loaded = _load_chat(target, model.id)
                if loaded is not None:
                    system_prompt = loaded.system_prompt
                    history[:] = loaded.history
                continue
            if lowered == "/box" or lowered.startswith("/box "):
                initial = line[len("/box"):].strip()
                print(dim("    （已打开记事本：编辑后 Ctrl+S 保存并关闭，内容自动作为一条消息发出）"))
                try:
                    text = edit_box(initial)
                except Exception as exc:
                    print(f"{red('记事本不可用：')} {exc}")
                    print(dim("    （可改用 /file、/clip 输入大段内容）"))
                    continue
                if text is None:
                    print(dim("（已取消，未检测到保存，没有发送内容）"))
                elif text.strip():
                    print(dim(f"    （记事本共 {len(text)} 字符作为一条消息发出）"))
                    send(text)
                else:
                    print(dim("（没有输入内容）"))
                continue
            if lowered == "/file" or lowered.startswith("/file "):
                raw = line[len("/file"):].strip().strip('"').strip("'")
                if not raw:
                    print(dim("用法：/file 路径（把 UTF-8 文本文件整份作为一条消息发出）"))
                    continue
                try:
                    text = Path(raw).read_text(encoding="utf-8")
                except (OSError, UnicodeError) as exc:
                    print(f"{red('读取失败：')} {exc}")
                    continue
                print(dim(f"    （已读取 {len(text)} 字符，来自 {raw}）"))
                if text.strip():
                    send(text)
                else:
                    print(dim("（文件是空的，没有发送）"))
                continue
            if lowered == "/clip":
                text = _read_clipboard()
                if not text or not text.strip():
                    print(red("读取失败：剪贴板为空或不可用（仅 Windows 文本剪贴板）"))
                    continue
                print(dim(f"    （已从剪贴板读取 {len(text)} 字符）"))
                send(text)
                continue
            if lowered == "/model":
                _print_models(engine)
                try:
                    choice = input(paint("切换到（序号或名称）：", "cyan")).strip()
                    think = input(_THINK_PROMPT).strip() if choice else None
                    split = input(_SPLIT_PROMPT).strip() if choice else None
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if choice:
                    previous_think = engine.think
                    previous_split = engine.split
                    engine.think = think == "1"
                    engine.split = _parse_split(split)
                    try:
                        model = engine.load(choice)
                        history.clear()
                        print(
                            f"{green('已切换到')} {bold(model.id)}；"
                            f"运行于 {cyan(engine.running_on)}{_device_note(engine)}，"
                            f"KV {cyan(engine.kv_type)}，上下文 {cyan(str(engine.context_size))}"
                        )
                    except Exception as exc:
                        engine.think = previous_think
                        engine.split = previous_split
                        print(f"{red('切换失败：')} {exc}")
                continue
            send(line)
    except KeyboardInterrupt:
        print()
    finally:
        engine.close()
        print(dim("（对话仅保存在内存中，退出时已全部清除；只有 /save 会写入文件）"))
    return 0
