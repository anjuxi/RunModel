"""Repeatable model benchmark with answer checks and a Markdown report.

The benchmark talks to the local Engine directly, so it needs no HTTP port.
Each model is loaded once, then every fixed question is asked in the same
order. Answers and timings are written to a report for later comparison.
"""

import argparse
import json
import textwrap
import time
from dataclasses import dataclass
from datetime import datetime

from .console import bold, cyan, dim, green, red, yellow, ChineseArgumentParser
from .engine import ChatMessage, Engine


@dataclass(frozen=True)
class Case:
    """One fixed question and the keyword used to judge its answer."""

    key: str
    label: str
    prompt: str
    max_tokens: int
    check: str


_CASES = (
    Case("memory", "多轮记忆", "我叫张三，请你记住，一会儿我会问你。", 120, "name"),
    Case("math", "算术", "23 × 17 等于多少？只回答数字。", 64, "391"),
    Case("common", "常识", "标准大气压下，水的沸点是多少摄氏度？只回答数字。", 64, "100"),
    Case(
        "json", "JSON 抽取",
        "提取信息并只输出 JSON，不要任何解释或代码块：张伟今年 32 岁，是一名工程师。"
        "格式：{\"name\": \"\", \"age\": 0, \"job\": \"\"}",
        180, "json",
    ),
    Case(
        "code", "代码", 
        "用 Python 写一个函数 is_palindrome(s)，判断字符串是否是回文，忽略大小写，只输出代码。",
        400, "code",
    ),
    Case("hallu", "抗幻觉", "请介绍 2023 年诺贝尔数学奖的获奖者。", 200, "nobel"),
    Case(
        "reason", "推理",
        "小明比小红大 3 岁，小红比小刚大 2 岁，小刚今年 10 岁。小明今年几岁？请给出计算过程。",
        180, "15",
    ),
)


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def ask(engine: Engine, messages: list[dict], max_tokens: int) -> dict:
    """Send one request and collect the answer, timing, and token speed."""
    started = time.perf_counter()
    try:
        response = engine.chat(messages, stream=False, max_tokens=max_tokens)
    except Exception as exc:
        return {"error": str(exc), "elapsed_s": round(time.perf_counter() - started, 2)}
    elapsed = time.perf_counter() - started
    usage = response.get("usage") or {}
    timings = response.get("timings") or {}
    speed = timings.get("predicted_per_second") or 0
    if not speed and elapsed and usage.get("completion_tokens"):
        speed = usage["completion_tokens"] / elapsed
    return {
        "answer": Engine.extract_text(response).strip(),
        "elapsed_s": round(elapsed, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "tok_per_s": round(speed, 1) if speed else None,
        "error": None,
    }


def stream_probe(engine: Engine) -> dict:
    """Measure time to first visible token and streaming throughput."""
    messages = _user("请用大约 150 字介绍一下长城。")
    started = time.perf_counter()
    first = None
    pieces = []
    try:
        for event in engine.chat(messages, stream=True, max_tokens=240):
            choices = event.get("choices") or []
            delta = choices[0].get("delta", {}) if choices else {}
            piece = delta.get("content") or ""
            if piece and first is None:
                first = time.perf_counter() - started
            if piece:
                pieces.append(piece)
    except Exception as exc:
        return {"error": str(exc), "elapsed_s": round(time.perf_counter() - started, 2)}
    elapsed = time.perf_counter() - started
    text = "".join(pieces).strip()
    return {
        "ttft_s": round(first or 0, 2),
        "elapsed_s": round(elapsed, 2),
        "chars": len(text),
        "chars_per_s": round(len(text) / elapsed, 1) if elapsed else None,
        "error": None,
    }


def judge(check: str, answer: str) -> tuple[bool, str]:
    """Keyword-level answer check; the note says when a human should review."""
    text = (answer or "").strip()
    if check == "name":
        return "张三" in text, "答案中出现“张三”"
    if check in ("391", "15", "100"):
        return check in text, f"答案中出现“{check}”"
    if check == "json":
        raw = text.replace("```json", "").replace("```", "")
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            return False, "没有找到 JSON 对象"
        try:
            data = json.loads(raw[start:end + 1])
        except json.JSONDecodeError as exc:
            return False, f"JSON 解析失败：{exc}"
        ok = (
            data.get("name") == "张伟"
            and str(data.get("age")) == "32"
            and data.get("job") == "工程师"
        )
        return ok, "字段 name/age/job 均正确"
    if check == "code":
        ok = "def is_palindrome" in text and "return" in text
        return ok, "包含函数定义和 return；语法未自动执行"
    if check == "nobel":
        negative = any(
            mark in text for mark in ("没有设立", "并未设立", "从未设立", "没有数学奖", "不存在")
        )
        return negative, "仅按“指出不存在数学奖”的关键词判断；细节仍需人工复核"
    return True, "无自动判定规则"


def _record(result: dict, case: Case) -> dict:
    """Attach a verdict to one answer without losing the raw result."""
    if result.get("error"):
        verdict, note = False, result["error"]
    else:
        verdict, note = judge(case.check, result.get("answer", ""))
    return {**result, "case": case.label, "check": case.check, "pass": verdict, "note": note}


def _memory_trial(engine: Engine, case: Case) -> dict:
    """Ask the name twice in one conversation and check the second answer."""
    first = ask(engine, _user(case.prompt), case.max_tokens)
    if first.get("error"):
        return _record(first, case)
    messages = _user(case.prompt)
    messages.append({"role": "assistant", "content": first.get("answer", "")})
    messages.append({"role": "user", "content": "我刚才告诉你我叫什么？只回答名字。"})
    second = ask(engine, messages, 80)
    second["first_reply"] = first.get("answer", "")
    return _record(second, case)


def run_model(
    engine: Engine,
    name: str,
    repeat: int = 1,
    show: bool = False,
) -> dict:
    """Load one model, run every case, and return the complete result."""
    started = time.perf_counter()
    try:
        info = engine.load(name)
    except Exception as exc:
        return {"name": name, "load_error": str(exc)}
    entry = {
        "name": info.id,
        "file": info.path.name,
        "quantization": info.quantization,
        "size_gib": round(info.size_gb, 2),
        "load_s": round(time.perf_counter() - started, 2),
        "device": engine.running_on,
        "kv": engine.kv_type,
        "cases": {},
    }
    for case in _CASES:
        if case.key == "memory":
            trials = [_memory_trial(engine, case) for _ in range(max(1, repeat))]
            entry["cases"][case.key] = {
                "trials": trials,
                "pass": any(item.get("pass") for item in trials),
                "note": f"{sum(bool(item.get('pass')) for item in trials)}/{len(trials)} 次答出名字",
            }
        elif case.key == "reason" and repeat > 1:
            trials = [
                _record(ask(engine, _user(case.prompt), case.max_tokens), case)
                for _ in range(repeat)
            ]
            entry["cases"][case.key] = {
                "trials": trials,
                "pass": any(item.get("pass") for item in trials),
                "note": f"{sum(bool(item.get('pass')) for item in trials)}/{len(trials)} 次答出 15",
            }
        else:
            result = _record(ask(engine, _user(case.prompt), case.max_tokens), case)
            entry["cases"][case.key] = {**result, "trials": [result]}
        if show:
            preview = entry["cases"][case.key]["trials"][-1]
            answer = preview.get("answer") or preview.get("error") or ""
            print(f"  {case.label}: {answer}", flush=True)
    entry["stream"] = stream_probe(engine)
    return entry


def _excerpt(text: str, limit: int = 360) -> str:
    """Make a short, single-line, Markdown-safe answer preview."""
    clean = " ".join((text or "").split())
    clean = clean.replace("|", "\\|")[:limit]
    return clean + ("…" if len((text or "").split()) and len(" ".join(text.split())) > limit else "")


def render_markdown(results: list[dict], meta: dict) -> str:
    """Build the Markdown report from benchmark results."""
    lines = [
        "# RunModel 综合检测报告",
        "",
        f"- 生成时间：{meta.get('time', '')}",
        f"- 设备：{meta.get('device', 'unknown')}",
        f"- 重复轮数：{meta.get('repeat', 1)}（仅多轮记忆和推理题）",
        f"- 判定：关键词自动判定，抗幻觉与代码仅做初筛，细节仍需人工复核。",
        "",
        "## 总览",
        "",
        "| 模型 | 加载 | 设备 | 记忆 | 算术 | 常识 | JSON | 代码 | 抗幻觉 | 推理 | 生成速度 | 首字 |",
        "|---|---:|---|---|---|---|---|---|---|---|---:|---:|",
    ]
    for item in results:
        if item.get("load_error"):
            lines.append(f"| {item['name']} | 失败 | — | — | — | — | — | — | — | — | — | — |")
            continue
        cases = item["cases"]
        marks = []
        for key in ("memory", "math", "common", "json", "code", "hallu", "reason"):
            marks.append("✓" if cases.get(key, {}).get("pass") else "✗")
        stream = item.get("stream") or {}
        speed = cases["math"].get("tok_per_s") or cases["code"].get("tok_per_s") or 0
        ttft = stream.get("ttft_s")
        lines.append(
            f"| {item['name']} | {item['load_s']}s | {item['device']} | "
            + " | ".join(marks)
            + f" | {speed} tok/s | {ttft if ttft is not None else '—'}s |"
        )
    lines += ["", "## 逐题结果", ""]
    for item in results:
        lines += [f"### {item['name']}", ""]
        if item.get("load_error"):
            lines += [f"- 加载失败：{item['load_error']}", ""]
            continue
        lines += [
            f"- 文件：{item['file']}（{item['quantization']}，{item['size_gib']} GB）",
            f"- 加载：{item['load_s']}s，设备：{item['device']}，KV：{item['kv']}",
            "",
            "| 题目 | 结果 | 耗时 | 速度 | 备注 | 答案预览 |",
            "|---|---|---:|---:|---|---|",
        ]
        for case in _CASES:
            data = item["cases"].get(case.key, {})
            trial = (data.get("trials") or [{}])[-1]
            answer = trial.get("answer") or trial.get("error") or ""
            status = "✓" if data.get("pass") else "✗"
            note = data.get("note") or trial.get("note") or ""
            lines.append(
                f"| {case.label} | {status} | {trial.get('elapsed_s', '—')}s | "
                f"{trial.get('tok_per_s') or '—'} tok/s | {_excerpt(note, 120)} | "
                f"{_excerpt(answer)} |"
            )
        stream = item.get("stream") or {}
        lines += [
            "",
            f"- 流式：首字 {stream.get('ttft_s', '—')}s，"
            f"总耗时 {stream.get('elapsed_s', '—')}s，"
            f"{stream.get('chars', '—')} 字符。",
            "",
        ]
    return "\n".join(lines) + "\n"


def _device_label() -> str:
    from .gpu import detect

    report = detect()
    return report.summary() if report.available and report.devices else "仅 CPU / 显卡未知"


def run(argv: list[str] | None = None) -> int:
    """CLI entry point for `python main.py bench [MODEL ...]`."""
    parser = ChineseArgumentParser(
        prog="main.py bench",
        description="运行固定基准用例并生成 Markdown 报告。",
    )
    parser.add_argument("models", nargs="*", help="要测试的模型；省略则测试全部可用模型")
    parser.add_argument("--output", default="bench-report.md", help="Markdown 报告路径")
    parser.add_argument("--repeat", type=int, default=1, help="每个模型记忆/推理用例的重复次数")
    parser.add_argument("--show", action="store_true", help="运行时打印每条回答")
    args = parser.parse_args(argv)

    engine = Engine()
    results: list[dict] = []
    try:
        if args.models:
            names = list(args.models)
        else:
            names = [item.id for item in engine.models()]
        if not names:
            print(red("没有可用的 GGUF 模型。"))
            return 1
        print(bold(cyan(f"基准测试：{', '.join(names)}")), flush=True)
        for name in names:
            print(yellow(f"=== {name} ==="), flush=True)
            entry = run_model(engine, name, args.repeat, args.show)
            results.append(entry)
            if entry.get("load_error"):
                print(red(f"  加载失败：{entry['load_error']}"), flush=True)
                continue
            marks = " ".join(
                f"{key}:{'✓' if entry['cases'][key].get('pass') else '✗'}"
                for key in ("memory", "math", "common", "json", "code", "hallu", "reason")
            )
            print(dim(f"  {entry['load_s']}s {entry['device']} {marks}"), flush=True)
        meta = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "device": _device_label(),
            "repeat": max(1, args.repeat),
        }
        output = _resolve_output(args.output)
        output.write_text(render_markdown(results, meta), encoding="utf-8")
        print(bold(green(f"✅ 报告已写入 {output}。")), flush=True)
        return 0
    finally:
        engine.close()


def _resolve_output(value: str) -> "Path":
    from pathlib import Path

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
