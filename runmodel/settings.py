"""Persist chat defaults in a small settings.json next to models.json.

Only the chat command reads these values, so the HTTP server stays stateless.
Command line flags always win over the saved defaults.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .console import bold, cyan, dim, green, pad, red, yellow

SETTINGS_FILE = Path(__file__).resolve().parent / "settings.json"

_V_DEFAULTS = {
    "model": "",
    "max_tokens": 4096,
}


@dataclass
class Settings:
    """Saved chat defaults; the runtime mode is always chosen automatically."""

    model: str = ""
    max_tokens: int = 4096

    def as_dict(self) -> dict:
        return asdict(self)


def load_settings(path: Path | str | None = None) -> Settings:
    """Read settings.json, falling back to built-in defaults for missing keys."""
    target = Path(path) if path is not None else SETTINGS_FILE
    merged = dict(_V_DEFAULTS)
    if target.is_file():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key in _V_DEFAULTS:
                    if key in raw:
                        merged[key] = raw[key]
        except (OSError, json.JSONDecodeError):
            pass
    try:
        max_tokens = int(merged["max_tokens"])
        merged["max_tokens"] = max_tokens if max_tokens > 0 else _V_DEFAULTS["max_tokens"]
        merged["model"] = str(merged["model"] or "")
    except (TypeError, ValueError):
        merged = dict(_V_DEFAULTS)
    return Settings(**merged)


def save_settings(settings: Settings, path: Path | str | None = None) -> None:
    """Write the settings to disk, creating the file when it does not exist."""
    target = Path(path) if path is not None else SETTINGS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(settings.as_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _print_settings(settings: Settings, path: Path) -> None:
    """Show the current saved defaults with their file location."""
    print(cyan(f"当前聊天默认设置（不含对话内容，{path}）："))
    shown = {
        "model": settings.model or dim("（每次询问）"),
        "max_tokens": settings.max_tokens,
        "运行模式": dim("按模型自动选择最优，显存不足自动降级"),
    }
    for key, value in shown.items():
        print(f"  {yellow(pad(key + ':', 14))} {value} ！")
    print()


def run(argv: list[str] | None = None) -> int:
    """CLI entry point for `python main.py config`."""
    argv = list(argv or [])
    model: str | None = None
    max_tokens: int | None = None
    reset = False
    index = 0
    usage = "用法：runmodel config [--model MODEL] [--max-tokens N] [--reset]"
    try:
        while index < len(argv):
            token = argv[index]
            if token in ("-m", "--model"):
                index += 1
                model = argv[index]
            elif token in ("-d", "--device", "-c", "--context"):
                print(red("运行模式由系统按模型自动选择最优配置，不能手动指定。"))
                return 2
            elif token in ("--max-tokens",):
                index += 1
                max_tokens = int(argv[index])
            elif token in ("--reset",):
                reset = True
            elif token in ("-h", "--help"):
                print(cyan(usage))
                return 0
            index += 1
    except (IndexError, ValueError):
        print(red("参数缺少取值或整数不合法，例如：runmodel config --max-tokens 2048 ！"))
        print(cyan(usage))
        return 2

    if max_tokens is not None and max_tokens < 1:
        print(red("--max-tokens 必须为正整数。"))
        return 2

    if reset:
        settings = Settings()
        save_settings(settings)
        print(green("已重置默认设置。"))
        _print_settings(settings, SETTINGS_FILE)
        return 0

    if any(value is not None for value in (model, max_tokens)):
        settings = load_settings()
        if model is not None:
            settings.model = model.strip()
        if max_tokens is not None:
            settings.max_tokens = max_tokens
        save_settings(settings)
        print(green("已保存默认设置（不含对话内容）。"))
    else:
        settings = load_settings()

    _print_settings(settings, SETTINGS_FILE)
    print(bold(f"✅ 聊天默认设置就绪！用 {cyan('python main.py chat')} 开始。\n"))
    return 0
