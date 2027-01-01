"""Readability helpers for terminal output.

Colours are plain ANSI escapes. They switch themselves off when stdout is not
a terminal (pipes, tests), when NO_COLOR is set, or when a legacy Windows
console refuses virtual terminal processing.
"""

import argparse
import os
import re
import sys
import unicodedata

_RESET = "\x1b[0m"
_CODES = {
    "bold": "\x1b[1m",
    "dim": "\x1b[90m",
    "red": "\x1b[31m",
    "green": "\x1b[32m",
    "yellow": "\x1b[33m",
    "blue": "\x1b[34m",
    "magenta": "\x1b[35m",
    "cyan": "\x1b[36m",
}
_enabled: bool | None = None


def _enable_vt() -> bool:
    """Turn on ANSI escape handling for the current Windows console."""
    if os.name != "nt":
        return True
    try:
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        return False


def enabled() -> bool:
    """Whether styled output should be emitted right now."""
    global _enabled
    if _enabled is None:
        ok = (
            sys.stdout.isatty()
            and not os.environ.get("NO_COLOR")
            and os.environ.get("TERM") != "dumb"
        )
        _enabled = ok and _enable_vt()
    return _enabled


def paint(text: str, *styles: str) -> str:
    """Wrap text in the given styles; return it untouched when colour is off."""
    if not styles or not enabled():
        return text
    prefix = "".join(_CODES[name] for name in styles if name in _CODES)
    if not prefix:
        return text
    return f"{prefix}{text}{_RESET}"


def bold(text: str) -> str:
    return paint(text, "bold")


def dim(text: str) -> str:
    return paint(text, "dim")


def red(text: str) -> str:
    return paint(text, "red")


def green(text: str) -> str:
    return paint(text, "green")


def yellow(text: str) -> str:
    return paint(text, "yellow")


def magenta(text: str) -> str:
    return paint(text, "magenta")


def cyan(text: str) -> str:
    return paint(text, "cyan")


def display_width(text: str) -> int:
    """Terminal columns occupied by a string (CJK chars take two)."""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def pad(text: str, width: int, align: str = "left") -> str:
    """Pad by display width so Chinese labels keep tables aligned.

    Always pad *before* painting: ANSI escapes must not count as columns.
    """
    gap = max(0, width - display_width(text))
    if align == "right":
        return " " * gap + text
    return text + " " * gap


class ChineseHelpFormatter(argparse.HelpFormatter):
    """argparse help with Chinese section titles and usage prefix."""

    def add_usage(self, usage, actions, groups, prefix=None):
        return super().add_usage(usage, actions, groups, prefix or "用法：")

    def start_section(self, heading):
        titles = {
            "positional arguments": "位置参数",
            "optional arguments": "可选参数",
            "options": "选项",
        }
        super().start_section(titles.get(heading, heading))

    def _get_help_string(self, action):
        if action.dest == "help":
            return "显示本帮助信息并退出"
        return super()._get_help_string(action)


class ChineseArgumentParser(argparse.ArgumentParser):
    """ArgumentParser whose help and error banner are in Chinese."""

    # argparse builds these messages in English; translate the parts a user
    # actually sees. Option names and candidate values stay untouched.
    _ERROR_TEXT = (
        ("the following arguments are required: ", "缺少必填参数："),
        ("unrecognized arguments: ", "无法识别的参数："),
        ("expected at least one argument", "至少需要一个参数取值"),
        ("expected one argument", "缺少参数取值"),
        ("invalid choice: ", "取值无效："),
        ("invalid int value: ", "需要整数，收到："),
        ("ambiguous option: ", "参数有歧义："),
        ("argument ", "参数 "),
    )

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("formatter_class", ChineseHelpFormatter)
        super().__init__(*args, **kwargs)

    def error(self, message):
        self.print_usage(sys.stderr)
        text = re.sub(r"\(choose from ([^)]*)\)", r"（可选值：\1）", str(message))
        for english, chinese in self._ERROR_TEXT:
            text = text.replace(english, chinese)
        self.exit(2, f"{self.prog}：错误：{text}\n")
