"""上下文占用进度条：静态渲染与终端原地刷新两种用法。

颜色沿用终端 ANSI（<50% 绿、<80% 黄、>=80% 红）；非终端输出（管道、
测试、文档生成）自动关闭颜色，与 console.py 的行为保持一致。
"""

import sys
import time

from .console import enabled as _color_enabled

MAX_TOKENS = 131072
BAR_WIDTH = 30
GREEN, YELLOW, RED, RESET = "\033[32m", "\033[33m", "\033[31m", "\033[0m"


def bar_percent(current: int, total: int) -> int:
    """已用 token 的百分比（整数，截断并夹在 0..100）。"""
    if total <= 0:
        return 0
    return max(0, min(100, int(current) * 100 // int(total)))


def bar_color(percent: int) -> str:
    """按占用率选颜色：绿 / 黄 / 红。"""
    return GREEN if percent < 50 else (YELLOW if percent < 80 else RED)


def paint_bar(percent: int, bar_width: int = BAR_WIDTH, *, color: bool | None = None) -> str:
    """返回 `[████░░░]  50%` 这一段，不含标签与数值。"""
    if color is None:
        color = _color_enabled()
    if bar_width <= 0:
        bar_width = BAR_WIDTH
    percent = max(0, min(100, int(percent)))
    filled = percent * bar_width // 100
    bar = "█" * filled + "░" * (bar_width - filled)
    style = bar_color(percent) if color else ""
    reset = RESET if color else ""
    return f"{style}[{bar}]{reset} {percent:3d}%"


def render_bar(
    current: int,
    cache_type: str = "q4_0",
    *,
    total: int = MAX_TOKENS,
    bar_width: int = BAR_WIDTH,
    color: bool | None = None,
) -> str:
    """渲染完整一行进度条文本（不含 \\r、清行与 flush）。"""
    percent = bar_percent(current, total)
    return (
        f"上下文占用： {max(0, int(current)):6d}/{max(1, int(total)):6d} tokens "
        f"{paint_bar(percent, bar_width, color=color)} "
        f"（占 {cache_type} 缓存的 {percent}%）！"
    )


def draw_bar(
    current: int,
    cache_type: str = "q4_0",
    *,
    total: int = MAX_TOKENS,
    bar_width: int = BAR_WIDTH,
    color: bool | None = None,
    stream=None,
) -> None:
    """原地刷新一行：\\r + 进度条 + \\033[K + 手动 flush（关键）。"""
    out = sys.stdout if stream is None else stream
    out.write(
        "\r"
        + render_bar(current, cache_type, total=total, bar_width=bar_width, color=color)
        + "\033[K"
    )
    out.flush()


if __name__ == "__main__":  # python -m runmodel.progress 查看动画演示
    for tok in range(0, MAX_TOKENS + 1, 4096):
        draw_bar(tok)
        time.sleep(0.05)
    print()
