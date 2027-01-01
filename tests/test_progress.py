"""上下文占用进度条：渲染、颜色阈值、原地刷新与 /stats 集成。"""

import contextlib
import io
import unittest
from unittest import mock

from runmodel.progress import (
    BAR_WIDTH,
    GREEN,
    RED,
    RESET,
    YELLOW,
    bar_color,
    bar_percent,
    draw_bar,
    paint_bar,
    render_bar,
)


class BarMathTest(unittest.TestCase):
    def test_percent_is_integer_and_clamped(self):
        self.assertEqual(bar_percent(0, 131072), 0)
        self.assertEqual(bar_percent(65536, 131072), 50)
        self.assertEqual(bar_percent(131072, 131072), 100)
        self.assertEqual(bar_percent(999999, 131072), 100)
        self.assertEqual(bar_percent(-5, 131072), 0)
        self.assertEqual(bar_percent(10, 0), 0)

    def test_color_thresholds(self):
        self.assertEqual(bar_color(0), GREEN)
        self.assertEqual(bar_color(49), GREEN)
        self.assertEqual(bar_color(50), YELLOW)
        self.assertEqual(bar_color(79), YELLOW)
        self.assertEqual(bar_color(80), RED)
        self.assertEqual(bar_color(100), RED)

    def test_bar_grows_to_full_width(self):
        self.assertEqual(paint_bar(0, color=False), "[" + "░" * BAR_WIDTH + "]   0%")
        self.assertEqual(paint_bar(50, color=False), "[" + "█" * 15 + "░" * 15 + "]  50%")
        self.assertEqual(paint_bar(80, color=False), "[" + "█" * 24 + "░" * 6 + "]  80%")
        self.assertEqual(paint_bar(100, color=False), "[" + "█" * BAR_WIDTH + "] 100%")

    def test_color_when_forced(self):
        text = paint_bar(0, color=True)
        self.assertTrue(text.startswith(GREEN))
        self.assertIn(RESET, text)
        self.assertIn(YELLOW, paint_bar(50, color=True))
        self.assertIn(RED, paint_bar(80, color=True))


class RenderTest(unittest.TestCase):
    def test_render_bar_matches_terminal_line(self):
        line = render_bar(0, "q4_0", color=False)
        self.assertTrue(line.startswith("上下文占用："))
        self.assertIn("     0/131072 tokens", line)
        self.assertIn("[" + "░" * BAR_WIDTH + "]   0%", line)
        self.assertIn("（占 q4_0 缓存的 0%）！", line)
        self.assertTrue(line.endswith("！"))

    def test_render_bar_uses_cache_type_and_total(self):
        line = render_bar(4096, "q8_0", total=8192, color=False)
        self.assertIn("（占 q8_0 缓存的 50%）！", line)
        self.assertIn("  4096/  8192 tokens", line)

    def test_draw_bar_uses_carriage_return_clear_and_flush(self):
        stream = mock.MagicMock()
        draw_bar(0, "q4_0", color=False, stream=stream)
        written = stream.write.call_args.args[0]
        self.assertTrue(written.startswith("\r"))
        self.assertTrue(written.endswith("\033[K"))
        self.assertIn("上下文占用：", written)
        stream.flush.assert_called_once_with()


class StatsIntegrationTest(unittest.TestCase):
    def test_stats_line_contains_bar_and_punctuation(self):
        from runmodel.cli import _print_stats

        engine = mock.MagicMock()
        engine.last_usage = {
            "prompt_tokens": 14, "completion_tokens": 10,
            "predicted_per_second": 9.5,
        }
        engine.context_size = 131072
        engine.kv_type = "q4_0"
        buf = io.StringIO()
        # 单测在真终端运行时默认会着色；固定关掉颜色以便断言纯文本。
        with mock.patch("runmodel.progress._color_enabled", return_value=False):
            with contextlib.redirect_stdout(buf):
                _print_stats(engine, 0.0, title="本次回复")
        out = buf.getvalue()
        self.assertIn("24/131072 tokens", out)
        self.assertIn("[" + "░" * BAR_WIDTH + "]   0%", out)
        self.assertIn("（占 q4_0 缓存的 0%）！", out)
        # 4 空格缩进、且仍是 4 行字段
        lines = [l for l in out.splitlines() if "：" in l and not l.endswith("：")]
        self.assertEqual(len(lines), 4)
        for line in lines:
            self.assertTrue(line.startswith("    "))
            self.assertFalse(line.startswith("     "))


if __name__ == "__main__":
    unittest.main(verbosity=2)
