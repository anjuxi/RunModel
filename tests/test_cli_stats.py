"""chat 模式：每轮回复后自动输出 /stats 统计，以及开关行为。"""

import contextlib
import io
import unittest
from unittest import mock


class AutoStatsTest(unittest.TestCase):
    @staticmethod
    def _run(inputs):
        from runmodel.cli import run as chat_run

        events = [
            {"choices": [{"delta": {"content": "收到"}}]},
            {"usage": {
                "prompt_tokens": 174,
                "completion_tokens": 445,
                "predicted_per_second": 16.5,
            }},
        ]
        buf = io.StringIO()
        with mock.patch("runmodel.cli.Engine") as eng, \
             mock.patch("builtins.input", side_effect=inputs):
            engine = eng.return_value
            engine.gpu.return_value.summary.return_value = "AMD 显卡：测试"
            engine.load.return_value.id = "Qwen3.5-4B-abliterated.Q4_K_M"
            engine.running_on = "GPU (Vulkan)"
            engine.kv_type = "q4_0"
            engine.context_size = 131072
            engine.last_usage = {
                "prompt_tokens": 174,
                "completion_tokens": 445,
                "predicted_per_second": 16.5,
            }
            engine.chat.return_value = events
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                code = chat_run(["-m", "x"])
        return code, buf.getvalue()

    def test_stats_printed_after_every_reply(self):
        code, out = self._run(["你好", "再问", EOFError()])
        self.assertEqual(code, 0)
        self.assertEqual(out.count("本次回复："), 2)
        self.assertIn("输入 token", out)
        self.assertIn("生成速度", out)
        self.assertIn("16.5 tok/s", out)
        self.assertIn("619/131072 tokens", out)
        self.assertIn("q4_0", out)

    def test_stats_off_disables_auto_but_keeps_manual(self):
        code, out = self._run(["/stats off", "你好", "/stats", EOFError()])
        self.assertEqual(code, 0)
        self.assertIn("已关闭每轮自动显示统计", out)
        self.assertNotIn("本次回复：", out)
        # /stats without an argument still shows the readout on demand.
        self.assertIn("上次回复：", out)
        self.assertIn("16.5 tok/s", out)

    def test_stats_on_re_enables(self):
        code, out = self._run(["/stats off", "/stats on", "你好", EOFError()])
        self.assertEqual(code, 0)
        self.assertIn("已开启每轮自动显示统计", out)
        self.assertEqual(out.count("本次回复："), 1)

    def test_help_lists_the_toggle(self):
        from runmodel.cli import _V_HELP

        entry = dict(_V_HELP)
        self.assertIn("stats [on|off]", entry)
        self.assertIn("开关", entry["stats [on|off]"])


class OutputFormatTest(unittest.TestCase):
    """chat 输出的提示符、模型名前缀、标点与 4 空格缩进。"""

    def test_input_prompt_is_I_and_reply_prefix_is_full_model_name(self):
        from runmodel.cli import run as chat_run

        buf = io.StringIO()
        with mock.patch("runmodel.cli.Engine") as eng, \
             mock.patch("builtins.input", side_effect=["你好", EOFError()]) as prompted:
            engine = eng.return_value
            engine.gpu.return_value.summary.return_value = "AMD 显卡：测试！"
            engine.load.return_value.id = "Qwen3.5-4B-abliterated.Q4_K_M"
            engine.running_on = "GPU (Vulkan)"
            engine.kv_type = "q4_0"
            engine.context_size = 131072
            engine.last_usage = {
                "prompt_tokens": 14, "completion_tokens": 10,
                "predicted_per_second": 9.5,
            }
            engine.chat.return_value = [{"choices": [{"delta": {"content": "收到"}}]}]
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                chat_run(["-m", "x"])
        out = buf.getvalue()
        self.assertIn("I> ", prompted.call_args_list[0].args[0])
        self.assertIn("Qwen3.5-4B-abliterated.Q4_K_M> ", out)
        self.assertNotIn("我> ", out)
        self.assertNotIn("助手> ", out)

    def test_stats_block_uses_four_space_indent(self):
        from runmodel.cli import _print_stats

        engine = mock.MagicMock()
        engine.last_usage = {
            "prompt_tokens": 14, "completion_tokens": 10,
            "predicted_per_second": 9.5,
        }
        engine.context_size = 131072
        engine.kv_type = "q4_0"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _print_stats(engine, 0.0, title="本次回复")
        lines = [
            line for line in buf.getvalue().splitlines()
            if "：" in line and not line.endswith("：")
        ]
        self.assertEqual(len(lines), 4)
        for line in lines:
            self.assertTrue(line.startswith("    "), repr(line))
            self.assertFalse(line.startswith("     "), repr(line))

    def test_help_block_uses_four_space_indent(self):
        from runmodel.cli import _print_help

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _print_help()
        lines = [line for line in buf.getvalue().splitlines() if line.lstrip().startswith("/")]
        self.assertEqual(len(lines), 11)
        for command in ("/load", "/box", "/file", "/clip"):
            self.assertTrue(any(command in line for line in lines))
        for line in lines:
            self.assertTrue(line.startswith("    "), repr(line))
            self.assertFalse(line.startswith("     "), repr(line))

    def test_gpu_summary_ends_with_punctuation(self):
        from runmodel.gpu import GpuReport

        ok = GpuReport(True, ["gfx1035"], compute_units=6, global_memory_gb=6.2, unified=True)
        self.assertEqual(ok.summary(), "AMD 显卡：gfx1035，6 CU，6.2 GB（统一内存）！")
        missing = GpuReport(False, [])
        self.assertTrue(missing.summary().endswith("！"))

    def test_gpu_summary_marks_device_name_red(self):
        from runmodel.gpu import GpuReport

        ok = GpuReport(True, ["gfx1035"], compute_units=6, global_memory_gb=6.2, unified=True)
        with mock.patch("runmodel.console.enabled", return_value=True):
            self.assertEqual(
                ok.summary(),
                "AMD 显卡：\x1b[31mgfx1035\x1b[0m，6 CU，6.2 GB（统一内存）！",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
