"""chat 模式：大段内容的输入方式（/box、/file、/clip、--prompt-file）。"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

MODEL = "Qwen3.5-4B-abliterated.Q4_K_M"


def _run(inputs, argv):
    from runmodel.cli import run as chat_run

    buf = io.StringIO()
    with mock.patch("runmodel.cli.Engine") as eng, \
         mock.patch("builtins.input", side_effect=inputs):
        engine = eng.return_value
        engine.gpu.return_value.summary.return_value = "AMD 显卡：测试！"
        engine.load.return_value.id = MODEL
        engine.running_on = "GPU (Vulkan)"
        engine.kv_type = "q4_0"
        engine.context_size = 131072
        engine.last_usage = {
            "prompt_tokens": 10, "completion_tokens": 5, "predicted_per_second": 12.0,
        }
        engine.chat.return_value = [{"choices": [{"delta": {"content": "收到"}}]}]
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = chat_run(list(argv))
    return code, buf.getvalue(), engine


class FileInputTest(unittest.TestCase):
    def test_file_sends_whole_content_without_truncation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "long.txt"
            text = "第一段说明\n\n" + "x" * 20000 + "\n结尾"
            path.write_text(text, encoding="utf-8")
            code, out, engine = _run([f"/file {path}", EOFError()], ["-m", "x"])
        self.assertEqual(code, 0)
        self.assertIn(f"已读取 {len(text)} 字符", out)
        self.assertEqual(engine.chat.call_args.args[0][-1].content, text)
        self.assertEqual(len(engine.chat.call_args.args[0][-1].content), len(text))

    def test_quoted_path_with_spaces(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "my prompt.txt"
            path.write_text("带空格的路径", encoding="utf-8")
            code, out, engine = _run([f'/file "{path}"', EOFError()], ["-m", "x"])
        self.assertEqual(code, 0)
        self.assertEqual(engine.chat.call_args.args[0][-1].content, "带空格的路径")

    def test_missing_file_reports_and_keeps_session(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, engine = _run(
                [f"/file {Path(folder) / 'nope.txt'}", "照常聊", EOFError()],
                ["-m", "x"],
            )
        self.assertEqual(code, 0)
        self.assertIn("读取失败", out)
        self.assertEqual(engine.chat.call_count, 1)
        self.assertEqual(engine.chat.call_args.args[0][-1].content, "照常聊")

    def test_empty_file_sends_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.txt"
            path.write_text("  \n", encoding="utf-8")
            code, out, engine = _run([f"/file {path}", EOFError()], ["-m", "x"])
        self.assertEqual(code, 0)
        self.assertIn("文件是空的", out)
        engine.chat.assert_not_called()


class ClipboardTest(unittest.TestCase):
    def test_clip_sends_clipboard_text(self):
        text = "剪贴板里的长文本\n" + "行" * 3000
        with mock.patch("runmodel.cli._read_clipboard", return_value=text):
            code, out, engine = _run(["/clip", EOFError()], ["-m", "x"])
        self.assertEqual(code, 0)
        self.assertIn("已从剪贴板读取", out)
        self.assertEqual(engine.chat.call_args.args[0][-1].content, text)

    def test_empty_clipboard_reports_error(self):
        with mock.patch("runmodel.cli._read_clipboard", return_value=None):
            code, out, engine = _run(["/clip", EOFError()], ["-m", "x"])
        self.assertEqual(code, 0)
        self.assertIn("剪贴板为空或不可用", out)
        engine.chat.assert_not_called()


class PromptFileArgumentTest(unittest.TestCase):
    def test_startup_sends_file_then_keeps_chatting(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompt.txt"
            path.write_text("很长的提示词\n" + "A" * 12000, encoding="utf-8")
            code, out, engine = _run(["接着问", EOFError()], ["--prompt-file", str(path), "-m", "x"])
        self.assertEqual(code, 0)
        self.assertIn("已读取 12007 字符", out)
        self.assertEqual(engine.chat.call_count, 2)
        self.assertEqual(engine.chat.call_args_list[0].args[0][-1].content,
                         "很长的提示词\n" + "A" * 12000)
        self.assertEqual(engine.chat.call_args_list[1].args[0][-1].content, "接着问")
        self.assertEqual(engine.chat.call_args_list[1].args[0][-2].content, "收到")

    def test_missing_prompt_file_fails_before_loading_model(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, engine = _run([], ["--prompt-file", str(Path(folder) / "nope.txt")])
        self.assertEqual(code, 1)
        self.assertIn("读取失败", out)
        engine.load.assert_not_called()

    def test_help_lists_input_commands(self):
        from runmodel.cli import _V_HELP

        entry = dict(_V_HELP)
        self.assertNotIn("paste", entry)
        for command in ("box [TEXT]", "file [FILE]", "clip"):
            self.assertIn(command, entry)

    def test_help_text_mentions_prompt_file(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            from runmodel.cli import run as chat_run
            chat_run(["--help"])
        self.assertIn("--prompt-file FILE", buf.getvalue())


class ThinkPromptTest(unittest.TestCase):
    def _run_pick(self, inputs):
        from runmodel.cli import run as chat_run

        buf = io.StringIO()
        item = mock.MagicMock()
        item.summary.return_value = MODEL + "  Q4_K_M  2.52GB"
        with mock.patch("runmodel.cli.Engine") as eng, \
             mock.patch("builtins.input", side_effect=inputs) as prompted:
            engine = eng.return_value
            engine.models.return_value = [item]
            engine.gpu.return_value.summary.return_value = "AMD 显卡：测试！"
            engine.load.return_value.id = MODEL
            engine.running_on = "GPU (Vulkan)"
            engine.kv_type = "q4_0"
            engine.context_size = 131072
            engine.last_usage = {}
            engine.chat.return_value = [{"choices": [{"delta": {"content": "收到"}}]}]
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                code = chat_run([])
        return code, buf.getvalue(), engine, prompted

    def test_think_prompt_enables_thinking_on_one(self):
        code, out, engine, prompted = self._run_pick(["1", "1", "6", "你好", EOFError()])
        self.assertEqual(code, 0)
        self.assertIn("是否开启思考（1=开启，0/回车=不开启）", str(prompted.call_args_list[1]))
        self.assertIn("上下文档位细粒度", str(prompted.call_args_list[2]))
        self.assertTrue(engine.think)
        self.assertEqual(engine.split, 6)
        engine.load.assert_called_once_with("1")

    def test_think_prompt_disabled_on_zero_or_enter(self):
        for answer in ("0", ""):
            code, out, engine, prompted = self._run_pick(["1", answer, "6", "你好", EOFError()])
            self.assertEqual(code, 0)
            self.assertIn("是否开启思考（1=开启，0/回车=不开启）", str(prompted.call_args_list[1]))
            self.assertFalse(engine.think)

    def test_think_prompt_not_shown_with_model_flag(self):
        code, out, engine = _run(["你好", EOFError()], ["-m", "x"])
        self.assertEqual(code, 0)
        self.assertNotIn("是否开启思考", out)

    def _run_switch(self, inputs, switch_error=None):
        from runmodel.cli import run as chat_run

        buf = io.StringIO()
        item = mock.MagicMock()
        item.summary.return_value = MODEL + "  Q4_K_M  2.52GB"
        with mock.patch("runmodel.cli.Engine") as eng, \
             mock.patch("builtins.input", side_effect=inputs) as prompted:
            engine = eng.return_value
            engine.models.return_value = [item]
            engine.gpu.return_value.summary.return_value = "AMD 显卡：测试！"
            engine.load.return_value.id = MODEL
            engine.think = False
            if switch_error is not None:
                first = mock.MagicMock()
                first.id = MODEL
                engine.load.side_effect = [first, switch_error]
            engine.running_on = "GPU (Vulkan)"
            engine.kv_type = "q4_0"
            engine.context_size = 32768
            engine.last_usage = {}
            engine.chat.return_value = [{"choices": [{"delta": {"content": "收到"}}]}]
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                code = chat_run(["-m", "x"])
        return code, buf.getvalue(), engine, prompted

    def test_model_switch_asks_thinking_and_enables_on_one(self):
        code, out, engine, prompted = self._run_switch(
            ["/model", "5", "1", "6", "你好", EOFError()]
        )
        self.assertEqual(code, 0)
        self.assertIn("切换到（序号或名称）：", str(prompted.call_args_list[1]))
        self.assertIn("是否开启思考（1=开启，0/回车=不开启）", str(prompted.call_args_list[2]))
        self.assertIn("上下文档位细粒度", str(prompted.call_args_list[3]))
        self.assertTrue(engine.think)
        self.assertEqual(engine.split, 6)
        engine.load.assert_called_with("5")

    def test_model_switch_thinking_off_on_zero_or_enter(self):
        for answer in ("0", ""):
            code, out, engine, prompted = self._run_switch(
                ["/model", "5", answer, "6", "你好", EOFError()]
            )
            self.assertEqual(code, 0)
            self.assertIn("是否开启思考（1=开启，0/回车=不开启）", str(prompted.call_args_list[2]))
            self.assertFalse(engine.think)
            engine.load.assert_called_with("5")

    def test_model_switch_can_change_thinking_between_switches(self):
        code, out, engine, prompted = self._run_switch(
            ["/model", "5", "1", "6", "/model", "2", "0", "6", EOFError()]
        )
        self.assertEqual(code, 0)
        self.assertEqual(engine.load.call_args_list[-1].args, ("2",))
        self.assertFalse(engine.think)

    def test_model_switch_restores_thinking_on_failure(self):
        code, out, engine, prompted = self._run_switch(
            ["/model", "5", "1", "6", EOFError()], switch_error=RuntimeError("内存不足")
        )
        self.assertEqual(code, 0)
        self.assertIn("切换失败", out)
        self.assertFalse(engine.think)

    def test_model_switch_blank_choice_skips_thinking_prompt(self):
        code, out, engine, prompted = self._run_switch(["/model", "", EOFError()])
        self.assertEqual(code, 0)
        self.assertEqual(len(prompted.call_args_list), 3)
        self.assertNotIn("是否开启思考", str(prompted.call_args_list[1]))
        self.assertEqual(engine.load.call_count, 1)  # initial -m load only

    def test_model_switch_eof_exits_cleanly(self):
        code, out, engine, prompted = self._run_switch(["/model", "5", EOFError()])
        self.assertEqual(code, 0)
        engine.close.assert_called_once()


class StreamThinkTest(unittest.TestCase):
    """chat 模式：思考内容暗色实时打印，但不进入返回的正文。"""

    @staticmethod
    def _stream(events):
        from runmodel.cli import _stream_reply

        engine = mock.MagicMock()
        engine.chat.return_value = iter(events)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            reply = _stream_reply(engine, [], 1024)
        return reply, buf.getvalue()

    def test_thinking_streamed_and_excluded_from_reply(self):
        events = [
            {"choices": [{"delta": {"reasoning_content": "先分析"}}]},
            {"choices": [{"delta": {"reasoning_content": "问题"}}]},
            {"choices": [{"delta": {"content": "答案"}}]},
            {"choices": [{"delta": {"content": "！"}}]},
        ]
        reply, out = self._stream(events)
        self.assertEqual(reply, "答案！")
        self.assertIn("〔思考〕", out)
        self.assertIn("先分析问题", out)
        self.assertIn("〔思考完毕〕", out)
        self.assertIn("答案！", out)

    def test_plain_stream_unchanged(self):
        events = [{"choices": [{"delta": {"content": "收到"}}]}]
        reply, out = self._stream(events)
        self.assertEqual(reply, "收到")
        self.assertNotIn("〔思考〕", out)
        self.assertNotIn("〔思考完毕〕", out)

    def test_thought_only_reply_returns_empty(self):
        events = [{"choices": [{"delta": {"reasoning_content": "只有思考"}}]}]
        reply, out = self._stream(events)
        self.assertEqual(reply, "")
        self.assertIn("只有思考", out)


class ServeThinkTest(unittest.TestCase):
    """serve 模式：--think/--no-think 直接生效，交互终端未指定时询问一次。"""

    def test_flags_take_precedence_without_prompting(self):
        from runmodel.api import _resolve_think

        with mock.patch("builtins.input") as prompted:
            self.assertTrue(_resolve_think(True))
            self.assertFalse(_resolve_think(False))
        prompted.assert_not_called()

    def test_non_tty_defaults_to_off_without_prompting(self):
        from runmodel.api import _resolve_think

        with mock.patch("runmodel.api.sys.stdin") as stdin, \
                mock.patch("builtins.input") as prompted:
            stdin.isatty.return_value = False
            self.assertFalse(_resolve_think(None))
        prompted.assert_not_called()

    def test_interactive_prompt_answer_one_enables(self):
        from runmodel.api import _resolve_think

        with mock.patch("runmodel.api.sys.stdin") as stdin, \
                mock.patch("builtins.input", return_value="1") as prompted:
            stdin.isatty.return_value = True
            self.assertTrue(_resolve_think(None))
        self.assertIn("是否开启思考", str(prompted.call_args))

    def test_interactive_prompt_enter_disables(self):
        from runmodel.api import _resolve_think

        with mock.patch("runmodel.api.sys.stdin") as stdin, \
                mock.patch("builtins.input", return_value=""):
            stdin.isatty.return_value = True
            self.assertFalse(_resolve_think(None))


class ServeSplitTest(unittest.TestCase):
    """serve 模式：--split N 直接生效，交互终端未指定时询问细粒度。"""

    def test_flag_takes_precedence_without_prompting(self):
        from runmodel.api import _resolve_split

        with mock.patch("builtins.input") as prompted:
            self.assertEqual(_resolve_split(3), 3)
        prompted.assert_not_called()

    def test_non_tty_defaults_to_64_without_prompting(self):
        from runmodel.api import _resolve_split

        with mock.patch("runmodel.api.sys.stdin") as stdin, \
                mock.patch("builtins.input") as prompted:
            stdin.isatty.return_value = False
            self.assertEqual(_resolve_split(None), 64)
        prompted.assert_not_called()

    def test_interactive_prompt_parses_the_number(self):
        from runmodel.api import _resolve_split

        with mock.patch("runmodel.api.sys.stdin") as stdin, \
                mock.patch("builtins.input", return_value="3") as prompted:
            stdin.isatty.return_value = True
            self.assertEqual(_resolve_split(None), 3)
        self.assertIn("上下文档位细粒度", str(prompted.call_args))

    def test_split_out_of_range_is_rejected(self):
        import contextlib
        import io
        from runmodel import api

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf), self.assertRaises(SystemExit):
            api.serve(["--port", "59998", "--split", "0"])
        self.assertIn("--split", buf.getvalue())
        with contextlib.redirect_stderr(buf), self.assertRaises(SystemExit):
            api.serve(["--port", "59998", "--split", "11"])
        self.assertIn("--split", buf.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
