"""chat 模式：/save 导出的记录可以用 /load 或 --load 载入，接着聊。"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from runmodel.cli import _read_chat, _save_chat
from runmodel.engine import ChatMessage

MODEL = "Qwen3.5-4B-abliterated.Q4_K_M"


def _make_engine(eng):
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
    return engine


def _run(inputs, argv, cwd=None):
    from runmodel.cli import run as chat_run

    buf = io.StringIO()
    patches = [mock.patch("runmodel.cli.Engine"), mock.patch("builtins.input", side_effect=inputs)]
    if cwd is not None:
        patches.append(mock.patch("runmodel.cli.Path.cwd", return_value=Path(cwd)))
    with contextlib.ExitStack() as stack:
        mocks = [stack.enter_context(p) for p in patches]
        engine = _make_engine(mocks[0])
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = chat_run(list(argv))
    return code, buf.getvalue(), engine


def _save_sample(path, history=None, system=None):
    history = history if history is not None else [
        ChatMessage("user", "第一句"),
        ChatMessage("assistant", "回复一\n\n### 小节\n\n- [x] 列表里的方括号"),
        ChatMessage("user", "第二句"),
        ChatMessage("assistant", "回复二"),
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        assert _save_chat(path, MODEL, system, history)
    return history


class ReadChatTest(unittest.TestCase):
    def test_round_trip_restores_every_message(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chat.txt"
            history = _save_sample(path, system="请讲中文")
            log = _read_chat(path)
        self.assertEqual(log.model, MODEL)
        self.assertEqual(log.system_prompt, "请讲中文")
        self.assertEqual(
            [(m.role, m.content) for m in log.history],
            [(m.role, m.content) for m in history],
        )

    def test_legacy_labels_are_readable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.txt"
            path.write_text(
                "# RunModel 对话记录\n# 模型：X\n\n[我]\n你好\n\n[助手]\n在呢\n",
                encoding="utf-8",
            )
            log = _read_chat(path)
        self.assertEqual([(m.role, m.content) for m in log.history],
                         [("user", "你好"), ("assistant", "在呢")])

    def test_load_chat_reports_missing_and_empty_files(self):
        from runmodel.cli import _load_chat

        with tempfile.TemporaryDirectory() as folder:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertIsNone(_load_chat(Path(folder) / "nope.txt"))
                empty = Path(folder) / "empty.txt"
                empty.write_text("# RunModel 对话记录\n# 模型：X\n", encoding="utf-8")
                self.assertIsNone(_load_chat(empty))
        self.assertEqual(buf.getvalue().count("载入失败"), 2)


class LoadCommandTest(unittest.TestCase):
    def test_load_replaces_history_and_next_request_uses_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chat.txt"
            _save_sample(path, system="请讲中文")
            code, out, engine = _run(
                ["旧的提问", f"/load {path}", "继续问", EOFError()],
                ["-m", "x"],
            )
        self.assertEqual(code, 0)
        self.assertIn("已载入 4 条消息", out)
        self.assertIn("已恢复系统提示词", out)
        messages = engine.chat.call_args_list[-1].args[0]
        self.assertEqual([m.role for m in messages][:3], ["system", "user", "assistant"])
        self.assertEqual(messages[0].content, "请讲中文")
        self.assertEqual(messages[1].content, "第一句")
        self.assertEqual(messages[-1].content, "继续问")
        self.assertNotIn("旧的提问", [m.content for m in messages])

    def test_load_without_argument_lists_files_and_number_selects(self):
        with tempfile.TemporaryDirectory() as folder:
            _save_sample(Path(folder) / "chat-20261224-185814.txt")
            code, out, engine = _run(
                ["/load", "/load 1", "继续", EOFError()],
                ["-m", "x"], cwd=folder,
            )
        self.assertEqual(code, 0)
        self.assertIn("可载入的对话记录", out)
        self.assertIn("chat-20261224-185814.txt", out)
        self.assertIn("已载入 4 条消息", out)
        messages = engine.chat.call_args.args[0]
        self.assertEqual(messages[0].content, "第一句")

    def test_bad_number_keeps_current_history(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, engine = _run(
                ["保留这句", "/load 9", "下一句", EOFError()],
                ["-m", "x"], cwd=folder,
            )
        self.assertEqual(code, 0)
        self.assertIn("载入失败：序号 9", out)
        messages = engine.chat.call_args.args[0]
        self.assertEqual([m.content for m in messages], ["保留这句", "收到", "下一句"])

    def test_model_mismatch_is_reported_but_not_switched(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chat.txt"
            _save_sample(path)
            with mock.patch("runmodel.cli.Engine") as eng:
                engine = _make_engine(eng)
                engine.load.return_value.id = "另一个模型"
                buf = io.StringIO()
                with mock.patch("builtins.input", side_effect=[f"/load {path}", EOFError()]), \
                     contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    from runmodel.cli import run as chat_run
                    chat_run(["-m", "x"])
        self.assertIn("文件记录的模型是", buf.getvalue())
        self.assertEqual(engine.load.call_count, 1)

    def test_help_lists_load(self):
        from runmodel.cli import _V_HELP

        entry = dict(_V_HELP)
        self.assertIn("load [FILE]", entry)
        self.assertIn("继续聊天", entry["load [FILE]"])

    def test_save_output_hints_at_load(self):
        with tempfile.TemporaryDirectory() as folder:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                _save_chat(Path(folder) / "chat.txt", MODEL, None, [])
            self.assertIn("/load", buf.getvalue())


class LoadArgumentTest(unittest.TestCase):
    def test_load_flag_picks_recorded_model_and_restores_history(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chat.txt"
            _save_sample(path, system="继续用中文")
            code, out, engine = _run(["接着聊", EOFError()], ["--load", str(path)])
        self.assertEqual(code, 0)
        self.assertEqual(engine.load.call_args.args[0], MODEL)
        self.assertIn("已载入 4 条消息", out)
        messages = engine.chat.call_args.args[0]
        self.assertEqual(messages[0].role, "system")
        self.assertEqual(messages[1].content, "第一句")
        self.assertEqual(messages[-1].content, "接着聊")

    def test_missing_file_fails_before_loading_a_model(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out, engine = _run([], ["--load", str(Path(folder) / "nope.txt")])
        self.assertEqual(code, 1)
        self.assertIn("载入失败", out)
        engine.load.assert_not_called()

    def test_help_text_mentions_load_flag(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            from runmodel.cli import run as chat_run
            chat_run(["--help"])
        self.assertIn("--load FILE", buf.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
