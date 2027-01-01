"""Tests for the Notepad-backed /box prompt editor."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path, PurePosixPath
from unittest import mock

from runmodel import box

MODEL = "Qwen3.5-4B-abliterated.Q4_K_M"


def _fake_popen(content=None, *, save=True, exit_early=True):
    """Build a Popen stub that optionally writes *content* to the temp file."""

    class Proc:
        def __init__(self, cmd):
            self.cmd = cmd
            self._exited = False

        def poll(self):
            return 0 if self._exited else None

        def wait(self, timeout=None):
            self._exited = True
            return 0

    def popen(cmd):
        proc = Proc(cmd)
        if save:
            time.sleep(0.01)
            path = Path(cmd[-1])
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content or "", encoding="utf-8-sig")
        if exit_early:
            proc._exited = True
        return proc

    return popen


class DefaultCommandTest(unittest.TestCase):
    def test_windows_uses_notepad(self):
        with mock.patch("runmodel.box.sys.platform", "win32"), \
             mock.patch.dict(os.environ, {}, clear=True):
            cmd = box._default_command(Path(r"D:\tmp\prompt.txt"))
        self.assertEqual(cmd, ["notepad.exe", r"D:\tmp\prompt.txt"])

    def test_posix_uses_editor_env(self):
        with mock.patch("runmodel.box.sys.platform", "linux"), \
             mock.patch.dict(os.environ, {"EDITOR": "code --wait"}, clear=True):
            cmd = box._default_command(PurePosixPath("/tmp/prompt.txt"))
        self.assertEqual(cmd, ["code", "--wait", "/tmp/prompt.txt"])


class EditBoxTest(unittest.TestCase):
    def test_saved_text_returned_verbatim(self):
        text = "第一行\n    缩进的第二行\n" + "长" * 5000
        with mock.patch("runmodel.box.subprocess.Popen", side_effect=_fake_popen(text)):
            result = box.edit_box()
        self.assertEqual(result, text)

    def test_utf8_bom_and_crlf_normalized(self):
        with mock.patch("runmodel.box.subprocess.Popen",
                        side_effect=_fake_popen("甲\r\n乙\r丙".encode("utf-8-sig"))):
            self.assertEqual(box.edit_box(), "甲\n乙\n丙")

    def test_gbk_saved_file_is_readable(self):
        with mock.patch("runmodel.box.subprocess.Popen",
                        side_effect=_fake_popen("中文内容".encode("gbk"))):
            self.assertEqual(box.edit_box(), "中文内容")

    def test_initial_text_written_as_utf8_bom(self):
        seen = {}

        def popen(cmd):
            seen["initial"] = Path(cmd[-1]).read_bytes()
            return _fake_popen("编辑后的内容")(cmd)

        with mock.patch("runmodel.box.subprocess.Popen", side_effect=popen):
            result = box.edit_box("初始草稿")
        self.assertEqual(seen["initial"], "初始草稿".encode("utf-8-sig"))
        self.assertEqual(result, "编辑后的内容")

    def test_unsaved_close_returns_none(self):
        with mock.patch("runmodel.box.subprocess.Popen", side_effect=_fake_popen(save=False)):
            self.assertIsNone(box.edit_box("初始草稿"))

    def test_temp_directory_removed(self):
        created = []

        def popen(cmd):
            created.append(Path(cmd[-1]).parent)
            return _fake_popen("内容")(cmd)

        with mock.patch("runmodel.box.subprocess.Popen", side_effect=popen):
            box.edit_box()
        self.assertEqual(len(created), 1)
        self.assertFalse(created[0].exists())

    def test_waits_for_window_when_process_exits_early(self):
        states = iter([True, True, False])
        with mock.patch("runmodel.box._editor_window_open", side_effect=lambda name: next(states, False)), \
             mock.patch("runmodel.box._POLL_INTERVAL", 0), \
             mock.patch("runmodel.box.subprocess.Popen",
                        side_effect=_fake_popen("窗口关闭后读取", exit_early=True)):
            self.assertEqual(box.edit_box(), "窗口关闭后读取")

    def test_popen_failure_propagates_and_cleans_up(self):
        created = []

        def popen(cmd):
            created.append(Path(cmd[-1]).parent)
            raise FileNotFoundError("notepad.exe")

        with mock.patch("runmodel.box.subprocess.Popen", side_effect=popen):
            with self.assertRaises(FileNotFoundError):
                box.edit_box()
        self.assertFalse(created[0].exists())


def _cli_run(inputs, argv, box_result, *, editor=None):
    from runmodel.cli import run as chat_run

    buf = io.StringIO()
    box_patch = editor if editor is not None else mock.patch(
        "runmodel.cli.edit_box", return_value=box_result)
    with mock.patch("runmodel.cli.Engine") as eng, \
         mock.patch("builtins.input", side_effect=inputs), \
         box_patch:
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


class CliBoxTest(unittest.TestCase):
    def test_box_sends_whole_text_as_one_message(self):
        text = "记事本第一行\n    缩进的第二行\n" + "x" * 5000
        code, out, engine = _cli_run(["/box", EOFError()], ["-m", "x"], text)
        self.assertEqual(code, 0)
        self.assertIn(f"记事本共 {len(text)} 字符", out)
        self.assertIn("已打开记事本", out)
        self.assertEqual(engine.chat.call_count, 1)
        self.assertEqual(engine.chat.call_args.args[0][-1].content, text)

    def test_box_unsaved_does_not_send(self):
        code, out, engine = _cli_run(["/box", "照常聊", EOFError()], ["-m", "x"], None)
        self.assertEqual(code, 0)
        self.assertIn("未检测到保存", out)
        self.assertEqual(engine.chat.call_args.args[0][-1].content, "照常聊")

    def test_box_empty_does_not_send(self):
        code, out, engine = _cli_run(["/box", EOFError()], ["-m", "x"], "   \n")
        self.assertEqual(code, 0)
        self.assertIn("没有输入内容", out)
        engine.chat.assert_not_called()

    def test_box_initial_text_passed_to_editor(self):
        with mock.patch("runmodel.cli.edit_box", return_value=None) as editor:
            _cli_run(["/box 初始草稿", EOFError()], ["-m", "x"], None, editor=editor)
        editor.assert_called_once_with("初始草稿")

    def test_box_failure_keeps_session_alive(self):
        from runmodel.cli import run as chat_run

        buf = io.StringIO()
        with mock.patch("runmodel.cli.Engine") as eng, \
             mock.patch("builtins.input", side_effect=["/box", "还能聊", EOFError()]), \
             mock.patch("runmodel.cli.edit_box", side_effect=OSError("找不到 notepad.exe")):
            engine = eng.return_value
            engine.gpu.return_value.summary.return_value = "AMD 显卡：测试！"
            engine.load.return_value.id = MODEL
            engine.running_on = "GPU (Vulkan)"
            engine.kv_type = "q4_0"
            engine.context_size = 131072
            engine.last_usage = {}
            engine.chat.return_value = [{"choices": [{"delta": {"content": "收到"}}]}]
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                code = chat_run(["-m", "x"])
        self.assertEqual(code, 0)
        self.assertIn("记事本不可用", buf.getvalue())
        self.assertEqual(engine.chat.call_args.args[0][-1].content, "还能聊")

    def test_help_lists_box(self):
        from runmodel.cli import _V_HELP

        self.assertIn("box [TEXT]", dict(_V_HELP))

    def test_help_mentions_notepad(self):
        from runmodel.cli import _V_HELP

        self.assertIn("记事本", dict(_V_HELP)["box [TEXT]"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
