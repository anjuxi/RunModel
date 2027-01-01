"""Edit a chat prompt in Notepad (or $EDITOR) and send the saved text.

Cooked console input has a line-length limit and splits pasted multi-line
text into separate messages.  ``edit_box`` writes the draft to a temporary
UTF-8 file, opens the system editor, waits until the editor window is closed,
and returns the saved content as one prompt.
"""

from __future__ import annotations

import ctypes
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_POLL_INTERVAL = 0.15


def _default_command(path: Path) -> list[str]:
    """Return the command line that opens *path* in the system text editor."""
    if sys.platform == "win32":
        return ["notepad.exe", str(path)]
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
    return shlex.split(editor) + [str(path)]


def _editor_window_open(name: str) -> bool:
    """Whether a visible window whose title contains *name* is still open."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        enum_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
        user32.IsWindowVisible.restype = ctypes.c_bool
        user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.EnumWindows.argtypes = [enum_proc, ctypes.c_void_p]
        user32.EnumWindows.restype = ctypes.c_bool

        found = False

        def callback(hwnd, _lparam):
            nonlocal found
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if name in buf.value:
                found = True
                return False
            return True

        user32.EnumWindows(enum_proc(callback), 0)
        return found
    except (AttributeError, OSError, ValueError):
        return False


def _wait_for_editor(proc: subprocess.Popen, name: str) -> None:
    """Wait until the editor process exits and its window is gone.

    Modern Windows Notepad and single-instance editors can hand the file to
    an existing window and exit immediately, so the window title is checked
    as well: if it appeared, we keep waiting until that window closes.
    """
    seen_window = False
    while True:
        code = proc.poll()
        open_window = _editor_window_open(name)
        if open_window:
            seen_window = True
        if not open_window and (code is not None or seen_window):
            return
        time.sleep(_POLL_INTERVAL)


def _read_saved(path: Path) -> str:
    """Read the file written by the editor, tolerating BOM and ANSI saves."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="gbk", errors="replace")
    return raw.replace("\r\n", "\n").replace("\r", "\n")


def edit_box(initial: str = "", *, command=None) -> str | None:
    """Open the editor on a temporary file; return saved text, or None if unsaved.

    ``command`` optionally overrides the editor command line (a sequence, or a
    callable receiving the temporary ``Path``).  Returns ``None`` when the
    file's modification time did not change, i.e. the user closed without
    saving.  The temporary directory is always removed afterwards.
    """
    directory = Path(tempfile.mkdtemp(prefix="runmodel-box-"))
    name = f"prompt-{os.getpid()}-{time.time_ns()}.txt"
    path = directory / name
    try:
        path.write_text(initial, encoding="utf-8-sig")
        before = path.stat().st_mtime_ns
        cmd = command(path) if callable(command) else (command or _default_command(path))
        proc = subprocess.Popen(cmd)
        try:
            _wait_for_editor(proc, name)
        finally:
            if proc.poll() is None and not _editor_window_open(name):
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        if path.stat().st_mtime_ns == before:
            return None
        return _read_saved(path)
    finally:
        shutil.rmtree(directory, ignore_errors=True)
