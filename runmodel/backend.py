"""Manage the llama.cpp server process and translate engine options to flags.

The binary is treated as an external kernel: the engine starts it, waits for
 readiness, and shuts it down. No inference math lives here.
"""

import atexit
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
from functools import lru_cache
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .discovery import ModelInfo
from .gpu import detect_backend
from .presets import Preset

_LOCALHOST = "127.0.0.1"
_DEVICE_CHOICES = ("auto", "cpu", "gpu")
_MEMORY_ERROR_MARKERS = (
    "outofdevicememory",
    "outofhostmemory",
    "out of memory",
    "outofmemory",
    "failed to allocate",
    "memory allocation",
    "cannot allocate",
    "insufficient memory",
    "not enough memory",
    "bad_alloc",
    # Vulkan's common_params_fit_impl aborts the load when the projected
    # footprint exceeds the visible device window with -ngl pinned to 999.
    "failed to fit",
    "does not fit",
)


def is_memory_error(exc: BaseException) -> bool:
    """Tell an out-of-memory startup failure apart from other load errors."""
    text = str(exc).lower()
    return any(marker in text for marker in _MEMORY_ERROR_MARKERS)


def format_http_error(exc: urllib.error.HTTPError) -> str:
    """Extract llama-server's error body so HTTP failures stay readable."""
    try:
        raw = exc.read().decode("utf-8", "replace")
    except Exception:
        raw = ""
    detail = raw.strip()
    try:
        body = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and error.get("message"):
            detail = str(error["message"])
        elif isinstance(error, str) and error:
            detail = error
    return f"llama-server HTTP {exc.code}: {detail or exc.reason}"


_live_pids: set[int] = set()
_live_lock = threading.Lock()
# Startup-only fallback logs used for diagnosing a failed launch. They are
# removed on stop() and on every exit path, so no trace survives the session.
_temp_logs: set[Path] = set()
_cleanup_installed = False
_console_handler_ref = None
_job_warned = False
# Let the server run its own shutdown (release Vulkan buffers, unpin shared
# pages) before falling back to TerminateProcess. A hard kill leaves driver
# state behind and is what makes a long session degrade to ~1 tok/s until a
# reboot. Startup failures get a shorter grace period since no inference has
# happened yet.
_V_GRACEFUL_WAIT = 8.0
_V_STARTUP_GRACEFUL_WAIT = 2.0
# atexit / console-close hooks cannot block for long, but 0.6s was too close
# to the measured 0.45s graceful exit: a small hiccup forced a hard kill and
# left Vulkan buffers behind. Keep roughly 4x headroom without stalling exit.
_V_EXIT_GRACEFUL_WAIT = 2.0
_graceful_warned = False


def _warn_graceful_failure() -> None:
    global _graceful_warned
    if _graceful_warned:
        return
    _graceful_warned = True
    try:
        from .console import yellow

        print(yellow("警告：llama-server 未能优雅退出，已强制终止；建议避免频繁切换配置。"))
    except Exception:
        pass


def _request_graceful_exit(process: subprocess.Popen) -> bool:
    """Ask the server to shut itself down instead of killing it.

    llama-server installs a Windows console control handler (and a SIGTERM
    handler elsewhere) that runs server_service::shutdown(), which drains the
    HTTP queue and frees the Vulkan backend buffers. CTRL_BREAK is delivered
    only to the child's own process group, so the parent is never signalled.
    """
    try:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            process.send_signal(signal.SIGTERM)
        return True
    except (OSError, ValueError, AttributeError, ProcessLookupError):
        return False


def _terminate_pid(pid: int) -> None:
    """Kill one child process immediately, without touching other processes."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.TerminateProcess.restype = wintypes.BOOL
            kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
            kernel.CloseHandle.restype = wintypes.BOOL
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            handle = kernel.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
            if handle:
                kernel.TerminateProcess(handle, 1)
                kernel.CloseHandle(handle)
        else:
            os.kill(pid, signal.SIGTERM)
    except Exception:
        pass


def _terminate_all() -> None:
    """Ask every live, registered child to shut down cleanly, then kill survivors.

    Used by the atexit / console-close hooks, where normal stop() has not run.
    Even there a CTRL_BREAK lets llama-server free its Vulkan buffers before
    the fallback hard kill. Only pids registered by start() and still alive are
    signalled: a recycled pid or a neighbouring console process must never be
    caught by this last-resort sweep.
    """
    with _live_lock:
        pids = [pid for pid in _live_pids if _pid_alive(pid)]
    if os.name == "nt" and pids:
        try:
            import ctypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            for pid in pids:
                kernel.GenerateConsoleCtrlEvent(1, pid)  # CTRL_BREAK_EVENT
        except Exception:
            pass
        deadline = time.monotonic() + _V_EXIT_GRACEFUL_WAIT
        while time.monotonic() < deadline:
            if not any(_pid_alive(pid) for pid in pids):
                break
            time.sleep(0.05)
    survivors = [pid for pid in pids if _pid_alive(pid)]
    if survivors:
        _warn_graceful_failure()
    for pid in survivors:
        _terminate_pid(pid)


def _register_child(pid: int) -> None:
    with _live_lock:
        _live_pids.add(pid)


def _unregister_child(pid: int) -> None:
    with _live_lock:
        _live_pids.discard(pid)


def _pid_alive(pid: int) -> bool:
    """Check a PID without side effects (os.kill(pid, 0) kills on Windows)."""
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    try:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        handle = kernel.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle(handle)
        return True
    except Exception:
        return True  # unknown: keep the file rather than delete a live log


def _sweep_stale_temp_logs() -> None:
    """Remove startup logs left behind by a previous hard kill.

    Closing the console can leave the log locked by the dying child, so the
    exit hook's unlink fails. Sweeping at the next startup keeps %TEMP% clean
    without ever touching a log owned by a still-running RunModel process.
    """
    prefix, suffix = "runmodel-server-", ".log"
    for path in Path(tempfile.gettempdir()).glob(prefix + "*" + suffix):
        middle = path.name[len(prefix):-len(suffix)]
        if not middle.isdigit() or _pid_alive(int(middle)):
            continue
        try:
            path.unlink()
        except OSError:
            continue
        with _live_lock:
            _temp_logs.discard(path)


def _cleanup_temp_logs() -> None:
    """Delete every startup log still registered (atexit / hard console close)."""
    with _live_lock:
        paths = list(_temp_logs)
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _cleanup_all() -> None:
    """Kill children first, then remove their startup logs."""
    _terminate_all()
    _cleanup_temp_logs()


def _install_cleanup() -> None:
    """Install exit and console hooks once.

    The job object already covers a hard kill. These hooks are a second layer:
    closing the console window (CTRL_CLOSE_EVENT) does not run Python's
    finally blocks, so a small console handler terminates the child directly.
    """
    global _cleanup_installed, _console_handler_ref
    if _cleanup_installed:
        return
    _sweep_stale_temp_logs()
    _cleanup_installed = True
    atexit.register(_cleanup_all)
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            handler_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

            def _on_console_event(event: int) -> bool:
                # 0 Ctrl+C, 1 Ctrl+Break, 2 close, 5 logoff, 6 shutdown.
                if event in (0, 1, 2, 5, 6):
                    _cleanup_all()
                return False  # let the default handler end this process

            callback = handler_type(_on_console_event)
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.SetConsoleCtrlHandler.restype = wintypes.BOOL
            kernel.SetConsoleCtrlHandler.argtypes = [handler_type, wintypes.BOOL]
            if kernel.SetConsoleCtrlHandler(callback, True):
                _console_handler_ref = callback
        except Exception:
            pass
    else:
        try:
            def _on_signal(signum, frame):
                _terminate_all()
                signal.signal(signum, signal.SIG_DFL)
                os.kill(os.getpid(), signum)

            signal.signal(signal.SIGTERM, _on_signal)
        except Exception:
            pass


def _warn_job_failure() -> None:
    global _job_warned
    if _job_warned:
        return
    _job_warned = True
    try:
        from .console import yellow

        print(yellow("警告：无法把 llama-server 绑定到作业对象，将依赖控制台清理。"))
    except Exception:
        pass


def _attach_job(pid: int) -> int | None:
    """Bind a child to a kill-on-close job so it cannot outlive this process.

    If the parent is force-killed, Windows closes the job handle and ends every
    process in the job, which stops llama-server from lingering as an orphan.
    Returns the job handle (keep it open) or None when unavailable.
    """
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimits),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
        ]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.CloseHandle.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]

        job = kernel.CreateJobObjectW(None, None)
        if not job:
            return None
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(
            job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            kernel.CloseHandle(job)
            return None
        handle = kernel.OpenProcess(0x0100 | 0x0001, False, pid)  # SET_QUOTA | TERMINATE
        if not handle:
            kernel.CloseHandle(job)
            return None
        ok = kernel.AssignProcessToJobObject(job, handle)
        kernel.CloseHandle(handle)
        if not ok:
            kernel.CloseHandle(job)
            return None
        return job
    except Exception:
        return None


def _release_job(handle: int | None) -> None:
    """Close a job handle; closing the last handle terminates its processes."""
    if not handle or os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CloseHandle.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle(handle)
    except Exception:
        pass


def parse_device(device: str | None) -> str:
    """Normalize a device choice to auto, cpu, or gpu."""
    value = (device or "auto").strip().lower()
    if value not in _DEVICE_CHOICES:
        raise ValueError(
            f"不支持的设备 '{device}'，只能选：{', '.join(_DEVICE_CHOICES)}。"
        )
    return value


def _binary_paths(name: str) -> list[str]:
    """Collect existing binaries in preference order: bundled runtime, then PATH."""
    runtime = Path(__file__).resolve().parent / "runtime"
    roots = [
        runtime / "vulkan",
        runtime / "hip",
        runtime / "cuda",
        runtime / "cpu",
        runtime,
    ]
    paths: list[str] = []
    for root in roots:
        for filename in (f"{name}.exe", name):
            candidate = root / filename
            if candidate.is_file():
                if str(candidate) not in paths:
                    paths.append(str(candidate))
                break
    from shutil import which

    found = which(name)
    if found and found not in paths:
        paths.append(found)
    return paths


_CUSTOM_BINARY_WARNED = set()


def _validate_custom_binary(raw: str) -> str:
    """S7: normalize and validate a user-supplied binary path.

    Environment/override paths are outside the bundled runtime, so resolve
    them to a concrete file and surface a one-time warning. This does not
    forbid custom binaries (a legitimate deployment need) but makes the
    trust boundary explicit instead of silently executing an arbitrary path.
    """
    candidate = Path(raw).expanduser()
    if not candidate.is_file():
        raise FileNotFoundError(raw)
    resolved = str(candidate.resolve())
    if raw not in _CUSTOM_BINARY_WARNED:
        _CUSTOM_BINARY_WARNED.add(raw)
        try:
            from .console import yellow

            print(yellow(f"使用自定义程序：{resolved}（来自环境变量或 --server 覆盖）"))
        except Exception:
            pass
    return resolved


def find_binary(name: str, override: str | None = None) -> str:
    """Locate llama-server.exe / llama-cli.exe with an optional override."""
    if override:
        return _validate_custom_binary(override)
    env_key = "RUNMODEL_SERVER" if name == "llama-server" else "RUNMODEL_CLI"
    env_value = os.environ.get(env_key)
    if env_value and Path(env_value).expanduser().is_file():
        return _validate_custom_binary(env_value)

    paths = _binary_paths(name)
    if paths:
        return paths[0]
    raise FileNotFoundError(
        f"Cannot find {name}.exe. Set {env_key} or put the binary in "
        "runtime/vulkan, runtime/cpu, or runtime/."
    )


def select_binary(
    name: str = "llama-server",
    device: str = "auto",
    override: str | None = None,
) -> str:
    """Pick a binary that matches the requested device."""
    mode = parse_device(device)
    env_key = "RUNMODEL_SERVER" if name == "llama-server" else "RUNMODEL_CLI"

    explicit = override or os.environ.get(env_key)
    if explicit:
        binary = _validate_custom_binary(explicit)
        if mode == "gpu" and detect_backend(binary) == "cpu":
            raise RuntimeError(f"GPU requested, but {binary} is a CPU-only build.")
        return binary

    paths = _binary_paths(name)
    if not paths:
        raise FileNotFoundError(
            f"Cannot find {name}.exe. Set {env_key} or put the binary in "
            "runtime/vulkan, runtime/cpu, or runtime/."
        )
    if mode == "gpu":
        gpu_paths = [path for path in paths if detect_backend(path) != "cpu"]
        if not gpu_paths:
            raise RuntimeError(
                "GPU requested, but no GPU-capable llama-server build was found. "
                "Put a Vulkan build in runtime/vulkan or set RUNMODEL_SERVER."
            )
        return gpu_paths[0]
    if mode == "cpu":
        cpu_paths = [path for path in paths if detect_backend(path) == "cpu"]
        return cpu_paths[0] if cpu_paths else paths[0]
    for path in paths:
        if detect_backend(path) != "cpu":
            return path
    return paths[0]


def effective_device(binary: str, preset: Preset) -> tuple[str, str]:
    """Return (kind, backend) for the given build and offload setting."""
    backend = detect_backend(binary)
    if backend == "cpu" or preset.n_gpu_layers == 0:
        return "cpu", backend
    return "gpu", backend


def _template_file_for(model: ModelInfo) -> Path | None:
    """Some GGUFs store a bare built-in template name instead of Jinja source."""
    raw = (model.chat_template or "").strip()
    if not raw or "{{" in raw or "{%" in raw:
        return None
    candidate = Path(__file__).resolve().parent / "templates" / f"{raw.lower()}.jinja"
    return candidate if candidate.is_file() else None


@lru_cache(maxsize=8)
def _supports_reasoning_format(binary: str) -> bool:
    """Check once per build whether --reasoning-format is available."""
    help_text = None
    try:
        help_text = subprocess.run(
            [binary, "--help"], capture_output=True, text=True,
            errors="replace", timeout=10,
        ).stdout
    except Exception:
        pass
    return bool(help_text and "--reasoning-format" in help_text)


def build_args(
    binary: str,
    model: ModelInfo,
    preset: Preset,
    *,
    host: str,
    port: int,
    alias: str | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    """Assemble the command line for llama-server."""
    args = [
        binary,
        "-m", str(model.path),
        "-t", str(preset.threads),
        "-c", str(preset.context),
        # RunModel serves requests serially (one lock, one model instance), so
        # llama-server's default 4 slots only quadruple the KV cache and burn
        # VRAM that a shared-memory GPU cannot spare. A single slot suffices;
        # extra --parallel in `extra` still wins if a caller really needs more.
        "--parallel", "1",
        "-fa", "on" if preset.flash_attn else "off",
        "--host", host,
        "--port", str(port),
        "--no-webui",
    ]
    if alias:
        args += ["--alias", alias]
    template_file = _template_file_for(model)
    if template_file is not None:
        args += ["--chat-template-file", str(template_file)]
    backend = detect_backend(binary)
    layers = preset.n_gpu_layers
    if backend != "cpu":
        if layers == 0:
            args += ["-ngl", "0"]
        elif layers:
            args += ["-ngl", "999" if layers < 0 else str(layers)]
    if preset.kv_type and preset.kv_type != "f16":
        args += ["--cache-type-k", preset.kv_type, "--cache-type-v", preset.kv_type]
    # Default "auto" may leave the model's thought text inside content. The
    # deepseek format moves it to reasoning_content no matter whether thinking
    # is on or off: the CLI prints the thoughts dimmed when they exist, and
    # API clients always get a clean `content`. Older builds do not know the
    # flag, so check once; without it the engine's <think> stripping covers
    # the off case and the CLI falls back to showing raw thought tags.
    if _supports_reasoning_format(binary):
        args += ["--reasoning-format", "deepseek"]
    if preset.reason_budget is not None:
        args += ["--reasoning-budget", str(preset.reason_budget)]
    elif preset.reason_off:
        args += ["-rea", "off"]
    if extra:
        args += list(extra)
    return args


@dataclass
class ServerProcess:
    """One llama-server instance with health checks and clean shutdown."""

    binary: str
    model: ModelInfo
    preset: Preset
    host: str = _LOCALHOST
    port: int = 8080
    alias: str | None = None
    extra: list[str] = field(default_factory=list)
    process: subprocess.Popen | None = field(default=None, repr=False)
    log_path: Path | None = None
    _job: int | None = field(default=None, init=False, repr=False)
    _temp_log: Path | None = field(default=None, init=False, repr=False)
    _graceful_exit: bool = field(default=False, init=False, repr=False)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self, timeout: float = 180.0) -> None:
        """Start the server and wait until /health responds."""
        if self.running:
            return
        _install_cleanup()
        args = build_args(
            self.binary, self.model, self.preset,
            host=self.host, port=self.port, alias=self.alias, extra=self.extra,
        )
        log_handle = None
        capture = self.log_path
        temp_log = False
        try:
            if capture:
                capture.parent.mkdir(parents=True, exist_ok=True)
                log_handle = capture.open("w", encoding="utf-8")
            else:
                # Keep startup output readable even without a log directory, so a
                # failed start reports the real reason instead of just an exit code.
                capture = Path(tempfile.gettempdir()) / f"runmodel-server-{os.getpid()}.log"
                self._temp_log = capture
                with _live_lock:
                    _temp_logs.add(capture)
                log_handle = capture.open("w", encoding="utf-8")
                temp_log = True
            kwargs = {"stdout": log_handle, "stderr": subprocess.STDOUT,
                      "stdin": subprocess.DEVNULL}
            if os.name == "nt":
                # Own process group so CTRL_BREAK_EVENT targets only this child.
                # CREATE_NO_WINDOW must NOT be set: it gives the child a private
                # console, and GenerateConsoleCtrlEvent only works within one
                # console. With it, stop() silently fell back to TerminateProcess
                # every time, skipping "cleaning up before exit" and leaving
                # Vulkan buffers / pinned shared pages for the driver to reclaim
                # later (the ~1 tok/s degradation after long sessions).
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            self.process = subprocess.Popen(args, **kwargs)
            _register_child(self.process.pid)
            self._job = _attach_job(self.process.pid)
            if os.name == "nt" and self._job is None:
                _warn_job_failure()
            deadline = time.time() + timeout
            delay = 0.1
            while time.time() < deadline:
                if self.process.poll() is not None:
                    code = self.process.returncode
                    tail = self._log_tail(capture, log_handle) if capture else ""
                    raise RuntimeError(
                        f"llama-server exited during startup (code {code}).\n{tail}"
                    )
                if self.healthy():
                    return
                time.sleep(delay)
                delay = min(0.5, delay * 1.5)
            raise TimeoutError(f"Server did not become healthy within {timeout}s")
        except BaseException:
            # A failed start must not leave a process or an open handle behind.
            self.stop(graceful_timeout=_V_STARTUP_GRACEFUL_WAIT)
            raise
        finally:
            if log_handle:
                try:
                    log_handle.close()
                except OSError:
                    pass
            # On a successful start the file stays in use until stop(); a failed
            # start has already stopped the child, so the file can go right away.
            if temp_log and capture and self.process is None:
                self._remove_temp_log()

    def _log_tail(self, path: Path | None = None, handle=None, lines: int = 25) -> str:
        """Read only the tail of a log file, flushing the handle first if open.

        P7: seek near EOF instead of reading the whole (possibly huge) log
        into memory just to keep the last few lines for a startup error.
        """
        path = path or self.log_path
        if handle is not None:
            try:
                handle.flush()
            except (OSError, ValueError):
                pass
        if not path or not path.is_file():
            return ""
        # Start from a bounded window large enough for `lines` lines; read a
        # little more if that window contains fewer newlines than requested.
        window = max(8 * 1024, lines * 512)
        with path.open("rb") as file:
            file.seek(0, os.SEEK_END)
            size = file.tell()
            start = max(0, size - window)
            file.seek(start)
            data = file.read()
        text = data.decode("utf-8", "replace")
        parts = text.splitlines()
        if len(parts) > lines:
            parts = parts[-lines:]
        elif start > 0:
            # The bounded window held fewer than `lines` lines; read the head.
            with path.open("rb") as file:
                head = file.read(start).decode("utf-8", "replace")
            parts = (head.splitlines() + parts)[-lines:]
        return "\n".join(parts)

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as response:
                return response.status == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def request(self, path: str, payload: dict | None = None, timeout: float = 600.0):
        """POST JSON to the server and return the decoded response."""
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            self.base_url + path, data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(format_http_error(exc)) from None

    def stream(self, path: str, payload: dict, timeout: float = 600.0) -> Iterator[dict]:
        """Yield server-sent events as parsed JSON objects."""
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path, data=data,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                for raw in response:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    try:
                        yield json.loads(body)
                    except json.JSONDecodeError:
                        continue
        except urllib.error.HTTPError as exc:
            raise RuntimeError(format_http_error(exc)) from None

    def stop(self, graceful_timeout: float | None = None) -> None:
        """Shut the server down gracefully, then release every owned resource.

        A live llama-server owns Vulkan buffers and pinned shared-memory pages.
        TerminateProcess skips its shutdown path and leaves the driver holding
        state that Windows later compresses, which collapses decode speed until
        a reboot. Ask it to exit first, wait briefly, and only then force-kill.
        """
        process = self.process
        self.process = None
        self._graceful_exit = False
        if process is not None:
            _unregister_child(process.pid)
            try:
                if process.poll() is None:
                    wait = _V_GRACEFUL_WAIT if graceful_timeout is None else graceful_timeout
                    if _request_graceful_exit(process):
                        try:
                            process.wait(timeout=wait)
                        except subprocess.TimeoutExpired:
                            pass
                    if process.poll() is None:
                        # Last resort: hard kill, still bounded by a wait so
                        # the child cannot outlive this call.
                        _warn_graceful_failure()
                        process.terminate()
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=5)
                    else:
                        self._graceful_exit = True
            except Exception:
                pass
        # Closing the last job handle terminates anything still in the job;
        # with the child already gone this only releases the kernel handle.
        _release_job(self._job)
        self._job = None
        self._remove_temp_log()

    def _remove_temp_log(self) -> None:
        """Delete the fallback log once no server process is writing to it."""
        temp = self._temp_log
        if temp is None:
            return
        try:
            temp.unlink(missing_ok=True)
            self._temp_log = None
            with _live_lock:
                _temp_logs.discard(temp)
        except OSError:
            pass

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass

    def __enter__(self) -> "ServerProcess":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
