"""Manage the llama.cpp server process and translate engine options to flags.

The binary is treated as an external kernel: the engine starts it, waits for
 readiness, and shuts it down. No inference math lives here.
"""

import json
import os
import subprocess
import tempfile
import time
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


def parse_device(device: str | None) -> str:
    """Normalize a device choice to auto, cpu, or gpu."""
    value = (device or "auto").strip().lower()
    if value not in _DEVICE_CHOICES:
        raise ValueError(
            f"Unsupported device '{device}'. Choose one of: {', '.join(_DEVICE_CHOICES)}."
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


def find_binary(name: str, override: str | None = None) -> str:
    """Locate llama-server.exe / llama-cli.exe with an optional override."""
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(override)
    env_key = "RUNMODEL_SERVER" if name == "llama-server" else "RUNMODEL_CLI"
    env_value = os.environ.get(env_key)
    if env_value and Path(env_value).is_file():
        return env_value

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
        candidate = Path(explicit).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(explicit)
        binary = str(candidate)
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
        "-fa", "on" if preset.flash_attn else "off",
        "--host", host,
        "--port", str(port),
        "--no-webui",
    ]
    if alias:
        args += ["--alias", alias]
    backend = detect_backend(binary)
    layers = preset.n_gpu_layers
    if backend != "cpu":
        if layers == 0:
            args += ["-ngl", "0"]
        elif layers:
            args += ["-ngl", "999" if layers < 0 else str(layers)]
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
        args = build_args(
            self.binary, self.model, self.preset,
            host=self.host, port=self.port, alias=self.alias, extra=self.extra,
        )
        log_handle = None
        capture = self.log_path
        if capture:
            capture.parent.mkdir(parents=True, exist_ok=True)
            log_handle = capture.open("w", encoding="utf-8")
        else:
            # Keep startup output readable even without a log directory, so a
            # failed start reports the real reason instead of just an exit code.
            capture = Path(tempfile.gettempdir()) / f"runmodel-server-{os.getpid()}.log"
            log_handle = capture.open("w", encoding="utf-8")
        kwargs = {"stdout": log_handle, "stderr": subprocess.STDOUT}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.process = subprocess.Popen(args, **kwargs)
        deadline = time.time() + timeout
        last_error = ""
        failed = False
        try:
            while time.time() < deadline:
                if self.process.poll() is not None:
                    failed = True
                    break
                if self.healthy():
                    return
                time.sleep(0.5)
            if not failed:
                self.stop()
                raise TimeoutError(f"Server did not become healthy within {timeout}s. {last_error}")
            tail = self._log_tail(capture, log_handle) if capture else ""
            raise RuntimeError(
                f"llama-server exited during startup (code {self.process.returncode}).\n{tail}"
            )
        finally:
            if log_handle:
                log_handle.close()
            if not self.log_path and capture:
                try:
                    capture.unlink(missing_ok=True)
                except OSError:
                    pass

    def _log_tail(self, path: Path | None = None, handle=None, lines: int = 25) -> str:
        """Read the tail of a log file, flushing the handle first if open."""
        path = path or self.log_path
        if handle is not None:
            try:
                handle.flush()
            except (OSError, ValueError):
                pass
        if not path or not path.is_file():
            return ""
        content = path.read_text(encoding="utf-8", errors="replace")
        return "\n".join(content.splitlines()[-lines:])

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
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def stream(self, path: str, payload: dict, timeout: float = 600.0) -> Iterator[dict]:
        """Yield server-sent events as parsed JSON objects."""
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path, data=data,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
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

    def stop(self) -> None:
        """Terminate the process and wait briefly for it to exit."""
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.process = None

    def __enter__(self) -> "ServerProcess":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
