"""High-level engine facade used by both the CLI and the API server."""

import itertools
import socket
from dataclasses import dataclass, field, replace
from pathlib import Path

from .backend import ServerProcess, effective_device, parse_device, select_binary
from .discovery import ModelInfo, scan_models
from .gpu import GpuReport, detect as detect_gpu, detect_backend
from .presets import Preset, suggest

_PORT_POOL = itertools.count(8090)


def _free_port() -> int:
    """Pick a port that is currently unused."""
    for _ in range(64):
        candidate = next(_PORT_POOL)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]
    raise RuntimeError("Cannot find a free port")


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True)
class DeviceStatus:
    """Where the loaded model is running."""

    kind: str
    backend: str
    binary: str = ""

    @property
    def label(self) -> str:
        if self.kind == "cpu":
            return "CPU"
        names = {"vulkan": "Vulkan", "hip": "HIP", "cuda": "CUDA"}
        return f"GPU ({names.get(self.backend, self.backend)})"

    def as_dict(self) -> dict:
        return {"device": self.kind, "backend": self.backend, "device_label": self.label}


@dataclass
class Engine:
    """Owns model selection and one live llama-server process."""

    model_dir: Path | None = None
    server_binary: str | None = None
    threads: int | None = None
    device: str = "auto"
    port: int | None = None
    host: str = "127.0.0.1"
    log_dir: Path | None = None
    extra_args: list[str] = field(default_factory=list)
    _server: ServerProcess | None = field(default=None, repr=False)
    _active: ModelInfo | None = field(default=None, repr=False)
    _alias: str = field(default="local-model", repr=False)
    _device_status: DeviceStatus | None = field(default=None, repr=False)
    _device_mode: str | None = field(default=None, repr=False)

    def models(self) -> list[ModelInfo]:
        return scan_models(self.model_dir)

    def find_model(self, key: str) -> ModelInfo:
        """Resolve a model by index, exact filename, or unique substring."""
        models = self.models()
        if not models:
            raise FileNotFoundError(f"No GGUF models found in {self.model_dir}")
        if key.isdigit():
            index = int(key)
            if 1 <= index <= len(models):
                return models[index - 1]
            raise IndexError(f"Model index out of range: {key}")
        key_lower = key.lower()
        for item in models:
            if item.id.lower() == key_lower:
                return item
        for item in models:
            if item.path.name.lower() == key_lower or item.path.stem.lower() == key_lower:
                return item
        matches = [
            item for item in models
            if key_lower in item.path.name.lower() or key_lower in item.id.lower()
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous model '{key}': {', '.join(m.id for m in matches)}")
        raise FileNotFoundError(f"No model matching '{key}'")

    def load(
        self,
        model: ModelInfo | str,
        preset: Preset | None = None,
        device: str | None = None,
    ) -> ModelInfo:
        """Start (or restart) the server with the chosen model."""
        info = model if isinstance(model, ModelInfo) else self.find_model(str(model))
        mode = parse_device(device if device is not None else self.device)
        if (
            self._server
            and self._server.running
            and self._active
            and self._active.path == info.path
            and self._device_mode == mode
        ):
            return info
        previous = self._active
        previous_mode = self._device_mode or self.device
        self.close()
        try:
            self._start(info, preset, mode)
        except Exception:
            # A failed switch should not leave the session without a model.
            # Put the previous one back when there was one; if that also
            # fails, surface the original startup error.
            if previous is not None:
                try:
                    self._start(previous, None, parse_device(previous_mode))
                except Exception:
                    pass
            raise
        return info

    def _start(self, info: ModelInfo, preset: Preset | None, mode: str) -> None:
        self.close()
        binary = select_binary("llama-server", mode, self.server_binary)
        chosen = replace(preset or suggest(info, self.threads))
        backend = detect_backend(binary)
        if mode == "cpu":
            chosen.n_gpu_layers = 0
        elif mode == "gpu":
            chosen.n_gpu_layers = -1
        elif backend == "cpu":
            chosen.n_gpu_layers = 0
        self._alias = info.id[:32]
        log_path = None
        if self.log_dir:
            log_path = Path(self.log_dir) / "llama-server.log"
        self._server = ServerProcess(
            binary=binary,
            model=info,
            preset=chosen,
            host=self.host,
            port=self.port or _free_port(),
            alias=self._alias,
            extra=list(self.extra_args),
            log_path=log_path,
        )
        self._server.start()
        self._active = info
        kind, backend = effective_device(binary, chosen)
        self._device_status = DeviceStatus(kind=kind, backend=backend, binary=binary)
        self._device_mode = mode

    @property
    def active(self) -> ModelInfo | None:
        return self._active

    @property
    def model_id(self) -> str:
        """Alias advertised by the running server."""
        return self._alias

    @property
    def device_status(self) -> DeviceStatus | None:
        return self._device_status

    @property
    def running_on(self) -> str:
        """Short label for the active device: CPU or GPU (Vulkan)."""
        if self._device_status is None:
            return "not loaded"
        return self._device_status.label

    @property
    def ready(self) -> bool:
        return self._server is not None and self._server.running

    def gpu(self) -> GpuReport:
        return detect_gpu()

    def chat(
        self,
        messages: list[ChatMessage] | list[dict],
        *,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 512,
        stream: bool = False,
    ):
        """Send a chat request. Returns a dict or an iterator of SSE events."""
        if not self.ready:
            raise RuntimeError("No model loaded. Call load() first.")
        payload_messages = [
            item if isinstance(item, dict) else {"role": item.role, "content": item.content}
            for item in messages
        ]
        payload = {
            "model": self._alias,
            "messages": payload_messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        path = "/v1/chat/completions"
        if stream:
            return self._server.stream(path, payload)
        return self._server.request(path, payload)

    @staticmethod
    def extract_text(response: dict) -> str:
        """Pull the assistant message out of a completion response."""
        try:
            return response["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            return ""

    def close(self) -> None:
        if self._server:
            self._server.stop()
        self._server = None
        self._active = None
        self._device_status = None
        self._device_mode = None

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
