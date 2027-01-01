"""High-level engine facade used by both the CLI and the API server."""

import socket
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from .backend import (
    ServerProcess, effective_device, is_memory_error, parse_device, select_binary,
)
from .console import dim, green, red, yellow
from .discovery import ModelInfo, scan_models
from .gpu import GpuReport, detect as detect_gpu, detect_backend
from .presets import Preset, next_kv_type, suggest


_THINK_START = "<think>"
_THINK_END = "<" + "/" + "think" + ">"


def _compact_name(name: str) -> str:
    """Strip punctuation and case, for last-resort matching of renamed GGUFs."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _drop_thoughts(text: str) -> str:
    """Keep only the part after the last closing thought tag."""
    if _THINK_END in text:
        text = text.rsplit(_THINK_END, 1)[1]
    text = text.lstrip()
    # A model that started a thought but never closed it has no usable answer.
    if _THINK_START in text:
        return ""
    return text


def _strip_think_prefix(pending: str, at_end: bool = False) -> tuple[str, bool]:
    """Return (cleaned, waiting). waiting means more tokens may finish a thought tag."""
    text = pending
    while True:
        stripped = text.lstrip()
        if not stripped:
            return "", True
        # A partial opening tag must wait too, otherwise "<think>" leaks into
        # the first streamed answer chunk before its closing tag arrives.
        if _THINK_START.startswith(stripped):
            if stripped != _THINK_START:
                return "", True
            end = text.find(_THINK_END)
            if end < 0:
                return "", True
            text = text[end + len(_THINK_END):]
            continue
        if stripped == _THINK_END:
            if at_end:
                text = ""
                continue
            return "", True
        if _THINK_END.startswith(stripped):
            return "", True
        if stripped.startswith(_THINK_END):
            text = stripped[len(_THINK_END):]
            continue
        return stripped, False


def _clean_leading_think(text: str) -> str:
    """Drop leading whitespace, empty thought blocks, and any thought prefix."""
    cleaned, waiting = _strip_think_prefix(text, at_end=True)
    return "" if waiting else _drop_thoughts(cleaned)


def _clean_stream(events):
    """Strip thought text from a stream without buffering the answer."""
    pending = ""
    settled = False
    for event in events:
        if settled:
            choices = event.get("choices") if isinstance(event, dict) else None
            delta = choices[0].get("delta") if choices and isinstance(choices, list) else None
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                piece = _drop_thoughts(delta["content"])
                delta["content"] = piece
            yield event
            continue
        if not isinstance(event, dict):
            yield event
            continue
        choices = event.get("choices")
        if not isinstance(choices, list) or not choices:
            yield event
            continue
        delta = choices[0].get("delta")
        piece = delta.get("content") if isinstance(delta, dict) else None
        if not piece:
            yield event
            continue
        pending += piece
        cleaned, waiting = _strip_think_prefix(pending)
        if waiting:
            continue
        settled = True
        pending = ""
        delta["content"] = cleaned
        yield event


def _free_port() -> int:
    """Ask the OS for an unused localhost port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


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
    context: int | None = None
    device: str = "auto"
    port: int | None = None
    host: str = "127.0.0.1"
    log_dir: Path | None = None
    kv_requested: str | None = None
    gpu_layers: int | None = None
    think: bool = False
    # 上下文档位细粒度：每档折 1/2^n 的 n，默认 6 即 1/64（见 estimate 模块）。
    split: int = 64
    extra_args: list[str] = field(default_factory=list)
    _server: ServerProcess | None = field(default=None, repr=False)
    _active: ModelInfo | None = field(default=None, repr=False)
    _preset: Preset | None = field(default=None, repr=False)
    _alias: str = field(default="local-model", repr=False)
    _device_status: DeviceStatus | None = field(default=None, repr=False)
    _device_mode: str | None = field(default=None, repr=False)
    _last_usage: dict = field(default_factory=dict, repr=False)
    _total_generated: int = field(default=0, repr=False)
    _slow_samples: int = field(default=0, repr=False)
    _scan_cache: list[ModelInfo] | None = field(default=None, repr=False)
    _scan_at: float = field(default=0.0, repr=False)
    _scan_ttl: float = field(default=5.0, repr=False)

    def _scanned(self) -> list[ModelInfo]:
        """Cache the directory scan briefly; new GGUF files show up within seconds."""
        now = time.monotonic()
        if self._scan_cache is not None and now - self._scan_at < self._scan_ttl:
            return self._scan_cache
        found = scan_models(self.model_dir)
        self._scan_cache, self._scan_at = found, now
        return found

    def models(
        self, include_small: bool = False, include_unhealthy: bool = False,
    ) -> list[ModelInfo]:
        """Usable models only; the include flags are for the list command."""
        found = self._scanned()
        if include_small and include_unhealthy:
            return found
        return [
            item for item in found
            if (include_small or item.usable)
            and (include_unhealthy or item.healthy)
        ]

    def find_model(self, key: str) -> ModelInfo:
        """Resolve by index, relative path, exact name, or unique substring."""
        all_models = self._scanned()
        models = [item for item in all_models if item.usable and item.healthy]
        if not models:
            raise FileNotFoundError(f"No GGUF models found in {self.model_dir}")
        if key.isdigit():
            index = int(key)
            if 1 <= index <= len(models):
                return models[index - 1]
            raise IndexError(f"模型序号超出范围：{key}")
        key_lower = key.lower()
        path_key = key_lower.replace("\\", "/").strip("/")
        from .bootstrap import default_model_dir

        root = (self.model_dir or default_model_dir()).resolve()
        # P8: resolve each parent directory at most once per lookup; the
        # original repeated path.resolve() for every candidate and again for
        # the at_root tie-break, which is a slow filesystem call on Windows.
        parent_cache: dict[Path, Path] = {}

        def parent_of(item: ModelInfo) -> Path:
            parent = item.path.parent
            resolved = parent_cache.get(parent)
            if resolved is None:
                resolved = parent.resolve()
                parent_cache[parent] = resolved
            return resolved

        def prefer_root(candidates: list[ModelInfo]) -> ModelInfo:
            """Root-level files win when the same name exists in subfolders."""
            return next(
                (item for item in candidates if parent_of(item) == root),
                candidates[0],
            )

        def named(item: ModelInfo) -> bool:
            return (
                item.id.lower() == key_lower
                or item.path.name.lower() == key_lower
                or item.path.stem.lower() == key_lower
                or key_lower in item.path.name.lower()
                or key_lower in item.id.lower()
            )

        # A relative path is the only unambiguous handle when one filename
        # exists both in the root and in a score subfolder.
        for item in models:
            if item.relative and item.relative.lower() == path_key:
                return item
        if "/" in path_key:
            hits = [item for item in models if item.relative and path_key in item.relative.lower()]
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                raise ValueError(
                    f"Ambiguous model path '{key}': "
                    + ", ".join(item.relative for item in hits)
                )
        exact_id = [item for item in models if item.id.lower() == key_lower]
        if exact_id:
            return prefer_root(exact_id)
        exact_name = [
            item for item in models
            if item.path.name.lower() == key_lower or item.path.stem.lower() == key_lower
        ]
        if exact_name:
            return prefer_root(exact_name)
        matches = [
            item for item in models
            if key_lower in item.path.name.lower() or key_lower in item.id.lower()
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            at_root = [item for item in matches if parent_of(item) == root]
            if len(at_root) == 1:
                return at_root[0]
            raise ValueError(
                f"Ambiguous model '{key}': "
                + ", ".join(item.relative or item.id for item in matches)
                + " (use the relative path to pick one)"
            )
        # Renamed GGUFs: tolerate a new prefix, dots vs hyphens and case
        # changes, e.g. "Qwen3.5-4B-abliterated.Q4_K_M" became
        # "Huihui-Qwen3.5-4B-abliterated-Q4_K_M". Compare punctuation-free
        # stems in both directions so adding or dropping a prefix both work.
        # Only as a last resort, and only when the result is unambiguous.
        compact_key = _compact_name(key_lower)
        if len(compact_key) >= 6:
            renamed = [
                item for item in models
                if compact_key in _compact_name(item.path.stem)
                or _compact_name(item.path.stem) in compact_key
            ]
            if len(renamed) == 1:
                return renamed[0]
            if len(renamed) > 1:
                raise ValueError(
                    f"Ambiguous renamed model '{key}': "
                    + ", ".join(item.relative or item.id for item in renamed)
                    + " (use the relative path to pick one)"
                )
        # A file may exist but stay hidden (broken header, still being written).
        # "is not loadable" is an English keyword matched by recovery.py when
        # classifying deterministic failures, so keep its wording.
        blocked = [item for item in all_models if not item.healthy and named(item)]
        if blocked:
            target = blocked[0]
            raise ValueError(
                f"{target.id} is not loadable: {'; '.join(target.issues)}"
            )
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
            and self._preset is not None
        ):
            # Compare the *effective* preset, not just the call arguments.
            # The recovery ladder pins a rung by setting self.context /
            # self.kv_requested; the running server allocated its KV cache at
            # startup, so only a restart can apply those changes. Returning
            # early here would report the new window while still serving the
            # old one (long prompts then fail or get truncated).
            wanted = replace(preset) if preset is not None else replace(self._preset)
            if self.context:
                wanted = replace(wanted, context=int(self.context))
            if self.kv_requested:
                wanted = replace(wanted, kv_type=self.kv_requested)
            if self.gpu_layers is not None:
                wanted = replace(wanted, n_gpu_layers=int(self.gpu_layers))
            if mode == "cpu":
                wanted = replace(wanted, n_gpu_layers=0)
            elif mode == "gpu":
                wanted = replace(wanted, n_gpu_layers=-1)
            if self._preset == wanted:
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

    @staticmethod
    def _print_auto_ladder(rungs, chosen_key) -> None:
        """Print every rung with its verdict, including those skipped by budget."""
        print(dim(f"逐档评估（共 {len(rungs)} 档，含被跳过的级别）："), flush=True)
        for rung in rungs:
            candidate = rung.candidate
            key = (candidate.device, candidate.preset.context, candidate.preset.kv_type)
            where = red("GPU") if candidate.device != "cpu" else "CPU"
            detail = candidate.label[3:] if candidate.label[:3] in ("GPU", "CPU") else candidate.label
            if key == chosen_key:
                if rung.fits or rung.budget_gib <= 0:
                    tag, lead = green("选用"), "预计"
                else:
                    # 预算内没有放得下的档位（内存很紧）：兜底实测链的最省档。
                    # 明确说出来，避免"选用却写着超出上限"的自相矛盾。
                    tag, lead = green("选用·实测"), "预算内没有放得下的档位，仍实测：预计"
            elif rung.in_chain:
                if rung.fits or rung.budget_gib <= 0:
                    tag, lead = dim("候选"), "预计"
                else:
                    tag, lead = dim("候选·实测"), "超出预算仍实测兜底：预计"
            elif rung.fits:
                # 防御性兜底：预算内档位现在全部进尝试链，正常不会出现此标签；
                # 一旦出现说明 ladder 的 chain 与实际尝试链不一致，便于排查。
                tag, lead = dim("未列入"), "预算内但不在尝试链；预计"
            elif rung.budget_gib <= 0:
                tag, lead = dim("跳过"), "预算未知，预计"
            else:
                tag, lead = yellow("跳过"), "预计"
            if rung.fits or rung.budget_gib <= 0:
                reason = f"{lead} {rung.need_gib:.2f} GiB"
                if rung.budget_gib > 0:
                    reason += f" / 上限 {rung.budget_gib:.2f} GiB"
            else:
                reason = f"{lead} {rung.need_gib:.2f} GiB > 上限 {rung.budget_gib:.2f} GiB"
            print(dim("  [") + tag + dim("] ") + where + dim(detail + "：" + reason), flush=True)

    def _start_auto(self, info: ModelInfo) -> None:
        """Pick the model's best mode and walk cheaper ones until one starts.

        No user flags here: the architecture and this machine's GPU/CPU budget
        decide the starting point, and a real startup OOM decides each step
        down. Runtime self-healing in recovery.py still uses _start() with
        explicit rungs, which deliberately bypasses this automatic ladder.
        """
        from .estimate import estimate
        from .optimal import chain_for, ladder, resource_snapshot

        free_now, headroom_now, gpu_budget, cpu_budget = resource_snapshot()
        chain = chain_for(info, gpu_budget, cpu_budget, think=self.think, split=self.split)
        label = chain[0].label
        if label.startswith("GPU"):
            print(dim("自动最优模式：") + red("GPU") + dim(label[3:]), flush=True)
        else:
            print(dim(f"自动最优模式：{label}"), flush=True)
        print(
            dim(f"当前预算（按空闲内存实时计算）：可用 {free_now:.2f} GiB，"
                f"动态余量 {headroom_now:.2f} GiB，"
                f"GPU {gpu_budget:.2f} / CPU {cpu_budget:.2f} GiB；"
                "关掉其他软件后上限会随之变大"),
            flush=True,
        )
        chosen = chain[0]
        if chosen.probe and gpu_budget > 0:
            # 预算有效但连最省档都装不下：解释为什么还要继续试，而不是直接报错。
            print(
                yellow(
                    f"内存紧张：按当前预算（GPU {gpu_budget:.2f} / CPU {cpu_budget:.2f} GiB）"
                    "没有放得下的档位，改为实测最省档（CPU 优先，不占 Vulkan 缓冲，"
                    "估算偏悲观时仍能跑起来）。建议关掉其他软件释放内存后再试。"
                ),
                flush=True,
            )
        rungs = ladder(
            info, gpu_budget, cpu_budget, think=self.think, chain=chain,
            split=self.split,
        )
        self._print_auto_ladder(
            rungs, (chosen.device, chosen.preset.context, chosen.preset.kv_type)
        )
        log_path = Path(self.log_dir) / "llama-server.log" if self.log_dir else None
        last_error: BaseException | None = None
        ceiling = 0.0
        last_device: str | None = None
        skipped = 0
        downgraded_from: str | None = None
        for index, candidate in enumerate(chain):
            if candidate.device != last_device:
                ceiling = gpu_budget if candidate.device == "auto" else cpu_budget
                last_device = candidate.device
            need = estimate(
                info, candidate.preset.context, candidate.preset.kv_type, 0.0
            ).total_gib
            # A real OOM tells us more than the estimate did: anything bigger
            # than what just failed is doomed too, so skip those launches.
            if ceiling > 0 and need > ceiling and not candidate.probe:
                skipped += 1
                print(
                    dim(f"（跳过 {candidate.label}：预计 {need:.2f} GiB > 上限 {ceiling:.2f} GiB，明显放不下）"),
                    flush=True,
                )
                continue
            if downgraded_from:
                print(
                    yellow(f"显存不足（{downgraded_from}）；降级为 {candidate.label}"),
                    flush=True,
                )
                downgraded_from = None
            binary = select_binary("llama-server", candidate.device, self.server_binary)
            self._alias = info.id[:32]
            self._server = ServerProcess(
                binary=binary,
                model=info,
                preset=candidate.preset,
                host=self.host,
                port=self.port or _free_port(),
                alias=self._alias,
                extra=list(self.extra_args),
                log_path=log_path,
            )
            try:
                self._server.start()
            except Exception as exc:
                self._server.stop()
                self._server = None
                # A too-large window can also abort the process without an
                # explicit OOM string ("failed to create context"). Treat those
                # startup failures as another step down, but never hide a
                # genuinely broken model by retrying non-startup errors.
                text = str(exc).lower()
                startup = "exited during startup" in text or "did not become healthy" in text
                capacity = "failed to create context" in text
                if not (is_memory_error(exc) or (startup and capacity)):
                    raise
                last_error = exc
                ceiling = min(ceiling, need * 0.9) if ceiling > 0 else need * 0.9
                print(dim(f"（实测后把上限收紧至 {ceiling:.2f} GiB）"), flush=True)
                downgraded_from = candidate.label
                continue
            if skipped:
                print(dim(f"（已跳过 {skipped} 档明显放不下的配置）"), flush=True)
            self._active = info
            self._preset = candidate.preset
            kind, backend = effective_device(binary, candidate.preset)
            self._device_status = DeviceStatus(kind=kind, backend=backend, binary=binary)
            self._device_mode = candidate.device
            return
        reason = str(last_error) if last_error is not None else (
            f"未实际启动：预算 GPU {gpu_budget:.2f} / CPU {cpu_budget:.2f} GiB，"
            f"{skipped} 档超出预算被跳过"
        )
        raise RuntimeError(
            f"{info.id} 在本机的自动降级链上全部启动失败"
            f"（共 {len(chain)} 档）。最后错误：{reason}"
        ) from last_error

    def _start(self, info: ModelInfo, preset: Preset | None, mode: str) -> None:
        self.close()
        # Auto mode only when nobody (user or recovery ladder) pinned a rung.
        if (
            preset is None
            and self.context is None
            and self.kv_requested is None
            and self.gpu_layers is None
            and mode == "auto"
        ):
            self._start_auto(info)
            return
        binary = select_binary("llama-server", mode, self.server_binary)
        chosen = replace(preset or suggest(info, self.threads))
        if self.think:
            chosen.reason_off = False
        if self.kv_requested:
            # Explicit KV width wins over the suggested preset. Startup OOM
            # fallback may still lower it further from here.
            chosen = replace(chosen, kv_type=self.kv_requested)
        if self.context:
            # Context is fixed at server start: KV cache is allocated once up front.
            chosen = replace(chosen, context=int(self.context))
        backend = detect_backend(binary)
        if mode == "cpu":
            chosen.n_gpu_layers = 0
        elif mode == "gpu":
            chosen.n_gpu_layers = -1
        elif backend == "cpu":
            chosen.n_gpu_layers = 0
        if self.gpu_layers is not None:
            # Partial offload: keep some layers on the GPU when full offload
            # does not fit. Used by the auto-recovery ladder.
            chosen.n_gpu_layers = int(self.gpu_layers)
        self._alias = info.id[:32]
        log_path = None
        if self.log_dir:
            log_path = Path(self.log_dir) / "llama-server.log"
        tried: list[str] = []
        while True:
            tried.append(chosen.kv_type)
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
            try:
                self._server.start()
                break
            except Exception as exc:
                self._server.stop()
                self._server = None
                if not is_memory_error(exc):
                    raise
                nxt = next_kv_type(chosen.kv_type, info.quantization)
                if nxt is None:
                    # Two quantization steps were not enough: this machine
                    # cannot hold the model.
                    raise RuntimeError(
                        f"Not enough memory to load {info.id}. "
                        f"Tried KV cache: {', '.join(tried)} "
                        f"(model quantization {info.quantization} is the lowest KV width allowed). "
                        "Try --device cpu, a smaller --context, or a smaller model.\n"
                        f"{exc}"
                    ) from exc
                print(
                    yellow(
                        f"加载 {info.id} 时显存不足（KV {chosen.kv_type}）；"
                        f"改用 KV {nxt} 重试"
                    ),
                    flush=True,
                )
                chosen = replace(chosen, kv_type=nxt)
        self._active = info
        self._preset = chosen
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
    def kv_type(self) -> str:
        """KV cache type actually used by the running model (f16, q8_0, q4_0)."""
        return self._preset.kv_type if self._preset is not None else "f16"

    @property
    def context_size(self) -> int:
        """Context window of the running model, for CLI usage readouts."""
        preset_context = self._preset.context if self._preset is not None else 0
        return int(self.context or preset_context)

    @property
    def last_usage(self) -> dict:
        """Token counts from the most recent chat call, empty until one is made."""
        return dict(self._last_usage)

    @property
    def total_generated_tokens(self) -> int:
        """Completion tokens produced since this engine was created."""
        return self._total_generated

    def _record_usage(self, response: dict) -> None:
        """Remember usage/timings so the CLI can report tokens and speed."""
        usage = dict(response.get("usage") or {})
        timings = dict(response.get("timings") or {})
        if not usage.get("prompt_tokens") and timings.get("prompt_n"):
            usage["prompt_tokens"] = timings["prompt_n"]
        if not usage.get("completion_tokens") and timings.get("predicted_n"):
            usage["completion_tokens"] = timings["predicted_n"]
        self._last_usage = {**usage, **{k: v for k, v in timings.items() if k in (
            "predicted_per_second", "prompt_per_second", "prompt_ms", "predicted_ms",
        )}}
        try:
            self._total_generated += int(self._last_usage.get("completion_tokens") or 0)
        except (TypeError, ValueError):
            pass

    @property
    def ready(self) -> bool:
        return self._server is not None and self._server.running

    def guard_slow_gpu(self) -> bool:
        """Escape a degraded GPU path without rebooting the machine.

        APU shared VRAM lives in system RAM. When Windows starts reclaiming or
        compressing those pages, GPU clocks and offload stay normal but decode
        collapses by an order of magnitude. Two consecutive slow replies are
        enough evidence: restart the same model on the CPU binary, which is
        measurably faster in that state.
        """
        status = self._device_status
        if status is None or status.kind != "gpu":
            self._slow_samples = 0
            return False
        usage = self._last_usage or {}
        try:
            speed = float(usage.get("predicted_per_second") or 0)
            count = int(usage.get("completion_tokens") or 0)
        except (TypeError, ValueError):
            self._slow_samples = 0
            return False
        if speed <= 0 or count < 4 or speed >= 3.0:
            self._slow_samples = 0
            return False
        self._slow_samples += 1
        if self._slow_samples < 2:
            return False
        info = self._active
        if info is None:
            self._slow_samples = 0
            return False
        self._slow_samples = 0
        try:
            self.load(info, device="cpu")
        except Exception as exc:
            print(yellow(f"GPU 生成速度异常（{speed:.2f} tok/s），切到 CPU 模式失败：{exc}"))
            return False
        print(yellow(
            f"GPU 生成速度异常（{speed:.2f} tok/s，共享显存疑似被系统回收）；"
            f"已自动切到 CPU 模式，无需关机重启。"
        ))
        return True

    def gpu(self) -> GpuReport:
        return detect_gpu()

    def _track_stream(self, events):
        """Forward stream events while remembering the final usage block."""
        for event in events:
            if isinstance(event, dict) and event.get("usage"):
                self._record_usage({"usage": event["usage"]})
            yield event

    def chat(
        self,
        messages: list[ChatMessage] | list[dict],
        *,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 4096,
        stream: bool = False,
        timeout: float = 600.0,
        extra: dict | None = None,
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
        if extra:
            # OpenAI-compatible options the API layer validated (stop, seed,
            # penalties, response_format, ...). Never let them overwrite the
            # fields this method owns.
            reserved = set(payload)
            payload.update({k: v for k, v in extra.items() if k not in reserved})
        path = "/v1/chat/completions"
        if stream:
            # Ask llama-server to include token counts in the final chunk.
            payload["stream_options"] = {"include_usage": True}
            events = self._server.stream(path, payload, timeout=timeout)
            events = self._track_stream(events)
            if self._clean_think:
                events = _clean_stream(events)
            return events
        response = self._server.request(path, payload, timeout=timeout)
        self._record_usage(response)
        if self._clean_think:
            for choice in response.get("choices", []):
                message = choice.get("message")
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    message["content"] = _clean_leading_think(message["content"])
        return response

    @property
    def _clean_think(self) -> bool:
        return self._preset is not None and self._preset.reason_budget == 0

    @staticmethod
    def extract_text(response: dict) -> str:
        """Pull the assistant message out of a completion response."""
        try:
            return response["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            return ""

    def close(self) -> None:
        server = self._server
        self._server = None
        self._active = None
        self._preset = None
        self._device_status = None
        self._device_mode = None
        if server is not None:
            try:
                server.stop()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
