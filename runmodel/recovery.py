"""Self-healing for long-running local API sessions.

A request can fail because the Vulkan window ran out of memory. Instead of
asking a human to stop the service, edit flags and start a new one, we walk a
ladder of cheaper configurations, restart llama-server at each rung, and let
the very request that failed continue on the new instance.

The HTTP server never restarts: same port, same base_url, no connection error
for the caller. Conversation history still belongs to the caller, so none of
this changes the stateless design of `serve`.
"""

import re
import time
from dataclasses import dataclass

from .backend import is_memory_error
from .console import bold, cyan, dim, green, yellow
from .estimate import _V_DEFAULT_SPLIT, context_rungs
from .gpu import detect as detect_gpu
from .presets import kv_fallback_types, next_kv_type

_V_MIN_CONTEXT = 2048
_V_HISTORY_LIMIT = 8
# 扩窗目标与 estimate 的启动档位同源：每档只比上一档大一点（从大往小每档折
# 1/2^n，默认 n=6 即 1/64），不再一步翻倍。上界保留 524288（有模型原生窗口
# 这么大），下界 4096 不变；升序是因为 context_for 找第一个 >= needed 的窗口。
_V_CONTEXT_CHOICES = tuple(reversed(context_rungs(524288, 4096)))
_V_CONTEXT_MARGIN = 1.25
_V_CONTEXT_SLACK = 1024
_V_OVERFLOW_MARKERS = (
    "exceeds the available context size", "exceeds context",
    "context size exceeded", "too many tokens",
)
_V_OVERFLOW_RE = re.compile(r"request\s*\((\d+)\s*tokens?\)", re.I)
_V_FATAL_MARKERS = (
    "no gguf models", "no model matching", "ambiguous model", "is not loadable",
    "below the", "gpu requested, but", "cannot listen", "messages must be",
    "not enough memory to load",
)
_V_TRANSIENT_MARKERS = (
    "connection", "refused", "reset", "broken", "timed out", "timeout",
    "exited during startup", "did not become healthy", "decode() failed",
    "http 500", "http 503", "remote end", "eof", "winerror 10061",
)


class RecoveryExhausted(RuntimeError):
    """Every rung of the ladder failed; the caller must surface the error."""


def context_overflow_tokens(exc: BaseException) -> int | None:
    """Read the requested token count from a context-size error, if it is one."""
    text = str(exc)
    if not any(marker in text.lower() for marker in _V_OVERFLOW_MARKERS):
        return None
    found = _V_OVERFLOW_RE.search(text)
    return int(found.group(1)) if found else None


def context_for(tokens: int, native: int = 0, split: int = _V_DEFAULT_SPLIT) -> int:
    """Pick the smallest dense-rung window above the requested token count."""
    needed = int(tokens * _V_CONTEXT_MARGIN) + _V_CONTEXT_SLACK
    rungs = _V_CONTEXT_CHOICES if split == _V_DEFAULT_SPLIT else tuple(
        reversed(context_rungs(524288, 4096, split=split)))
    ceiling = min(max(rungs), native) if native else max(rungs)
    for size in rungs:
        if size >= needed:
            return min(size, ceiling)
    return ceiling


def kv_floor(quantization: str) -> str:
    """Cheapest KV type; every model may go down to q4_0 regardless of weights."""
    ladder = kv_fallback_types(quantization)
    return ladder[-1] if ladder else "f16"


def classify_failure(exc: BaseException) -> str:
    """Sort a request failure into fatal, context_overflow, memory, transient, unknown."""
    text = str(exc).lower()
    if any(marker in text for marker in _V_FATAL_MARKERS):
        return "fatal"
    if context_overflow_tokens(exc) is not None:
        return "context_overflow"
    if is_memory_error(exc):
        return "memory"
    # A 400 is the client's or template's fault, not something a restart fixes.
    if "http 400" in text:
        return "fatal"
    if any(marker in text for marker in _V_TRANSIENT_MARKERS):
        return "transient"
    return "unknown"


@dataclass(frozen=True)
class Rung:
    """One configuration step on the fallback ladder."""

    name: str
    summary: str
    kv: str | None = None
    context: int | None = None
    device: str | None = None
    gpu_layers: int | None = None

    def apply(self, engine) -> None:
        if self.kv is not None:
            engine.kv_requested = self.kv
        if self.context is not None:
            engine.context = self.context
        if self.device is not None:
            engine.device = self.device
        if self.gpu_layers is not None:
            engine.gpu_layers = self.gpu_layers


def build_ladder(
    engine,
    info,
    *,
    allow_cpu: bool = True,
    initial_kv: str | None = None,
    initial_context: int | None = None,
    min_context: int = 0,
    allow_partial_offload: bool = True,
) -> list[Rung]:
    """Order fallback steps from cheapest to most drastic.

    The downgrade policy, exactly as requested for the ClenWT service:

      1. lower KV precision first (f16 -> q8_0 -> q4_0), never below the
         model's own weight quantization width;
      2. if still out of VRAM, shrink ONLY the context;
      3. if still out of VRAM, lower BOTH precision and context together.

    KV quantization keeps the long context that ClenWT needs; shrinking the
    context is a last resort because a long prompt then fails outright instead
    of merely running slowly, so the "both down" tier is deliberately the
    final one. A CPU rung is inserted before context shrinking because system
    RAM is larger than the Vulkan window and can restore the comfortable
    context. Partial offload is only useful on a discrete GPU: on an APU with
    unified memory it is slower than pure CPU while still using VRAM.
    """
    kv = (initial_kv or engine.kv_type or "f16").lower()
    context = int(initial_context if initial_context is not None else (engine.context_size or 0))
    floor = max(_V_MIN_CONTEXT, int(min_context or 0))
    # Never shrink below a window we already know the caller needs.
    context = max(context, floor) if floor > context else context
    device = engine.device
    layers = int(getattr(info, "layers", 0) or 0)
    quant = getattr(info, "quantization", "unknown")

    # Step 0 costs nothing: Vulkan fragments its small window after many
    # allocate/free cycles, and a fresh process often fixes that by itself.
    rungs = [Rung("restart", "重启服务以回收碎片显存")]

    # Step 1: narrower KV cache. Never go below the model's own quantization.
    cursor = kv
    while True:
        nxt = next_kv_type(cursor, quant)
        if nxt is None:
            break
        rungs.append(Rung(f"kv_{nxt}", f"把 KV 缓存降为 {nxt}", kv=nxt))
        cursor = nxt

    # Step 2: keep only part of the layers on the GPU. Useful on a discrete
    # card; on unified-memory APUs the extra host/device copies make it
    # slower than simply switching to CPU, so RecoveryManager disables it.
    if allow_partial_offload and device != "cpu" and layers > 1:
        for count in dict.fromkeys((layers // 2, layers // 4)):
            if 0 < count < layers:
                rungs.append(
                    Rung(f"offload_{count}", f"只在 GPU 上保留 {count}/{layers} 层", gpu_layers=count)
                )

    cpu_rung = None
    if allow_cpu and device != "cpu":
        # System RAM is larger than the Vulkan window, so the CPU rung can
        # restore the comfortable context and KV width from startup.
        cpu_rung = Rung(
            "cpu", "放弃 GPU，改用 CPU 运行",
            device="cpu", gpu_layers=0, kv=kv,
            context=context or None,
        )
        rungs.append(cpu_rung)

    # Step 4: shrink the window only above the known requirement. Shrinking
    # below it would make long prompts fail with HTTP 400 instead of OOM.
    # This tier lowers ONLY the context: the KV precision stays wherever the
    # preceding rungs (or the CPU rung) left it.
    ctx_steps: list[int] = []
    ctx = context
    while ctx > floor:
        ctx = max(floor, ctx // 2)
        ctx_steps.append(ctx)
    for value in ctx_steps:
        rungs.append(Rung(f"ctx_{value}", f"把上下文缩到 {value} tokens", context=value))

    # Step 5: last resort — lower BOTH precision and context together. Walk
    # the same context ladder again but pin the cheapest KV the model's own
    # quantization allows on every rung, so a CPU rung that restored the
    # initial precision is brought back down as well.
    lowest_kv = kv
    cursor = kv
    while True:
        nxt = next_kv_type(cursor, quant)
        if nxt is None:
            break
        lowest_kv = nxt
        cursor = nxt
    for value in ctx_steps:
        rungs.append(
            Rung(
                f"both_{value}",
                f"KV 降到 {lowest_kv} 且上下文缩到 {value}（精度与上下文同时降）",
                context=value, kv=lowest_kv,
            )
        )
    return rungs


def build_growth_rungs(info, target: int, *, allow_cpu: bool = True) -> list[Rung]:
    """Steps that GROW the window after a context-size error.

    A long prompt needs a bigger -c, not a smaller one. Widening the window
    costs VRAM, so pair it with the cheapest legal KV type; if the GPU still
    refuses, fall back to CPU where system RAM is larger.
    """
    cheapest = kv_floor(getattr(info, "quantization", "unknown"))
    rungs = [
        Rung(
            f"grow_{target}_{cheapest}",
            f"把上下文扩到 {target}，KV 用 {cheapest}",
            context=target, kv=cheapest, device="auto", gpu_layers=-1,
        )
    ]
    if allow_cpu:
        rungs.append(
            Rung(
                f"grow_{target}_cpu",
                f"在 CPU 上把上下文扩到 {target}",
                context=target, kv=cheapest, device="cpu", gpu_layers=0,
            )
        )
    return rungs


class RecoveryManager:
    """Owns the ladder, applies one rung per failure, and restarts the engine."""

    def __init__(
        self, engine, *, enabled: bool = True, allow_cpu_fallback: bool = True,
        partial_offload: bool | None = None,
    ):
        self.engine = engine
        self.enabled = enabled
        self.allow_cpu_fallback = allow_cpu_fallback
        if partial_offload is None:
            # Unified memory means GPU and CPU share one bus; partial offload
            # only adds copies, so skip those rungs on APUs like gfx1035.
            try:
                partial_offload = not bool(detect_gpu().unified)
            except Exception:
                partial_offload = True
        self.partial_offload = bool(partial_offload)
        self.history: list[dict] = []
        self.last_error: str | None = None
        self.last_kind: str | None = None
        self.last_duration_s: float | None = None
        self.required_context: int = 0
        self._info = None
        self._initial_kv: str = "f16"
        self._initial_context: int = 0
        self._rungs: list[Rung] | None = None
        self._index = 0

    def observe(self, info) -> None:
        """Remember which model defines the ladder; reset only when it changes."""
        if self._info is not None and self._info.path == info.path:
            return
        self._info = info
        self._initial_kv = self.engine.kv_type
        self._initial_context = int(self.engine.context_size or 0)
        self._rungs = None
        self._index = 0
        self.required_context = 0

    def _ladder(self, info=None) -> list[Rung]:
        target = info or self._info
        if target is None:
            return []
        if self._rungs is None:
            rungs = build_ladder(
                self.engine, target,
                allow_cpu=self.allow_cpu_fallback,
                initial_kv=self._initial_kv,
                initial_context=self._initial_context,
                min_context=self.required_context,
                allow_partial_offload=self.partial_offload,
            )
            if self.required_context > self._initial_context:
                rungs = build_growth_rungs(
                    target, self.required_context, allow_cpu=self.allow_cpu_fallback,
                ) + rungs
            self._rungs = rungs
        return self._rungs

    @property
    def current_rung(self) -> str:
        rungs = self._ladder()
        if not rungs or self._index == 0:
            return "startup"
        return rungs[min(self._index, len(rungs)) - 1].name

    def as_dict(self) -> dict:
        rungs = self._ladder()
        return {
            "enabled": self.enabled,
            "allow_cpu_fallback": self.allow_cpu_fallback,
            "partial_offload": self.partial_offload,
            "current": self.current_rung,
            "attempts": self._index,
            "ladder": [rung.name for rung in rungs],
            "remaining": [rung.name for rung in rungs[self._index:]],
            "last_error": self.last_error,
            "last_kind": self.last_kind,
            "last_duration_s": self.last_duration_s,
            "required_context": self.required_context,
            "history": list(self.history[-5:]),
        }

    def _record(self, rung: Rung, reason: str, ok: bool, elapsed: float) -> None:
        self.history.append({
            "at": time.strftime("%H:%M:%S"),
            "rung": rung.name,
            "ok": ok,
            "reason": reason[:200],
            "duration_s": round(elapsed, 1),
        })
        del self.history[:-_V_HISTORY_LIMIT]

    def recover(self, exc: BaseException, info=None) -> bool:
        """Close, retune and restart; True means the failed request can be retried."""
        if not self.enabled:
            return False
        kind = classify_failure(exc)
        if kind == "fatal":
            return False
        target = info or self._info
        if target is None:
            return False
        if kind == "context_overflow":
            tokens = context_overflow_tokens(exc)
            needed = context_for(
                tokens or 0,
                int(getattr(target, "context", 0) or 0),
                split=getattr(self.engine, "split", _V_DEFAULT_SPLIT),
            )
            if needed <= self.required_context:
                # Already grew to that size: further restarts cannot help, so
                # let the caller see the real HTTP 400 instead of looping.
                return False
            self.required_context = needed
            self._rungs = None
            self._index = 0
            print(
                cyan(
                    f"提示词约需 {tokens} tokens：把窗口扩到 {needed}，"
                    f"而不是缩小它"
                ),
                flush=True,
            )
        rungs = self._ladder(target)
        reason = str(exc).replace("\n", " ")[:200]
        self.last_error = reason
        self.last_kind = kind
        print(yellow(f"触发自动恢复（{kind}）：{reason}"), flush=True)
        started = time.monotonic()
        while self._index < len(rungs):
            rung = rungs[self._index]
            self._index += 1
            print(f"  {cyan('->')} {bold(rung.name)}：{dim(rung.summary)}", flush=True)
            self.engine.close()
            rung.apply(self.engine)
            try:
                self.engine.load(target)
            except Exception as load_exc:
                detail = str(load_exc).replace("\n", " ")[:200]
                self._record(rung, detail, False, time.monotonic() - started)
                print(yellow(f"    重启失败：{detail[:160]}"), flush=True)
                continue
            elapsed = time.monotonic() - started
            self.last_duration_s = round(elapsed, 1)
            self._record(rung, reason, True, elapsed)
            print(
                green(
                    f"新实例就绪：{self.engine.running_on}，"
                    f"KV {self.engine.kv_type}，ctx {self.engine.context_size}；"
                    f"重试刚才失败的请求！"
                ),
                flush=True,
            )
            return True
        self.last_duration_s = round(time.monotonic() - started, 1)
        tried = ", ".join(rung.name for rung in rungs) or "(none)"
        hint = (
            "缩短提示词或腾出内存，让更大的窗口装得下"
            if self.last_kind == "context_overflow"
            else "腾出系统内存或换更小的模型"
        )
        raise RecoveryExhausted(
            f"自动恢复已用尽（共 {self._index} 次尝试）。"
            f"已尝试：{tried}。最后错误：{reason}。"
            f"{getattr(target, 'id', 'model')} 当前无法在这台机器上运行；{hint}。"
        )
