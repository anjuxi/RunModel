"""Suggested runtime settings per model family.

These are starting points measured on a Ryzen 6800H with 16 GB memory.
They trade context length for speed and are meant to be overridden.
"""

import re
from dataclasses import dataclass

from .discovery import ModelInfo


@dataclass
class Preset:
    threads: int
    context: int
    flash_attn: bool = True
    n_gpu_layers: int = -1
    reason_off: bool = True
    reason_budget: int | None = None
    kv_type: str = "f16"

# KV cache types tried in order when a model does not fit in memory. Every
# model offers the full ladder regardless of its own quantization width: the
# KV quantization error is what the user consciously trades for a longer
# context, so the choice belongs to the budget ladder, not to the weights.
_KV_LADDER = (("q8_0", 8), ("q4_0", 4))


def quant_bits(quantization: str) -> int:
    """Approximate bit width from a GGUF quantization label: Q4_K_M -> 4, F16 -> 16."""
    label = (quantization or "").strip().upper()
    if label.startswith("F32"):
        return 32
    if label.startswith(("F16", "BF16")):
        return 16
    found = re.search(r"(\d+)", label)
    if found:
        return int(found.group(1))
    return 16


def kv_fallback_types(quantization: str) -> list[str]:
    """KV cache types allowed for a model, from least to most compression.

    The full ladder for every model: f16 is granted separately by the callers
    (`legal_widths` / `suggest_fit`), so this returns the two quantized rungs
    regardless of the model's own quantization width.
    """
    return [name for name, _ in _KV_LADDER]


def kv_type_for_model(quantization: str) -> str:
    """Lowest KV cache precision; every model may go down to q4_0."""
    return kv_fallback_types(quantization)[-1]


def next_kv_type(current: str, quantization: str) -> str | None:
    """Next KV cache type to try after an allocation failure, or None at the floor."""
    ladder = kv_fallback_types(quantization)
    current = (current or "f16").lower()
    if current == "f16":
        return ladder[0] if ladder else None
    if current in ladder:
        index = ladder.index(current)
        if index + 1 < len(ladder):
            return ladder[index + 1]
        return None
    return ladder[0] if ladder and ladder[0] != current else None


_CONTEXT_BY_SIZE = [
    (6.0, 32768),
    (3.0, 8192),
    (1.0, 8192),
    (0.0, 4096),
]


def _context_for(size_gb: float, native: int) -> int:
    for threshold, target in _CONTEXT_BY_SIZE:
        if size_gb >= threshold:
            return min(target, native or target)
    return min(4096, native or 4096)


def physical_cores() -> int:
    """Best-effort physical core count without third-party packages."""
    import os

    try:
        import ctypes

        class _SYSTEM_INFO(ctypes.Structure):
            _fields_ = [
                ("dwOemId", ctypes.c_uint32),
                ("dwPageSize", ctypes.c_uint32),
                ("lpMinimumApplicationAddress", ctypes.c_void_p),
                ("lpMaximumApplicationAddress", ctypes.c_void_p),
                ("dwActiveProcessorMask", ctypes.c_size_t),
                ("dwNumberOfProcessors", ctypes.c_uint32),
                ("dwProcessorType", ctypes.c_uint32),
                ("dwAllocationGranularity", ctypes.c_uint32),
                ("wProcessorLevel", ctypes.c_uint16),
                ("wProcessorRevision", ctypes.c_uint16),
            ]

        info = _SYSTEM_INFO()
        ctypes.windll.kernel32.GetSystemInfo(ctypes.byref(info))
        logical = info.dwNumberOfProcessors
    except Exception:
        logical = os.cpu_count() or 4
    # Most laptops expose SMT; half is the physical core count.
    return max(2, logical // 2) if logical > 2 else logical


def suggest(info: ModelInfo, threads: int | None = None) -> Preset:
    """Pick conservative defaults that fit the model and the machine."""
    cores = physical_cores()
    chosen_threads = threads if threads and threads > 0 else min(cores, 8)
    context = _context_for(info.size_gb, info.context)
    preset = Preset(threads=chosen_threads, context=context)
    # Thinking is off by default so the first token arrives quickly; the chat
    # CLI asks whether to enable it when picking a model interactively. No
    # hard --reasoning-budget 0 cap is imposed, so enabling it leaves the
    # runtime free to think as long as max_tokens allows.
    preset.reason_off = True
    if info.multimodal:
        preset.context = min(preset.context, 8192)
    return preset
