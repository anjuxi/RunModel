"""Suggested runtime settings per model family.

These are starting points measured on a Ryzen 6800H with 16 GB memory.
They trade context length for speed and are meant to be overridden.
"""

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


_CONTEXT_BY_SIZE = [
    (6.0, 32768),
    (3.0, 16384),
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
    # Skip the thought block by default for every model: on this GPU thinking
    # adds seconds before any visible answer and can exhaust small max_tokens
    # budgets. Set preset.reason_off = False (and a reason_budget) to bring
    # thinking back. The flag is harmless for models without a thought mode.
    preset.reason_off = True
    if info.multimodal:
        preset.context = min(preset.context, 8192)
    return preset
