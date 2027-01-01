"""RunModel: a thin local engine for GGUF models on AMD machines.

The inference kernel is llama.cpp; GPU detection uses the system OpenCL
runtime directly (no PyAMDC dependency). The engine adds model discovery,
presets, a chat CLI, and an OpenAI-compatible API.
"""

from .backend import ServerProcess, build_args, find_binary
from .bench import Case, ask, judge, render_markdown, run_model
from .discovery import ModelInfo, inspect_model, registry_conflicts, scan_models, stale_aliases
from .doctor import Check, check_binary, check_models, check_ports, check_processes
from .engine import ChatMessage, DeviceStatus, Engine
from .estimate import MemoryEstimate, estimate, kv_bytes, memory_budget, suggest_fit
from .gpu import GpuReport, available_physical_gb, detect as detect_gpu
from .presets import Preset, suggest
from .recovery import (
    RecoveryExhausted, RecoveryManager, Rung, build_growth_rungs, build_ladder,
    classify_failure, context_for, context_overflow_tokens, kv_floor,
)
from .settings import Settings, load_settings, save_settings

__version__ = "0.1.0"

__all__ = [
    "Engine", "ChatMessage", "DeviceStatus", "ModelInfo", "Preset", "GpuReport",
    "scan_models", "inspect_model", "registry_conflicts", "stale_aliases", "suggest", "detect_gpu",
    "find_binary", "build_args", "ServerProcess",
    "MemoryEstimate", "estimate", "kv_bytes", "memory_budget", "suggest_fit",
    "available_physical_gb",
    "Check", "check_binary", "check_models", "check_ports", "check_processes",
    "Case", "ask", "judge", "render_markdown", "run_model",
    "Settings", "load_settings", "save_settings",
    "RecoveryManager", "RecoveryExhausted", "Rung", "build_ladder", "build_growth_rungs",
    "classify_failure", "context_for", "context_overflow_tokens", "kv_floor",
]
