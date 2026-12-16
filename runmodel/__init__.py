"""RunModel: a thin local engine for GGUF models on AMD machines.

The inference kernel is llama.cpp; PyAMDC supplies read-only GPU detection.
The engine adds model discovery, presets, a chat CLI, and an OpenAI-compatible API.
"""

from .backend import ServerProcess, build_args, find_binary
from .discovery import ModelInfo, inspect_model, scan_models
from .engine import ChatMessage, DeviceStatus, Engine
from .gpu import GpuReport, detect as detect_gpu
from .presets import Preset, suggest

__version__ = "0.1.0"

__all__ = [
    "Engine", "ChatMessage", "DeviceStatus", "ModelInfo", "Preset", "GpuReport",
    "scan_models", "inspect_model", "suggest", "detect_gpu",
    "find_binary", "build_args", "ServerProcess",
]
