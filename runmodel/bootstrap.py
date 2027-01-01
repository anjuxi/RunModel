"""Where GGUF files live when the user did not override it.

RunModel is self-contained: it no longer locates or imports PyAMDC/PyAMDAI.
GPU detection uses the system OpenCL runtime (see opencl.py), and inference
runs in the bundled llama.cpp binaries.
"""

from pathlib import Path

_DEFAULT_MODEL_DIR = Path("E:/本地模型")


def default_model_dir() -> Path:
    """Where GGUF files live when the user did not override it."""
    return _DEFAULT_MODEL_DIR
