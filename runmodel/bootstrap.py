"""Locate the workspace and make the sibling packages importable.

The engine lives next to PyAMDC and PyAMDAI. GPU detection borrows PyAMDC's
read-only device queries; the inference kernel itself is the llama.cpp binary.
"""

import sys
from pathlib import Path

_DEFAULT_MODEL_DIR = Path("E:/本地模型")


def find_workspace_root(start: Path | None = None) -> Path | None:
    """Walk up from start until the directory containing PyAMDC is found."""
    if start is None:
        start = Path(__file__).resolve()
    candidate = start if start.is_dir() else start.parent
    for node in (candidate, *candidate.parents):
        if (node / "PyAMDC" / "pyamdc" / "__init__.py").is_file():
            return node
    return None


def ensure_siblings(root: Path | None = None) -> Path:
    """Inject PyAMDC and PyAMDAI into sys.path; return the workspace root."""
    root = root or find_workspace_root()
    if root is None:
        raise RuntimeError(
            "Cannot locate the workspace root containing the PyAMDC directory. "
            "Run the engine from its folder or from the workspace root."
        )
    for name in ("PyAMDC", "PyAMDAI"):
        path = str(root / name)
        if path not in sys.path:
            sys.path.insert(0, path)
    return root


def default_model_dir() -> Path:
    """Where GGUF files live when the user did not override it."""
    return _DEFAULT_MODEL_DIR
