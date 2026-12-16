"""Scan GGUF files and read just enough metadata to drive the engine.

Only the header is parsed; weights stay memory-mapped and untouched.
Falls back to reading the GGUF header directly when the gguf package is absent.
"""

import json
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

GGUF_MAGIC = 0x46554747
REGISTRY_FILE = Path(__file__).resolve().parent / "models.json"

# general.file_type encoding from llama.h (llama_ftype), not tensor ggml_type.
_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
    14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M",
    18: "Q6_K", 19: "Q8_K",
    20: "IQ2_XXS", 21: "IQ2_XS", 22: "IQ3_XXS", 23: "IQ1_S",
    24: "IQ4_NL", 25: "IQ3_S", 26: "IQ2_S", 27: "IQ4_XS",
    28: "IQ1_M", 30: "BF16",
}


@lru_cache(maxsize=1)
def _registry() -> tuple[dict[str, str], dict[str, str]]:
    """Load models.json: (lower filename -> alias, lower alias -> filename)."""
    by_file: dict[str, str] = {}
    by_alias: dict[str, str] = {}
    if not REGISTRY_FILE.is_file():
        return by_file, by_alias
    try:
        raw = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return by_file, by_alias
    for alias, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        filename = str(entry.get("file") or "").strip()
        if not filename:
            continue
        by_file[filename.lower()] = alias
        by_alias[alias.lower()] = filename
    return by_file, by_alias


def file_for_alias(alias: str) -> str | None:
    """Map a registered model name back to its GGUF filename."""
    _, by_alias = _registry()
    return by_alias.get(alias.strip().lower())


def alias_for_file(filename: str) -> str:
    """Registered name for a GGUF filename, or the stem when unregistered."""
    by_file, _ = _registry()
    stem = Path(filename).stem
    return by_file.get(Path(filename).name.lower(), stem)


@dataclass
class ModelInfo:
    path: Path
    name: str
    architecture: str = "unknown"
    family: str = "unknown"
    file_type: int = -1
    quantization: str = "unknown"
    size: int = 0
    layers: int = 0
    embedding: int = 0
    context: int = 0
    params_b: float = 0.0
    multimodal: bool = False
    alias: str = ""

    @property
    def size_gb(self) -> float:
        return self.size / (1024 ** 3)

    @property
    def id(self) -> str:
        """Name clients use in the OpenAI `model` field."""
        return self.alias or self.path.stem

    def summary(self) -> str:
        bits = f"{self.quantization}" if self.quantization != "unknown" else f"type {self.file_type}"
        parts = [self.id, f"{self.architecture}/{bits}", f"{self.size_gb:.2f} GB"]
        if self.params_b:
            parts.append(f"~{self.params_b:.1f}B")
        if self.multimodal:
            parts.append("multimodal")
        return "  ".join(parts)


def _family_of(arch: str) -> str:
    arch = arch.lower()
    table = {
        "llama": "llama", "qwen2": "qwen", "qwen3": "qwen",
        "qwen35": "qwen", "chatglm": "glm", "phi3": "phi",
        "mistral": "mistral", "gemma": "gemma", "gemma2": "gemma",
        "gpt-2": "gpt2", "stablelm": "stablelm",
    }
    return table.get(arch, arch or "unknown")


def _read_with_gguf(path: Path) -> dict[str, Any]:
    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    fields: dict[str, Any] = {}

    def value(key: str) -> Any:
        fld = reader.fields.get(key)
        if fld is None or not fld.data or fld.data[0] < 0:
            return None
        part = fld.parts[fld.data[0]]
        if part.dtype.name == "uint8":
            return part.tobytes()
        raw = part.tolist() if hasattr(part, "tolist") else part
        # GGUF scalars land in a one-element array; unwrap them.
        if isinstance(raw, list) and len(raw) == 1:
            return raw[0]
        return raw

    def text(key: str) -> str:
        raw = value(key)
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw).decode("utf-8", "replace").strip("\x00")
        return str(raw) if raw is not None else ""

    arch = text("general.architecture")
    fields["architecture"] = arch
    fields["name"] = text("general.name") or path.stem
    fields["file_type"] = value("general.file_type")
    prefix = f"{arch}." if arch else ""
    fields["layers"] = value(prefix + "block_count")
    fields["embedding"] = value(prefix + "embedding_length")
    fields["context"] = value(prefix + "context_length")
    fields["multimodal"] = any(
        key.startswith("clip.") or key.startswith("vision.") for key in reader.fields
    )
    return fields


# GGUFValueType numeric codes (stable across GGUF v2/v3).
_VT = {
    "uint8": 0, "int8": 1, "uint16": 2, "int16": 3, "uint32": 4,
    "int32": 5, "float32": 6, "bool": 7, "string": 8, "array": 9,
    "uint64": 10, "int64": 11, "float64": 12,
}
_SCALAR_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_WANTED = (
    "general.architecture", "general.name", "general.file_type",
)


def _read_header(path: Path) -> dict[str, Any]:
    """Fast header parse: read only the handful of keys the engine needs.

    Reading the full KV block is slow because GGUF stores the tokenizer as a
    large string array. We stop once the architecture and shape keys are known.
    """
    with path.open("rb") as handle:
        raw = handle.read(24)
        if len(raw) < 8:
            raise ValueError(f"Not a GGUF file: {path.name}")
        magic, version = struct.unpack("<2I", raw[:8])
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path.name}")
        # GGUF v3 stores tensor/KV counts as uint64; v2 used uint32.
        counts_fmt = "<2Q" if version >= 3 else "<2I"
        _tensors, kv_count = struct.unpack(counts_fmt, raw[8:8 + struct.calcsize(counts_fmt)])

        def read_str() -> str:
            length = struct.unpack("<Q", handle.read(8))[0]
            return handle.read(length).decode("utf-8", "replace")

        def skip_value(vtype: int) -> None:
            """Advance past a value without materializing it."""
            if vtype == _VT["string"]:
                length = struct.unpack("<Q", handle.read(8))[0]
                handle.seek(length, 1)
            elif vtype == _VT["array"]:
                etype, count = struct.unpack("<IQ", handle.read(12))
                if etype == _VT["string"]:
                    for _ in range(count):
                        length = struct.unpack("<Q", handle.read(8))[0]
                        handle.seek(length, 1)
                else:
                    handle.seek(count * struct.calcsize(_SCALAR_FMT[etype]), 1)
            else:
                handle.seek(struct.calcsize(_SCALAR_FMT[vtype]), 1)

        def read_value(vtype: int) -> Any:
            if vtype == _VT["string"]:
                return read_str()
            if vtype == _VT["array"]:
                etype, count = struct.unpack("<IQ", handle.read(12))
                if etype == _VT["string"] or count > 16:
                    skip_remaining = etype != _VT["string"]
                    if skip_remaining:
                        handle.seek(count * struct.calcsize(_SCALAR_FMT[etype]), 1)
                    return []
                fmt = _SCALAR_FMT[etype]
                return [struct.unpack(fmt, handle.read(struct.calcsize(fmt)))[0] for _ in range(count)]
            fmt = _SCALAR_FMT[vtype]
            return struct.unpack(fmt, handle.read(struct.calcsize(fmt)))[0]

        meta: dict[str, Any] = {}
        arch = ""
        for _ in range(kv_count):
            key = read_str()
            vtype = struct.unpack("<I", handle.read(4))[0]
            # Shape keys share the architecture prefix; grab them too.
            wanted = key in _WANTED or key.startswith("llama.") or key.startswith("qwen")
            if key.endswith((".block_count", ".embedding_length",
                             ".context_length")) or "clip." in key:
                wanted = True
            if wanted:
                meta[key] = read_value(vtype)
            else:
                skip_value(vtype)
            if not arch and meta.get("general.architecture"):
                arch = str(meta["general.architecture"])

    prefix = f"{arch}."
    return {
        "architecture": arch,
        "name": str(meta.get("general.name") or path.stem),
        "file_type": meta.get("general.file_type", -1),
        "layers": meta.get(prefix + "block_count", 0),
        "embedding": meta.get(prefix + "embedding_length", 0),
        "context": meta.get(prefix + "context_length", 0),
        "multimodal": any(k.startswith(("clip.", "vision.")) for k in meta),
    }


def _estimate_params(info: ModelInfo) -> float:
    """Rough parameter count in billions from the embedding dimension."""
    if info.embedding and info.layers:
        # Transformer params scale roughly with layers * embed^2 * 12.
        return round(info.layers * (info.embedding ** 2) * 12 / 1e9, 1)
    return 0.0


def inspect_model(path: Path) -> ModelInfo:
    """Build a ModelInfo for one GGUF file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    # The lightweight header parse is enough and avoids loading the tokenizer.
    # Fall back to GGUFReader only if the fast path cannot read the file.
    try:
        meta = _read_header(path)
        if not meta.get("architecture"):
            raise ValueError("architecture not found in header")
    except Exception:
        try:
            meta = _read_with_gguf(path)
        except Exception:
            meta = {"architecture": "unknown", "name": path.stem}

    ftype = int(meta.get("file_type") or -1)
    info = ModelInfo(
        path=path,
        name=str(meta.get("name") or path.stem),
        architecture=str(meta.get("architecture") or "unknown"),
        family=_family_of(str(meta.get("architecture") or "")),
        file_type=ftype,
        quantization=_FILE_TYPES.get(ftype, f"type{ftype}"),
        size=path.stat().st_size,
        layers=int(meta.get("layers") or 0),
        embedding=int(meta.get("embedding") or 0),
        context=int(meta.get("context") or 0),
        multimodal=bool(meta.get("multimodal")),
        alias=alias_for_file(path.name),
    )
    info.params_b = _estimate_params(info)
    return info


def scan_models(directory: Path | str | None = None, recursive: bool = True) -> list[ModelInfo]:
    """List all GGUF models in a directory, sorted by size."""
    from .bootstrap import default_model_dir

    root = Path(directory) if directory is not None else default_model_dir()
    if not root.is_dir():
        return []
    pattern = "**/*.gguf" if recursive else "*.gguf"
    models: list[ModelInfo] = []
    for path in root.glob(pattern):
        if path.name.endswith(".tmp"):
            continue
        try:
            models.append(inspect_model(path))
        except (ValueError, OSError, struct.error):
            continue
    return sorted(models, key=lambda item: item.size)
