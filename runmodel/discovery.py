"""Scan GGUF files and read just enough metadata to drive the engine.

Only the header is parsed; weights stay memory-mapped and untouched.
Falls back to reading the GGUF header directly when the gguf package is absent.
"""

import json
import os
import struct
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

# Models below this many billion parameters cannot hold a conversation:
# MiniMind2 (0.1B) and MiniCPM5 1B answer off-topic and forget what was just
# said, while 2B and up answer normally. Keep them out of the model list.
# 0 = 不按参数量过滤，任何 GGUF（含 2B 以下小模型）都可选用。
# 想重新设门槛时改成正数即可，例如 2.0 表示低于 2B 不可用。
MIN_PARAMS_B = 0.0

GGUF_MAGIC = 0x46554747
REGISTRY_FILE = Path(__file__).resolve().parent / "models.json"

# S5: bounds for header parsing. A malformed GGUF declares huge string
# lengths / array counts; without limits the parser can read far past a
# legitimate header and exhaust memory. These caps comfortably exceed any
# real key name, chat template, or metadata array.
_HDR_MAX_STRING = 64 * 1024 * 1024   # 64 MiB per string (chat templates are small).
_HDR_MAX_ARRAY = 1 << 24             # 16M elements per metadata array.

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


@lru_cache(maxsize=1)
def registry_conflicts() -> dict[str, tuple[str, ...]]:
    """Find aliases mapped to more than one file in models.json.

    The return value maps a lower-case alias to the conflicting file names.
    Two files sharing one alias make `-m name` ambiguous at load time, so the
    model list should warn before the user tries to start either one.
    """
    if not REGISTRY_FILE.is_file():
        return {}
    try:
        raw = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    by_alias: dict[str, set[str]] = {}
    for alias, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        filename = str(entry.get("file") or "").strip()
        if not filename:
            continue
        by_alias.setdefault(alias.lower(), set()).add(filename.lower())
    return {
        alias: tuple(sorted(files))
        for alias, files in by_alias.items()
        if len(files) > 1
    }


def stale_aliases(directory: Path | str | None = None) -> dict[str, str]:
    """Aliases in models.json whose GGUF is nowhere under the model directory.

    Every GGUF below the root counts, including files in score subfolders;
    only a file that has vanished entirely leaves a dead alias. Returns
    ``{lower alias: filename}`` for the dead entries.
    """
    from .bootstrap import default_model_dir

    _, by_alias = _registry()
    if not by_alias:
        return {}
    root = Path(directory) if directory is not None else default_model_dir()
    present = (
        {path.name.lower() for path in root.rglob("*.gguf") if path.is_file()}
        if root.is_dir() else set()
    )
    return {
        alias: filename for alias, filename in by_alias.items()
        if filename.lower() not in present
    }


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
    # Path relative to the scanned model root, in POSIX form. Empty for
    # ModelInfo built by hand (e.g. in tests) instead of via scan_models().
    relative: str = ""
    chat_template: str = ""
    kv_heads: int = 0
    head_dim: int = 0
    # Hybrid models (e.g. qwen35) keep a KV cache only on every Nth layer;
    # the rest use linear/SSM attention with a fixed-size state. Full-attention
    # models report an interval of 1. Used to size the KV cache correctly.
    full_attention_interval: int = 1
    header_ok: bool = True
    being_written: bool = False
    issues: tuple[str, ...] = ()

    @property
    def healthy(self) -> bool:
        """Header is readable and the file has stopped changing."""
        return self.header_ok and not self.being_written

    @property
    def size_gb(self) -> float:
        return self.size / (1024 ** 3)

    @property
    def id(self) -> str:
        """Name clients use in the OpenAI `model` field."""
        return self.alias or self.path.stem

    @property
    def usable(self) -> bool:
        """True unless a parameter floor (MIN_PARAMS_B > 0) rejects it.

        Unknown parameter counts are never rejected; with the default floor of
        zero every GGUF is usable regardless of size.
        """
        return self.params_b <= 0 or self.params_b >= MIN_PARAMS_B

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
    fields["kv_heads"] = value(prefix + "attention.head_count_kv")
    fields["head_dim"] = value(prefix + "attention.key_length")
    fields["full_attention_interval"] = value(prefix + "full_attention_interval")
    fields["multimodal"] = any(
        key.startswith("clip.") or key.startswith("vision.") for key in reader.fields
    )
    fields["chat_template"] = text("tokenizer.chat_template")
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
    "tokenizer.chat_template",
)


def _read_header(path: Path) -> dict[str, Any]:
    """Fast header parse: read only the handful of keys the engine needs.

    Reading the full KV block is slow because GGUF stores the tokenizer as a
    large string array. We stop once the architecture and shape keys are known.
    """
    with path.open("rb") as handle:
        raw = handle.read(24)
        if len(raw) < 8:
            raise ValueError(f"不是有效的 GGUF 文件：{path.name}")
        magic, version = struct.unpack("<2I", raw[:8])
        if magic != GGUF_MAGIC:
            raise ValueError(f"不是有效的 GGUF 文件：{path.name}")
        # GGUF v3 stores tensor/KV counts as uint64; v2 used uint32.
        counts_fmt = "<2Q" if version >= 3 else "<2I"
        _tensors, kv_count = struct.unpack(counts_fmt, raw[8:8 + struct.calcsize(counts_fmt)])
        if kv_count > _HDR_MAX_ARRAY:
            raise ValueError("GGUF KV 数量超出合理上限")

        def _read_u64() -> int:
            raw8 = handle.read(8)
            if len(raw8) < 8:
                raise ValueError("GGUF 头部数据被截断")
            return struct.unpack("<Q", raw8)[0]

        def _bounded_length(value: int) -> int:
            if value > _HDR_MAX_STRING:
                raise ValueError("GGUF 字符串长度超出合理上限")
            return value

        def read_str() -> str:
            length = _bounded_length(_read_u64())
            data = handle.read(length)
            if len(data) < length:
                raise ValueError("GGUF 字符串数据被截断")
            return data.decode("utf-8", "replace")

        def skip_value(vtype: int) -> None:
            """Advance past a value without materializing it."""
            if vtype == _VT["string"]:
                handle.seek(_bounded_length(_read_u64()), 1)
            elif vtype == _VT["array"]:
                head = handle.read(12)
                if len(head) < 12:
                    raise ValueError("GGUF 数组头被截断")
                etype, count = struct.unpack("<IQ", head)
                if count > _HDR_MAX_ARRAY:
                    raise ValueError("GGUF 数组长度超出合理上限")
                if etype == _VT["string"]:
                    for _ in range(count):
                        handle.seek(_bounded_length(_read_u64()), 1)
                else:
                    handle.seek(count * struct.calcsize(_SCALAR_FMT[etype]), 1)
            else:
                handle.seek(struct.calcsize(_SCALAR_FMT[vtype]), 1)

        def read_value(vtype: int) -> Any:
            if vtype == _VT["string"]:
                return read_str()
            if vtype == _VT["array"]:
                head = handle.read(12)
                if len(head) < 12:
                    raise ValueError("GGUF 数组头被截断")
                etype, count = struct.unpack("<IQ", head)
                if count > _HDR_MAX_ARRAY:
                    raise ValueError("GGUF 数组长度超出合理上限")
                if etype == _VT["string"] or count > 16:
                    if etype != _VT["string"]:
                        handle.seek(count * struct.calcsize(_SCALAR_FMT[etype]), 1)
                    return []
                fmt = _SCALAR_FMT[etype]
                size = struct.calcsize(fmt)
                out = []
                for _ in range(count):
                    part = handle.read(size)
                    if len(part) < size:
                        raise ValueError("GGUF 数组数据被截断")
                    out.append(struct.unpack(fmt, part)[0])
                return out
            fmt = _SCALAR_FMT[vtype]
            size = struct.calcsize(fmt)
            part = handle.read(size)
            if len(part) < size:
                raise ValueError("GGUF 标量数据被截断")
            return struct.unpack(fmt, part)[0]

        meta: dict[str, Any] = {}
        arch = ""
        for _ in range(kv_count):
            key = read_str()
            vtype = struct.unpack("<I", handle.read(4))[0]
            # Shape keys share the architecture prefix; grab them too.
            wanted = key in _WANTED or key.startswith("llama.") or key.startswith("qwen")
            if key.endswith((".block_count", ".embedding_length",
                             ".context_length", ".head_count_kv", ".key_length",
                             ".value_length", ".full_attention_interval")) or "clip." in key:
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
        "kv_heads": meta.get(prefix + "attention.head_count_kv", 0),
        "head_dim": meta.get(
            prefix + "attention.key_length", meta.get(prefix + "attention.value_length", 0)
        ),
        # qwen35: only every Nth layer is full attention; the rest use SSM.
        # Absent on ordinary transformer architectures -> interval 1.
        "full_attention_interval": meta.get(prefix + "full_attention_interval", 1),
        "multimodal": any(k.startswith(("clip.", "vision.")) for k in meta),
        "chat_template": str(meta.get("tokenizer.chat_template") or ""),
    }


def _estimate_params(info: ModelInfo) -> float:
    """Rough parameter count in billions from the embedding dimension."""
    if info.embedding and info.layers:
        # Transformer params scale roughly with layers * embed^2 * 12.
        return round(info.layers * (info.embedding ** 2) * 12 / 1e9, 1)
    return 0.0


@lru_cache(maxsize=256)
def _cached_meta(path_text: str, mtime_ns: int, size: int) -> dict[str, Any]:
    """Parse a GGUF header once per file version; the key changes on edit."""
    path = Path(path_text)
    # The lightweight header parse is enough and avoids loading the tokenizer.
    # Fall back to GGUFReader only if the fast path cannot read the file.
    try:
        meta = _read_header(path)
        if not meta.get("architecture"):
            raise ValueError("architecture not found in header")
    except Exception:
        try:
            meta = _read_with_gguf(path)
        except Exception as exc:
            # Keep the failure reason so the model list can show it in red.
            meta = {
                "architecture": "unknown",
                "name": path.stem,
                "_header_error": f"GGUF 文件头无法读取：{exc}" if str(exc) else "GGUF 文件头不完整",
            }
    return meta


def inspect_model(path: Path) -> ModelInfo:
    """Build a ModelInfo for one GGUF file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    stat = path.stat()
    meta = _cached_meta(str(path), stat.st_mtime_ns, stat.st_size)
    ftype = int(meta.get("file_type") or -1)
    info = ModelInfo(
        path=path,
        name=str(meta.get("name") or path.stem),
        architecture=str(meta.get("architecture") or "unknown"),
        family=_family_of(str(meta.get("architecture") or "")),
        file_type=ftype,
        quantization=_FILE_TYPES.get(ftype, f"type{ftype}"),
        size=stat.st_size,
        layers=int(meta.get("layers") or 0),
        embedding=int(meta.get("embedding") or 0),
        context=int(meta.get("context") or 0),
        multimodal=bool(meta.get("multimodal")),
        alias=alias_for_file(path.name),
        chat_template=str(meta.get("chat_template") or ""),
        kv_heads=int(meta.get("kv_heads") or 0),
        head_dim=int(meta.get("head_dim") or 0),
        full_attention_interval=max(1, int(meta.get("full_attention_interval") or 1)),
        header_ok=not bool(meta.get("_header_error")),
        issues=(str(meta["_header_error"]),) if meta.get("_header_error") else (),
    )
    info.params_b = _estimate_params(info)
    return info


def file_changed(before: os.stat_result, after: os.stat_result) -> bool:
    """Compare size and modification time to spot a file still being written."""
    return (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)


def scan_models(directory: Path | str | None = None) -> list[ModelInfo]:
    """List every GGUF under the model directory, root-level files first.

    Subfolders (score buckets, archived runs) are searched recursively so all
    models in E:/本地模型 are usable. Root-level models are listed first, then
    everything else ordered by file size; equal sizes fall back to the relative
    path so the order is stable. Health problems are attached to each ModelInfo
    instead of silently dropping the file, so the list command can show them
    in red.
    """
    from .bootstrap import default_model_dir

    root = Path(directory) if directory is not None else default_model_dir()
    if not root.is_dir():
        return []
    root_resolved = root.resolve()
    paths = [
        path for path in root.rglob("*.gguf")
        if path.is_file()
        and not path.name.endswith(".tmp")
        # Ignore editor/checkpoint folders such as .ipynb_checkpoints.
        and not any(part.startswith(".") for part in path.relative_to(root).parts[:-1])
    ]
    stats: dict[Path, os.stat_result] = {}
    for path in paths:
        try:
            stats[path] = path.stat()
        except OSError:
            continue
    # Only files touched recently need a second look. Stable files add no delay.
    recent = [path for path, stat in stats.items() if time.time() - stat.st_mtime < 30]
    changing: set[Path] = set()
    if recent:
        time.sleep(0.2)
        for path in recent:
            try:
                if file_changed(stats[path], path.stat()):
                    changing.add(path)
            except OSError:
                changing.add(path)
    conflicts = registry_conflicts()
    models: list[ModelInfo] = []
    for path, stat in stats.items():
        try:
            model = inspect_model(path)
        except (ValueError, OSError, struct.error) as exc:
            model = ModelInfo(
                path=path,
                name=path.stem,
                header_ok=False,
                issues=(f"GGUF 文件头无法读取：{exc}",),
                size=stat.st_size,
            )
        issues = list(model.issues)
        if path in changing:
            model.being_written = True
            issues.append("文件仍在写入中")
        clash = conflicts.get(model.id.lower())
        if clash:
            issues.append("别名同时被以下文件使用：" + ", ".join(name for name in clash if name != path.name.lower()))
        model.issues = tuple(issues)
        model.relative = path.relative_to(root).as_posix()
        models.append(model)
    return sorted(
        models,
        key=lambda item: (
            0 if item.path.parent.resolve() == root_resolved else 1,
            item.size,
            item.relative.lower(),
        ),
    )
