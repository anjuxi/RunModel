"""Estimate the memory needed to load a GGUF model.

The numbers are deliberately conservative: the model file is the weight size,
KV cache comes from the architecture metadata, and a fixed buffer covers the
compute/output allocations llama.cpp makes at startup.
"""

import argparse
import math
from dataclasses import dataclass

from .console import bold, cyan, dim, green, pad, red, yellow, ChineseArgumentParser
from .discovery import ModelInfo
from .gpu import GpuReport, available_physical_gb, detect
from .presets import Preset, kv_fallback_types, suggest

_GIB = 1024 ** 3
# Fixed runtime buffers held by llama-server over the weights: compute graph,
# output/logits, and per-slot bookkeeping. Measured as process private bytes
# minus weights minus KV on the 680M Vulkan build: 8192/q4_0 used 3.85 GiB
# for a 2.52 GiB model (overhead 1.26 GiB), so the old 0.16 GiB figure
# understated real usage by ~1 GiB and let the auto mode pick configs that
# actually exceeded free RAM.
_V_COMPUTE_GIB = 1.25
# llama.cpp's KV buffers come out ~25% larger than the formula below reports
# (alignment + per-slot padding): 262144/q4_0 measured 6.54 GiB total against
# 4.78 GiB predicted with weight + compute only.
_V_KV_SAFETY = 1.25
# Keep part of the reported capacity free: shared memory is never fully usable.
_V_SAFETY = 0.9
# Bytes per KV cache element, measured from llama.cpp's "KV buffer size" on
# this Vulkan build. Quantized types carry a 16-byte block header per 32/256
# elements, so they are 1.0625 and 0.5625 B/element, NOT 1.125 / 0.625.
_KV_BYTES_PER_ELEMENT = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}
# 上下文档位：最宽在前，每一档只比上一档小 1/2^n（对齐 256）。旧的折半序列
# （131072、65536 …）一档就丢掉一半上下文，降级太粗；用户先要求折 1/4、再折
# 1/8，最后要求细粒度可调：启动时输入 n 即「每档折 1/2^n」，默认 n=6 也就是
# 1/64——档位多也不怕。n=1 退回折半，n 越大档越密。对齐 256 是为了让 -c 值
# 保持规整。qwen35 这类混合注意力模型原生窗口有 262144，所以梯子必须一直伸
# 到那么大，建议才不会停在 32768。
_V_CONTEXT_ALIGN = 256
_V_DEFAULT_SPLIT = 64
_V_SPLIT_RANGE = (1, 10)  # n 的合法范围：n=10 时单是上下文档就有几千档


def context_rungs(maximum: int, minimum: int = 1024, split: int = _V_DEFAULT_SPLIT) -> tuple[int, ...]:
    """Descending context rungs; each rung is 1/split smaller than the one above."""
    split = max(2, int(split))
    ratio = (split - 1) / split
    if maximum < minimum:
        return (maximum,)
    values = [maximum]
    value = maximum
    while value > minimum:
        value = (int(value * ratio) // _V_CONTEXT_ALIGN) * _V_CONTEXT_ALIGN
        if value < minimum:
            break
        values.append(value)
    if values[-1] != minimum:
        values.append(minimum)
    return tuple(values)


@dataclass(frozen=True)
class MemoryEstimate:
    """One model's predicted footprint and the verdict for the current budget."""

    info: ModelInfo
    context: int
    kv_type: str
    weight_gib: float
    kv_gib: float
    compute_gib: float
    budget_gib: float

    @property
    def total_gib(self) -> float:
        return self.weight_gib + self.kv_gib + self.compute_gib

    @property
    def fits(self) -> bool:
        return self.total_gib <= self.budget_gib

    def as_dict(self) -> dict:
        """Compact view for scripts that want the numbers without parsing text."""
        return {
            "model": self.info.id,
            "file": self.info.path.name,
            "context": self.context,
            "kv": self.kv_type,
            "weight_gib": round(self.weight_gib, 2),
            "kv_gib": round(self.kv_gib, 2),
            "compute_gib": round(self.compute_gib, 2),
            "total_gib": round(self.total_gib, 2),
            "budget_gib": round(self.budget_gib, 2),
            "fits": self.fits,
        }


def kv_bytes(info: ModelInfo, context: int, kv_type: str) -> float:
    """KV cache size in bytes for one sequence of `context` tokens.

    Hybrid architectures (qwen35 and friends) interleave full attention with
    linear/SSM layers. Only every ``full_attention_interval``-th layer owns a
    KV cache; the SSM state is a fixed-size buffer and does not grow with the
    context. Using ``block_count`` for those models overstates KV by the
    interval factor (4x for qwen35), which makes `estimate`, `list`,
    `suggest_fit` and the /health snapshot reject configurations that fit.
    """
    heads = info.kv_heads or 8
    head_dim = info.head_dim or 128
    interval = max(1, int(getattr(info, "full_attention_interval", 1) or 1))
    layers = math.ceil((info.layers or 32) / interval)
    width = _KV_BYTES_PER_ELEMENT.get((kv_type or "f16").lower(), 2.0)
    # Two caches (K and V), each: layers * tokens * heads * head_dim * width.
    return 2 * layers * max(1, context) * max(1, heads) * max(1, head_dim) * width


def memory_budget(gpu: GpuReport | None = None, device: str = "auto") -> tuple[float, str]:
    """Return (usable GiB, explanation) for the requested device."""
    mode = (device or "auto").lower()
    if mode not in ("auto", "cpu", "gpu"):
        raise ValueError(f"不支持的设备 '{device}'，只能选 auto、cpu 或 gpu。")
    available = available_physical_gb()
    if mode == "cpu":
        if available <= 0:
            return 0.0, "无法获取物理内存容量"
        return available * _V_SAFETY, f"可用物理内存 {available:.2f} GB"
    report = gpu or detect()
    if not report.available or not report.global_memory_gb:
        if available <= 0:
            return 0.0, "未报告 GPU 容量，且无法获取物理内存"
        return available * _V_SAFETY, "未报告 GPU 容量，改用物理内存估算"
    gpu_limit = report.global_memory_gb
    if report.unified and available > 0:
        # An APU's GPU memory is carved out of system RAM. OpenCL reports the
        # OpenCL window, while Vulkan can address more of the shared pool.
        return available * _V_SAFETY, (
            f"统一内存 GPU，可用物理内存 {available:.2f} GB "
            f"（OpenCL 可见窗口 {gpu_limit:.2f} GB）"
        )
    if available > 0:
        limit = min(gpu_limit, available)
        return limit * _V_SAFETY, (
            f"GPU 报告 {gpu_limit:.2f} GB，可用物理内存 {available:.2f} GB"
        )
    return gpu_limit * _V_SAFETY, f"GPU 报告 {gpu_limit:.2f} GB"


def estimate(
    info: ModelInfo,
    context: int | None = None,
    kv_type: str = "f16",
    budget_gib: float = 0.0,
) -> MemoryEstimate:
    """Estimate weight+KV+buffer for one model at a given context width."""
    preset: Preset = suggest(info)
    width = (kv_type or "f16").lower()
    if width not in _KV_BYTES_PER_ELEMENT:
        raise ValueError(f"Unsupported KV type '{kv_type}'. Choose f16, q8_0, or q4_0.")
    tokens = int(context or preset.context)
    return MemoryEstimate(
        info=info,
        context=tokens,
        kv_type=width,
        weight_gib=info.size / _GIB,
        kv_gib=kv_bytes(info, tokens, width) * _V_KV_SAFETY / _GIB,
        compute_gib=_V_COMPUTE_GIB,
        budget_gib=budget_gib,
    )


def suggest_fit(
    info: ModelInfo,
    budget_gib: float,
    context: int | None = None,
    kv_type: str = "f16",
    split: int = _V_DEFAULT_SPLIT,
) -> tuple[int, str] | None:
    """Find the widest context/KV pair that fits, preferring larger context."""
    preset = suggest(info)
    native = int(context or preset.context)
    widths = [kv_type] + [item for item in kv_fallback_types(info.quantization) if item != kv_type]
    for tokens in context_rungs(262144, split=split):
        if tokens > native:
            continue
        for width in widths:
            if estimate(info, tokens, width, budget_gib).fits:
                return tokens, width
    return None


def _fmt(gib: float) -> str:
    return f"{gib:.2f} GB"


def render(
    estimates: list[MemoryEstimate],
    report: GpuReport | None,
    device: str,
    budget_note: str,
) -> None:
    """Print a compact table plus per-model advice."""
    if report is not None:
        print(bold(cyan(report.summary())))
    print(dim(f"显存预算：{_fmt(estimates[0].budget_gib)}（{budget_note}）；设备 {device}。"))
    header = (
        f"{'#':>3}  {pad('名称', 20)} {pad('权重', 9, 'right')} {pad('KV缓存', 9, 'right')} "
        f"{pad('计算缓冲', 9, 'right')} {pad('合计', 9, 'right')} {pad('可运行', 6, 'right')}"
    )
    print(bold(header))
    for index, item in enumerate(estimates, 1):
        verdict = green("是") if item.fits else red("否")
        print(
            f"{yellow(f'{index:>3}')}  {bold(f'{item.info.id:<20}')} "
            f"{dim(f'{_fmt(item.weight_gib):>9}')} "
            f"{cyan(f'{_fmt(item.kv_gib):>9}')} "
            f"{dim(f'{_fmt(item.compute_gib):>9}')} "
            f"{bold(f'{_fmt(item.total_gib):>9}')} {verdict:>6}"
        )
    print()
    for item in estimates:
        if item.fits:
            continue
        fit = suggest_fit(item.info, item.budget_gib, item.context, item.kv_type)
        if fit is None:
            if item.info.size / _GIB > item.budget_gib:
                advice = "仅模型权重就超出预算；试试 --device cpu"
            else:
                advice = "减小 --context 或改用 --device cpu"
        else:
            context, width = fit
            advice = f"可试 --context {context} --kv {width} 或 --device cpu"
        print(
            f"{yellow(item.info.id)}：需要 {_fmt(item.total_gib)}，"
            f"预算 {_fmt(item.budget_gib)}；{advice}。"
        )
    print(bold(green(f"✅ 已估算 {len(estimates)} 个模型。")))


def run(argv: list[str] | None = None) -> int:
    """CLI entry point for `python main.py estimate [MODEL] [options]`."""
    parser = ChineseArgumentParser(
        prog="main.py estimate",
        description="估算模型显存占用：权重 + KV 缓存 + 计算缓冲。",
    )
    parser.add_argument("model", nargs="?", help="模型名、文件名或序号；省略则估算全部")
    parser.add_argument("--context", type=int, help="KV 上下文长度；默认取模型预设")
    parser.add_argument("--kv", default="f16", choices=("f16", "q8_0", "q4_0"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "gpu"))
    args = parser.parse_args(argv)

    from .engine import Engine

    engine = Engine()
    report: GpuReport | None = None
    try:
        if args.model:
            try:
                models = [engine.find_model(args.model)]
            except (ValueError, FileNotFoundError, IndexError) as exc:
                print(red(f"{exc}"))
                return 2
        else:
            models = engine.models()
        if not models:
            print(red("没有找到 GGUF 模型，无法估算。"))
            return 1
        mode = (args.device or "auto").lower()
        if mode != "cpu":
            try:
                report = detect()
            except Exception as exc:
                report = GpuReport(available=False, devices=[], note=str(exc))
        budget, note = memory_budget(report, args.device)
        if budget <= 0:
            print(red(f"无法估算显存预算：{note}。"))
            return 1
        items = [estimate(item, args.context, args.kv, budget) for item in models]
        render(items, report, args.device, note)
        return 0
    finally:
        engine.close()
