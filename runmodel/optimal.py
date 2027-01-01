"""按模型与本机硬件自动挑选最优运行模式，装不下时逐级降级。

用户不再指定 --device / --context / --kv。加载每个模型时先看它的架构
（原生窗口、混合注意力的 KV 层数、KV 头数、量化位宽）和当前 GPU/CPU
预算，挑出"上下文尽量大、KV 精度尽量高、优先 GPU"的最优点；真正启动时
若 Vulkan 仍报显存不足，就沿候选链一档档往下降，直到能跑起来为止。
"""

from dataclasses import dataclass, replace
import time

from .discovery import ModelInfo
from .estimate import _V_DEFAULT_SPLIT, context_rungs, estimate
from .gpu import available_physical_gb
from .presets import Preset, suggest

# 与 estimate.memory_budget 一致：共享显存永远不能全额使用。
_V_SAFETY = 0.9
# 给系统留出的余量按「当前空闲物理内存」动态计算，而不是写死一个 GiB 数：
# 关掉其他软件、空闲内存变多时，余量与预算一起变大；空闲内存变少时一起收窄。
# APU 上 Vulkan 的大块分配会把 Windows 待机页压进内存压缩，一旦权重/KV 页被
# 卷入压缩，解码会从 ~15 tok/s 掉到 1~2 tok/s 且卸载后不立刻恢复，所以始终
# 保留空闲内存的 30%（并设一个最小绝对余量），避免把机器推到压缩临界点。
_V_HEADROOM_RATIO = 0.30
_V_MIN_HEADROOM = 1.5
# 空闲物理内存取几次采样的最大值：刚卸载服务的那一瞬间读数可能还没回落。
_V_FREE_SAMPLES = 3
_V_FREE_SAMPLE_GAP = 0.02
# 有内存数据但连最省档都放不下时用的哨兵预算（区别于"探测失效"的 0）。
_V_TINY_BUDGET = 0.01
# KV 精度由高到低，排序时精度的损失比上下文减半更靠后考虑。
_V_WIDTHS = ("f16", "q8_0", "q4_0")


@dataclass(frozen=True)
class Candidate:
    """One runnable configuration on the automatic ladder."""

    preset: Preset
    device: str  # "auto" = GPU 优先（有 GPU 构建时）；"cpu" = 只用 CPU 构建
    label: str   # 中文说明，用于加载行与降级提示
    probe: bool = False  # 预算探测失效时的实测档，不受预算上限跳过


@dataclass(frozen=True)
class ModeChoice:
    candidate: Candidate
    gpu_budget_gib: float
    cpu_budget_gib: float

    @property
    def label(self) -> str:
        return self.candidate.label


@dataclass(frozen=True)
class LadderRung:
    """One configuration on the full ladder, with its fit verdict."""

    candidate: Candidate
    need_gib: float
    budget_gib: float
    fits: bool
    in_chain: bool = False


def dynamic_headroom(available: float) -> float:
    """OS headroom in GiB, derived from the currently free physical memory."""
    if available <= 0:
        return 0.0
    return max(_V_MIN_HEADROOM, available * _V_HEADROOM_RATIO)


def _usable(available: float) -> float:
    """Usable GiB after the safety share and a headroom that scales with free RAM."""
    if available <= 0:
        return 0.0
    return min(available * _V_SAFETY, max(0.0, available - dynamic_headroom(available)))


def _free_gib() -> float:
    """Available physical memory in GiB, best of a few quick samples.

    刚关掉一个服务或切换模型的那一瞬间读数可能还没回落；取最大值，避免
    一次瞬时低谷把预算压塌，也避免据此作出错误的"内存很紧"结论。
    """
    best = 0.0
    for index in range(_V_FREE_SAMPLES):
        best = max(best, available_physical_gb())
        if index + 1 < _V_FREE_SAMPLES:
            time.sleep(_V_FREE_SAMPLE_GAP)
    return max(0.0, best)


def resource_snapshot() -> tuple[float, float, float, float]:
    """(free_gib, headroom_gib, gpu_budget, cpu_budget) at this instant.

    One sampling pass, so the printed explanation and the budgets used for
    the ladder always describe the very same machine state.
    """
    free = _free_gib()
    usable = _usable(free)
    if usable <= 0 and free > 0:
        usable = _V_TINY_BUDGET
    return free, dynamic_headroom(free), usable, usable


def budgets() -> tuple[float, float]:
    """Return (GPU, CPU) usable GiB, computed from current free RAM only.

    可用资源是动态的：关掉其他软件空闲内存变多，预算就自动变大；反过来内存
    被占满时预算自动收窄。OpenCL 报告的显存窗口是硬件固定值，只作为信息展示，
    不再拿来卡 GPU 预算——APU 上 Vulkan 能寻址的共享池比它大，真正装不下时
    启动会报 OOM 并沿候选链逐档降级。余量按空闲内存比例动态留，避免压到内存
    压缩临界点（退化的 GPU 只有 1~2 tok/s，重启才恢复）。
    """
    _, _, gpu, cpu = resource_snapshot()
    return gpu, cpu


def context_choices(info: ModelInfo, split: int = _V_DEFAULT_SPLIT) -> list[int]:
    """Widest-first context rungs, including the model's exact native window."""
    native = int(info.context or 0)
    rungs = context_rungs(262144, split=split)
    choices = set(rungs)
    if 0 < native <= max(rungs):
        choices.add(native)
    return sorted((c for c in choices if native <= 0 or c <= native), reverse=True)


def legal_widths(info: ModelInfo) -> list[str]:
    """All three KV types (f16, q8_0, q4_0) for every model.

    KV 精度不再受模型自身量化位宽约束：量化 KV 的精度损失是用户用上下文
    长度换来的自觉选择，由预算梯子决定，而不是由权重位宽决定。
    """
    return list(_V_WIDTHS)


def _make(info: ModelInfo, base: Preset, context: int, width: str, device: str, probe: bool = False) -> Candidate:
    preset = replace(
        base,
        context=context,
        kv_type=width,
        n_gpu_layers=0 if device == "cpu" else -1,
    )
    where = "CPU" if device == "cpu" else "GPU"
    return Candidate(preset, device, f"{where}，上下文 {context}，KV {width}", probe)


def _fits(info: ModelInfo, context: int, width: str, budget: float) -> bool:
    return budget > 0 and estimate(info, context, width, budget).fits


def candidate_chain(
    info: ModelInfo,
    gpu_budget: float,
    cpu_budget: float,
    *,
    limit: int | None = None,
    think: bool = False,
    split: int = _V_DEFAULT_SPLIT,
) -> list[Candidate]:
    """Ordered from best to cheapest, keeping every configuration that fits.

    GPU 档位优先，CPU 档位紧随其后（系统内存通常比 Vulkan 窗口大，把长上下文
    还回来）；预算内的档位**全部**进入尝试链，不抽样、不按固定数量截断。同一
    设备内先按上下文降序、再按 KV 精度降序，与 `estimate.suggest_fit` 的取向
    一致，用户问过的"最大上下文下最高 KV 精度"就是这么算出来的。真正启动时
    `Engine._start_auto` 仍会用实测 OOM 收紧 ceiling 跳过明显放不下的档，所以
    长链不会变成几十次无谓重启。`limit` 只作为可选的安全阀，默认不限制。
    """
    base = suggest(info)
    if think:
        base = replace(base, reason_off=False)
    contexts = context_choices(info, split=split)
    widths = legal_widths(info)
    per_device: list[list[Candidate]] = []
    for device, budget in (("auto", gpu_budget), ("cpu", cpu_budget)):
        found: list[Candidate] = []
        if budget > 0:
            for context in contexts:
                for width in widths:
                    if _fits(info, context, width, budget):
                        found.append(_make(info, base, context, width, device))
        per_device.append(found)

    def sample_ends(items: list[Candidate], head: int, tail: int) -> list[Candidate]:
        """保住最优附近的精细档位，再等间隔取样直到最省档位。

        只在预算探测失效、要靠真实启动决定降到第几档时使用：那时没有
        "预算内档位"可依据，全梯度实测会长到几十次重启，必须限长。预算有效
        时走的是下面的全量链，不经过这里。
        """
        if len(items) <= head + tail:
            return items
        rest = items[head:]
        if tail <= 1:
            picked = [rest[-1]]
        else:
            step = (len(rest) - 1) / (tail - 1)
            picked = [rest[int(round(i * step))] for i in range(tail)]
        return items[:head] + picked

    # 预算内的档位全部纳入尝试链：GPU 优先，随后 CPU 全量兜底。之前按
    # head/tail 抽样 + 14 档截断会让预算内的档位本次根本不被尝试；真正限制
    # 重启次数的是 Engine._start_auto 里的
    # ceiling（一次实测 OOM 后按 need*0.9 收紧，跳过比它大的档）。
    chain = list(per_device[0])
    seen = {(c.device, c.preset.context, c.preset.kv_type) for c in chain}
    for item in per_device[1]:
        key = (item.device, item.preset.context, item.preset.kv_type)
        if key not in seen:
            seen.add(key)
            chain.append(item)
    if not chain:
        if gpu_budget > 0 or cpu_budget > 0:
            # 预算有效但连最省档都装不下（机器本身内存已经很紧）。这时绝不能
            # 再从最大上下文试起：Vulkan 共享内存不会报 OOM，只会把系统压进
            # 内存压缩，解码掉到 1~2 tok/s。先走最省的 CPU 档——它不占 Vulkan
            # 缓冲，是内存吃紧时唯一不退化的一档；再留个最小 GPU 档兜底。
            cheapest_cpu = _make(info, base, contexts[-1], widths[-1], "cpu", True)
            cheapest_gpu = _make(info, base, contexts[-1], widths[-1], "auto", True)
            chain = [cheapest_cpu, cheapest_gpu]
        else:
            # 预算探测失效时不要塌缩成单档：按完整梯度构造实测链，GPU 优先，
            # 从最大上下文与最高 KV 一路降到最省档，由真实启动决定降到第几档。
            combos = [(c, w) for c in contexts for w in widths]
            gpu_probe = [_make(info, base, c, w, "auto", True) for c, w in combos]
            cpu_probe = [_make(info, base, c, w, "cpu", True) for c, w in combos]
            chain = sample_ends(gpu_probe, 4, 4) + sample_ends(cpu_probe, 2, 2)
    elif not per_device[1]:
        # CPU 预算探测失败或太紧：留一个最省档的 CPU 实测机会。系统内存可分页，
        # 估算最不准，不该仅凭数字就放弃比 GPU 窗口更大的内存池。
        chain.append(_make(info, base, contexts[-1], widths[-1], "cpu", True))
    return chain if limit is None else chain[:limit]


def ladder(
    info: ModelInfo,
    gpu_budget: float,
    cpu_budget: float,
    *,
    think: bool = False,
    chain: list[Candidate] | None = None,
    split: int = _V_DEFAULT_SPLIT,
) -> list[LadderRung]:
    """Every GPU/CPU × context × KV rung, best first, with fit and chain flags.

    `candidate_chain` filters out configurations that do not fit and keeps
    every survivor (startup retries are bounded by the measured ceiling in
    `Engine._start_auto`, not by sampling the chain). This full ladder is what
    lets the CLI show the user every rung that was skipped and why.
    """
    base = suggest(info)
    if think:
        base = replace(base, reason_off=False)
    contexts = context_choices(info, split=split)
    widths = legal_widths(info)
    chain_keys = {(c.device, c.preset.context, c.preset.kv_type) for c in (chain or [])}
    rungs: list[LadderRung] = []
    for device, budget in (("auto", gpu_budget), ("cpu", cpu_budget)):
        for context in contexts:
            for width in widths:
                est = estimate(info, context, width, budget)
                candidate = _make(info, base, context, width, device)
                key = (device, context, width)
                rungs.append(LadderRung(
                    candidate=candidate,
                    need_gib=est.total_gib,
                    budget_gib=budget,
                    fits=est.fits,
                    in_chain=key in chain_keys,
                ))
    return rungs


def choose_optimal(info: ModelInfo, split: int = _V_DEFAULT_SPLIT) -> ModeChoice:
    """Pick the best runnable mode for this model on this machine."""
    gpu, cpu = budgets()
    chain = candidate_chain(info, gpu, cpu, split=split)
    return ModeChoice(chain[0], gpu, cpu)


def chain_for(
    info: ModelInfo,
    gpu_budget: float | None = None,
    cpu_budget: float | None = None,
    *,
    think: bool = False,
    split: int = _V_DEFAULT_SPLIT,
) -> list[Candidate]:
    """Full ladder Engine should walk when the optimal mode fails to start."""
    if gpu_budget is None or cpu_budget is None:
        gpu_budget, cpu_budget = budgets()
    return candidate_chain(info, gpu_budget, cpu_budget, think=think, split=split)
