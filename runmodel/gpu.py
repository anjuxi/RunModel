"""Read-only AMD GPU detection through the system OpenCL runtime.

RunModel does not depend on PyAMDC: it queries OpenCL directly with ctypes
(see opencl.py), independent of any sibling package. If the OpenCL runtime
is unavailable the engine still runs on CPU; detection simply degrades.
"""

from dataclasses import dataclass

from .console import red


@dataclass
class GpuReport:
    available: bool
    devices: list[str]
    device_name: str = ""
    compute_units: int = 0
    global_memory_gb: float = 0.0
    unified: bool = False
    note: str = ""

    def summary(self) -> str:
        if not self.available or not self.devices:
            return f"AMD 显卡：不可用（{self.note or '未检测到设备'}）！"
        head = self.devices[0]
        detail = ""
        if self.compute_units:
            detail += f"，{self.compute_units} CU"
        if self.global_memory_gb:
            detail += f"，{self.global_memory_gb:.1f} GB"
        return f"AMD 显卡：{red(head)}{detail}{'（统一内存）' if self.unified else ''}！"


def detect() -> GpuReport:
    """Query AMD devices through the OpenCL runtime without creating a Context."""
    try:
        from . import opencl
    except Exception as exc:
        return GpuReport(available=False, devices=[], note=f"OpenCL 运行时不可用：{exc}")

    try:
        opencl.ensure_runtime()
    except Exception as exc:
        return GpuReport(available=False, devices=[], note=f"OpenCL 运行时不可用：{exc}")

    try:
        pairs = opencl.list_devices()
    except Exception as exc:
        return GpuReport(available=False, devices=[], note=f"设备枚举失败：{exc}")

    devices = [name for _platform, name in pairs]
    if not devices:
        return GpuReport(available=True, devices=[], note="未检测到 AMD 平台")

    report = GpuReport(available=True, devices=devices)
    try:
        info = opencl.device_info(0)
        report.device_name = info.name
        report.compute_units = info.compute_units
        report.global_memory_gb = info.global_memory / (1024 ** 3) if info.global_memory else 0.0
        report.unified = info.unified_memory
    except Exception as exc:
        report.note = f"设备信息不可用：{exc}"
    return report


def available_physical_gb() -> float:
    """Report available physical memory in GiB, or 0 when unavailable."""
    import ctypes
    import os

    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.ullAvailPhys / (1024 ** 3)
        except Exception:
            return 0.0
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return pages * size / (1024 ** 3)
    except (AttributeError, OSError, ValueError):
        return 0.0


def detect_backend(binary: str) -> str:
    """Report the GPU backend by the presence of llama.cpp backend DLLs.

    Every build accepts -ngl in --help, even CPU-only ones, so reading the
    help text gives false positives. Backend DLLs next to the executable are
    the reliable signal: a Vulkan build ships ggml-vulkan.dll, a HIP build
    ships ggml-hip.dll. Without either, offload is unavailable and passing
    -ngl would make a CPU-only server hang on startup.
    """
    from pathlib import Path

    folder = Path(binary).parent
    dlls = {p.name.lower() for p in folder.glob("*.dll")}
    if any(name.startswith("ggml-vulkan") or "vulkan" in name for name in dlls):
        return "vulkan"
    if any(name.startswith("ggml-hip") or "hipblas" in name or "rocblas" in name for name in dlls):
        return "hip"
    if any(name.startswith("ggml-cuda") or "cublas" in name for name in dlls):
        return "cuda"
    return "cpu"
