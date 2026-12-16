"""Read-only AMD GPU detection through PyAMDC.

The engine never reimplements hardware access. PyAMDC already knows how to
enumerate AMD devices, so we call it and report what it finds. If PyAMDC is
unavailable the engine still runs on CPU; detection simply degrades.
"""

from dataclasses import dataclass

from .bootstrap import ensure_siblings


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
            return f"AMD GPU: not available ({self.note or 'no device'})"
        head = self.devices[0]
        detail = ""
        if self.compute_units:
            detail += f", {self.compute_units} CU"
        if self.global_memory_gb:
            detail += f", {self.global_memory_gb:.1f} GB"
        return f"AMD GPU: {head}{detail}{' (unified)' if self.unified else ''}"


def detect() -> GpuReport:
    """Query AMD devices via PyAMDC without initializing a compute context."""
    try:
        ensure_siblings()
        from pyamdc import GpuContext
    except Exception as exc:
        return GpuReport(available=False, devices=[], note=f"PyAMDC unavailable: {exc}")

    try:
        pairs = GpuContext.list_devices()
    except Exception as exc:
        return GpuReport(available=False, devices=[], note=f"enumeration failed: {exc}")

    devices = [name for _platform, name in pairs]
    if not devices:
        return GpuReport(available=True, devices=[], note="no AMD platform found")

    report = GpuReport(available=True, devices=devices)
    try:
        gpu = GpuContext().init(0)
        info = gpu.info()
        report.device_name = info.device_name
        report.compute_units = info.compute_units
        report.global_memory_gb = info.global_memory / (1024 ** 3) if info.global_memory else 0.0
        report.unified = info.unified_memory
        gpu.release()
    except Exception as exc:
        report.note = f"device info unavailable: {exc}"
    return report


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
