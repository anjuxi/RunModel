"""Read-only OpenCL device queries via ctypes.

RunModel only needs the GPU name, compute-unit count, shared memory size and
whether memory is unified. It talks to the system OpenCL runtime directly
(``OpenCL.dll`` / ``libOpenCL.so``) instead of importing PyAMDC, so RunModel
has no dependency on that package; PyAMDAI is the only package that depends
on PyAMDC.

No compute context is created here: the queries use the platform and device
handles only, so detection never touches the GPU's memory window.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from dataclasses import dataclass

CL_SUCCESS = 0
CL_DEVICE_NOT_FOUND = -1
CL_DEVICE_TYPE_GPU = 1 << 2

CL_PLATFORM_NAME = 0x0902
CL_PLATFORM_VENDOR = 0x0903
CL_DEVICE_NAME = 0x102B
CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002
CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F
CL_DEVICE_HOST_UNIFIED_MEMORY = 0x1035


class OpenClError(RuntimeError):
    """The OpenCL runtime is missing, or a query call returned an error."""


@dataclass(frozen=True)
class DeviceInfo:
    """Read-only snapshot of one GPU device."""

    name: str
    compute_units: int = 0
    global_memory: int = 0
    unified_memory: bool = False


class _Api:
    """Bound OpenCL function pointers, kept alive alongside the library."""

    __slots__ = ("clGetPlatformIDs", "clGetPlatformInfo", "clGetDeviceIDs", "clGetDeviceInfo")

    def __init__(
        self,
        platform_ids,
        platform_info,
        device_ids,
        device_info,
    ) -> None:
        self.clGetPlatformIDs = platform_ids
        self.clGetPlatformInfo = platform_info
        self.clGetDeviceIDs = device_ids
        self.clGetDeviceInfo = device_info


_LOCK = threading.Lock()
_API: _Api | None = None


def _library_names() -> tuple[str, ...]:
    if os.name == "nt":
        return ("OpenCL.dll", "amdocl64.dll")
    if sys.platform == "darwin":
        return ("/System/Library/Frameworks/OpenCL.framework/OpenCL",)
    return ("libOpenCL.so.1", "libOpenCL.so")


def _bind(lib) -> _Api:
    vp = ctypes.c_void_p
    ci = ctypes.c_int32
    cu = ctypes.c_uint32
    cul = ctypes.c_uint64
    sz = ctypes.c_size_t

    wanted = (
        ("clGetPlatformIDs", ci, [cu, ctypes.POINTER(vp), ctypes.POINTER(cu)]),
        ("clGetPlatformInfo", ci, [vp, cu, sz, vp, ctypes.POINTER(sz)]),
        ("clGetDeviceIDs", ci, [vp, cul, cu, ctypes.POINTER(vp), ctypes.POINTER(cu)]),
        ("clGetDeviceInfo", ci, [vp, cu, sz, vp, ctypes.POINTER(sz)]),
    )
    bound = {}
    for name, restype, argtypes in wanted:
        handle = getattr(lib, name, None)
        if handle is None:
            raise OpenClError(f"the OpenCL runtime is missing required function {name}")
        handle.restype = restype
        handle.argtypes = argtypes
        bound[name] = handle
    return _Api(
        bound["clGetPlatformIDs"],
        bound["clGetPlatformInfo"],
        bound["clGetDeviceIDs"],
        bound["clGetDeviceInfo"],
    )


def ensure_runtime() -> _Api:
    """Load the OpenCL library once and return its bound functions."""
    global _API
    if _API is not None:
        return _API
    with _LOCK:
        if _API is not None:
            return _API
        problems: list[str] = []
        for name in _library_names():
            try:
                lib = ctypes.WinDLL(name) if os.name == "nt" else ctypes.CDLL(name)
            except OSError as exc:
                problems.append(f"{name} ({exc})")
                continue
            _API = _bind(lib)
            return _API
        raise OpenClError("failed to load the OpenCL runtime; tried: " + ", ".join(problems))


def _check(code: int, what: str) -> None:
    if code != CL_SUCCESS:
        raise OpenClError(f"{what} failed (code {code})")


def _query_string(query, handle: int, param: int) -> str:
    size = ctypes.c_size_t(0)
    _check(query(handle, param, 0, None, ctypes.byref(size)), "OpenCL property size query")
    if size.value <= 1:
        return ""
    buffer = ctypes.create_string_buffer(size.value)
    _check(query(handle, param, size.value, buffer, ctypes.byref(size)), "OpenCL property query")
    return buffer.raw[: size.value].rstrip(b"\x00").decode("utf-8", errors="replace")


def _query_uint(query, handle: int, param: int) -> int:
    value = ctypes.c_uint32(0)
    _check(query(handle, param, 4, ctypes.byref(value), None), "OpenCL device info query")
    return int(value.value)


def _query_ulong(query, handle: int, param: int) -> int:
    value = ctypes.c_uint64(0)
    _check(query(handle, param, 8, ctypes.byref(value), None), "OpenCL device info query")
    return int(value.value)


def _platforms(api: _Api) -> list[int]:
    count = ctypes.c_uint32(0)
    _check(api.clGetPlatformIDs(0, None, ctypes.byref(count)), "clGetPlatformIDs")
    if count.value == 0:
        return []
    array = (ctypes.c_void_p * count.value)()
    _check(api.clGetPlatformIDs(count.value, array, None), "clGetPlatformIDs")
    return [int(array[i]) for i in range(count.value)]


def _devices(api: _Api, platform: int) -> list[int]:
    count = ctypes.c_uint32(0)
    code = api.clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, None, ctypes.byref(count))
    if code == CL_DEVICE_NOT_FOUND:
        return []
    _check(code, "clGetDeviceIDs")
    if count.value == 0:
        return []
    array = (ctypes.c_void_p * count.value)()
    _check(api.clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, count.value, array, None),
           "clGetDeviceIDs")
    return [int(array[i]) for i in range(count.value)]


def _is_amd_platform(api: _Api, platform: int) -> bool:
    vendor = _query_string(api.clGetPlatformInfo, platform, CL_PLATFORM_VENDOR).lower()
    name = _query_string(api.clGetPlatformInfo, platform, CL_PLATFORM_NAME).lower()
    return any("amd" in text or "advanced micro devices" in text for text in (vendor, name))


def _amd_devices(api: _Api):
    """Yield (platform, device) handles for every GPU on an AMD platform."""
    for platform in _platforms(api):
        if not _is_amd_platform(api, platform):
            continue
        for device in _devices(api, platform):
            yield platform, device


def list_devices() -> list[tuple[str, str]]:
    """Return (platform name, device name) for each GPU on AMD platforms."""
    api = ensure_runtime()
    result: list[tuple[str, str]] = []
    for platform, device in _amd_devices(api):
        platform_name = _query_string(api.clGetPlatformInfo, platform, CL_PLATFORM_NAME)
        device_name = _query_string(api.clGetDeviceInfo, device, CL_DEVICE_NAME)
        result.append((platform_name, device_name))
    return result


def device_info(index: int = 0) -> DeviceInfo:
    """Return a read-only snapshot of the index-th GPU on AMD platforms."""
    api = ensure_runtime()
    for position, (_platform, device) in enumerate(_amd_devices(api)):
        if position != index:
            continue
        return DeviceInfo(
            name=_query_string(api.clGetDeviceInfo, device, CL_DEVICE_NAME),
            compute_units=_query_uint(api.clGetDeviceInfo, device, CL_DEVICE_MAX_COMPUTE_UNITS),
            global_memory=_query_ulong(api.clGetDeviceInfo, device, CL_DEVICE_GLOBAL_MEM_SIZE),
            unified_memory=_query_uint(
                api.clGetDeviceInfo, device, CL_DEVICE_HOST_UNIFIED_MEMORY
            ) != 0,
        )
    raise OpenClError(f"no GPU at index {index} on AMD platforms")
