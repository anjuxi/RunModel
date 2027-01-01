"""Read-only environment checks for RunModel.

`doctor` looks for broken GGUF files, missing server binaries, blocked ports,
and orphaned llama-server processes. It never changes or kills anything.
"""

import argparse
import os
import socket
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .backend import _binary_paths, detect_backend, find_binary, select_binary
from .bootstrap import default_model_dir
from .console import bold, cyan, dim, green, red, yellow, ChineseArgumentParser
from .discovery import scan_models, stale_aliases
from .gpu import GpuReport, available_physical_gb, detect


@dataclass(frozen=True)
class Check:
    """One doctor result: ok, problem, or just information."""

    name: str
    ok: bool
    detail: str
    warn: bool = False

    @property
    def status(self) -> str:
        if self.ok:
            return "正常"
        return "警告" if self.warn else "异常"


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    """Whether a TCP port can be bound; false means another process owns it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def server_processes() -> list[str]:
    """List running llama-server processes without using psutil."""
    if os.name == "nt":
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            result = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/NH"],
                capture_output=True, text=True, errors="replace", timeout=10,
                creationflags=flags,
            )
            lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            return [line for line in lines if "llama-server" in line.lower()]
        except Exception:
            return []
    try:
        result = subprocess.run(
            ["pgrep", "-af", "llama-server"],
            capture_output=True, text=True, errors="replace", timeout=10,
        )
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]
    except Exception:
        return []


def check_binary() -> list[Check]:
    """Check that server binaries exist and report their backends."""
    results: list[Check] = []
    try:
        binary = find_binary("llama-server")
    except FileNotFoundError as exc:
        results.append(Check("服务程序", False, str(exc)))
        return results
    backend = detect_backend(binary)
    results.append(Check("服务程序", True, f"{binary} ({backend})"))
    paths = _binary_paths("llama-server")
    kinds = {detect_backend(path) for path in paths}
    if "cpu" in kinds or any("cpu" in Path(path).parts for path in paths):
        results.append(Check("CPU 后备", True, "已找到可运行于 CPU 的程序"))
    else:
        results.append(Check(
            "CPU 后备", False,
            "没有独立的 CPU 版本；GPU 版本配合 -ngl 0 仍可在 CPU 上运行",
            warn=True,
        ))
    return results


def check_gpu() -> list[Check]:
    """Report GPU and physical memory as information, not a hard requirement."""
    report: GpuReport = detect()
    if report.available and report.devices:
        detail = report.summary()
        if report.note:
            detail += f"; {report.note}"
        results = [Check("显卡", True, detail)]
    else:
        results = [Check("显卡", False, report.note or "未检测到 AMD 显卡", warn=True)]
    available = available_physical_gb()
    if available > 0:
        results.append(Check("物理内存", True, f"可用物理内存 {available:.2f} GB"))
    else:
        results.append(Check("物理内存", False, "可用物理内存未知", warn=True))
    return results


def check_models(directory: Path | None = None) -> list[Check]:
    """Verify GGUF headers and report temporary files left by downloads."""
    root = directory or default_model_dir()
    if not root.is_dir():
        return [Check("model directory", False, f"{root} is missing")]
    models = scan_models(root)
    results = [Check("模型目录", True, f"{root}：共 {len(models)} 个 GGUF 文件")]
    all_files = sorted(root.rglob("*.gguf"))
    broken = [path.name for path in all_files if path not in {m.path for m in models}]
    if broken:
        results.append(Check(
            "GGUF 文件头", False,
            f"无法读取：{', '.join(broken)}",
        ))
    else:
        results.append(Check("GGUF 文件头", True, f"{len(all_files)} 个文件可读取"))
    temps = [path.relative_to(root).as_posix() for path in root.rglob("*.tmp")]
    if temps:
        results.append(Check("临时文件", False, f"{', '.join(temps)}", warn=True))
    else:
        results.append(Check("临时文件", True, "无"))
    dead = stale_aliases(root)
    if dead:
        names = ", ".join(f"{alias} -> {filename}" for alias, filename in sorted(dead.items()))
        results.append(Check(
            "模型别名", False,
            f"已注册但模型目录下找不到（已忽略）：{names}", warn=True,
        ))
    else:
        results.append(Check("模型别名", True, "所有已注册文件都在模型目录下"))
    return results


def check_ports(ports: list[int]) -> list[Check]:
    """Check each requested local port once."""
    results = []
    for port in ports:
        if port_open(port):
            results.append(Check(f"端口 {port}", True, "空闲"))
        else:
            results.append(Check(f"端口 {port}", False, "已被占用"))
    return results


def check_processes() -> list[Check]:
    """Report orphaned llama-server processes as a warning."""
    found = server_processes()
    if found:
        return [Check(
            "残留进程", False,
            f"有 {len(found)} 个 llama-server 进程在运行：{found[0]}",
            warn=True,
        )]
    return [Check("残留进程", True, "无")]


def collect(ports: list[int] | None = None) -> list[Check]:
    """Run every check and return the combined list."""
    results = check_binary()
    results += check_gpu()
    results += check_models()
    results += check_ports(ports or [8080, 8081, 8082])
    results += check_processes()
    return results


def render(results: list[Check]) -> None:
    """Print a compact status table and a one-line verdict."""
    print(bold(cyan("RunModel 环境体检")))
    for item in results:
        status = green(item.status) if item.ok else (
            yellow(item.status) if item.warn else red(item.status)
        )
        print(f"  {status}  {bold(item.name)}  {dim(item.detail)}")
    failures = [item for item in results if not item.ok and not item.warn]
    warnings = [item for item in results if not item.ok and item.warn]
    print()
    if failures:
        print(red(f"发现 {len(failures)} 个问题、{len(warnings)} 个警告。"))
    else:
        print(bold(green(f"✅ 体检通过（{len(warnings)} 个警告）。")))


def run(argv: list[str] | None = None) -> int:
    """CLI entry point for `python main.py doctor`."""
    parser = ChineseArgumentParser(
        prog="main.py doctor",
        description="检查服务程序、模型、端口与残留进程。",
    )
    parser.add_argument(
        "--port", type=int, action="append",
        help="要检查的端口；可重复指定，默认 8080/8081/8082",
    )
    args = parser.parse_args(argv)
    results = collect(args.port)
    render(results)
    return 1 if any(not item.ok and not item.warn for item in results) else 0
