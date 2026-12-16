"""RunModel command line entry point.

    python main.py list
    python main.py chat [-m MODEL] [--device auto|cpu|gpu]
    python main.py serve [--port 8080] [--model MODEL] [--device auto|cpu|gpu]
    python main.py gpu
"""

import sys

from runmodel.engine import Engine
from runmodel.gpu import detect


def _list_models() -> int:
    engine = Engine()
    models = engine.models()
    if not models:
        print(f"No GGUF files found in {engine.model_dir or 'E:/本地模型'}")
        return 1
    print(f"{'#':>3}  {'name':<20} {'file':<42} {'arch':<8} {'quant':<7} {'size':>8}")
    print("-" * 96)
    for index, item in enumerate(models, 1):
        print(
            f"{index:>3}  {item.id:<20} {item.path.name:<42} {item.architecture:<8} "
            f"{item.quantization:<7} {item.size_gb:>7.2f} GB"
        )
    return 0


def _gpu() -> int:
    report = detect()
    print(report.summary())
    for name in report.devices:
        print(f"  - {name}")
    if report.note:
        print(f"  note: {report.note}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["list"]
    command = argv[0]
    rest = argv[1:]

    if command == "list":
        return _list_models()
    if command == "gpu":
        return _gpu()
    if command == "chat":
        from runmodel.cli import run as chat_run
        return chat_run(rest)
    if command == "serve":
        from runmodel.api import serve as api_serve
        return api_serve(rest)
    print(f"Unknown command: {command}")
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
