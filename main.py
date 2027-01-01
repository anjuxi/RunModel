"""RunModel 命令行入口。

    python main.py list [--context N]                    列出模型
    python main.py chat [-m MODEL] [--load FILE] [--prompt-file FILE]
                                                      交互式聊天（运行模式自动选；/box、/file、/clip 输入大段内容）
    python main.py serve --port 8080                       启动 API 服务（默认 Qwen3.5-4B-abliterated.Q4_K_M，全自动适配）
                                                          最优形态自动选、显存不足降精度→降上下文→两者都降；
                                                          提示词+max_tokens 超出当前窗口直接返回 400 并给出建议，不重启后端
    python main.py estimate [MODEL] [--context N]         显存估算
    python main.py doctor [--port 8080]                   环境体检
    python main.py bench [MODEL ...] [--output FILE]      快速基准
    python main.py evaluate [MODEL ...] [--output DIR]    百分制评测
    python main.py config [--model MODEL] [--reset]       聊天默认设置（不含运行模式）
    python main.py gpu                                   显卡信息
"""

import sys

from runmodel.console import bold, cyan, dim, green, magenta, pad, red, yellow
from runmodel.discovery import scan_models, stale_aliases
from runmodel.engine import Engine
from runmodel.estimate import kv_bytes
from runmodel.gpu import detect
from runmodel.presets import kv_type_for_model, suggest


def _list_models(rest: list[str] | None = None) -> int:
    """List models with architecture, context and an estimated KV footprint."""
    rest = list(rest or [])
    context_override: int | None = None
    index = 0
    try:
        while index < len(rest):
            token = rest[index]
            if token.startswith("--context="):
                context_override = int(token.split("=", 1)[1])
            elif token in ("-c", "--context"):
                index += 1
                if index >= len(rest):
                    raise ValueError
                context_override = int(rest[index])
            elif token in ("-h", "--help"):
                print(cyan("用法：runmodel list [--context N]"))
                return 0
            index += 1
    except ValueError:
        print(red("参数 --context 需要整数，例如：runmodel list --context 40960"))
        print(cyan("用法：runmodel list [--context N]"))
        return 2

    engine = Engine()
    # 列表展示全部 GGUF，包括文件头损坏或仍在写入的文件（红色标出）。
    models = scan_models(engine.model_dir)
    if not models:
        print(red(f"未在 {engine.model_dir or 'E:/本地模型'} 找到 GGUF 模型文件"))
        return 1
    header = (
        f"{'#':>3}  {pad('名称', 36)} {pad('文件', 48)} {pad('架构', 8)} {pad('量化', 7)} "
        f"{pad('体积GB', 7, 'right')} {pad('上下文', 7, 'right')} {pad('KV头', 4, 'right')} "
        f"{pad('多模态', 6, 'right')} {pad('KV@-c', 8, 'right')} {pad('健康', 7, 'right')}"
    )
    print(bold(cyan(header)))
    print(dim("-" * 148))
    problems: list[tuple[str, list[str]]] = []
    for index, item in enumerate(models, 1):
        context = context_override or item.context or suggest(item).context
        kv_type = kv_type_for_model(item.quantization)
        kv_gb = kv_bytes(item, context, kv_type) / (1024 ** 3)
        mm = "yes" if item.multimodal else "-"
        issues = list(item.issues)
        state = "正常" if not issues else "异常"
        if issues:
            problems.append((item.id, issues))
        label = item.relative or item.path.name
        row = (
            f"{index:>3}  {pad(item.id, 36)} {pad(label, 48)} "
            f"{pad(item.architecture, 8)} {pad(item.quantization, 7)} "
            f"{item.size_gb:>7.2f} {item.context:>7} "
            f"{item.kv_heads:>4} {mm:>6} "
            f"{kv_gb:>7.2f}GB {state:>7}"
        )
        if issues:
            print(red(row))
        else:
            print(
                f"{yellow(f'{index:>3}')}  {bold(pad(item.id, 36))} "
                f"{dim(pad(label, 48))} "
                f"{magenta(pad(item.architecture, 8))} {yellow(pad(item.quantization, 7))} "
                f"{green(f'{item.size_gb:>7.2f}')} {dim(f'{item.context:>7}')} "
                f"{cyan(f'{item.kv_heads:>4}')} {magenta(f'{mm:>6}')} "
                f"{bold(f'{kv_gb:>7.2f}GB')} {green(f'{state:>7}')}"
            )
    for name, issues in problems:
        print(red(f"  ! {name}：{'; '.join(issues)}"))
    context_note = str(context_override) if context_override else "各模型最大上下文"
    print(dim(f"ctx = 原生上下文；kv = KV 头数；mm = 多模态；KV@-c 按 -c={context_note}、模型自身量化对应的 KV 精度估算。"))
    print(dim("健康 = GGUF 文件头、写入状态与别名冲突；红色行需要留意。"))
    dead = stale_aliases(engine.model_dir)
    if dead:
        print(yellow("失效别名（模型目录下找不到对应文件，已忽略）："
                     + ", ".join(f"{alias} -> {filename}" for alias, filename in sorted(dead.items()))))
    else:
        print(dim("扫描范围 = 模型目录下全部 GGUF；根目录优先，其余按文件大小排列。"))
    print(dim("同名文件：用相对模型目录的路径指定（用 / 分隔），例如 Qwen3/Qwen3-4B-Q5_K_M.gguf"))
    return 0


def _gpu() -> int:
    report = detect()
    print(cyan(report.summary()))
    for name in report.devices:
        print(f"  {dim('-')} {bold(name)}")
    if report.note:
        print(yellow(f"  说明：{report.note}"))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["list"]
    command = argv[0]
    rest = argv[1:]

    if command == "list":
        return _list_models(rest)
    if command == "estimate":
        from runmodel.estimate import run as estimate_run
        return estimate_run(rest)
    if command == "doctor":
        from runmodel.doctor import run as doctor_run
        return doctor_run(rest)
    if command == "bench":
        from runmodel.bench import run as bench_run
        return bench_run(rest)
    if command == "evaluate":
        from runmodel.evaluate import run as evaluate_run
        return evaluate_run(rest)
    if command == "config":
        from runmodel.settings import run as config_run
        return config_run(rest)
    if command == "gpu":
        return _gpu()
    if command == "chat":
        from runmodel.cli import run as chat_run
        return chat_run(rest)
    if command == "serve":
        from runmodel.api import serve as api_serve
        return api_serve(rest)
    print(red(f"未知命令：{command}"))
    print(dim(__doc__))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
