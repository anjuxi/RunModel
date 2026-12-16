"""Interactive terminal chat on top of the engine."""

import sys

from .backend import parse_device
from .engine import ChatMessage, Engine


def _print_models(engine: Engine) -> None:
    models = engine.models()
    if not models:
        print(f"No GGUF files found in {engine.model_dir or '(default model dir)'}")
        return
    print("\nAvailable models:")
    for index, item in enumerate(models, 1):
        print(f"  [{index}] {item.summary()}")
    print()


def _stream_reply(engine: Engine, messages: list[ChatMessage], max_tokens: int) -> str:
    """Print tokens as they arrive and return the full text."""
    pieces: list[str] = []
    for event in engine.chat(messages, stream=True, max_tokens=max_tokens):
        try:
            delta = event["choices"][0].get("delta", {})
            token = delta.get("content") or ""
        except (KeyError, IndexError, TypeError):
            continue
        if token:
            pieces.append(token)
            sys.stdout.write(token)
            sys.stdout.flush()
    print()
    return "".join(pieces)


def run(argv: list[str] | None = None) -> int:
    """Entry point for the interactive CLI."""
    argv = list(sys.argv[1:] if argv is None else argv)

    model_key: str | None = None
    max_tokens = 512
    device = "auto"
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in ("-m", "--model"):
            index += 1
            model_key = argv[index]
        elif token in ("-d", "--device"):
            index += 1
            device = argv[index]
        elif token in ("--max-tokens",):
            index += 1
            max_tokens = int(argv[index])
        elif token in ("-h", "--help"):
            print("usage: runmodel chat [-m MODEL] [--device auto|cpu|gpu] [--max-tokens N]")
            return 0
        index += 1

    try:
        device = parse_device(device)
    except ValueError as exc:
        print(exc)
        return 2

    engine = Engine(device=device)
    gpu_info = engine.gpu()
    print(gpu_info.summary())

    if model_key is None:
        _print_models(engine)
        models = engine.models()
        if not models:
            return 1
        choice = input("Select a model (number or name) [1]: ").strip() or "1"
        model_key = choice

    try:
        model = engine.load(model_key)
    except (FileNotFoundError, ValueError, IndexError, RuntimeError) as exc:
        print(f"Cannot load model: {exc}")
        return 1
    print(f"Loaded {model.id}. Running on {engine.running_on}. Type /quit to exit, /clear to reset, /model to switch.\n")

    history: list[ChatMessage] = []
    try:
        while True:
            try:
                line = input("You> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line.lower() in ("/quit", "/exit"):
                break
            if line.lower() == "/clear":
                history.clear()
                print("(history cleared)")
                continue
            if line.lower() == "/model":
                _print_models(engine)
                choice = input("Switch to (number or name): ").strip()
                if choice:
                    try:
                        model = engine.load(choice)
                        history.clear()
                        print(f"Switched to {model.id}. Running on {engine.running_on}")
                    except Exception as exc:
                        print(f"Switch failed: {exc}")
                continue
            history.append(ChatMessage("user", line))
            print("Assistant> ", end="", flush=True)
            try:
                reply = _stream_reply(engine, history, max_tokens)
            except Exception as exc:
                print(f"\n[error] {exc}")
                history.pop()
                continue
            history.append(ChatMessage("assistant", reply))
    finally:
        engine.close()
    return 0
