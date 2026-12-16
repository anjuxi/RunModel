"""OpenAI-compatible HTTP API backed by the local engine.

Standard library only, so the engine does not depend on a web framework.
Supports /v1/models, /v1/chat/completions, and streaming responses.
"""

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .backend import parse_device
from .engine import Engine


def _now() -> int:
    return int(time.time())


class ApiState:
    """Shared engine instance and its lock."""

    def __init__(self, engine: Engine, default_model: str | None = None):
        self.engine = engine
        self.default_model = default_model
        self.lock = threading.RLock()

    def ensure_model(self, requested: str | None) -> None:
        wanted = requested or self.default_model
        if wanted in ("local-model", "local", "default"):
            wanted = None
        if wanted:
            info = self.engine.find_model(wanted)
        else:
            if self.engine.ready and self.engine.active:
                return
            models = self.engine.models()
            if not models:
                raise FileNotFoundError("No GGUF models available")
            info = models[0]
        if (
            self.engine.ready
            and self.engine.active
            and self.engine.active.path == info.path
        ):
            return
        self.engine.load(info)
        print(
            f"Loaded {info.id} ({info.path.name}). "
            f"Running on {self.engine.running_on}."
        )


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: ApiState

    def log_message(self, fmt: str, *args) -> None:
        # Keep the console readable; errors still surface on requests.
        return

    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
        self._json({"error": {"message": message, "type": kind}}, status)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}

    def do_GET(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path in ("/health", "/v1/health"):
            payload = {"status": "ok", "ready": self.state.engine.ready}
            status = self.state.engine.device_status
            if status is not None:
                payload.update(status.as_dict())
            active = self.state.engine.active
            if active is not None:
                payload["model"] = active.id
            self._json(payload)
            return
        if path in ("/v1/models", "/models"):
            models = self.state.engine.models()
            data = []
            for item in models:
                data.append({
                    "id": item.id,
                    "object": "model",
                    "created": _now(),
                    "owned_by": "runmodel",
                    "meta": {
                        "file": item.path.name,
                        "architecture": item.architecture,
                        "quantization": item.quantization,
                        "size_gb": round(item.size_gb, 2),
                        "path": str(item.path),
                    },
                })
            self._json({"object": "list", "data": data})
            return
        self._error(404, "Not found")

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._error(404, "Not found")
            return
        payload = self._body()
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            self._error(400, "messages must be a non-empty array")
            return
        model_id = payload.get("model")
        stream = bool(payload.get("stream", False))
        params = {
            "temperature": float(payload.get("temperature", 0.7)),
            "top_p": float(payload.get("top_p", 0.9)),
            "max_tokens": int(payload.get("max_tokens", 512)),
        }
        with self.state.lock:
            try:
                self.state.ensure_model(model_id)
                if not stream:
                    response = self.state.engine.chat(messages, stream=False, **params)
                    self._json(response)
                    return
            except Exception as exc:
                self._error(500, str(exc), "server_error")
                return

        # Streaming: send SSE frames outside the lock so other requests can proceed.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = _now()
        try:
            with self.state.lock:
                events = self.state.engine.chat(messages, stream=True, **params)
                for event in events:
                    if not isinstance(event, dict):
                        continue
                    for choice in event.get("choices", []):
                        choice.setdefault("index", 0)
                    event.setdefault("id", completion_id)
                    event.setdefault("created", created)
                    frame = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(frame)
                    self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                frame = f"data: {json.dumps({'error': str(exc)})}\n\n".encode("utf-8")
                self.wfile.write(frame)
                self.wfile.flush()
            except OSError:
                pass


def serve(argv: list[str] | None = None) -> int:
    """Run the HTTP server until interrupted."""
    parser = argparse.ArgumentParser(description="RunModel OpenAI-compatible API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default=None, help="model file name or index to preload")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument(
        "--device", default="auto",
        help="where to run the model: auto, cpu, or gpu (default: auto)",
    )
    args = parser.parse_args(argv)
    try:
        device = parse_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))

    engine = Engine(host=args.host, threads=args.threads, device=device)
    state = ApiState(engine, default_model=args.model)
    Handler.state = state

    try:
        if args.model:
            model = engine.load(args.model)
            print(f"Preloaded: {model.id} ({model.path.name}). Running on {engine.running_on}")
    except Exception as exc:
        print(f"Preload failed (will retry on first request): {exc}")

    print(f"Serving on http://{args.host}:{args.port}/v1 (device preference: {args.device})")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping")
    finally:
        server.server_close()
        engine.close()
    return 0
