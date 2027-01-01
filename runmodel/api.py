"""OpenAI-compatible HTTP API backed by the local engine.

Standard library only, so the engine does not depend on a web framework.
Supports /v1/models, /v1/chat/completions, streaming responses, and a health
endpoint with runtime metrics. The server itself keeps no conversation state.
"""

import argparse
import hmac
import json
import math
import os
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .adaptive import estimate_tokens
from .console import bold, cyan, dim, green, red, yellow, ChineseArgumentParser
from .engine import Engine
from .estimate import estimate as estimate_memory, memory_budget
from .recovery import RecoveryExhausted, RecoveryManager

# Default model loaded when serve() is started without --model; resolves
# through find_model to the real GGUF in E:\本地模型 by its filename stem.
DEFAULT_SERVE_MODEL = "Qwen3.5-4B-abliterated.Q4_K_M"

# Deprecated names older callers still put in the OpenAI `model` field.
# "Qwen3_4B" used to be a registry alias for Qwen3-4B-Q4_K_M.gguf; the
# registry now uses the file stem, so the short name no longer resolves.
# Normalizing only incoming requests (not the registry) keeps ClenWT V3.0,
# which hardcodes MODEL_NAME="Qwen3_4B", working against the new default
# while /v1/models, list and chat -m all report real filenames.
_LEGACY_REQUEST_ALIASES = {"qwen3_4b": DEFAULT_SERVE_MODEL}


def normalize_request_model(name: str | None) -> str | None:
    """Map a deprecated request-side model name to its current equivalent."""
    if not isinstance(name, str):
        return name
    return _LEGACY_REQUEST_ALIASES.get(name.strip().lower(), name)


def _now() -> int:
    return int(time.time())


# Cap how many rungs one request may walk, so a broken caller cannot spin the
# service into endless restarts. The ladder itself continues on later requests.
_V_MAX_RECOVERIES = 4

# S2: hard caps on request size so a broken/malicious client cannot exhaust
# memory via Content-Length or generate unbounded token counts.
_MAX_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB is ample for a chat payload.
_MAX_MESSAGES = 512
_MAX_TEMPERATURE = 2.0
_MAX_TOP_P = 1.0
_MAX_TOKENS = 1_000_000


class BadRequest(ValueError):
    """A client-side validation failure that maps to HTTP 400."""


# Programming errors are not runtime failures. Replaying the request after a
# restart cannot fix them, and every needless restart costs a graceful
# shutdown + relaunch of the Vulkan backend (VRAM churn on a shared-memory
# APU). Report them instead of feeding them to the recovery ladder.
_NON_RECOVERABLE = (AttributeError, TypeError, KeyError, NameError, IndexError, BadRequest)


def _recoverable(exc: BaseException) -> bool:
    """Whether restarting the engine could plausibly fix this failure."""
    return not isinstance(exc, _NON_RECOVERABLE)


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    """Bind the listening port exclusively.

    ``HTTPServer`` sets ``allow_reuse_address = 1`` (SO_REUSEADDR). On Windows
    that does *not* mean "reuse a TIME_WAIT port": it lets a completely different
    process bind the same ip:port and succeed. Both sockets then listen, and the
    first one keeps receiving the connections. RunModel would print "服务地址"
    and preload a model while every client request still landed on a stale
    llama-server (e.g. one started with ``-c 2048``), producing confusing
    ``exceed_context_size_error`` responses with no obvious cause.

    ``SO_EXCLUSIVEADDRUSE`` makes such a bind fail loudly, so the port check
    behaves as documented instead of silently serving the wrong backend.
    """

    allow_reuse_address = False

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            try:
                self.socket.setsockopt(
                    socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1,
                )
            except OSError:
                pass
        super().server_bind()


class ApiState:
    """Shared engine instance, its lock, and idle-unload bookkeeping."""

    def __init__(
        self, engine: Engine, default_model: str | None = None, idle_timeout: int = 0,
        auto_recover: bool = True, allow_cpu_fallback: bool = True,
        budget: tuple[float, str] | None = None, api_key: str | None = None,
    ):
        self.engine = engine
        self.default_model = default_model
        # Three distinct concerns, three locks (P1/S4):
        #  - lock: bookkeeping (counters, last_activity) and model lifecycle
        #    decisions; always held for very short, non-blocking operations.
        #  - infer_lock: serializes the actual (long-running) inference and
        #    recovery so only one request touches the engine at a time. Never
        #    held while answering /health or while the idle watchdog runs.
        #  - api_key: optional bearer token; set whenever the server binds a
        #    non-loopback interface.
        self.lock = threading.RLock()
        self.infer_lock = threading.Lock()
        self.api_key = api_key or None
        self.idle_timeout = max(0, int(idle_timeout or 0))
        self.last_activity = time.monotonic()
        self.active_requests = 0
        self.last_model: str | None = None
        # True while the idle watchdog is closing the engine outside state.lock.
        self._unloading = False
        # Snapshot the budget BEFORE any model is loaded. memory_budget() reads
        # currently free physical memory, so computing it lazily from /health
        # (after the weights and KV are already resident) under-reports the
        # budget and makes memory_estimate.fits report false for a running,
        # perfectly valid configuration.
        self._budget: tuple[float, str] | None = budget
        self.recovery = RecoveryManager(
            engine, enabled=auto_recover, allow_cpu_fallback=allow_cpu_fallback,
        )

    def recover(self, exc: BaseException) -> bool:
        """Retune and restart the engine after a failed request (caller holds lock)."""
        return self.recovery.recover(exc)

    def touch(self) -> None:
        """Mark the moment of the latest request, used by the idle watchdog."""
        self.last_activity = time.monotonic()

    def begin_request(self) -> None:
        """Count a request as active so the watchdog never unloads mid-reply."""
        with self.lock:
            self.active_requests += 1
            self.touch()

    def end_request(self) -> None:
        """Release an active request and restart the idle countdown."""
        with self.lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.touch()

    def idle_remaining(self, now: float | None = None) -> float | None:
        """Seconds left before an idle unload, or None when the feature is off."""
        if not self.idle_timeout:
            return None
        current = time.monotonic() if now is None else now
        return max(0.0, self.idle_timeout - (current - self.last_activity))

    def memory_snapshot(self) -> dict | None:
        """Estimate the loaded model's footprint against the startup budget."""
        active = self.engine.active
        if active is None:
            return None
        if self._budget is None:
            # Fallback for callers that construct ApiState directly (tests,
            # embedding code): the number may be pessimistic while loaded.
            try:
                self._budget = memory_budget(device=self.engine.device)
            except Exception as exc:
                self._budget = (0.0, str(exc))
        budget, note = self._budget
        result = estimate_memory(
            active, self.engine.context_size or None, self.engine.kv_type, budget,
        )
        data = result.as_dict()
        data["note"] = note
        # The startup budget above stays fixed on purpose (fits must judge the
        # loaded configuration against the budget it was chosen for), but also
        # report the live, dynamic resources so /health never presents a stale
        # number as the machine's current state.
        try:
            from .optimal import resource_snapshot
            free_now, headroom_now, budget_now, _ = resource_snapshot()
            data["free_now_gib"] = round(free_now, 2)
            data["headroom_now_gib"] = round(headroom_now, 2)
            data["budget_now_gib"] = round(budget_now, 2)
        except Exception:
            pass
        return data

    @staticmethod
    def _names_match(key: str, model_id: str, path: Path) -> bool:
        """Cheap alias check, mirroring find_model without touching the disk."""
        lowered = key.lower()
        return (
            lowered == model_id.lower()
            or lowered == path.name.lower()
            or lowered == path.stem.lower()
            or lowered in path.name.lower()
            or lowered in model_id.lower()
        )

    def ensure_model(self, requested: str | None) -> None:
        """Load the wanted model, reusing the last one after an idle unload."""
        wanted = requested or self.last_model or self.default_model
        if wanted in ("local-model", "local", "default"):
            wanted = self.last_model or self.default_model
        wanted = normalize_request_model(wanted)
        # ClenWT sends the same model name on every one of its many requests.
        # When that model is already running there is nothing to resolve, so
        # skip find_model (which rescans the whole GGUF directory each time).
        if self.engine.ready and self.engine.active:
            active = self.engine.active
            if wanted is None or (
                isinstance(wanted, str) and self._names_match(wanted, active.id, active.path)
            ):
                self.recovery.observe(active)
                return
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
        self.last_model = info.id
        self.recovery.observe(info)
        print(
            f"{green('已加载')} {bold(info.id)}（{dim(info.path.name)}）；"
            f"运行于 {cyan(self.engine.running_on)}，KV {cyan(self.engine.kv_type)}。"
        )

    def adapt_for_prompt(
        self, messages: list, requested: str | None, max_tokens: int = 4096,
    ) -> None:
        """Pre-flight: reject prompts that cannot fit the running window.

        serve 的启动档位是「按当前空闲内存依次降级」选出的，已经是最省 KV
        下能装下的最宽窗口；运行时再扩窗只会重启后端、拿同一份资源重演 OOM，
        还可能把 Windows 压进内存压缩（GPU 解码掉到 1~2 tok/s 且重启前恢复
        不了）。所以超出窗口直接抛 BadRequest（映射为 HTTP 400），由调用方决定
        缩短提示词、调小 max_tokens 或换模型，不再隐式重启后端 / 热切换模型。
        `requested` 保留以兼容既有调用点（不再用于换模型）。
        """
        active = self.engine.active
        if active is None or not self.engine.ready:
            return
        prompt = estimate_tokens(messages)
        allowed = max(0, int(max_tokens))
        needed = prompt + allowed
        current_ctx = int(self.engine.context_size or 0)
        native = int(getattr(active, "context", 0) or 0)
        if not current_ctx or needed <= current_ctx:
            return
        room = current_ctx - prompt
        advice = (
            f"把 max_tokens 调到不超过 {room}，或缩短提示词"
            if room > 0 else "缩短提示词（当前窗口连提示词都放不下）"
        )
        raise BadRequest(
            f"提示词约需 {prompt} tokens，加上 max_tokens {allowed} 共需 {needed} tokens，"
            f"超过当前上下文 {current_ctx}（模型原生上限 {native}）。"
            f"启动档位已按当前空闲内存逐级降级选出，不会再扩窗或换模型；"
            f"请{advice}，或重启服务时改用更大上下文的模型。"
        )

    def guard_speed(self) -> bool:
        """Apply the speed guard and keep the recovery ladder in sync."""
        if not self.recovery.allow_cpu_fallback:
            self.engine._slow_samples = 0
            return False
        if not self.engine.guard_slow_gpu():
            return False
        info = self.engine.active
        if info is not None:
            self.last_model = info.id
            self.recovery.observe(info)
        return True


def _usage_numbers(engine: Engine) -> dict | None:
    """Build a usage block from the engine's latest token counts."""
    usage = engine.last_usage or {}
    try:
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
    except (TypeError, ValueError):
        return None
    if not prompt and not completion:
        return None
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def health_payload(state: ApiState) -> dict:
    """Return the health response with device, context, token and memory data."""
    engine = state.engine
    payload = {"status": "ok", "ready": engine.ready}
    status = engine.device_status
    if status is not None:
        payload.update(status.as_dict())
    active = engine.active
    if active is not None:
        payload["model"] = active.id
    usage = engine.last_usage or {}
    try:
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
    except (TypeError, ValueError):
        prompt, completion = 0, 0
    size = engine.context_size
    used = prompt + completion if engine.ready else 0
    payload["context"] = {
        "size": size,
        "used": used,
        "usage_pct": round(100 * used / size, 1) if size else 0.0,
    }
    payload["kv_type"] = engine.kv_type
    payload["think"] = bool(engine.think)
    payload["tokens"] = {
        "prompt_last": prompt,
        "completion_last": completion,
        "generated_total": engine.total_generated_tokens,
    }
    payload["memory_estimate"] = state.memory_snapshot()
    payload["idle"] = {
        "timeout_s": state.idle_timeout,
        "remaining_s": None if not state.idle_timeout else round(
            state.idle_remaining() or 0.0, 1
        ),
        "model_loaded": engine.ready,
    }
    payload["recovery"] = state.recovery.as_dict()
    return payload


def forward_stream(state: ApiState, events, completion_id, created, emit) -> None:
    """Forward SSE events and guarantee a final frame with token counts."""
    usage_seen = False
    for event in events:
        if not isinstance(event, dict):
            continue
        for choice in event.get("choices", []):
            choice.setdefault("index", 0)
        event.setdefault("id", completion_id)
        event.setdefault("created", created)
        event.setdefault("model", state.engine.model_id)
        if event.get("usage"):
            usage = dict(event["usage"])
            fallback = _usage_numbers(state.engine)
            if fallback:
                for key, value in fallback.items():
                    usage.setdefault(key, value)
            event["usage"] = usage
            usage_seen = True
        emit(event)
    if not usage_seen:
        usage = _usage_numbers(state.engine)
        if usage:
            emit({
                "id": completion_id,
                "created": created,
                "object": "chat.completion.chunk",
                "model": state.engine.model_id,
                "choices": [],
                "usage": usage,
            })


def unload_if_idle(state: ApiState, now: float | None = None) -> bool:
    """Unload the model when no request has arrived for the configured time.

    engine.close() waits for llama-server's graceful shutdown (up to 8s while
    Vulkan buffers are freed). Doing that under state.lock would stall
    /health and every incoming request for the whole wait, so only the
    decision is made under the lock; the teardown runs under infer_lock,
    which already serializes with inference.
    """
    if not state.idle_timeout:
        return False
    with state.lock:
        if not state.engine.ready or state.active_requests or state._unloading:
            return False
        remaining = state.idle_remaining(now)
        if remaining is None or remaining > 0:
            return False
        state._unloading = True
    try:
        with state.infer_lock:
            state.engine.close()
    finally:
        with state.lock:
            state._unloading = False
    return True


def _idle_loop(state: ApiState, stop: threading.Event) -> None:
    """Check idle time in the background and release the model when due."""
    interval = max(0.2, min(1.0, state.idle_timeout / 4.0))
    while not stop.wait(interval):
        if unload_if_idle(state):
            print(
                yellow(
                    f"空闲 {state.idle_timeout} 秒，已卸载模型释放内存！"
                ),
                flush=True,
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

    def _authorized(self) -> bool:
        """S4: constant-time bearer check when an API key is configured."""
        expected = self.state.api_key
        if not expected:
            return True
        header = self.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return False
        return hmac.compare_digest(header[7:].strip(), expected)

    def _body(self) -> dict:
        # S2: bound Content-Length before reading, and reject a body that is
        # not a JSON object. A malformed/absent body still yields {} so the
        # existing "messages must be a non-empty array" 400 path is preserved.
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            raise BadRequest("Content-Length 无效")
        if length < 0:
            raise BadRequest("Content-Length 不能为负")
        if length > _MAX_BODY_BYTES:
            raise BadRequest(f"请求体过大（上限 {_MAX_BODY_BYTES} 字节）")
        if not length:
            return {}
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}
        if not isinstance(payload, dict):
            raise BadRequest("请求体必须是 JSON 对象")
        return payload

    @staticmethod
    def _params(payload: dict) -> dict:
        """S2: validate and clamp sampling parameters before they reach the engine."""
        def number(key: str, default: float, low: float, high: float) -> float:
            raw = payload.get(key, default)
            if isinstance(raw, bool):
                raise BadRequest(f"{key} 必须是数字")
            try:
                value = float(raw)
            except (TypeError, ValueError):
                raise BadRequest(f"{key} 必须是数字")
            if not math.isfinite(value) or not low <= value <= high:
                raise BadRequest(f"{key} 必须介于 {low} 与 {high} 之间")
            return value

        try:
            max_tokens = int(payload.get("max_tokens", 4096))
        except (TypeError, ValueError):
            raise BadRequest("max_tokens 必须是整数")
        if isinstance(payload.get("max_tokens"), bool) or not 0 < max_tokens <= _MAX_TOKENS:
            raise BadRequest(f"max_tokens 必须介于 1 与 {_MAX_TOKENS} 之间")

        # ClenWT sends standard OpenAI options. Dropping them made every reply
        # ignore stop sequences / JSON mode / seed, so the client retried with
        # backoff. Validate strictly here, then forward to llama-server.
        extra: dict = {}
        stop = payload.get("stop")
        if stop is not None:
            if isinstance(stop, str):
                stop = [stop]
            if (not isinstance(stop, list) or len(stop) > 8
                    or not all(isinstance(s, str) and 0 < len(s) <= 256 for s in stop)):
                raise BadRequest("stop 必须是字符串或不超过 8 个短字符串的数组")
            extra["stop"] = stop
        seed = payload.get("seed")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or not -(2**31) <= seed < 2**31:
                raise BadRequest("seed 必须是 32 位整数")
            extra["seed"] = seed
        for key, low, high in (("frequency_penalty", -2.0, 2.0),
                               ("presence_penalty", -2.0, 2.0),
                               ("min_p", 0.0, 1.0),
                               ("repeat_penalty", 0.0, 2.0),
                               ("typical_p", 0.0, 1.0)):
            if key in payload:
                extra[key] = number(key, 0.0, low, high)
        if "top_k" in payload:
            extra["top_k"] = int(number("top_k", 0, 0, 100000))
        fmt = payload.get("response_format")
        if fmt is not None:
            if not isinstance(fmt, dict):
                raise BadRequest("response_format 必须是对象")
            kind = fmt.get("type")
            if kind == "text":
                pass  # default, nothing to forward
            elif kind == "json_object":
                extra["response_format"] = {"type": "json_object"}
            elif kind == "json_schema":
                schema = fmt.get("json_schema")
                if not isinstance(schema, dict):
                    raise BadRequest("response_format.json_schema 必须是对象")
                extra["response_format"] = {"type": "json_schema", "json_schema": schema}
            else:
                raise BadRequest("response_format.type 必须是 text/json_object/json_schema")
        return {
            "temperature": number("temperature", 0.7, 0.0, _MAX_TEMPERATURE),
            "top_p": number("top_p", 0.9, 0.0, _MAX_TOP_P),
            "max_tokens": max_tokens,
            "extra": extra,
        }

    def do_GET(self) -> None:
        self.state.begin_request()
        try:
            if not self._authorized():
                self._error(401, "需要有效的 Bearer 令牌", "authentication_error")
                return
            self._handle_get()
        except (BrokenPipeError, ConnectionResetError, OSError):
            # A health probe that times out is normal; do not print an English
            # socketserver traceback into the colored Chinese console.
            return
        except Exception as exc:
            print(red(f"请求处理失败：{exc}"), flush=True)
        finally:
            self.state.end_request()

    def _handle_get(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path in ("/health", "/v1/health"):
            self._json(health_payload(self.state))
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
        self.state.begin_request()
        try:
            if not self._authorized():
                self._error(401, "需要有效的 Bearer 令牌", "authentication_error")
                return
            self._handle_post()
        except BadRequest as exc:
            # S3: client errors get a 400 instead of a dropped connection.
            try:
                self._error(400, str(exc))
            except OSError:
                pass
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            # S3: never let an unhandled exception tear down the connection
            # with an English socketserver traceback.
            print(red(f"请求处理失败：{exc}"), flush=True)
            try:
                self._error(500, str(exc), "server_error")
            except OSError:
                pass
        finally:
            self.state.end_request()

    def _handle_post(self) -> None:
        path = urlparse(self.path).path.rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._error(404, "Not found")
            return
        payload = self._body()
        messages = payload.get("messages")
        # The server is stateless on purpose: no chat history is kept here.
        # Callers pass the full conversation every turn, which keeps memory
        # flat no matter how long a session runs.
        if not isinstance(messages, list) or not messages:
            raise BadRequest("messages 必须是非空数组")
        if len(messages) > _MAX_MESSAGES:
            raise BadRequest(f"messages 条数超过上限 {_MAX_MESSAGES}")
        # Without this check a malformed element reaches estimate_tokens() and
        # llama-server as-is: an int crashes the pre-flight with a 500, and a
        # dict content silently produces token counts for the wrong text.
        for item in messages:
            if not isinstance(item, dict):
                raise BadRequest("messages 的每一项必须是对象")
            if item.get("role") not in ("system", "user", "assistant", "tool"):
                raise BadRequest("messages[].role 必须是 system/user/assistant/tool")
            content = item.get("content")
            if isinstance(content, list):
                if not all(isinstance(part, dict) and isinstance(part.get("type"), str)
                           for part in content):
                    raise BadRequest("messages[].content 数组元素必须是含 type 的对象")
            elif not isinstance(content, str):
                raise BadRequest("messages[].content 必须是字符串或内容数组")
        model_id = payload.get("model")
        if model_id is not None and not isinstance(model_id, str):
            raise BadRequest("model 必须是字符串")
        stream = bool(payload.get("stream", False))
        params = self._params(payload)

        # P1: acquire only infer_lock for the long-running path. state.lock is
        # free for /health and the idle watchdog, so a slow stream no longer
        # blocks health probes or starves the unload timer.
        with self.state.infer_lock:
            # One request, up to a few rungs of the fallback ladder. The failing
            # request is replayed on the new instance, so the caller sees success.
            attempts = 0
            while True:
                try:
                    self.state.ensure_model(model_id)
                    # Pre-flight: prompt + max_tokens must fit the window the
                    # startup ladder selected; otherwise surface a clear 400.
                    self.state.adapt_for_prompt(messages, model_id, params["max_tokens"])
                    if not stream:
                        response = self.state.engine.chat(messages, stream=False, **params)
                        self._json(response)
                        self.state.guard_speed()
                        return
                    break
                except BadRequest:
                    # Client errors belong to do_POST's 400 path, not the ladder.
                    raise
                except Exception as exc:
                    if attempts >= _V_MAX_RECOVERIES or not _recoverable(exc):
                        self._error(500, str(exc), "server_error")
                        return
                    try:
                        recovered = self.state.recover(exc)
                    except RecoveryExhausted as exhausted:
                        self._error(500, str(exhausted), "server_error")
                        return
                    if not recovered:
                        self._error(500, str(exc), "server_error")
                        return
                    attempts += 1

        # Streaming: send SSE frames while still holding infer_lock so no
        # second request interleaves engine state; state.lock stays free.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        # Without chunked encoding the client can only tell the stream ended
        # when the socket closes, so keep-alive would hang until timeout.
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = _now()

        emitted = False

        def emit(event: dict) -> None:
            nonlocal emitted
            frame = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(frame)
            self.wfile.flush()
            emitted = True

        try:
            with self.state.infer_lock:
                attempts = 0
                while True:
                    events = None
                    try:
                        events = self.state.engine.chat(messages, stream=True, **params)
                        forward_stream(self.state, events, completion_id, created, emit)
                        break
                    except Exception as exc:
                        if events is not None:
                            close = getattr(events, "close", None)
                            if close is not None:
                                try:
                                    close()
                                except Exception:
                                    pass
                        # Once frames are on the wire a replay would duplicate
                        # text; only recover before the first chunk is sent.
                        if emitted or attempts >= _V_MAX_RECOVERIES or not _recoverable(exc):
                            raise
                        if not self.state.recover(exc):
                            raise
                        attempts += 1
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.state.guard_speed()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                emit({"error": str(exc)})
            except OSError:
                pass


def _resolve_think(explicit: bool | None) -> bool:
    """--think / --no-think 直接生效；未指定且在交互终端时询问一次。

    非交互环境（脚本、测试、重定向）不询问，保持默认关闭。
    """
    if explicit is not None:
        return explicit
    if not sys.stdin.isatty():
        return False
    # 延迟导入：思考提示语与 chat 共用同一份措辞，且避免模块级循环依赖。
    from .cli import _THINK_PROMPT

    return input(_THINK_PROMPT).strip() == "1"


def _resolve_split(explicit: int | None) -> int:
    """--split N 直接生效；未指定且在交互终端时询问一次。

    非交互环境（脚本、测试、重定向）不询问，保持默认 6（每档折 1/2^6 = 1/64）。
    """
    from .estimate import _V_DEFAULT_SPLIT

    if explicit is not None:
        return explicit
    if not sys.stdin.isatty():
        return _V_DEFAULT_SPLIT
    from .cli import _SPLIT_PROMPT, _parse_split

    return _parse_split(input(_SPLIT_PROMPT))


def serve(argv: list[str] | None = None) -> int:
    """Run the HTTP server until interrupted."""
    parser = ChineseArgumentParser(prog="main.py serve", description="RunModel 本地 OpenAI 兼容接口（不保存任何对话）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--model", default=DEFAULT_SERVE_MODEL,
        help=f"要预加载的模型文件名或序号（默认 {DEFAULT_SERVE_MODEL}）",
    )
    parser.add_argument(
        "--log-dir", default=None,
        help="llama-server.log 的目录（默认不写日志，仅显式指定时才落盘）",
    )
    parser.add_argument(
        "--idle-timeout", type=int, default=300,
        help="空闲 N 秒后卸载模型；0 表示一直保持加载（默认 300）",
    )
    parser.add_argument(
        "--api-key", default=None,
        help="Bearer 令牌；监听非本机地址时必填，本机地址可选",
    )
    think_group = parser.add_mutually_exclusive_group()
    think_group.add_argument(
        "--think", dest="think", action="store_true", default=None,
        help="开启思考（模型会先推理再回答，思考内容进入响应的 reasoning_content 字段）",
    )
    think_group.add_argument(
        "--no-think", dest="think", action="store_false",
        help="关闭思考（默认）",
    )
    parser.add_argument(
        "--split", type=int, default=None,
        help="上下文档位细粒度 n：每档只折 1/2^n（默认 6 即 1/64；1 是折半，"
             "n 越大档位越密，仅交互终端未指定时询问）",
    )
    args = parser.parse_args(argv)
    if args.idle_timeout < 0:
        parser.error("--idle-timeout 必须为零或正整数秒")
    from .estimate import _V_SPLIT_RANGE

    if args.split is not None and not (_V_SPLIT_RANGE[0] <= args.split <= _V_SPLIT_RANGE[1]):
        parser.error(
            f"--split 的 n 必须在 {_V_SPLIT_RANGE[0]}~{_V_SPLIT_RANGE[1]} 之间"
            f"（n=6 即每档折 1/64）"
        )

    # S4: an unauthenticated service must never be exposed beyond loopback.
    loopback = args.host in ("127.0.0.1", "localhost", "::1")
    if not loopback and not args.api_key:
        print(red("拒绝启动：监听非本机地址时必须通过 --api-key 设置 Bearer 令牌。"))
        return 1

    # No persistent log unless the user asks for one explicitly: a local chat
    # session must leave nothing on disk when the model is closed.
    log_dir = Path(args.log_dir) if args.log_dir else None
    # 运行模式完全由模型与本机硬件决定，用户只选择 chat / serve。
    engine = Engine(host=args.host, log_dir=log_dir)
    try:
        engine.think = _resolve_think(args.think)
        engine.split = _resolve_split(args.split)
    except (EOFError, KeyboardInterrupt):
        print()
        engine.close()
        return 0
    print(dim(f"思考：{'开启' if engine.think else '关闭（默认，加快首字输出）'}"))
    print(dim(f"上下文档位：每档折 1/2^{engine.split}（回车默认 6 即 1/64）"))
    # Capture the free-memory budget now, before preloading a model consumes
    # it; /health reports this fixed startup figure for the whole session.
    try:
        startup_budget: tuple[float, str] | None = memory_budget()
    except Exception as exc:
        startup_budget = (0.0, str(exc))
    state = ApiState(
        engine, default_model=args.model, idle_timeout=args.idle_timeout,
        auto_recover=True,
        allow_cpu_fallback=True,
        budget=startup_budget,
        api_key=args.api_key,
    )
    Handler.state = state

    # Bind first: if the port is taken, fail before loading a model. Do not
    # silently share the port with a leftover llama-server (see the note on
    # ExclusiveThreadingHTTPServer above).
    try:
        server = ExclusiveThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        print(red(f"无法监听 {args.host}:{args.port}：{exc}"))
        print(yellow(
            f"该端口已被其它程序占用（常见原因：之前手动启动的 llama-server 没有关掉）。"
        ))
        print(dim(
            f"查看占用进程：netstat -ano | findstr :{args.port}；"
            f"关闭后重试，或改用其它端口，例如 "
            f"python main.py serve --port {args.port + 1} --model {args.model or '序号/模型名'}"
        ))
        engine.close()
        return 1
    server.daemon_threads = True
    stop_idle = threading.Event()
    idle_thread: threading.Thread | None = None
    try:
        try:
            if args.model:
                model = engine.load(args.model)
                state.last_model = model.id
                state.recovery.observe(model)
                print(
                    f"{green('已预加载：')} {bold(model.id)}（{dim(model.path.name)}）；"
                    f"运行于 {cyan(engine.running_on)}，KV {cyan(engine.kv_type)}"
                )
        except Exception as exc:
            print(yellow(f"预加载失败（首个请求时会重试）：{exc}"))

        print(
            f"{cyan('服务地址')} {bold(f'http://{args.host}:{args.port}/v1')} "
            f"{dim('（运行模式：按模型自动选择最优，显存不足自动降级）')}"
        )
        if args.idle_timeout:
            print(
                f"{cyan('空闲超时：')} {args.idle_timeout} 秒 "
                f"{dim('（卸载模型，下次请求再加载）')}"
            )
            idle_thread = threading.Thread(
                target=_idle_loop, args=(state, stop_idle), daemon=True,
            )
            idle_thread.start()
        ladder = ", ".join(state.recovery.as_dict()["ladder"])
        detail = f"（{ladder}）" if ladder else "（首次加载后生效）"
        print(f"{cyan('自动恢复：')} 开启 {dim(detail)}")
        if log_dir:
            print(f"{dim('服务日志：')} {dim(str(log_dir / 'llama-server.log'))} "
                  f"{dim('（仅当显式指定 --log-dir 时写入）')}")
        else:
            print(dim("服务日志：未启用（不记录任何对话内容）"))
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print(dim("\n正在停止服务"))
    finally:
        stop_idle.set()
        if idle_thread is not None:
            idle_thread.join(timeout=1)
        server.server_close()
        engine.close()
    return 0
