"""Stdlib HTTP API: /health /ready /metrics /query /eval.

Optional API-key auth via RAG_API_KEY (off by default); health and
readiness stay open for container/Kubernetes probes. All errors are
graceful JSON: {"error": {"code", "message", "request_id"}}.
"""
from __future__ import annotations

import hmac
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .evaluation import evaluate
from .ops import RateLimitExceeded, get_logger
from .service import RagService
from .tracing import new_trace_id

MAX_BODY_BYTES = 64 * 1024


def make_handler(service: RagService, questions_path: str | Path):
    log = get_logger(level=service.settings.log_level)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status: int, body: bytes, content_type: str,
                  request_id: str, extra_headers: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", request_id)
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict, request_id: str,
                  extra_headers: dict | None = None) -> None:
            self._send(status, json.dumps(payload).encode("utf-8"),
                       "application/json", request_id, extra_headers)

        def _error(self, status: int, code: str, message: str, request_id: str,
                   extra_headers: dict | None = None) -> None:
            self._json(status, {"error": {"code": code, "message": message,
                                          "request_id": request_id}},
                       request_id, extra_headers)

        def _authorised(self) -> bool:
            api_key = service.settings.api_key
            if not api_key:
                return True
            presented = self.headers.get("X-API-Key", "")
            auth = self.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                presented = auth[7:].strip()
            return hmac.compare_digest(presented, api_key)

        def _request_id(self) -> str:
            return self.headers.get("X-Request-Id") or new_trace_id()

        def do_GET(self):  # noqa: N802
            request_id = self._request_id()
            started = time.perf_counter()
            path = self.path.split("?")[0]
            try:
                if path == "/health":
                    self._json(200, {"status": "ok",
                                     "documents": len(service.documents),
                                     "chunks": len(service.chunks),
                                     "provider": service.provider.name}, request_id)
                elif path == "/ready":
                    ready = service.ready
                    self._json(200 if ready else 503,
                               {"status": "ready" if ready else "not_ready",
                                "documents": len(service.documents),
                                "chunks": len(service.chunks)}, request_id)
                elif path in {"/metrics", "/eval"}:
                    if not self._authorised():
                        self._error(401, "unauthorised", "valid API key required", request_id)
                    elif path == "/metrics":
                        self._send(200, service.metrics_text().encode("utf-8"),
                                   "text/plain; version=0.0.4", request_id)
                    else:
                        self._json(200, evaluate(service, questions_path), request_id)
                else:
                    self._error(404, "not_found", f"no route for {path}", request_id)
            except Exception as exc:  # graceful JSON, never a stack trace
                log.exception("request failed", extra={"request_id": request_id, "path": path})
                self._error(500, "internal_error", str(exc), request_id)
            finally:
                log.info("http request", extra={
                    "request_id": request_id, "path": path,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3)})

        def do_POST(self):  # noqa: N802
            request_id = self._request_id()
            path = self.path.split("?")[0]
            if path != "/query":
                self._error(404, "not_found", f"no route for {path}", request_id)
                return
            if not self._authorised():
                self._error(401, "unauthorised", "valid API key required", request_id)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length > MAX_BODY_BYTES:
                self._error(413, "payload_too_large", "request body too large", request_id)
                return
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError("JSON object expected")
                question = str(payload["question"]).strip()
                if not question:
                    raise ValueError("question must not be empty")
                top_k = int(payload.get("top_k", 3))
                if not 1 <= top_k <= 10:
                    raise ValueError("top_k must be between 1 and 10")
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                self._error(400, "bad_request", str(exc), request_id)
                return
            client_id = self.headers.get("X-Client-Id") or self.client_address[0]
            try:
                result = service.query(question, top_k=top_k, client_id=client_id,
                                       request_id=request_id)
            except RateLimitExceeded as exc:
                self._error(429, "rate_limited", "rate limit exceeded", request_id,
                            {"Retry-After": str(exc.retry_after_seconds)})
                return
            except Exception as exc:
                log.exception("query failed", extra={"request_id": request_id, "path": path})
                self._error(500, "internal_error", str(exc), request_id)
                return
            self._json(200, result, request_id)

        def log_message(self, format, *args):
            return

    return Handler


def serve(service: RagService, questions_path: str | Path, host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(service, questions_path))
    get_logger(level="INFO").info(f"listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
