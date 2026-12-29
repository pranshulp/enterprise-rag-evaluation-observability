"""Tiny stdlib HTTP API: GET /health, POST /query, GET /eval."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .evaluation import evaluate
from .service import RagService


def make_handler(service: RagService, questions_path: str | Path):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._send(200, {
                    "status": "ok",
                    "documents": len(service.documents),
                    "chunks": len(service.chunks),
                    "provider": service.provider.name,
                })
            elif self.path == "/eval":
                self._send(200, evaluate(service, questions_path))
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/query":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                question = str(payload["question"]).strip()
                if not question:
                    raise ValueError("question must not be empty")
                self._send(200, service.query(question, top_k=int(payload.get("top_k", 3))))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                self._send(400, {"error": str(exc)})

        def log_message(self, format, *args):
            return

    return Handler


def serve(service: RagService, questions_path: str | Path, host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(service, questions_path))
    print(f"listening on http://{host}:{port}")
    server.serve_forever()
