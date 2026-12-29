"""CLI: query, evaluate, report, gate (regression check) and serve."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import serve
from .config import Settings
from .evaluation import check_gate, evaluate
from .ops import RateLimitExceeded
from .report import write_dashboard
from .service import RagService

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "data" / "sample_docs"
QUESTIONS = ROOT / "data" / "eval_questions.json"
TRACE = ROOT / "reports" / "traces.jsonl"
REPORT = ROOT / "reports" / "dashboard.html"
METRICS = ROOT / "reports" / "metrics.json"
SETTINGS_FILE = ROOT / "config" / "settings.json"
GATE_FILE = ROOT / "config" / "eval_gate.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    query_parser = sub.add_parser("query", help="ask the local knowledge assistant")
    query_parser.add_argument("question")
    query_parser.add_argument("--top-k", type=int, default=3)
    sub.add_parser("eval", help="run the evaluation set")
    sub.add_parser("report", help="evaluate and write HTML dashboard")
    gate_parser = sub.add_parser(
        "gate", help="evaluate and fail (exit 1) if metrics regress below thresholds")
    gate_parser.add_argument("--gate-config", default=str(GATE_FILE))
    serve_parser = sub.add_parser("serve", help="run HTTP API")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args(argv)

    settings = Settings.from_env(SETTINGS_FILE)
    if args.command == "serve":
        settings.log_level = "INFO"
    service = RagService(DOCS, trace_path=TRACE, settings=settings)
    if args.command == "query":
        try:
            print(json.dumps(service.query(args.question, top_k=args.top_k), indent=2))
        except RateLimitExceeded as exc:
            print(json.dumps({"error": {"code": "rate_limited",
                                         "retry_after_seconds": exc.retry_after_seconds}}))
            return 1
    elif args.command in {"eval", "report", "gate"}:
        metrics = evaluate(service, QUESTIONS)
        METRICS.parent.mkdir(parents=True, exist_ok=True)
        METRICS.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        if args.command == "report":
            print(f"wrote {write_dashboard(metrics, REPORT)}")
        print(json.dumps({k: v for k, v in metrics.items() if k != "rows"}, indent=2))
        if args.command == "gate":
            gate = check_gate(metrics, gate_path=args.gate_config)
            print(json.dumps({"regression_gate": gate}, indent=2))
            if not gate["passed"]:
                failed = [c["metric"] for c in gate["checks"] if not c["passed"]]
                print(f"REGRESSION GATE FAILED: {', '.join(failed)}")
                return 1
            print("REGRESSION GATE PASSED")
    elif args.command == "serve":
        serve(service, QUESTIONS, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
