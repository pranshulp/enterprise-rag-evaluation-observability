"""CLI: query, evaluate, report and serve."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import serve
from .evaluation import evaluate
from .report import write_dashboard
from .service import RagService

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "data" / "sample_docs"
QUESTIONS = ROOT / "data" / "eval_questions.json"
TRACE = ROOT / "reports" / "traces.jsonl"
REPORT = ROOT / "reports" / "dashboard.html"
METRICS = ROOT / "reports" / "metrics.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    query_parser = sub.add_parser("query", help="ask the local knowledge assistant")
    query_parser.add_argument("question")
    query_parser.add_argument("--top-k", type=int, default=3)
    sub.add_parser("eval", help="run the evaluation set")
    sub.add_parser("report", help="evaluate and write HTML dashboard")
    serve_parser = sub.add_parser("serve", help="run HTTP API")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args(argv)

    service = RagService(DOCS, trace_path=TRACE)
    if args.command == "query":
        print(json.dumps(service.query(args.question, top_k=args.top_k), indent=2))
    elif args.command in {"eval", "report"}:
        metrics = evaluate(service, QUESTIONS)
        METRICS.parent.mkdir(parents=True, exist_ok=True)
        METRICS.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        if args.command == "report":
            print(f"wrote {write_dashboard(metrics, REPORT)}")
        print(json.dumps({k: v for k, v in metrics.items() if k != "rows"}, indent=2))
    elif args.command == "serve":
        serve(service, QUESTIONS, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
