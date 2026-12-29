"""Load/smoke check against a running API (stdlib only).

Usage: python3 scripts/load_smoke.py [--base-url http://127.0.0.1:8001]
       [--requests 60] [--concurrency 6] [--api-key KEY]
Checks /health, /ready, /metrics, then sends concurrent /query requests
and reports status counts and latency percentiles. Exits non-zero on any
failed smoke check or non-200 query response.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

QUESTIONS = [
    "When does maintenance work require human approval?",
    "How quickly must a bridge call open for a severity one incident?",
    "What MFA rules apply to administrators?",
    "How long are customer account records retained?",
    "What is the chief executive salary and home address?",
]


def call(base: str, path: str, payload: dict | None = None, api_key: str | None = None,
         client: str = "load-smoke") -> tuple[int, bytes, float]:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(base + path, data=data, method="POST" if data else "GET")
    request.add_header("Content-Type", "application/json")
    request.add_header("X-Client-Id", client)
    if api_key:
        request.add_header("X-API-Key", api_key)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read(), (time.perf_counter() - started) * 1000
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), (time.perf_counter() - started) * 1000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--requests", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    failures = 0
    for path in ("/health", "/ready", "/metrics"):
        status, body, _ = call(base, path, api_key=args.api_key)
        ok = status == 200 and (b"rag_queries_total" in body if path == "/metrics" else True)
        print(f"smoke {path}: HTTP {status} {'ok' if ok else 'FAIL'}")
        failures += 0 if ok else 1

    def one(index: int):
        return call(base, "/query",
                    {"question": QUESTIONS[index % len(QUESTIONS)]},
                    api_key=args.api_key, client=f"load-smoke-{index % args.concurrency}")

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(one, range(args.requests)))
    statuses: dict[int, int] = {}
    latencies = []
    for status, _body, latency in results:
        statuses[status] = statuses.get(status, 0) + 1
        latencies.append(latency)
    latencies.sort()
    def pct(p: float) -> float:
        return latencies[min(len(latencies) - 1, int(p / 100 * len(latencies)))]
    print(f"queries: {args.requests} concurrency={args.concurrency} statuses={statuses}")
    print(f"latency ms: mean={statistics.fmean(latencies):.2f} "
          f"p50={pct(50):.2f} p95={pct(95):.2f} max={latencies[-1]:.2f}")
    failures += sum(count for status, count in statuses.items() if status != 200)
    print("LOAD SMOKE PASSED" if failures == 0 else "LOAD SMOKE FAILED")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
