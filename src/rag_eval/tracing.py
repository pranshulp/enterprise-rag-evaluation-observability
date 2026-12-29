"""JSONL audit tracing for queries and evaluations."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Trace:
    trace_id: str
    timestamp_utc: str
    question: str
    retrieved_chunk_ids: list[str]
    retrieval_scores: list[float]
    citations: list[str]
    refused: bool
    provider: str
    mode: str
    latency_ms: float
    input_tokens_estimate: int
    output_tokens_estimate: int
    estimated_cost_usd: float
    request_id: str = ""
    cache_hit: bool = False
    guardrail_flags: list[str] = field(default_factory=list)
    pii_redactions: int = 0
    grounding_score: float | None = None
    budget_exceeded: bool = False
    expansion_terms: list[str] = field(default_factory=list)


class TraceLogger:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.traces: list[Trace] = []

    def record(self, trace: Trace) -> None:
        self.traces.append(trace)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(trace)) + "\n")


def new_trace_id() -> str:
    return str(uuid.uuid4())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000
        return False
