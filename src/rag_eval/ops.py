"""Operational primitives: TTL cache, token-bucket rate limiting,
Prometheus-style metrics and structured JSON logging. Stdlib only."""
from __future__ import annotations

import copy
import json
import logging
import sys
import threading
import time
from collections import OrderedDict


class RateLimitExceeded(Exception):
    def __init__(self, retry_after_seconds: float):
        super().__init__("rate limit exceeded")
        self.retry_after_seconds = round(max(retry_after_seconds, 0.0), 3)


class TokenBucketLimiter:
    """Per-client token bucket. ``clock`` is injectable for tests."""

    def __init__(self, capacity: float = 120.0, refill_per_second: float = 2.0, clock=time.monotonic):
        self.capacity = float(capacity)
        self.refill = float(refill_per_second)
        self.clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_id: str = "local", cost: float = 1.0) -> None:
        now = self.clock()
        with self._lock:
            tokens, updated = self._buckets.get(client_id, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - updated) * self.refill)
            if tokens < cost:
                self._buckets[client_id] = (tokens, now)
                wait = (cost - tokens) / self.refill if self.refill > 0 else 60.0
                raise RateLimitExceeded(wait)
            self._buckets[client_id] = (tokens - cost, now)


class ResponseCache:
    """Small LRU cache with per-entry TTL and hit/miss counters."""

    def __init__(self, ttl_seconds: float = 300.0, max_entries: int = 512, clock=time.monotonic):
        self.ttl = float(ttl_seconds)
        self.max_entries = int(max_entries)
        self.clock = clock
        self._entries: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or self.clock() - entry[0] > self.ttl:
                if entry is not None:
                    del self._entries[key]
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(entry[1])

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self._entries[key] = (self.clock(), copy.deepcopy(value))
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0


class Metrics:
    """Counters/sums rendered in Prometheus text exposition format."""

    def __init__(self):
        self._lock = threading.Lock()
        self.counters: dict[str, float] = {}
        self.latency_ms_sum = 0.0
        self.latency_count = 0

    def inc(self, name: str, amount: float = 1.0) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0.0) + amount

    def observe_latency(self, latency_ms: float) -> None:
        with self._lock:
            self.latency_ms_sum += latency_ms
            self.latency_count += 1
            self.counters["rag_latency_ms_sum"] = self.latency_ms_sum
            self.counters["rag_latency_ms_count"] = float(self.latency_count)

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return dict(self.counters)

    def render_prometheus(self, extra: dict[str, float] | None = None) -> str:
        values = self.snapshot()
        if extra:
            values.update(extra)
        lines = []
        for name in sorted(values):
            lines.append(f"# TYPE {name} counter" if not name.endswith(("_sum", "_count", "_rate", "_entries"))
                         else f"# TYPE {name} gauge")
            lines.append(f"{name} {values[name]}")
        return "\n".join(lines) + "\n"


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp_utc": self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("trace_id", "request_id", "client_id", "path", "status",
                    "latency_ms", "refused", "cache_hit", "guardrail"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload)


def get_logger(name: str = "rag_eval", level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if not any(getattr(h, "_rag_json", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonLogFormatter())
        handler._rag_json = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger
