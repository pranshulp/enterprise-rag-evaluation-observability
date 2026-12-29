"""Runtime configuration: defaults, optional JSON file, environment overrides.

Stdlib only. No secret is required: the API key is optional and off by
default, and local mode never calls a paid provider.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    # Hybrid retrieval fusion weights (normalised at use time).
    weight_bm25: float = 0.40
    weight_tfidf: float = 0.35
    weight_dense: float = 0.25
    candidate_pool: int = 16
    min_score: float = 0.30  # calibrated: answerable top scores >=0.42, unanswerable <=0.27 on sample eval
    # Response cache.
    cache_ttl_seconds: float = 300.0
    cache_max_entries: int = 512
    # Token-bucket rate limiting, per client id.
    rate_limit_capacity: float = 120.0
    rate_limit_refill_per_second: float = 2.0
    # Budgets. Local extractive mode costs USD 0, so the cost budget only
    # bites if a priced provider/price is configured.
    latency_budget_ms: float = 2000.0
    cost_budget_usd_per_query: float = 0.05
    price_usd_per_1k_tokens: float = 0.0
    # Optional API-key auth (off unless RAG_API_KEY is set).
    api_key: str | None = None
    log_level: str = "WARNING"  # serve mode raises this to INFO

    @classmethod
    def from_env(cls, config_path: str | Path | None = None) -> "Settings":
        values: dict = {}
        if config_path and Path(config_path).exists():
            data = json.loads(Path(config_path).read_text(encoding="utf-8"))
            values.update(data.get("settings", data))
        settings = cls(**{k: v for k, v in values.items() if k in cls.__dataclass_fields__})
        env_map = {
            "RAG_WEIGHT_BM25": ("weight_bm25", float),
            "RAG_WEIGHT_TFIDF": ("weight_tfidf", float),
            "RAG_WEIGHT_DENSE": ("weight_dense", float),
            "RAG_MIN_SCORE": ("min_score", float),
            "RAG_CACHE_TTL_SECONDS": ("cache_ttl_seconds", float),
            "RAG_RATE_LIMIT_CAPACITY": ("rate_limit_capacity", float),
            "RAG_RATE_LIMIT_REFILL_PER_SECOND": ("rate_limit_refill_per_second", float),
            "RAG_LATENCY_BUDGET_MS": ("latency_budget_ms", float),
            "RAG_COST_BUDGET_USD_PER_QUERY": ("cost_budget_usd_per_query", float),
            "RAG_PRICE_USD_PER_1K_TOKENS": ("price_usd_per_1k_tokens", float),
            "RAG_LOG_LEVEL": ("log_level", str),
        }
        for env_name, (attr, cast) in env_map.items():
            if os.environ.get(env_name):
                setattr(settings, attr, cast(os.environ[env_name]))
        settings.api_key = os.environ.get("RAG_API_KEY") or None
        return settings

    @property
    def weights(self) -> dict[str, float]:
        raw = {"bm25": self.weight_bm25, "tfidf": self.weight_tfidf, "dense": self.weight_dense}
        total = sum(raw.values()) or 1.0
        return {k: v / total for k, v in raw.items()}


DEFAULT_GATE_THRESHOLDS = {
    "recall_at_k": 0.85,
    "mrr": 0.80,
    "keyword_coverage": 0.70,
    "citation_precision": 0.80,
    "refusal_accuracy": 0.90,
    "grounding_score": 0.95,
}


def load_gate_thresholds(path: str | Path | None = None) -> dict[str, float]:
    thresholds = dict(DEFAULT_GATE_THRESHOLDS)
    if path and Path(path).exists():
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        thresholds.update(data.get("thresholds", data))
    return {k: float(v) for k, v in thresholds.items()}
