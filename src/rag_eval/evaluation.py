"""Retrieval, citation, groundedness and refusal evaluation."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from .service import RagService


def evaluate(service: RagService, questions_path: str | Path, top_k: int = 3) -> dict:
    cases = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        result = service.query(case["question"], top_k=top_k)
        retrieved_doc_ids = [item["doc_id"] for item in result["retrieved"]]
        expected_docs = set(case.get("expected_doc_ids", []))
        answerable = bool(case.get("answerable", True))
        recall_at_k = (
            len(expected_docs & set(retrieved_doc_ids)) / len(expected_docs)
            if expected_docs else None
        )
        reciprocal_rank = 0.0
        for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
            if doc_id in expected_docs:
                reciprocal_rank = 1.0 / rank
                break
        expected_keywords = [k.lower() for k in case.get("expected_keywords", [])]
        keyword_coverage = (
            sum(1 for k in expected_keywords if k in result["answer"].lower())
            / len(expected_keywords)
            if expected_keywords else None
        )
        citation_doc_ids = {c.split(":")[0] for c in result["citations"]}
        citation_precision = (
            len(citation_doc_ids & expected_docs) / len(citation_doc_ids)
            if citation_doc_ids and expected_docs else None
        )
        refusal_correct = (result["refused"] is True) if not answerable else (result["refused"] is False)
        rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "answerable": answerable,
                "refused": result["refused"],
                "refusal_correct": refusal_correct,
                "retrieved_doc_ids": retrieved_doc_ids,
                "recall_at_k": recall_at_k,
                "reciprocal_rank": reciprocal_rank if expected_docs else None,
                "keyword_coverage": keyword_coverage,
                "citation_precision": citation_precision,
                "latency_ms": result["observability"]["latency_ms"],
                "estimated_cost_usd": result["observability"]["estimated_cost_usd"],
            }
        )

    def mean(key: str):
        values = [row[key] for row in rows if row[key] is not None]
        return round(statistics.fmean(values), 4) if values else None

    return {
        "dataset": "self-written enterprise operations sample documents and questions",
        "questions": len(rows),
        "top_k": top_k,
        "recall_at_k": mean("recall_at_k"),
        "mrr": mean("reciprocal_rank"),
        "keyword_coverage": mean("keyword_coverage"),
        "citation_precision": mean("citation_precision"),
        "refusal_accuracy": round(
            sum(row["refusal_correct"] for row in rows) / len(rows), 4
        ) if rows else 0.0,
        "mean_latency_ms": mean("latency_ms"),
        "total_estimated_cost_usd": round(sum(row["estimated_cost_usd"] for row in rows), 6),
        "rows": rows,
    }
