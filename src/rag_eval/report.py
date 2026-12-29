"""Static HTML evaluation/observability dashboard."""
from __future__ import annotations

import html
from pathlib import Path


def write_dashboard(metrics: dict, path: str | Path) -> Path:
    summary_keys = [
        "documents", "chunks", "questions", "answerable_questions",
        "unanswerable_questions", "top_k", "recall_at_k", "mrr",
        "keyword_coverage", "citation_precision", "grounding_score",
        "refusal_accuracy", "mean_latency_ms", "total_estimated_cost_usd",
    ]
    summary = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(metrics.get(k)))}</td></tr>"
        for k in summary_keys
    )
    rows = ""
    for row in metrics["rows"]:
        rows += (
            "<tr>"
            f"<td>{html.escape(row['id'])}</td>"
            f"<td>{html.escape(row['question'])}</td>"
            f"<td>{html.escape(', '.join(row['retrieved_doc_ids']))}</td>"
            f"<td>{row['recall_at_k']}</td><td>{row['keyword_coverage']}</td>"
            f"<td>{row.get('citation_precision')}</td><td>{row.get('grounding_score')}</td>"
            f"<td>{row['refused']}</td><td>{row['latency_ms']}</td></tr>"
        )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>RAG Evaluation and Observability Report</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 20px;color:#17202a}}
table{{border-collapse:collapse;width:100%;margin:16px 0}}td,th{{border:1px solid #d5dbe1;padding:8px;text-align:left}}
.note{{background:#fff4d6;padding:12px;border-radius:8px}}
</style></head><body>
<h1>RAG Evaluation and Observability Report</h1>
<p class="note">Hybrid retrieval (BM25 + TF-IDF + hashing embeddings) with reranking; local extractive answers over self-written sample documents.
No hosted LLM was called; estimated cost is therefore USD 0 for this run.</p>
<h2>Summary</h2><table>{summary}</table>
<h2>Per-question results</h2>
<table><tr><th>ID</th><th>Question</th><th>Retrieved docs</th><th>Recall@k</th>
<th>Keyword coverage</th><th>Citation precision</th><th>Grounding</th><th>Refused</th><th>Latency ms</th></tr>{rows}</table>
</body></html>
"""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    return output
