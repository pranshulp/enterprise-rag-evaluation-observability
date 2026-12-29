"""Enterprise knowledge-assistant service with guardrails and tracing."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .documents import chunk_documents, load_documents
from .embeddings import TfidfIndex
from .providers import LocalExtractiveProvider
from .tracing import Timer, Trace, TraceLogger, new_trace_id, utc_now


class RagService:
    def __init__(self, documents_dir: str | Path, trace_path: str | Path | None = None):
        self.documents = load_documents(documents_dir)
        self.chunks = chunk_documents(self.documents)
        self.index = TfidfIndex(self.chunks)
        self.provider = LocalExtractiveProvider()
        self.logger = TraceLogger(trace_path)

    def query(self, question: str, top_k: int = 3) -> dict:
        with Timer() as timer:
            retrieved = self.index.search(question, top_k=top_k)
            result = self.provider.answer(question, retrieved)
        refused = result.answer.startswith("I do not have enough evidence")
        trace = Trace(
            trace_id=new_trace_id(),
            timestamp_utc=utc_now(),
            question=question,
            retrieved_chunk_ids=[item["chunk"].chunk_id for item in retrieved],
            retrieval_scores=[item["score"] for item in retrieved],
            citations=result.citations,
            refused=refused,
            provider=result.provider,
            mode=result.mode,
            latency_ms=round(timer.elapsed_ms, 3),
            input_tokens_estimate=result.input_tokens_estimate,
            output_tokens_estimate=result.output_tokens_estimate,
            estimated_cost_usd=result.estimated_cost_usd,
        )
        self.logger.record(trace)
        return {
            "question": question,
            "answer": result.answer,
            "citations": result.citations,
            "refused": refused,
            "provider": result.provider,
            "mode": result.mode,
            "retrieved": [
                {
                    "chunk_id": item["chunk"].chunk_id,
                    "doc_id": item["chunk"].doc_id,
                    "title": item["chunk"].title,
                    "score": item["score"],
                    "text": item["chunk"].text,
                }
                for item in retrieved
            ],
            "observability": {
                "trace_id": trace.trace_id,
                "latency_ms": trace.latency_ms,
                "input_tokens_estimate": trace.input_tokens_estimate,
                "output_tokens_estimate": trace.output_tokens_estimate,
                "estimated_cost_usd": trace.estimated_cost_usd,
            },
        }
