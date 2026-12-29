"""Enterprise knowledge-assistant service: hybrid retrieval, reranking,
guardrails, cache, rate limiting, budgets, metrics and tracing."""
from __future__ import annotations

import time
from pathlib import Path

from .config import Settings
from .documents import chunk_documents, load_documents
from .guardrails import detect_injection, redact_pii
from .ops import Metrics, RateLimitExceeded, ResponseCache, TokenBucketLimiter, get_logger
from .providers import LocalExtractiveProvider, estimate_tokens
from .retrieval import HybridRetriever
from .tracing import Trace, TraceLogger, new_trace_id, utc_now
from .verification import verify_citations

REFUSAL = "I do not have enough evidence in the indexed documents to answer that."


class RagService:
    def __init__(self, documents_dir: str | Path, trace_path: str | Path | None = None,
                 settings: Settings | None = None, provider=None):
        self.settings = settings or Settings.from_env()
        self.documents = load_documents(documents_dir)
        all_chunks = chunk_documents(self.documents)
        # Document-instruction guardrail: chunks carrying injection-style
        # instructions are excluded from the index and counted, never served.
        self.flagged_chunks = []
        self.chunks = []
        for chunk in all_chunks:
            finding = detect_injection(chunk.text)
            if finding.flagged:
                self.flagged_chunks.append({"chunk_id": chunk.chunk_id, "reasons": finding.reasons})
            else:
                self.chunks.append(chunk)
        self.retriever = HybridRetriever(
            self.chunks, weights=self.settings.weights,
            candidate_pool=self.settings.candidate_pool)
        self.index = self.retriever.tfidf  # backwards-compatible handle
        self.provider = provider or LocalExtractiveProvider()
        self.logger = TraceLogger(trace_path)
        self.log = get_logger(level=self.settings.log_level)
        self.cache = ResponseCache(self.settings.cache_ttl_seconds,
                                   self.settings.cache_max_entries)
        self.limiter = TokenBucketLimiter(self.settings.rate_limit_capacity,
                                          self.settings.rate_limit_refill_per_second)
        self.metrics = Metrics()
        self.metrics.inc("rag_indexed_documents", len(self.documents))
        self.metrics.inc("rag_indexed_chunks", len(self.chunks))
        self.metrics.inc("rag_flagged_chunks_excluded", len(self.flagged_chunks))

    @property
    def ready(self) -> bool:
        return bool(self.documents and self.chunks)

    def query(self, question: str, top_k: int = 3, client_id: str = "local",
              request_id: str | None = None) -> dict:
        started = time.perf_counter()
        trace_id = new_trace_id()
        request_id = request_id or trace_id
        top_k = max(1, min(int(top_k), 10))
        redacted = redact_pii(question)
        safe_question = redacted.text
        if redacted.total:
            self.metrics.inc("rag_pii_redactions_total", redacted.total)
        try:
            self.limiter.allow(client_id)
        except RateLimitExceeded:
            self.metrics.inc("rag_rate_limited_total")
            self.log.warning("rate limited", extra={
                "trace_id": trace_id, "request_id": request_id, "client_id": client_id})
            raise
        cache_key = f"{top_k}:{safe_question.strip().lower()}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            self.metrics.inc("rag_cache_hits_total")
            self.metrics.inc("rag_queries_total")
            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            cached["observability"].update({
                "trace_id": trace_id, "request_id": request_id,
                "latency_ms": latency_ms, "cache_hit": True})
            self.metrics.observe_latency(latency_ms)
            self._record(trace_id, request_id, safe_question, cached, latency_ms,
                         cache_hit=True, pii=redacted.total)
            return cached
        self.metrics.inc("rag_cache_misses_total")
        self.metrics.inc("rag_queries_total")

        guardrail_flags: list[str] = []
        injection = detect_injection(question)
        retrieved: list[dict] = []
        expansion_terms: list[str] = []
        budget_exceeded = False
        refusal_reason = None

        if injection.flagged:
            guardrail_flags.extend(f"query_injection:{r}" for r in injection.reasons)
            self.metrics.inc("rag_guardrail_flags_total", len(injection.reasons))
            answer, citations, refused = REFUSAL, [], True
            refusal_reason = "prompt_injection_guardrail"
            in_tokens, out_tokens, cost = estimate_tokens(safe_question), estimate_tokens(answer), 0.0
        else:
            retrieved, info = self.retriever.search(safe_question, top_k=top_k)
            expansion_terms = info["expansion_terms"]
            context = "\n".join(item["chunk"].text for item in retrieved)
            in_tokens = estimate_tokens(safe_question + context)
            estimated_cost = in_tokens / 1000 * self.settings.price_usd_per_1k_tokens
            elapsed_ms = (time.perf_counter() - started) * 1000
            if estimated_cost > self.settings.cost_budget_usd_per_query:
                budget_exceeded, refusal_reason = True, "cost_budget_exceeded"
                answer, citations, refused = REFUSAL, [], True
                out_tokens, cost = estimate_tokens(answer), 0.0
            elif elapsed_ms > self.settings.latency_budget_ms:
                budget_exceeded, refusal_reason = True, "latency_budget_exceeded"
                answer, citations, refused = REFUSAL, [], True
                out_tokens, cost = estimate_tokens(answer), 0.0
            else:
                result = self.provider.answer(safe_question, retrieved,
                                              min_score=self.settings.min_score)
                answer_redacted = redact_pii(result.answer)
                if answer_redacted.total:
                    self.metrics.inc("rag_pii_redactions_total", answer_redacted.total)
                    guardrail_flags.append("answer_pii_redacted")
                answer, citations = answer_redacted.text, result.citations
                refused = answer.startswith("I do not have enough evidence")
                if refused:
                    refusal_reason = "insufficient_evidence"
                in_tokens = result.input_tokens_estimate
                out_tokens = result.output_tokens_estimate
                cost = result.estimated_cost_usd

        chunk_text = {item["chunk"].chunk_id: item["chunk"].text for item in retrieved}
        verification = (verify_citations(answer, citations, chunk_text)
                        if not refused else
                        {"grounded": None, "grounding_score": None,
                         "sentences_checked": 0, "unsupported_sentences": []})
        if verification["grounded"] is False:
            guardrail_flags.append("citation_verification_failed")
            self.metrics.inc("rag_guardrail_flags_total")
            answer, citations, refused = REFUSAL, [], True
            refusal_reason = "citation_verification_failed"

        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        if latency_ms > self.settings.latency_budget_ms:
            budget_exceeded = True
        if budget_exceeded:
            self.metrics.inc("rag_budget_exceeded_total")
        if refused:
            self.metrics.inc("rag_refusals_total")
        self.metrics.inc("rag_estimated_cost_usd_total", cost)
        self.metrics.observe_latency(latency_ms)

        response = {
            "question": safe_question,
            "answer": answer,
            "citations": citations,
            "refused": refused,
            "refusal_reason": refusal_reason,
            "provider": self.provider.name,
            "mode": self.provider.mode,
            "guardrails": {
                "flags": guardrail_flags,
                "pii_redactions": redacted.total,
                "flagged_chunks_excluded": len(self.flagged_chunks),
            },
            "verification": verification,
            "retrieval": {"expansion_terms": expansion_terms,
                          "weights": self.settings.weights, "reranked": True},
            "retrieved": [
                {
                    "chunk_id": item["chunk"].chunk_id,
                    "doc_id": item["chunk"].doc_id,
                    "title": item["chunk"].title,
                    "score": item["score"],
                    "scores": {"bm25": item["bm25"], "tfidf": item["tfidf"],
                               "dense": item["dense"], "fused": item["fused_score"],
                               "rerank": item["rerank_score"]},
                    "text": redact_pii(item["chunk"].text).text,
                }
                for item in retrieved
            ],
            "observability": {
                "trace_id": trace_id,
                "request_id": request_id,
                "latency_ms": latency_ms,
                "input_tokens_estimate": in_tokens,
                "output_tokens_estimate": out_tokens,
                "estimated_cost_usd": cost,
                "cache_hit": False,
                "budget_exceeded": budget_exceeded,
                "latency_budget_ms": self.settings.latency_budget_ms,
                "cost_budget_usd_per_query": self.settings.cost_budget_usd_per_query,
            },
        }
        self.cache.put(cache_key, response)
        self._record(trace_id, request_id, safe_question, response, latency_ms,
                     cache_hit=False, pii=redacted.total)
        self.log.info("query completed", extra={
            "trace_id": trace_id, "request_id": request_id, "client_id": client_id,
            "latency_ms": latency_ms, "refused": refused, "cache_hit": False,
            "guardrail": ",".join(guardrail_flags) or None})
        return response

    def _record(self, trace_id, request_id, safe_question, response, latency_ms,
                cache_hit, pii):
        obs = response["observability"]
        self.logger.record(Trace(
            trace_id=trace_id, timestamp_utc=utc_now(), question=safe_question,
            retrieved_chunk_ids=[r["chunk_id"] for r in response["retrieved"]],
            retrieval_scores=[r["score"] for r in response["retrieved"]],
            citations=response["citations"], refused=response["refused"],
            provider=response["provider"], mode=response["mode"],
            latency_ms=latency_ms,
            input_tokens_estimate=obs["input_tokens_estimate"],
            output_tokens_estimate=obs["output_tokens_estimate"],
            estimated_cost_usd=obs["estimated_cost_usd"],
            request_id=request_id, cache_hit=cache_hit,
            guardrail_flags=response["guardrails"]["flags"],
            pii_redactions=pii,
            grounding_score=response["verification"]["grounding_score"],
            budget_exceeded=obs["budget_exceeded"],
            expansion_terms=response["retrieval"]["expansion_terms"],
        ))

    def metrics_text(self) -> str:
        return self.metrics.render_prometheus(extra={
            "rag_cache_hits": float(self.cache.hits),
            "rag_cache_misses": float(self.cache.misses),
            "rag_cache_hit_rate": self.cache.hit_rate,
            "rag_cache_entries": float(len(self.cache._entries)),
        })
