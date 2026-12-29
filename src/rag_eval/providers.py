"""Answer-provider abstraction.

The default provider is local and extractive: it selects sentences from the
retrieved chunks and cites them. A hosted LLM provider can implement the same
interface later, but this repository does not require or use an API key.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .documents import split_sentences
from .embeddings import tokenize


@dataclass(frozen=True)
class ProviderResult:
    answer: str
    citations: list[str]
    input_tokens_estimate: int
    output_tokens_estimate: int
    estimated_cost_usd: float
    provider: str
    mode: str


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4)) if text else 0


class LocalExtractiveProvider:
    name = "local-extractive"
    mode = "extractive (no LLM generation)"

    def answer(self, question: str, retrieved: list[dict], min_score: float = 0.08) -> ProviderResult:
        context = "\n".join(item["chunk"].text for item in retrieved)
        if not retrieved or retrieved[0]["score"] < min_score:
            answer = "I do not have enough evidence in the indexed documents to answer that."
            return ProviderResult(
                answer=answer,
                citations=[],
                input_tokens_estimate=estimate_tokens(question + context),
                output_tokens_estimate=estimate_tokens(answer),
                estimated_cost_usd=0.0,
                provider=self.name,
                mode=self.mode,
            )

        query_terms = set(tokenize(question))
        candidates = []
        score_floor = max(min_score, retrieved[0]["score"] * 0.65)
        for rank, item in enumerate(retrieved):
            if item["score"] < score_floor:
                continue
            chunk = item["chunk"]
            for sentence in split_sentences(chunk.text):
                overlap = len(query_terms & set(tokenize(sentence)))
                if overlap:
                    candidates.append((overlap, -rank, sentence, chunk.chunk_id))
        if not candidates:
            answer = "I do not have enough evidence in the indexed documents to answer that."
            return ProviderResult(
                answer, [], estimate_tokens(question + context), estimate_tokens(answer),
                0.0, self.name, self.mode,
            )

        best_overlap = max(c[0] for c in candidates)
        overlap_floor = max(2, -(-best_overlap * 3 // 5))  # ceil(0.6 * best)
        candidates = [c for c in candidates if c[0] >= overlap_floor] or candidates
        selected = []
        citations = []
        for _, _, sentence, chunk_id in sorted(candidates, reverse=True):
            clean = re.sub(r"\s+", " ", sentence).strip()
            if clean not in selected:
                selected.append(clean)
            if chunk_id not in citations:
                citations.append(chunk_id)
            if len(selected) >= 3:
                break
        citation_text = " ".join(f"[{citation}]" for citation in citations)
        answer = " ".join(selected) + f" {citation_text}"
        return ProviderResult(
            answer=answer,
            citations=citations,
            input_tokens_estimate=estimate_tokens(question + context),
            output_tokens_estimate=estimate_tokens(answer),
            estimated_cost_usd=0.0,
            provider=self.name,
            mode=self.mode,
        )
