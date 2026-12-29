"""Citation verification: every answer sentence must be supported by a
cited chunk. Support is exact containment or high token containment, which
is the right check for extractive answers and a first gate for generated
answers behind the provider abstraction."""
from __future__ import annotations

import re

from .documents import split_sentences
from .embeddings import tokenize

_CITATION = re.compile(r"\[[a-z0-9][a-z0-9_-]*:\d+\]", re.I)


def verify_citations(answer: str, citations: list[str],
                     chunk_text_by_id: dict[str, str],
                     min_containment: float = 0.6) -> dict:
    clean = _CITATION.sub("", answer).strip()
    sentences = split_sentences(clean)
    if not sentences or not citations:
        return {"grounded": False, "grounding_score": 0.0,
                "sentences_checked": len(sentences), "unsupported_sentences": sentences}
    cited_texts = [chunk_text_by_id.get(c, "") for c in citations]
    unsupported = []
    for sentence in sentences:
        sentence_tokens = set(tokenize(sentence))
        supported = False
        for text in cited_texts:
            if sentence.lower() in text.lower():
                supported = True
                break
            chunk_tokens = set(tokenize(text))
            if sentence_tokens and len(sentence_tokens & chunk_tokens) / len(sentence_tokens) >= min_containment:
                supported = True
                break
        if not supported:
            unsupported.append(sentence)
    score = (len(sentences) - len(unsupported)) / len(sentences)
    return {"grounded": not unsupported, "grounding_score": round(score, 4),
            "sentences_checked": len(sentences), "unsupported_sentences": unsupported}
