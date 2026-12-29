"""Local sparse TF-IDF vectors and cosine search.

These are lexical vectors, not neural embeddings. They let the project run
offline with no API key while keeping the same retrieval interface a dense
embedding model would use.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .documents import Chunk

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "should", "that", "the", "to",
    "what", "when", "where", "which", "who", "why", "with",
}


def stem(token: str) -> str:
    """Very light suffix stemming so approve/approved/approval and
    require/requires match. Consistent on query and document sides."""
    if len(token) > 5 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 6 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 5 and token.endswith("ed"):
        token = token[:-2]
    if len(token) > 7 and token.endswith("al"):
        token = token[:-2]
    if len(token) > 4 and token.endswith("es"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s"):
        token = token[:-1]
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [
        stem(token)
        for token in re.findall(r"[a-z0-9][a-z0-9_-]*", text.lower())
        if token not in STOPWORDS and len(token) > 1
    ]


class TfidfIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        document_frequency: Counter[str] = Counter()
        tokenized = []
        for chunk in chunks:
            tokens = tokenize(f"{chunk.title} {chunk.text}")
            tokenized.append(tokens)
            document_frequency.update(set(tokens))
        total = max(len(chunks), 1)
        self.idf = {
            term: math.log((1 + total) / (1 + count)) + 1.0
            for term, count in document_frequency.items()
        }
        self.vectors = [self._vectorize(tokens) for tokens in tokenized]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vector = {
            term: (1.0 + math.log(count)) * self.idf.get(term, 1.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
        return {term: value / norm for term, value in vector.items()}

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query_vector = self._vectorize(tokenize(query))
        scored = []
        for chunk, vector in zip(self.chunks, self.vectors):
            score = sum(query_vector.get(term, 0.0) * value for term, value in vector.items())
            scored.append({"chunk": chunk, "score": round(score, 4)})
        return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]
