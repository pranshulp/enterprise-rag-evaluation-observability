"""Hybrid retrieval: BM25 + TF-IDF + dense-style hashing embeddings,
query rewriting/expansion and a reranking stage.

Honesty note: the "dense" vectors are signed feature-hashing vectors over
tokens, bigrams and character trigrams built locally. They behave like a
dense embedding space (fixed dimension, cosine similarity) and sit behind
the same interface a neural embedding provider would use, but they are not
a trained neural model and need no API key.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from .documents import Chunk
from .embeddings import TfidfIndex, tokenize

# Abbreviation / synonym expansion applied to the query before retrieval.
EXPANSIONS: dict[str, list[str]] = {
    "kpi": ["key", "performance", "indicator", "metrics"],
    "kpis": ["key", "performance", "indicators", "metrics"],
    "hr": ["human", "resources", "people", "onboarding"],
    "mfa": ["multi", "factor", "authentication"],
    "sla": ["service", "level", "agreement", "response", "time"],
    "po": ["purchase", "order"],
    "pii": ["personal", "data"],
    "gdpr": ["personal", "data", "retention", "privacy"],
    "sev1": ["severity", "one", "critical", "incident"],
    "sev2": ["severity", "two", "major", "incident"],
    "rca": ["root", "cause", "analysis", "post", "incident", "review"],
    "approve": ["approval", "approved"],
    "approval": ["approve", "approved"],
    "cost": ["estimated", "eur", "price", "spend"],
    "price": ["cost", "eur"],
    "vendor": ["supplier"],
    "supplier": ["vendor"],
    "employee": ["staff", "joiner"],
    "joiner": ["employee", "onboarding", "starter"],
    "starter": ["joiner", "onboarding", "employee"],
    "delete": ["deletion", "retention", "remove", "removed"],
    "keep": ["retention", "retain", "retained"],
    "retain": ["retention", "kept"],
    "outage": ["incident", "downtime"],
    "downtime": ["unplanned", "availability"],
    "login": ["access", "authentication", "account"],
    "password": ["authentication", "credential", "credentials"],
    "buy": ["procurement", "purchase", "order"],
    "buying": ["procurement", "purchase"],
    "hire": ["onboarding", "joiner", "recruitment"],
    "hiring": ["onboarding", "joiner"],
    "budget": ["finance", "approval", "spend"],
    "invoice": ["finance", "payment", "procurement"],
    "pay": ["payment", "finance"],
    "payment": ["finance", "invoice"],
    "security": ["access", "authentication", "mfa"],
    "urgent": ["escalated", "same", "working", "day", "severity"],
    "escalate": ["escalated", "escalation"],
    "fix": ["maintenance", "repair", "inspected"],
    "broken": ["fault", "faults", "downtime"],
    "fault": ["faults", "maintenance"],
    "remove": ["removed", "deletion", "access"],
    "access": ["account", "login"],
    "records": ["documents", "data", "retention"],
    "document": ["documents"],
    "documents": ["document"],
    "check": ["checked", "verify", "verification", "review"],
    "verify": ["verification", "checked"],
    "review": ["reviewed", "check"],
    "morning": ["daily"],
    "daily": ["every", "morning"],
    "how long": ["retention", "period", "days", "years"],
    "how quickly": ["within", "hours", "response"],
    "how fast": ["within", "hours", "response"],
}


def expand_query(question: str) -> tuple[str, list[str]]:
    """Return (expanded query text, expansion terms added)."""
    lowered = question.lower()
    added: list[str] = []
    for phrase, terms in EXPANSIONS.items():
        if " " in phrase and phrase in lowered:
            added.extend(terms)
    for token in tokenize(question):
        added.extend(EXPANSIONS.get(token, []))
    original = set(tokenize(question))
    unique = [t for t in dict.fromkeys(added) if t not in original]
    expanded = question + (" " + " ".join(unique) if unique else "")
    return expanded, unique


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tokenized = [tokenize(f"{c.title} {c.text}") for c in chunks]
        self.doc_len = [len(t) for t in self.tokenized]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 1.0
        df: Counter[str] = Counter()
        for tokens in self.tokenized:
            df.update(set(tokens))
        total = max(len(chunks), 1)
        self.idf = {
            term: math.log(1 + (total - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }
        self.term_freqs = [Counter(t) for t in self.tokenized]

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for freqs, length in zip(self.term_freqs, self.doc_len):
            score = 0.0
            for term in terms:
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                score += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / denom
            out.append(score)
        return out


class HashingEmbeddingIndex:
    """Fixed-dimension signed feature-hashing vectors (dense-style)."""

    def __init__(self, chunks: list[Chunk], dimensions: int = 256):
        self.chunks = chunks
        self.dimensions = dimensions
        self.vectors = [self._embed(f"{c.title} {c.text}") for c in chunks]

    def _features(self, text: str) -> list[str]:
        tokens = tokenize(text)
        features = list(tokens)
        features += [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for token in tokens:
            padded = f"#{token}#"
            features += [padded[i:i + 3] for i in range(len(padded) - 2)]
        return features

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for feature in self._features(text):
            digest = hashlib.md5(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            weight = 1.0 if "_" not in feature and len(feature) > 3 else 0.5
            vector[index] += sign * weight
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def scores(self, query: str) -> list[float]:
        query_vector = self._embed(query)
        return [
            sum(q * v for q, v in zip(query_vector, vector))
            for vector in self.vectors
        ]


class HybridRetriever:
    """Fuse BM25, TF-IDF and hashing-embedding scores, then rerank."""

    def __init__(self, chunks: list[Chunk], weights: dict[str, float] | None = None,
                 candidate_pool: int = 16):
        self.chunks = chunks
        self.weights = weights or {"bm25": 0.40, "tfidf": 0.35, "dense": 0.25}
        self.candidate_pool = candidate_pool
        self.tfidf = TfidfIndex(chunks)
        self.bm25 = BM25Index(chunks)
        self.dense = HashingEmbeddingIndex(chunks)

    def _component_scores(self, expanded_query: str) -> list[dict]:
        tfidf_hits = {id(h["chunk"]): h["score"]
                      for h in self.tfidf.search(expanded_query, top_k=len(self.chunks))}
        bm25_raw = self.bm25.scores(expanded_query)
        dense_raw = self.dense.scores(expanded_query)
        rows = []
        for chunk, bm25, dense in zip(self.chunks, bm25_raw, dense_raw):
            rows.append({
                "chunk": chunk,
                # Saturating normalisation keeps BM25 on a 0..1 scale so an
                # absolute refusal threshold stays meaningful.
                "bm25": bm25 / (bm25 + 4.0) if bm25 > 0 else 0.0,
                "tfidf": max(tfidf_hits.get(id(chunk), 0.0), 0.0),
                "dense": max(dense, 0.0),
            })
        return rows

    def rerank(self, question: str, candidates: list[dict]) -> list[dict]:
        """Second stage: exact phrase, title overlap and best-sentence
        coverage of the *original* (unexpanded) question terms."""
        from .documents import split_sentences

        query_terms = set(tokenize(question))
        phrase = re.sub(r"\s+", " ", question.lower()).strip(" ?.")
        for item in candidates:
            chunk = item["chunk"]
            title_terms = set(tokenize(chunk.title))
            title_overlap = len(query_terms & title_terms) / len(query_terms) if query_terms else 0.0
            sentence_cover = 0.0
            for sentence in split_sentences(chunk.text):
                terms = set(tokenize(sentence))
                if query_terms:
                    sentence_cover = max(sentence_cover, len(query_terms & terms) / len(query_terms))
            phrase_bonus = 1.0 if len(phrase) > 12 and phrase in chunk.text.lower() else 0.0
            item["rerank_score"] = round(
                0.70 * item["fused_score"] + 0.15 * sentence_cover
                + 0.10 * title_overlap + 0.05 * phrase_bonus, 4)
            item["score"] = item["rerank_score"]
        return sorted(candidates, key=lambda i: i["rerank_score"], reverse=True)

    def search(self, question: str, top_k: int = 3) -> tuple[list[dict], dict]:
        expanded, added = expand_query(question)
        rows = self._component_scores(expanded)
        for row in rows:
            row["fused_score"] = round(
                self.weights["bm25"] * row["bm25"]
                + self.weights["tfidf"] * row["tfidf"]
                + self.weights["dense"] * row["dense"], 4)
            for key in ("bm25", "tfidf", "dense"):
                row[key] = round(row[key], 4)
        pool = sorted(rows, key=lambda r: r["fused_score"], reverse=True)
        pool = pool[:max(self.candidate_pool, top_k)]
        ranked = self.rerank(question, pool)
        info = {"expanded_query": expanded, "expansion_terms": added,
                "weights": dict(self.weights)}
        return ranked[:top_k], info
