"""Document loading and chunking."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str


def load_documents(directory: str | Path) -> list[Document]:
    documents = []
    for path in sorted(Path(directory).glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        first_line = text.splitlines()[0] if text else path.stem
        title = first_line.lstrip("# ").strip() or path.stem
        body = "\n".join(text.splitlines()[1:]).strip() if first_line.startswith("#") else text
        documents.append(
            Document(doc_id=path.stem, title=title, text=body, source=path.name)
        )
    return documents


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.replace("#", " ")).strip()
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]


def chunk_document(document: Document, max_words: int = 90, overlap_sentences: int = 1) -> list[Chunk]:
    sentences = split_sentences(document.text)
    chunks: list[Chunk] = []
    current: list[str] = []
    current_words = 0

    def flush() -> None:
        if current:
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}:{len(chunks) + 1}",
                    doc_id=document.doc_id,
                    title=document.title,
                    text=" ".join(current),
                    source=document.source,
                )
            )

    for sentence in sentences:
        words = len(sentence.split())
        if current and current_words + words > max_words:
            flush()
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_words = sum(len(s.split()) for s in current)
        current.append(sentence)
        current_words += words
    flush()
    return chunks


def chunk_documents(documents: list[Document]) -> list[Chunk]:
    return [chunk for document in documents for chunk in chunk_document(document)]
