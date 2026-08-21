"""Local monograph retrieval with deterministic lexical scoring."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import TypedDict, cast

from healthcare_rag.application.errors import RetrievalFailure
from healthcare_rag.domain.models import Evidence, Product

_TOKEN = re.compile(r"[a-z0-9]+")


class ChunkRow(TypedDict, total=False):
    id: int
    id_: int
    text: str
    contextualized: str
    page_numbers: list[int]
    doc_source: str
    chunk_id: str
    source_revision: str


def _tokens(value: str) -> list[str]:
    return _TOKEN.findall(value.casefold())


def _stable_id(product: Product, revision: str, text: str, pages: tuple[int, ...]) -> str:
    material = "\0".join(
        (product.value, revision, ",".join(map(str, pages)), " ".join(text.split()))
    )
    return hashlib.sha256(material.encode()).hexdigest()[:24]


class JsonMonographRetriever:
    """Retrieve from bundled chunks without network, model downloads, or persistence."""

    def __init__(self, data_dir: Path, docs_dir: Path, limit: int = 4) -> None:
        self._data_dir = data_dir
        self._docs_dir = docs_dir
        self._limit = limit

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        query_counts = Counter(_tokens(query))
        if not query_counts:
            return ()
        candidates: list[Evidence] = []
        for product in products:
            rows, fallback_revision = self._load(product)
            document_frequency: Counter[str] = Counter()
            tokenized = [_tokens(row.get("contextualized") or row.get("text", "")) for row in rows]
            for tokens in tokenized:
                document_frequency.update(set(tokens))
            total = max(len(rows), 1)
            average_document_length = sum(map(len, tokenized)) / total
            for row, tokens in zip(rows, tokenized, strict=True):
                score = self._bm25(
                    query_counts,
                    tokens,
                    document_frequency,
                    total,
                    average_document_length,
                )
                if score <= 0:
                    continue
                text = row.get("contextualized") or row.get("text", "")
                pages = tuple(row.get("page_numbers", []))
                revision = row.get("source_revision") or fallback_revision
                evidence_id = row.get("chunk_id") or _stable_id(product, revision, text, pages)
                candidates.append(
                    Evidence(
                        evidence_id=evidence_id,
                        product=product,
                        source_revision=revision,
                        page_numbers=pages,
                        text=text,
                        score=score,
                    )
                )
        return tuple(sorted(candidates, key=lambda item: item.score, reverse=True)[: self._limit])

    def _load(self, product: Product) -> tuple[list[ChunkRow], str]:
        chunk_path = self._data_dir / f"chunks_{product.value}.json"
        pdf_path = self._docs_dir / f"{product.value}.pdf"
        try:
            payload: object = json.loads(chunk_path.read_text())
            if isinstance(payload, dict):
                payload = payload.get("chunks")
            if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
                raise TypeError("chunk corpus must contain a chunk array")
            rows = cast(list[ChunkRow], payload)
            revision = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:16]
        except (OSError, json.JSONDecodeError, TypeError) as error:
            raise RetrievalFailure(f"invalid local corpus for {product.value}") from error
        return rows, revision

    @staticmethod
    def _bm25(
        query: Counter[str],
        document: list[str],
        document_frequency: Counter[str],
        total_documents: int,
        average_document_length: float,
    ) -> float:
        frequencies = Counter(document)
        length = max(len(document), 1)
        score = 0.0
        for token, query_frequency in query.items():
            term_frequency = frequencies[token]
            if not term_frequency:
                continue
            inverse_document_frequency = math.log(
                1
                + (total_documents - document_frequency[token] + 0.5)
                / (document_frequency[token] + 0.5)
            )
            normalized = (term_frequency * 2.2) / (
                term_frequency + 1.2 * (0.25 + 0.75 * length / max(average_document_length, 1.0))
            )
            score += inverse_document_frequency * normalized * query_frequency
        return score
