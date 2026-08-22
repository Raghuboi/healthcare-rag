"""Optional local Sentence Transformers index and Retriever adapters."""

from __future__ import annotations

import hashlib
import json
from importlib import import_module
from importlib import metadata as package_metadata
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.manifest import atomic_write_bytes
from healthcare_rag.retrieval.dense import (
    DenseIndex,
    DenseIndexMetadata,
    RankedCandidate,
    RetrievalConfig,
    evidence_ids_fingerprint,
    rank_dense,
)
from healthcare_rag.retrieval.fusion import reciprocal_rank_fusion
from healthcare_rag.retrieval.index import LocalCorpusIndex


class DenseUnavailable(RuntimeError):
    """The optional model/index is absent, stale, or malformed."""


class QueryEmbedder(Protocol):
    """Minimal normalized query embedding contract."""

    def encode_one(self, text: str) -> tuple[float, ...]: ...


class LexicalRetriever(Protocol):
    """Minimal first-stage lexical retrieval contract for hybrid fusion."""

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]: ...


class SentenceTransformerEmbedder:
    """Lazy local model wrapper; construction is always explicit operator work."""

    def __init__(self, config: RetrievalConfig) -> None:
        try:
            sentence_transformers = import_module("sentence_transformers")
        except ImportError as error:
            raise DenseUnavailable(
                "dense retrieval is optional; run `uv sync --group retrieval-dense`"
            ) from error
        self._model = sentence_transformers.SentenceTransformer(
            config.model_id,
            revision=config.model_revision,
        )
        self._config = config

    def encode_one(self, text: str) -> tuple[float, ...]:
        """Encode one query as a normalized immutable vector."""
        encoded = self._model.encode(
            [text],
            normalize_embeddings=self._config.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        rows = encoded.tolist()
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], list):
            raise DenseUnavailable("embedding model returned an invalid query matrix")
        return tuple(float(value) for value in rows[0])


class LocalDenseRetriever:
    """Dense retrieval over a prebuilt, fingerprint-validated immutable matrix."""

    def __init__(
        self,
        index: DenseIndex,
        embedder: QueryEmbedder,
        *,
        limit: int = 4,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._limit = limit

    def rank_candidates(
        self, query: str, products: tuple[Product, ...], *, limit: int | None = None
    ) -> tuple[RankedCandidate, ...]:
        """Embed a query and return deterministic dense candidates."""
        vector = self._embedder.encode_one(query)
        return rank_dense(vector, self._index, products, limit or self._limit)

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Return canonical evidence with bounded dense diagnostic scores."""
        return tuple(
            self._index.evidence_by_id[candidate.evidence_id].model_copy(
                update={"score": candidate.normalized_score}
            )
            for candidate in self.rank_candidates(query, products)
        )


class LocalHybridRetriever:
    """Independent BM25 and dense ranks fused only by transparent RRF."""

    def __init__(
        self,
        lexical: LexicalRetriever,
        dense: LocalDenseRetriever,
        dense_index: DenseIndex,
        config: RetrievalConfig,
        *,
        limit: int = 4,
    ) -> None:
        self._lexical = lexical
        self._dense = dense
        self._index = dense_index
        self._config = config
        self._limit = limit

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        """Fuse independent lexical/dense ranks and return bounded canonical evidence."""
        lexical_evidence = await self._lexical.retrieve(query, products)
        lexical_candidates = tuple(
            RankedCandidate(
                evidence_id=item.evidence_id,
                source_rank=rank,
                raw_score=item.score,
                normalized_score=item.score / (1.0 + item.score),
                backend="bm25",
            )
            for rank, item in enumerate(lexical_evidence, start=1)
        )
        dense_candidates = self._dense.rank_candidates(
            query,
            products,
            limit=self._config.candidate_depth,
        )
        fused = reciprocal_rank_fusion(
            {"bm25": lexical_candidates, "dense": dense_candidates},
            rrf_k=self._config.rrf_k,
            weights=self._config.fusion_weights,
            candidate_depth=self._config.candidate_depth,
        )
        return tuple(
            self._index.evidence_by_id[candidate.evidence_id].model_copy(
                update={"score": candidate.normalized_score}
            )
            for candidate in fused[: self._limit]
        )


def build_dense_index(
    corpus: LocalCorpusIndex,
    config: RetrievalConfig,
    output: Path,
) -> DenseIndexMetadata:
    """Explicitly download/load the model, embed the corpus, and write artifacts."""
    try:
        np = import_module("numpy")
        sentence_transformers = import_module("sentence_transformers")
    except ImportError as error:
        raise DenseUnavailable(
            "dense index build requires `uv sync --group retrieval-dense`"
        ) from error
    output.mkdir(parents=True, exist_ok=True)
    evidence_ids = tuple(sorted(corpus.evidence_by_id))
    contextualized_by_id = {
        document.chunk_id: document.contextualized for document in corpus.documents
    }
    texts = [contextualized_by_id[evidence_id] for evidence_id in evidence_ids]
    model = sentence_transformers.SentenceTransformer(
        config.model_id,
        revision=config.model_revision,
    )
    matrix = model.encode(
        texts,
        batch_size=config.batch_size,
        normalize_embeddings=config.normalize_embeddings,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    if tuple(matrix.shape) != (len(evidence_ids), config.dimension):
        raise DenseUnavailable("embedding matrix shape does not match reviewed config")
    matrix = matrix.astype("float32", copy=False)
    matrix_path = output / "embeddings.npy"
    temporary = output / ".embeddings.npy.tmp"
    with temporary.open("wb") as stream:
        np.save(stream, matrix, allow_pickle=False)
    temporary.replace(matrix_path)
    ids_bytes = json.dumps(evidence_ids, indent=2).encode() + b"\n"
    atomic_write_bytes(output / "evidence-ids.json", ids_bytes)
    matrix_sha = hashlib.sha256(matrix_path.read_bytes()).hexdigest()
    ids_fingerprint = evidence_ids_fingerprint(evidence_ids)
    index_fingerprint = hashlib.sha256(
        (
            config.fingerprint
            + corpus.corpus_fingerprint
            + corpus.index_fingerprint
            + ids_fingerprint
        ).encode()
    ).hexdigest()
    metadata = DenseIndexMetadata(
        config_fingerprint=config.fingerprint,
        corpus_fingerprint=corpus.corpus_fingerprint,
        index_fingerprint=index_fingerprint,
        model_id=config.model_id,
        model_revision=config.model_revision,
        tokenizer_id=config.tokenizer_id,
        normalize_embeddings=True,
        dimension=config.dimension,
        library=config.library,
        library_version=package_metadata.version("sentence-transformers"),
        document_count=len(evidence_ids),
        evidence_ids_fingerprint=ids_fingerprint,
        matrix_sha256=matrix_sha,
    )
    atomic_write_bytes(
        output / "metadata.json",
        json.dumps(metadata.model_dump(mode="json"), indent=2, sort_keys=True).encode() + b"\n",
    )
    return metadata


def load_dense_index(
    corpus: LocalCorpusIndex,
    config: RetrievalConfig,
    directory: Path,
) -> DenseIndex:
    """Load a prebuilt matrix only after exact corpus/config/artifact checks."""
    try:
        np = import_module("numpy")
        metadata_payload = json.loads((directory / "metadata.json").read_text())
        ids_payload = json.loads((directory / "evidence-ids.json").read_text())
        matrix_path = directory / "embeddings.npy"
        matrix_bytes = matrix_path.read_bytes()
    except (ImportError, OSError, json.JSONDecodeError) as error:
        raise DenseUnavailable("dense index is not prepared or unreadable") from error
    try:
        index_metadata = DenseIndexMetadata.model_validate(metadata_payload)
    except Exception as error:
        raise DenseUnavailable("dense index metadata is invalid") from error
    if index_metadata.config_fingerprint != config.fingerprint:
        raise DenseUnavailable("dense index config fingerprint mismatch")
    if index_metadata.corpus_fingerprint != corpus.corpus_fingerprint:
        raise DenseUnavailable("dense index corpus fingerprint mismatch")
    if index_metadata.model_revision != config.model_revision:
        raise DenseUnavailable("dense index model revision mismatch")
    if hashlib.sha256(matrix_bytes).hexdigest() != index_metadata.matrix_sha256:
        raise DenseUnavailable("dense matrix checksum mismatch")
    if not isinstance(ids_payload, list) or not all(isinstance(item, str) for item in ids_payload):
        raise DenseUnavailable("dense evidence id roster is invalid")
    evidence_ids = tuple(ids_payload)
    if evidence_ids_fingerprint(evidence_ids) != index_metadata.evidence_ids_fingerprint:
        raise DenseUnavailable("dense evidence id fingerprint mismatch")
    if evidence_ids != tuple(sorted(corpus.evidence_by_id)):
        raise DenseUnavailable("dense evidence ids do not match canonical corpus")
    try:
        matrix = np.load(BytesIO(matrix_bytes), allow_pickle=False)
        vectors = tuple(tuple(float(value) for value in row) for row in matrix.tolist())
    except (OSError, ValueError, TypeError) as error:
        raise DenseUnavailable("dense matrix is invalid") from error
    return DenseIndex(
        evidence_ids=evidence_ids,
        vectors=vectors,
        evidence_by_id=MappingProxyType(dict(corpus.evidence_by_id)),
        metadata=index_metadata,
    )
