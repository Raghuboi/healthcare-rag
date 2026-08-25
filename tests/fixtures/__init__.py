from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from healthcare_rag.application.errors import GenerationUnavailableError
from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.models import ConversationTurn, UserRequest
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.ingestion import (
    CHUNKER_VERSION,
    PARSER_VERSION,
    CanonicalCorpusFile,
    ChunkRecord,
    CorpusSource,
    content_sha256,
    count_tokens,
    json_bytes,
    make_chunk_id,
    make_index_fingerprint,
    write_corpus_manifest,
)
from healthcare_rag.retrieval.embedding import EMBEDDING_DIMENSION
from healthcare_rag.retrieval.indexing import (
    GatewayObject,
    MonographEvidenceSchema,
    WeaviateIndexError,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def unit_vector(dimension: int = EMBEDDING_DIMENSION, slot: int = 0) -> list[float]:
    return [1.0 if index == slot else 0.0 for index in range(dimension)]


class FakeGateway:
    def __init__(
        self,
        ready: bool = True,
        fail_ready: WeaviateIndexError | None = None,
        drop_property: str | None = None,
        drop_upserts: int = 0,
    ) -> None:
        self.objects: dict[UUID, tuple[dict[str, object], tuple[float, ...] | None]] = {}
        self.created_collections: list[str] = []
        self.ready, self.fail_ready = ready, fail_ready
        self.drop_property, self.drop_upserts = drop_property, drop_upserts

    def is_ready(self) -> bool:
        return self.ready

    def server_version(self) -> str:
        return "1.39.0"

    def collection_exists(self, name: str) -> bool:
        return name in self.created_collections

    def collection_config(self, name: str) -> dict[str, object]:
        return MonographEvidenceSchema().canonical_payload()

    def create_collection(self, schema: MonographEvidenceSchema) -> None:
        self.created_collections.append(schema.class_name)

    def delete_collection(self, name: str) -> None:
        self.created_collections.remove(name)
        self.objects.clear()

    def upsert_objects(self, objects: Any) -> None:
        for obj in list(objects)[: -self.drop_upserts or None]:
            properties = dict(obj.properties)
            if self.drop_property is not None:
                properties.pop(self.drop_property, None)
            self.objects[obj.uuid] = (properties, obj.vector)

    def fetch_all_objects(self, *, include_vectors: bool) -> tuple[GatewayObject, ...]:
        return tuple(
            GatewayObject(uuid=u, properties=p, vector=v if include_vectors else None)
            for u, (p, v) in self.objects.items()
        )

    def delete_objects_by_id(self, ids: Any) -> None:
        for item in ids:
            self.objects.pop(item, None)

    def count_objects(self) -> int:
        return len(self.objects)

    def close(self) -> None:
        return None

    def hybrid_search(self, **_kwargs: object) -> tuple[Any, ...]:
        if self.fail_ready is not None:
            raise self.fail_ready
        return ()


@dataclass
class FakeRetriever:
    evidence: tuple[Evidence, ...] = ()
    error: BaseException | None = None
    call_log: tuple[tuple[str, tuple[Product, ...]], ...] = ()

    @property
    def calls(self) -> int:
        return len(self.call_log)

    async def retrieve(self, query: str, products: tuple[Product, ...]) -> tuple[Evidence, ...]:
        self.call_log += ((query, products),)
        if self.error is not None:
            raise self.error
        return self.evidence


@dataclass
class FakeGenerator:
    answer: GeneratedAnswer | None = None
    error: BaseException | None = None
    call_log: tuple[tuple[str, tuple[Evidence, ...]], ...] = ()

    @property
    def calls(self) -> int:
        return len(self.call_log)

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        self.call_log += ((query, evidence),)
        if self.error is not None:
            raise self.error
        if self.answer is None:
            raise GenerationUnavailableError("missing fake answer")
        return self.answer


def request(
    query: str = "How should Lipitor be stored?", *, prior_turns: tuple[ConversationTurn, ...] = ()
) -> UserRequest:
    return UserRequest(query=query, correlation_id="test-correlation", prior_turns=prior_turns)


def _turn(role: Literal["user", "assistant"], text: str) -> ConversationTurn:
    return ConversationTurn(role=role, text=text)


user_turn = partial(_turn, "user")
assistant_turn = partial(_turn, "assistant")


def lipitor_evidence() -> Evidence:
    return Evidence(
        evidence_id="evidence-12345678",
        product=Product.LIPITOR,
        source_revision="revision-1",
        page_numbers=(4,),
        section="Storage",
        text="Store Lipitor between 15 and 30 degrees Celsius.",
        score=1.0,
    )


def metformin_evidence() -> Evidence:
    return Evidence(
        evidence_id="evidence-metformin-01",
        product=Product.METFORMIN,
        source_revision="revision-1",
        page_numbers=(4,),
        section="Dosage",
        text="Metformin dose is 500 mg twice daily with meals.",
        score=1.0,
    )


def grounded_generator(
    evidence: Evidence,
    *,
    text: str = "The monograph says between 15 and 30 degrees Celsius.",
    quote: str = "between 15 and 30 degrees Celsius",
) -> FakeGenerator:
    citation = Citation(evidence_id=evidence.evidence_id, quote=quote)
    claim = GeneratedClaim(text=text, citations=(citation,))
    return FakeGenerator(GeneratedAnswer(claims=(claim,)))


@dataclass(frozen=True)
class CorpusPaths:
    data_dir: Path
    docs_dir: Path
    chunks_dir: Path
    manifest_path: Path


def build_synthetic_corpus(tmp_path: Path) -> CorpusPaths:
    data_dir = tmp_path / "data"
    chunks_dir, docs_dir = data_dir / "chunks", data_dir / "monographs"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    index_fingerprint = make_index_fingerprint(chunk_target=512, chunk_overlap=64)
    sha = content_sha256("synthetic-source-pdf-bytes")
    for product in Product:
        (docs_dir / f"{product.value}.pdf").write_bytes(b"synthetic-source-pdf-bytes")
        chunks = tuple(
            ChunkRecord(
                chunk_id=make_chunk_id(sha, product, (), text),
                product=product,
                source_sha256=sha,
                source_revision=sha[:16],
                content_sha256=content_sha256(text),
                parser_fingerprint=PARSER_VERSION,
                chunker_fingerprint=CHUNKER_VERSION,
                page_numbers=pages,
                text=text,
                contextualized=text,
                token_count=count_tokens(text),
            )
            for text, pages in (
                ("Storage information for the synthetic monograph.", (3,)),
                ("Adverse reactions are listed in the warning section.", (5,)),
            )
        )
        envelope = CanonicalCorpusFile(
            product=product,
            source=CorpusSource(filename=f"{product.value}.pdf", sha256=sha, revision=sha[:16]),
            parser_fingerprint=PARSER_VERSION,
            chunker_fingerprint=CHUNKER_VERSION,
            index_fingerprint=index_fingerprint,
            chunks=chunks,
        )
        (chunks_dir / f"{product.value}.json").write_bytes(json_bytes(envelope))
    write_corpus_manifest(data_dir, data_dir / "manifest.json", index_fingerprint)
    return CorpusPaths(data_dir, docs_dir, chunks_dir, data_dir / "manifest.json")
