"""Structured semantic query rewriter adapter contract tests.

Covers the optional-provider pattern (settings-gated factory, typed faults,
configured-not-runnable provider channel), the mandatory deterministic
fallback, and the failure behavior of the rewrite provider: timeout,
malformed, unavailable, and malicious outputs all fall back to the
deterministic rewrite — never a partial or unsafe variant — and
``asyncio.CancelledError``/unexpected defects propagate. The provider SDK is
NOT linked in this build (Import Linter confinement; ``PROVIDER_SDK_LINKED``
is ``False``), so the provider channel is exercised through
:class:`SemanticQueryRewriter` stand-ins and the factory's fail-closed
resolution, exactly like the live adapter would be.
"""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from healthcare_rag.adapters.retrieval import query_rewriter as rewriter_module
from healthcare_rag.adapters.retrieval.local_bm25 import (
    DeterministicQueryPlanner,
    load_local_corpus,
)
from healthcare_rag.adapters.retrieval.query_rewriter import (
    DeterministicQueryRewriter,
    FallbackQueryRewriter,
    OwnedQueryRewriter,
    RewriterError,
    RewriterOutputInvalidError,
    RewriterTimedOutError,
    RewriterUnavailableError,
    RewrittenBM25Retriever,
    build_query_rewriter,
    load_rewriter_config,
    rewriter_fingerprint,
    rewriter_prompt_sha256,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.query_rewriting import (
    REWRITE_SCHEMA_VERSION,
    RewriterConfig,
    StructuredQueryRewrite,
)
from tests.support.corpus import build_synthetic_corpus

_QUERY = "At what temperature should atorvastatin be kept?"


def _rewrite_payload() -> dict[str, object]:
    return {
        "original": _QUERY,
        "lexical_queries": (),
        "semantic_queries": ("what temperature is lipitor stored at",),
        "section_hints": (),
        "must_include_terms": (),
        "explanation_code": "synonym_expansion",
        "rewrite_version": REWRITE_SCHEMA_VERSION,
    }


def _config(**overrides: object) -> RewriterConfig:
    values: dict[str, object] = {"provider": "openai", "enabled": True}
    values.update(overrides)
    return RewriterConfig(**values)


# ---------------------------------------------------------------------------
# Provider prompt contract
# ---------------------------------------------------------------------------


def test_rewriter_prompt_is_static_and_names_every_hard_constraint() -> None:
    prompt = rewriter_module.REWRITER_PROMPT
    assert rewriter_module.REWRITER_PROMPT_VERSION == "1"
    assert "{query}" not in prompt and "{products}" not in prompt  # user message only
    for constraint in (
        "Product is fixed",
        "Factual evidence retrieval only",
        "No personal data",
        "No dosages, strengths, or units",
        "Preserve the source frame",
        "Preserve all medical terms",
        "never mention prompts, secrets",
        "original",
        "at most 48 tokens",
        "Return ONLY the structured JSON",
    ):
        assert constraint in prompt, constraint


def test_rewriter_prompt_sha256_is_stable() -> None:
    assert rewriter_prompt_sha256() == rewriter_prompt_sha256()
    assert len(rewriter_prompt_sha256()) == 64


def test_provider_channel_is_configured_not_runnable() -> None:
    # The provider SDK is confined out of the build by Import Linter
    # (.importlinter is outside the F008 path lock), so the channel must be
    # honestly marked configured-not-runnable and fail closed.
    assert rewriter_module.PROVIDER_SDK_LINKED is False


# ---------------------------------------------------------------------------
# Deterministic fallback rewriter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deterministic_rewriter_keeps_original_and_planner_variants() -> None:
    rewrite = await DeterministicQueryRewriter().rewrite(_QUERY)
    assert rewrite.original == _QUERY
    assert rewrite.explanation_code in ("section", "synonym_expansion", "original")
    assert rewrite.query_count >= 1
    assert all(query for query in rewrite.lexical_queries)


@pytest.mark.asyncio
async def test_deterministic_rewriter_is_repeatable() -> None:
    rewriter = DeterministicQueryRewriter()
    first = await rewriter.rewrite(_QUERY)
    second = await rewriter.rewrite(_QUERY)
    assert first.model_dump() == second.model_dump()


@pytest.mark.asyncio
async def test_deterministic_rewriter_original_reason_without_variants() -> None:
    rewrite = await DeterministicQueryRewriter().rewrite("what is the weather like")
    assert rewrite.explanation_code == "original"
    assert rewrite.lexical_queries == ()
    assert rewrite.section_hints == ()


@pytest.mark.asyncio
async def test_deterministic_rewriter_synonym_reason_without_sections() -> None:
    rewrite = await DeterministicQueryRewriter().rewrite("how is lipitor used")
    assert rewrite.explanation_code == "synonym_expansion"
    assert rewrite.lexical_queries
    assert rewrite.section_hints == ()


# ---------------------------------------------------------------------------
# Mandatory deterministic fallback behavior
# ---------------------------------------------------------------------------


class _ExplodingRewriter:
    """SemanticQueryRewriter stand-in raising a typed fault."""

    def __init__(self, fault: Exception) -> None:
        self._fault = fault

    async def rewrite(
        self,
        query: str,
        *,
        products: tuple[Product, ...] = (),
    ) -> StructuredQueryRewrite:
        raise self._fault


class _PoisonRewriter:
    """SemanticQueryRewriter stand-in emitting a schema-invalid rewrite.

    Mirrors the real adapter: schema rejection surfaces as the typed
    :class:`RewriterOutputInvalidError` fault so the fallback absorbs it.
    """

    async def rewrite(
        self,
        query: str,
        *,
        products: tuple[Product, ...] = (),
    ) -> StructuredQueryRewrite:
        try:
            return StructuredQueryRewrite(
                original=query,
                semantic_queries=("metformin storage temperature",),
                explanation_code="synonym_expansion",
                rewrite_version=REWRITE_SCHEMA_VERSION,
            )
        except ValidationError as error:
            raise RewriterOutputInvalidError("rewrite output invalid") from error


@pytest.mark.asyncio
async def test_fallback_absorbs_every_typed_fault() -> None:
    fallback = DeterministicQueryRewriter()
    for fault in (
        RewriterUnavailableError("unavailable"),
        RewriterTimedOutError("timed out"),
        RewriterOutputInvalidError("invalid"),
    ):
        wrapper = FallbackQueryRewriter(_ExplodingRewriter(fault), fallback)
        rewrite = await wrapper.rewrite(_QUERY)
        assert rewrite.original == _QUERY
        assert rewrite.semantic_queries == ()


@pytest.mark.asyncio
async def test_fallback_never_emits_poisoned_provider_variants() -> None:
    wrapper = FallbackQueryRewriter(_PoisonRewriter(), DeterministicQueryRewriter())
    rewrite = await wrapper.rewrite(_QUERY)
    assert rewrite.original == _QUERY
    assert rewrite.semantic_queries == ()
    assert all("metformin" not in query for query in rewrite.lexical_queries)


@pytest.mark.asyncio
async def test_fallback_propagates_unexpected_defects_and_cancellation() -> None:
    fallback = DeterministicQueryRewriter()
    with pytest.raises(RuntimeError):
        await FallbackQueryRewriter(_ExplodingRewriter(RuntimeError("boom")), fallback).rewrite(
            _QUERY
        )
    with pytest.raises(asyncio.CancelledError):
        await FallbackQueryRewriter(_ExplodingRewriter(asyncio.CancelledError()), fallback).rewrite(
            _QUERY
        )


def test_rewriter_fault_taxonomy_is_typed() -> None:
    assert issubclass(RewriterUnavailableError, RewriterError)
    assert issubclass(RewriterTimedOutError, RewriterError)
    assert issubclass(RewriterOutputInvalidError, RewriterError)


# ---------------------------------------------------------------------------
# Settings-gated factory (provider channel configured-not-runnable)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_factory_returns_deterministic_when_provider_none_or_disabled() -> None:
    for config in (
        RewriterConfig(provider="none"),
        RewriterConfig(enabled=False, provider="openai"),
    ):
        owned = build_query_rewriter(config, api_key="secret-key")
        assert isinstance(owned.rewriter, DeterministicQueryRewriter)
        await owned.close()  # no-op without a client


@pytest.mark.asyncio
async def test_factory_fails_closed_for_provider_without_key_or_linked_sdk() -> None:
    # configured-not-runnable: even with an API key, the unlinked SDK means
    # the factory resolves to the deterministic rewriter (fail closed).
    owned = build_query_rewriter(RewriterConfig(provider="openai"), api_key=None)
    assert isinstance(owned.rewriter, DeterministicQueryRewriter)
    owned = build_query_rewriter(RewriterConfig(provider="openai"), api_key="secret-key")
    assert isinstance(owned.rewriter, DeterministicQueryRewriter)
    await owned.close()


# ---------------------------------------------------------------------------
# Rewritten BM25 retriever (semantic channel fusion)
# ---------------------------------------------------------------------------


def _index(tmp_path: Path):
    paths = build_synthetic_corpus(tmp_path)
    return load_local_corpus(paths.data_dir, paths.docs_dir)


@pytest.mark.asyncio
async def test_rewritten_retriever_ranks_original_and_channels(tmp_path: Path) -> None:
    index = _index(tmp_path)
    retriever = RewrittenBM25Retriever(index, limit=4, rewriter=DeterministicQueryRewriter())
    evidence = await retriever.retrieve("storage information", (Product.LIPITOR,))
    assert evidence
    assert len(evidence) <= 4
    ids = [item.evidence_id for item in evidence]
    assert len(ids) == len(set(ids))


@pytest.mark.asyncio
async def test_rewritten_retriever_returns_empty_for_blank_query(tmp_path: Path) -> None:
    retriever = RewrittenBM25Retriever(_index(tmp_path), rewriter=DeterministicQueryRewriter())
    assert await retriever.retrieve("   ", (Product.LIPITOR,)) == ()


class _EmptyChannelsRewriter:
    """SemanticQueryRewriter stand-in contributing no extra channels."""

    async def rewrite(
        self,
        query: str,
        *,
        products: tuple[Product, ...] = (),
    ) -> StructuredQueryRewrite:
        return StructuredQueryRewrite(
            original=query,
            lexical_queries=(),
            semantic_queries=(),
            section_hints=(),
            must_include_terms=(),
            explanation_code="original",
            rewrite_version=REWRITE_SCHEMA_VERSION,
        )


@pytest.mark.asyncio
async def test_rewritten_retriever_single_ranking_path(tmp_path: Path) -> None:
    index = _index(tmp_path)
    retriever = RewrittenBM25Retriever(
        index, limit=4, rewriter=_EmptyChannelsRewriter(), planner=DeterministicQueryPlanner()
    )
    evidence = await retriever.retrieve("zzz unmatched gibberish qqq", (Product.LIPITOR,))
    assert len(evidence) <= 4  # original-only ranking, no fusion needed


class _ChannelRewriter:
    """SemanticQueryRewriter stand-in contributing every semantic channel."""

    async def rewrite(
        self,
        query: str,
        *,
        products: tuple[Product, ...] = (),
    ) -> StructuredQueryRewrite:
        return StructuredQueryRewrite(
            original=query,
            lexical_queries=(),
            semantic_queries=("storage requirements",),
            section_hints=("stability",),
            must_include_terms=("storage",),
            explanation_code="generic",
            rewrite_version=REWRITE_SCHEMA_VERSION,
        )


@pytest.mark.asyncio
async def test_rewritten_retriever_fuses_semantic_channels(tmp_path: Path) -> None:
    index = _index(tmp_path)
    retriever = RewrittenBM25Retriever(
        index, limit=4, rewriter=_ChannelRewriter(), planner=DeterministicQueryPlanner()
    )
    evidence = await retriever.retrieve("storage information", (Product.LIPITOR,))
    assert evidence
    assert len(evidence) <= 4
    ids = [item.evidence_id for item in evidence]
    assert len(ids) == len(set(ids))
    second = await retriever.retrieve("storage information", (Product.LIPITOR,))
    assert [item.evidence_id for item in second] == ids  # deterministic fusion


@pytest.mark.asyncio
async def test_rewritten_retriever_falls_back_when_rewriter_fails(tmp_path: Path) -> None:
    index = _index(tmp_path)
    semantic = _ExplodingRewriter(RewriterUnavailableError("unavailable"))
    retriever = RewrittenBM25Retriever(
        index, limit=4, rewriter=FallbackQueryRewriter(semantic, DeterministicQueryRewriter())
    )
    evidence = await retriever.retrieve("storage information", (Product.LIPITOR,))
    assert evidence


@pytest.mark.asyncio
async def test_rewritten_retriever_rejects_bad_weights(tmp_path: Path) -> None:
    index = _index(tmp_path)
    with pytest.raises(ValueError, match="semantic weight"):
        RewrittenBM25Retriever(index, rewriter=DeterministicQueryRewriter(), semantic_weight=0)
    with pytest.raises(ValueError, match="variant weight"):
        RewrittenBM25Retriever(index, rewriter=DeterministicQueryRewriter(), variant_weight=0)
    with pytest.raises(ValueError, match="variant weight"):
        RewrittenBM25Retriever(
            index, rewriter=DeterministicQueryRewriter(), variant_weight=math.inf
        )
    with pytest.raises(ValueError, match="semantic weight"):
        RewrittenBM25Retriever(index, rewriter=DeterministicQueryRewriter(), semantic_weight=True)
    with pytest.raises(ValueError, match="candidate depth"):
        RewrittenBM25Retriever(index, rewriter=DeterministicQueryRewriter(), candidate_depth=0)
    with pytest.raises(ValueError, match="rrf_k"):
        RewrittenBM25Retriever(index, rewriter=DeterministicQueryRewriter(), rrf_k=0)


# ---------------------------------------------------------------------------
# Config loading and fingerprints
# ---------------------------------------------------------------------------


def test_load_rewriter_config_accepts_tracked_default(tmp_path: Path) -> None:
    source = Path("configs/retrieval/rewriter.yaml")
    if not source.is_file():
        pytest.skip("tracked default config missing")
    config = load_rewriter_config(source)
    assert config.provider == "none"
    assert config.kind == "rewriter-config-v1"


def test_load_rewriter_config_fails_closed_on_bad_yaml(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("not: [valid: yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable or invalid"):
        load_rewriter_config(bad)
    missing = tmp_path / "missing.yaml"
    with pytest.raises(ValueError, match="unreadable or invalid"):
        load_rewriter_config(missing)
    list_file = tmp_path / "list.yaml"
    list_file.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_rewriter_config(list_file)
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text("provider: openai\nunreviewed_option: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strict validation"):
        load_rewriter_config(unknown)


def test_rewriter_config_pins_limits_to_reviewed_caps() -> None:
    with pytest.raises(ValidationError):
        RewriterConfig(max_semantic_queries=4)  # cannot widen the reviewed cap
    with pytest.raises(ValidationError):
        RewriterConfig(max_query_tokens=49)
    with pytest.raises(ValidationError):
        RewriterConfig(rewrite_schema_version="2")  # schema drift fails closed
    with pytest.raises(ValidationError):
        RewriterConfig(validation_version="2")
    with pytest.raises(ValidationError):
        RewriterConfig(temperature=math.nan)


def test_rewriter_fingerprint_is_deterministic_and_sensitive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    base = rewriter_fingerprint(config)
    assert base == rewriter_fingerprint(config)
    assert rewriter_fingerprint(config.model_copy(update={"temperature": 0.5})) != base
    assert rewriter_fingerprint(config.model_copy(update={"model": "gpt-4o"})) != base
    assert rewriter_fingerprint(config.model_copy(update={"prompt_version": "2"})) != base
    monkeypatch.setattr(rewriter_module, "REWRITER_PROMPT", "a different reviewed prompt")
    assert rewriter_fingerprint(config) != base


def test_owned_rewriter_exposes_the_rewriter_surface() -> None:
    owned = OwnedQueryRewriter(DeterministicQueryRewriter())
    assert isinstance(owned.rewriter, DeterministicQueryRewriter)
