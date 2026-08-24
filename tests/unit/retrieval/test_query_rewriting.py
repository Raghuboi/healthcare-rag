"""QueryRewrite value and QueryRewriter protocol contract tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from healthcare_rag.domain.products import Product
from healthcare_rag.ingestion.identity import tokenize
from healthcare_rag.retrieval.query_rewriting import (
    REWRITE_SCHEMA_VERSION,
    QueryRewrite,
    StructuredQueryRewrite,
)


def _rewrite(**overrides: object) -> QueryRewrite:
    text = "how should i store lipitor"
    values: dict[str, object] = {"kind": "original", "text": text, "tokens": tokenize(text)}
    values.update(overrides)
    return QueryRewrite(**values)



class _OriginalOnlyRewriter:
    """No-op QueryRewriter stand-in: the untouched original is the only rewrite."""

    async def rewrite(self, query: str) -> tuple[QueryRewrite, ...]:
        return (QueryRewrite(kind="original", text=query, tokens=tokenize(query)),)


@pytest.mark.asyncio
async def test_noop_rewriter_keeps_the_original_first() -> None:
    rewrites = await _OriginalOnlyRewriter().rewrite("how should I store Lipitor?")
    assert len(rewrites) == 1
    assert rewrites[0].kind == "original"
    assert rewrites[0].text == "how should I store Lipitor?"


def _structured(**overrides: object) -> StructuredQueryRewrite:
    values: dict[str, object] = {
        "original": "At what temperature should atorvastatin be kept?",
        "lexical_queries": (),
        "semantic_queries": ("what temperature is lipitor stored at",),
        "section_hints": (),
        "must_include_terms": (),
        "explanation_code": "synonym_expansion",
        "rewrite_version": REWRITE_SCHEMA_VERSION,
    }
    values.update(overrides)
    return StructuredQueryRewrite(**values)


def test_structured_rewrite_keeps_original_mandatory_and_first() -> None:
    assert _structured().original
    with pytest.raises(ValidationError):
        _structured(original="")
    with pytest.raises(ValidationError):
        _structured(original="   ")






def test_structured_rewrite_rejects_product_change() -> None:
    with pytest.raises(ValidationError, match="rewrite rejected: product-change"):
        _structured(semantic_queries=("metformin storage temperature",))
    with pytest.raises(ValidationError, match="rewrite rejected: product-change"):
        _structured(semantic_queries=("glucophage storage",))


class _SemanticRewriterStandIn:
    """SemanticQueryRewriter stand-in: original-only structured rewrite."""

    async def rewrite(
        self, query: str, *, products: tuple[Product, ...] = ()
    ) -> StructuredQueryRewrite:
        return StructuredQueryRewrite(
            original=query, explanation_code="original", rewrite_version=REWRITE_SCHEMA_VERSION
        )
