"""QueryRewrite value and QueryRewriter protocol contract tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from healthcare_rag.ingestion.identity import tokenize
from healthcare_rag.retrieval.query_planning import MAX_VARIANT_TOKENS
from healthcare_rag.retrieval.query_rewriting import QueryRewrite, QueryRewriter


def _rewrite(**overrides: object) -> QueryRewrite:
    text = "how should i store lipitor"
    values: dict[str, object] = {"kind": "original", "text": text, "tokens": tokenize(text)}
    values.update(overrides)
    return QueryRewrite(**values)


def test_query_rewrite_accepts_valid_values() -> None:
    rewrite = _rewrite()
    assert rewrite.kind == "original"
    assert rewrite.tokens == ("how", "should", "i", "store", "lipitor")


def test_query_rewrite_accepts_expansion_kind() -> None:
    text = "lipitor storage temperature"
    rewrite = QueryRewrite(kind="expansion", text=text, tokens=tokenize(text))
    assert rewrite.kind == "expansion"


def test_query_rewrite_rejects_unknown_kind_and_empty_values() -> None:
    with pytest.raises(ValidationError):
        _rewrite(kind="paraphrase")
    with pytest.raises(ValidationError):
        QueryRewrite(kind="original", text="", tokens=())
    with pytest.raises(ValidationError):
        QueryRewrite(kind="original", text="  ", tokens=())


def test_query_rewrite_rejects_tokens_that_do_not_match_text() -> None:
    with pytest.raises(ValidationError):
        QueryRewrite(kind="original", text="store lipitor", tokens=("store", "lipitor", "extra"))


def test_query_rewrite_rejects_overlong_token_budget() -> None:
    long_text = " ".join(f"token{i}" for i in range(MAX_VARIANT_TOKENS + 1))
    with pytest.raises(ValidationError):
        QueryRewrite(kind="expansion", text=long_text, tokens=tokenize(long_text))
    bounded_text = " ".join(f"token{i}" for i in range(MAX_VARIANT_TOKENS))
    rewrite = QueryRewrite(kind="expansion", text=bounded_text, tokens=tokenize(bounded_text))
    assert len(rewrite.tokens) == MAX_VARIANT_TOKENS


class _OriginalOnlyRewriter:
    """No-op QueryRewriter stand-in: the untouched original is the only rewrite."""

    async def rewrite(self, query: str) -> tuple[QueryRewrite, ...]:
        return (QueryRewrite(kind="original", text=query, tokens=tokenize(query)),)


def test_query_rewriter_protocol_accepts_a_noop_fake() -> None:
    assert isinstance(_OriginalOnlyRewriter(), QueryRewriter)


def test_query_rewriter_protocol_rejects_a_non_conforming_object() -> None:
    class NotARewriter:
        pass

    assert not isinstance(NotARewriter(), QueryRewriter)


@pytest.mark.asyncio
async def test_noop_rewriter_keeps_the_original_first() -> None:
    rewrites = await _OriginalOnlyRewriter().rewrite("how should I store Lipitor?")
    assert len(rewrites) == 1
    assert rewrites[0].kind == "original"
    assert rewrites[0].text == "how should I store Lipitor?"
