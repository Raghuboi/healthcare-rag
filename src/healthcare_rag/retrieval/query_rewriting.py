"""Bounded structured query rewriting contract.

``QueryRewrite`` is one bounded rewrite of the original query: the untouched
original itself (``kind="original"``) or a model-produced expansion
(``kind="expansion"``). Rewrites are untrusted model output, so the value
fails closed at construction: text is bounded, tokens must equal the shared
lexical tokenizer's output for that text, and the token budget reuses the
reviewed bounded-query cap of the lexical planner
(``retrieval/query_planning.MAX_VARIANT_TOKENS``) so no second, unreviewed
bound exists.

``QueryRewriter`` is the internal protocol below the application ports that
produces rewrites: the untouched original is always the first rewrite, and a
rewrite can never change product routing or safety semantics — it is only an
expansion of surface wording, and the deterministic policy has already run on
the original before the rewriter is ever invoked.
"""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, ValidationInfo, field_validator

from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.ingestion.identity import tokenize
from healthcare_rag.retrieval.query_planning import MAX_VARIANT_TOKENS

QueryRewriteKind = Literal["original", "expansion"]

MAX_REWRITE_TEXT = 500


class QueryRewrite(StrictModel):
    """One bounded rewrite of the original query.

    ``text`` is the rewrite's query string (bounded) and ``tokens`` is its
    shared-lexical tokenization, validated to be exactly
    ``tokenize(text)`` so a rewrite can never carry tokens its text does not
    contain. The token budget is the reviewed bounded-query cap shared with
    the lexical planner; a rewrite that exceeds it is rejected.
    """

    kind: QueryRewriteKind
    text: str = Field(min_length=1, max_length=MAX_REWRITE_TEXT)
    tokens: tuple[str, ...] = Field(min_length=1, max_length=MAX_VARIANT_TOKENS)

    @field_validator("tokens")
    @classmethod
    def _tokens_match_text(cls, value: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        """Reject a rewrite whose tokens are not its text's tokenization."""
        text = info.data.get("text")
        if text is not None and value != tokenize(text):
            raise ValueError("tokens must equal the shared tokenization of text")
        return value


@runtime_checkable
class QueryRewriter(Protocol):
    """Internal structured-query-rewriting boundary (below the application ports).

    The rewriter is invoked only after the deterministic policy has approved
    the untouched original, so blocked, refused, and urgent requests never
    reach it. The returned tuple always starts with the untouched original as
    its first rewrite (``kind="original"``); every following rewrite is a
    bounded expansion that preserves product routing and safety semantics by
    construction. Rewrites are untrusted model output: the retrieval stage
    treats them as candidates, never as authority.
    """

    async def rewrite(self, query: str) -> tuple[QueryRewrite, ...]:
        """Return the original rewrite plus bounded, semantics-preserving expansions."""
        ...
