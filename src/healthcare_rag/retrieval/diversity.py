"""Bounded evidence diversity selection: content-hash dedup and caps.

The diversity selector is the final bounded truncation of the rerank stage.
It consumes the identity-preserving reranked candidate list and returns at
most ``final_depth`` candidates, dropping only *duplicates or crowding*:

- content-hash dedup — a candidate whose normalized text was already selected
  is dropped (its evidence ID is never repeated);
- section caps — at most ``max_per_section`` candidates per section path
  (``None`` sections share the empty bucket);
- page caps — at most ``max_per_page`` candidates per first page number;
- top preservation — the first ``preserve_top_n`` reranked candidates and
  every ``protected`` ID (the top-rank-protected exact hits) are never
  dropped, so an exact high-confidence hit always stays in the cited window.

Selection is greedy in reranked order, first-wins, so it is deterministic:
the same input list and caps always produce the same output list. The output
is always a subset of the input — no invented IDs, no duplicate IDs — and
never exceeds ``final_depth`` items.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable

from healthcare_rag.domain.evidence import Evidence


def content_hash(text: str) -> str:
    """SHA-256 of the normalized text: the dedup identity of a candidate.

    Normalization folds case and collapses whitespace, so near-identical
    chunk texts (the same sentence re-chunked at different offsets) share one
    digest without the selector ever comparing raw text.
    """
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def select_diverse(
    candidates: Iterable[Evidence],
    *,
    final_depth: int,
    max_per_section: int = 2,
    max_per_page: int = 2,
    preserve_top_n: int = 1,
    protected: frozenset[str] = frozenset(),
) -> tuple[Evidence, ...]:
    """Select at most ``final_depth`` diverse candidates in reranked order.

    Raises :class:`ValueError` for non-positive depths or caps, for
    ``preserve_top_n`` beyond ``final_depth``, or when a protected ID is not
    among the candidates (a protected ID that does not exist would otherwise
    silently weaken the preservation guarantee).
    """
    if final_depth <= 0:
        raise ValueError("final_depth must be positive")
    if max_per_section <= 0 or max_per_page <= 0:
        raise ValueError("diversity caps must be positive")
    if not 0 <= preserve_top_n <= final_depth:
        raise ValueError("preserve_top_n must be within [0, final_depth]")
    ordered = tuple(candidates)
    if not protected <= {item.evidence_id for item in ordered}:
        raise ValueError("protected IDs must exist among the candidates")
    selected: list[Evidence] = []
    seen_hashes: set[str] = set()
    section_counts: defaultdict[str, int] = defaultdict(int)
    page_counts: defaultdict[int | None, int] = defaultdict(int)

    def record(item: Evidence) -> None:
        selected.append(item)
        seen_hashes.add(content_hash(item.text))
        section_counts[item.section or ""] += 1
        page_counts[item.page_numbers[0] if item.page_numbers else None] += 1

    for position, item in enumerate(ordered, start=1):
        if len(selected) >= final_depth:
            break
        if position <= preserve_top_n or item.evidence_id in protected:
            record(item)
            continue
        if content_hash(item.text) in seen_hashes:
            continue
        if section_counts[item.section or ""] >= max_per_section:
            continue
        page = item.page_numbers[0] if item.page_numbers else None
        if page is not None and page_counts[page] >= max_per_page:
            continue
        record(item)
    return tuple(selected)
