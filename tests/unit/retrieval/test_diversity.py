"""Evidence diversity selector contract tests."""

from __future__ import annotations

from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.retrieval.diversity import select_diverse


def _evidence(
    evidence_id: str,
    *,
    text: str = "Storage at room temperature.",
    section: str | None = "storage",
    page: int = 3,
) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        product=Product.LIPITOR,
        source_revision="r" * 16,
        page_numbers=(page,),
        section=section,
        text=text,
        score=0.5,
    )


def test_select_diverse_deduplicates_by_content_hash() -> None:
    same = "Store at room temperature."
    candidates = (
        _evidence("evidence-0001", text=same),
        _evidence("evidence-0002", text=same),
        _evidence("evidence-0003", text="A different sentence."),
    )
    selected = select_diverse(candidates, final_depth=3, preserve_top_n=0)
    assert [item.evidence_id for item in selected] == ["evidence-0001", "evidence-0003"]



def test_select_diverse_never_drops_protected_ids() -> None:
    candidates = (
        _evidence("evidence-0001", section="storage"),
        _evidence("evidence-0002", section="storage"),
        _evidence("evidence-0003", section="storage"),
    )
    selected = select_diverse(
        candidates,
        final_depth=3,
        max_per_section=2,
        preserve_top_n=0,
        protected=frozenset({"evidence-0003"}),
    )
    assert [item.evidence_id for item in selected] == ["evidence-0001", "evidence-0003"]


