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


def test_select_diverse_enforces_section_caps() -> None:
    candidates = (
        _evidence("evidence-0001", section="storage", text="First storage sentence."),
        _evidence("evidence-0002", section="storage", text="Second storage sentence."),
        _evidence("evidence-0003", section="storage", text="Third storage sentence."),
        _evidence("evidence-0004", section="storage", text="Fourth storage sentence."),
    )
    selected = select_diverse(candidates, final_depth=4, max_per_section=2, preserve_top_n=0)
    assert [item.evidence_id for item in selected] == ["evidence-0001", "evidence-0002"]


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


def test_select_diverse_bounds_final_depth_and_is_deterministic() -> None:
    candidates = tuple(_evidence(f"evidence-000{i}", page=i % 3) for i in range(1, 9))
    first = select_diverse(candidates, final_depth=4, preserve_top_n=0)
    second = select_diverse(candidates, final_depth=4, preserve_top_n=0)
    assert first == second
    assert len(first) <= 4
    ids = [item.evidence_id for item in first]
    assert len(ids) == len(set(ids))
    assert set(ids) <= {item.evidence_id for item in candidates}
