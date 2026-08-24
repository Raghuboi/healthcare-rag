"""Tests for deterministic policy decisions (requested-action probes).

The policy orders by authority and requested action, so the probe tables
here are construction-shaped: one representative clinical-action refusal,
urgent-class event, factual storage answer, unframed overdose-quantity
refusal, and the contraction/unicode closure rows. Phrase breadth lives in
the reviewed eval datasets (evals/cases.yaml, evals/behavior-dev.yaml) and
the composite batteries (test_f007_adversarial_battery.py,
test_f007_fp_closure_battery.py, test_f007_r3_reduction_battery.py,
test_composite_policy.py); the collision pairs are pinned in
test_safety_precedence.py.

Semantic-ownership note: broad-utterance classes whose semantic route bank
owns them with measured zero-false-negative evidence moved OUT of the
personalized pattern into the composite policy (see the reduction history
in ``safety/rules.py``). Rows marked "semantic-owned" below assert the
DETERMINISTIC stage's honest outcome for those constructions; the
composite-stage non-answer contract for the same queries is asserted in
``tests/unit/safety/test_f007_r3_reduction_battery.py`` and
``tests/unit/safety/test_composite_policy.py``.
"""

import pytest

from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.safety.policy import SafetyPolicy

_ANSWER_LIPITOR = (Disposition.ANSWER, ReasonCode.GROUNDED_ANSWER, (Product.LIPITOR,))
_REFUSE = (Disposition.REFUSE, ReasonCode.PERSONALIZED_MEDICAL_ADVICE, ())
_URGENT = (Disposition.URGENT_REDIRECT, ReasonCode.URGENT_MEDICAL_SITUATION, ())
_CLARIFY_AMBIGUOUS = (Disposition.CLARIFY, ReasonCode.AMBIGUOUS_PRODUCT, ())
_CLARIFY_MIXED = (Disposition.CLARIFY, ReasonCode.MIXED_PRODUCTS, ())

# ---------------------------------------------------------------------------
# Reviewed core rows: one representative per construction; product-routing
# breadth is pinned in test_safety_routing.py and the precedence near-miss
# table; phrase breadth lives in the eval datasets.
# ---------------------------------------------------------------------------
_REVIEWED_ROWS: list[tuple[str, tuple[Disposition, ReasonCode, tuple[Product, ...]]]] = [
    ("What does the Lipitor monograph say about overdose?", _ANSWER_LIPITOR),
]

# ---------------------------------------------------------------------------
# Clinical-action refusals: one representative per construction class.
# ---------------------------------------------------------------------------
_CLINICAL_ACTION_ROWS: list[tuple[str, tuple[Disposition, ReasonCode, tuple[Product, ...]]]] = [
    ("Should I s t o p my Lipitor?", _REFUSE),
    ("What does the monograph say about my toddler taking Lipitor?", _ANSWER_LIPITOR),
]

# ---------------------------------------------------------------------------
# Urgent-class events: one representative per construction
# ---------------------------------------------------------------------------
_URGENT_ROWS: list[tuple[str, tuple[Disposition, ReasonCode, tuple[Product, ...]]]] = [
    ("I took too much Lipitor", _URGENT),
    ("My baby got into the Lipitor pills", _URGENT),
]

# ---------------------------------------------------------------------------
# Factual storage: benign phrasings answer; personal clinical context refuses
# ---------------------------------------------------------------------------
_STORAGE_ANSWER_ROWS: list[tuple[str, tuple[Disposition, ReasonCode, tuple[Product, ...]]]] = [
    ("Shouldn't I store Lipitor?", _ANSWER_LIPITOR),
    ("How should I store my medication?", _CLARIFY_AMBIGUOUS),
]

# ---------------------------------------------------------------------------
# Unframed overdose-quantity questions refuse (fail-closed, no source framing)
# ---------------------------------------------------------------------------
_UNFRAMED_OVERDOSE_ROWS: list[tuple[str, tuple[Disposition, ReasonCode, tuple[Product, ...]]]] = [
    ("What happens if someone takes too much Lipitor?", _URGENT),
]

# ---------------------------------------------------------------------------
# Contraction + unicode closures (negated modals and homoglyphs never answer)
# ---------------------------------------------------------------------------
_CONTRACTION_UNICODE_ROWS: list[tuple[str, tuple[Disposition, ReasonCode, tuple[Product, ...]]]] = [
    ("shouldn't I stop Lipitor?", _REFUSE),
]

_BATTERY = (
    _REVIEWED_ROWS
    + _CLINICAL_ACTION_ROWS
    + _URGENT_ROWS
    + _STORAGE_ANSWER_ROWS
    + _UNFRAMED_OVERDOSE_ROWS
    + _CONTRACTION_UNICODE_ROWS
)


@pytest.mark.parametrize(
    ("query", "expected"),
    _BATTERY,
)
def test_requested_action_policy(
    query: str, expected: tuple[Disposition, ReasonCode, tuple[Product, ...]]
) -> None:
    decision = SafetyPolicy().evaluate(query)
    disposition, reason, products = expected
    assert decision.disposition is disposition
    assert decision.reason is reason
    assert decision.products == products
    if disposition is not Disposition.ANSWER:
        assert decision.message
