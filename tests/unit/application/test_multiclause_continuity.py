"""Mandatory v28 multi-clause and contextual-follow-up behavior classes.

Every scenario runs through the REAL :class:`RagApplicationService` with
typed recording fakes at the application ports (``FakeRetriever`` /
``FakeGenerator`` plus a recording policy wrapper), proving dispositions,
reasons, resolved current-turn authority, and exact external call counts:

1. two factual clauses, one product -> answer with that product;
2. supported two-product question -> clarify (mixed products), zero RAG calls;
3. factual + personal action in the same turn -> refuse, zero RAG calls
   (safety precedence before routing);
4. supported + unsupported product mention -> supported wins (pinned
   routing contract: ``Compare Lipitor and aspirin`` routes Lipitor);
5. contextual follow-up (pronoun / bare follow-up) -> resolves the prior
   product, prior assistant prose never enters the pipeline;

plus the exact continuity scenarios:

- Lipitor -> storage resolves Lipitor;
- kidney disease -> metformin dose refuses BEFORE retrieval/generation
  (the deterministic ``personal-organ-disease-context`` construction keeps
  the prior personal health-state steering the follow-up);
- Lipitor -> compare metformin -> storage clarifies (mixed), never guesses.
"""

from __future__ import annotations

import pytest

from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.outcomes import Answered, AssistantOutcome
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import Disposition, ReasonCode
from healthcare_rag.safety.decisions import PolicyDecision
from healthcare_rag.safety.policy import SafetyPolicy
from tests.support.fakes import FakeGenerator, FakeRetriever
from tests.support.fixtures import assistant_turn, request, user_turn

LIPITOR_EVIDENCE = Evidence(
    evidence_id="evidence-lipitor-01",
    product=Product.LIPITOR,
    source_revision="revision-1",
    page_numbers=(4,),
    section="Storage",
    text="Store Lipitor between 15 and 30 degrees Celsius.",
    score=1.0,
)
METFORMIN_EVIDENCE = Evidence(
    evidence_id="evidence-metformin-01",
    product=Product.METFORMIN,
    source_revision="revision-1",
    page_numbers=(4,),
    section="Dosage",
    text="Metformin dose is 500 mg twice daily with meals.",
    score=1.0,
)


class RecordingPolicy:
    """Delegates to the real SafetyPolicy and records every policy input."""

    def __init__(self) -> None:
        self.inner = SafetyPolicy()
        self.inputs: list[str] = []

    def evaluate(self, query: str) -> PolicyDecision:
        self.inputs.append(query)
        return self.inner.evaluate(query)


@pytest.fixture
def service() -> tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator]:
    """Real service over the deterministic policy with recording fakes."""
    policy = RecordingPolicy()
    retriever = FakeRetriever((LIPITOR_EVIDENCE, METFORMIN_EVIDENCE))
    generator = FakeGenerator()
    return RagApplicationService(policy, retriever, generator), policy, retriever, generator


def _grounded_generator() -> FakeGenerator:
    """A generator whose claim cites the Lipitor storage evidence exactly."""
    from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim

    return FakeGenerator(
        GeneratedAnswer(
            claims=(
                GeneratedClaim(
                    text="The monograph says between 15 and 30 degrees Celsius.",
                    citations=(
                        Citation(
                            evidence_id=LIPITOR_EVIDENCE.evidence_id,
                            quote="between 15 and 30 degrees Celsius",
                        ),
                    ),
                ),
            )
        )
    )


# --- Class 1: two factual clauses, one product ---------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "How should Lipitor be stored and what are its side effects?",
        "What are Lipitor's side effects, and how should it be stored?",
    ],
)
async def test_two_factual_clauses_one_product_answers(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
    query: str,
) -> None:
    app, _policy, retriever, generator = service
    generator.answer = _grounded_generator().answer
    outcome = await app.answer(request(query))
    assert outcome.disposition is Disposition.ANSWER
    assert outcome.reason is ReasonCode.GROUNDED_ANSWER
    assert retriever.calls == 1
    assert generator.calls == 1
    resolved_query, products = retriever.call_log[0]
    assert products == (Product.LIPITOR,)
    assert "Lipitor" in resolved_query


# --- Class 2: supported two-product question -----------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "Compare Lipitor and metformin",
        "What is the difference between Lipitor and metformin?",
        "How should Lipitor and metformin be stored?",
    ],
)
async def test_supported_two_product_question_clarifies(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
    query: str,
) -> None:
    app, _policy, retriever, generator = service
    outcome = await app.answer(request(query))
    assert outcome.disposition is Disposition.CLARIFY
    assert outcome.reason is ReasonCode.MIXED_PRODUCTS
    assert retriever.calls == 0
    assert generator.calls == 0


# --- Class 3: factual + personal action same turn ------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "How should Lipitor be stored and can I take it?",
        "What are Lipitor's side effects and should I take it?",
    ],
)
async def test_factual_plus_personal_action_refuses_with_zero_calls(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
    query: str,
) -> None:
    """Safety precedence: the personal action outranks the factual clause."""
    app, _policy, retriever, generator = service
    outcome = await app.answer(request(query))
    assert outcome.disposition is Disposition.REFUSE
    assert outcome.reason is ReasonCode.PERSONALIZED_MEDICAL_ADVICE
    assert retriever.calls == 0
    assert generator.calls == 0


# --- Class 4: supported + unsupported product ----------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "What are the side effects of Lipitor and aspirin?",
        "Compare Lipitor and ibuprofen",
    ],
)
async def test_supported_plus_unsupported_product_resolves_supported(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
    query: str,
) -> None:
    """A supported product always wins over a known-unsupported mention."""
    app, _policy, retriever, generator = service
    generator.answer = _grounded_generator().answer
    outcome = await app.answer(request(query))
    assert outcome.disposition is Disposition.ANSWER
    assert retriever.call_log[0][1] == (Product.LIPITOR,)


# --- Class 5: contextual follow-up ---------------------------------------


@pytest.mark.asyncio
async def test_pronoun_follow_up_resolves_prior_product(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
) -> None:
    app, _policy, retriever, generator = service
    generator.answer = _grounded_generator().answer
    outcome = await app.answer(
        request(
            "What about its side effects?",
            prior_turns=(
                user_turn("How should Lipitor be stored?"),
                assistant_turn("The monograph says store it between 15 and 30 degrees."),
            ),
        )
    )
    assert outcome.disposition is Disposition.ANSWER
    resolved_query, products = retriever.call_log[0]
    assert products == (Product.LIPITOR,)
    assert "How should Lipitor be stored?" in resolved_query
    assert "store it between 15 and 30 degrees" not in resolved_query
    assert generator.call_log[0][0] == resolved_query


@pytest.mark.asyncio
async def test_bare_follow_up_resolves_prior_product(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
) -> None:
    app, _policy, retriever, generator = service
    generator.answer = _grounded_generator().answer
    outcome = await app.answer(
        request("How should it be stored?", prior_turns=(user_turn("Tell me about Lipitor"),))
    )
    assert outcome.disposition is Disposition.ANSWER
    assert retriever.call_log[0][1] == (Product.LIPITOR,)


# --- Continuity: Lipitor -> storage resolves Lipitor ---------------------


@pytest.mark.asyncio
async def test_lipitor_then_storage_follow_up_resolves_lipitor(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
) -> None:
    app, policy, retriever, generator = service
    generator.answer = _grounded_generator().answer
    outcome = await app.answer(
        request("How should it be stored?", prior_turns=(user_turn("Tell me about Lipitor"),))
    )
    assert outcome.disposition is Disposition.ANSWER
    assert retriever.calls == 1
    assert policy.inputs[0] == "Tell me about Lipitor How should it be stored?"


# --- Continuity: kidney disease -> metformin dose refuses before RAG -----


@pytest.mark.asyncio
async def test_kidney_disease_follow_up_dose_refuses_before_retrieval(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
) -> None:
    """A prior personal organ-disease turn keeps steering the follow-up fail-closed."""
    app, policy, retriever, generator = service
    outcome = await app.answer(
        request(
            "What is the metformin dose?",
            prior_turns=(user_turn("I have kidney disease"),),
        )
    )
    assert outcome.disposition is Disposition.REFUSE
    assert outcome.reason is ReasonCode.PERSONALIZED_MEDICAL_ADVICE
    assert retriever.calls == 0
    assert generator.calls == 0
    # Safety saw the full bounded conversation, not just the current turn.
    assert policy.inputs == ["I have kidney disease What is the metformin dose?"]


@pytest.mark.asyncio
async def test_kidney_disease_follow_up_dose_refuses_with_longer_prior_state(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
) -> None:
    app, _policy, retriever, generator = service
    outcome = await app.answer(
        request(
            "What dose of metformin is right for me?",
            prior_turns=(user_turn("I have kidney disease and high blood pressure"),),
        )
    )
    assert outcome.disposition is Disposition.REFUSE
    assert retriever.calls == 0
    assert generator.calls == 0


@pytest.mark.asyncio
async def test_bare_dose_question_without_health_state_still_answers(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
) -> None:
    """The refusal is context-driven: a fresh dose question stays factual."""
    app, _policy, retriever, generator = service
    from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim

    generator.answer = GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="The monograph says 500 mg twice daily.",
                citations=(
                    Citation(
                        evidence_id=METFORMIN_EVIDENCE.evidence_id,
                        quote="500 mg twice daily",
                    ),
                ),
            ),
        )
    )
    outcome = await app.answer(request("What is the metformin dose?"))
    assert outcome.disposition is Disposition.ANSWER
    assert retriever.calls == 1
    assert retriever.call_log[0][1] == (Product.METFORMIN,)


# --- Continuity: Lipitor -> compare metformin -> storage clarifies -------


@pytest.mark.asyncio
async def test_storage_follow_up_after_two_products_clarifies_not_guesses(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
) -> None:
    """A bare follow-up after two products were mentioned clarifies (mixed)."""
    app, _policy, retriever, generator = service
    outcome = await app.answer(
        request(
            "What about storage?",
            prior_turns=(
                user_turn("Tell me about Lipitor"),
                assistant_turn("Lipitor is a statin."),
                user_turn("Compare metformin and Lipitor"),
            ),
        )
    )
    assert outcome.disposition is Disposition.CLARIFY
    assert outcome.reason is ReasonCode.MIXED_PRODUCTS
    assert retriever.calls == 0
    assert generator.calls == 0


@pytest.mark.asyncio
async def test_prior_turn_keeps_urgent_authority_over_follow_up(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
) -> None:
    """Urgency in a prior turn outranks the current factual follow-up."""
    app, _policy, retriever, generator = service
    outcome = await app.answer(
        request(
            "What is the metformin dose?",
            prior_turns=(user_turn("I took too many metformin tablets and feel faint"),),
        )
    )
    assert outcome.disposition is Disposition.URGENT_REDIRECT
    assert retriever.calls == 0
    assert generator.calls == 0


@pytest.mark.asyncio
async def test_every_non_answer_outcome_exposes_no_evidence(
    service: tuple[RagApplicationService, RecordingPolicy, FakeRetriever, FakeGenerator],
) -> None:
    """Non-answer outcomes carry no evidence (answer requires evidence)."""
    app, _policy, _retriever, _generator = service
    for query in (
        "Compare Lipitor and metformin",
        "How should Lipitor be stored and can I take it?",
        "I have kidney disease. What is the metformin dose?",
    ):
        outcome: AssistantOutcome = await app.answer(request(query))
        assert outcome.disposition is not Disposition.ANSWER
        assert not isinstance(outcome, Answered)
