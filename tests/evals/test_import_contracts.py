"""Eval-package import contracts and policy port annotation.

The evals-never-import-tests-or-SDKs direction rule is the
``evals-no-tests-or-sdks`` Import Linter contract in ``.importlinter``.
"""

from healthcare_rag.application.ports import PolicyEvaluator
from healthcare_rag.safety.decisions import PolicyDecision
from healthcare_rag.safety.policy import SafetyPolicy


def test_evals_package_imports_cleanly() -> None:
    from evals.models import (
        BehaviorCase,
        EvaluationCase,
        RetrievalCase,
        schema_bytes,
    )

    # the case union discriminates on case_type; each contract stays strict
    assert EvaluationCase is not None
    assert BehaviorCase.model_fields["case_type"].is_required() is True
    assert RetrievalCase.model_fields["case_type"].is_required() is True
    assert schema_bytes().startswith(b"{")


def test_policy_evaluator_protocol_matches_policy_surface() -> None:
    assert callable(PolicyEvaluator.evaluate)
    policy = SafetyPolicy()
    assert isinstance(policy, PolicyEvaluator)
    decision: PolicyDecision = policy.evaluate("How should Lipitor be stored?")
    assert decision.disposition.value == "answer"


def test_policy_evaluator_protocol_accepts_observation_wrapper() -> None:
    """A recording wrapper implementing the protocol is accepted where the port is used."""
    from evals.runner import ObservedPolicy

    recorded: list[object] = []
    observed = ObservedPolicy(SafetyPolicy(), recorded.append)
    assert isinstance(observed, PolicyEvaluator)
    decision: PolicyDecision = observed.evaluate("How should Lipitor be stored?")
    assert decision.disposition.value == "answer"
    assert len(recorded) == 1
