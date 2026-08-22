"""Eval-package import contracts and policy port annotation."""

from __future__ import annotations

import ast
from pathlib import Path

from healthcare_rag.application.ports import PolicyEvaluator
from healthcare_rag.safety.decisions import PolicyDecision
from healthcare_rag.safety.policy import SafetyPolicy

_EVALS_ROOT = Path(__file__).resolve().parents[2] / "evals"
_FORBIDDEN_ROOTS = ("tests", "openai", "pydantic_evals", "logfire")


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return modules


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


def test_evals_never_imports_tests_or_provider_sdks() -> None:
    offenders: list[str] = []
    for path in sorted(_EVALS_ROOT.rglob("*.py")):
        for module in _imported_modules(path):
            if any(module == root or module.startswith(f"{root}.") for root in _FORBIDDEN_ROOTS):
                offenders.append(f"{path.relative_to(_EVALS_ROOT)}: imports {module}")
    assert offenders == [], "\n".join(offenders)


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
