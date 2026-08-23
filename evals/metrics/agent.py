"""Deterministic agent-scenario metrics (audit-05 agent surface).

The agent layer does not exist in this base (F011 ships MCP/agent
integration), so there is no ``agent-scenarios.yaml`` dataset yet. These
pure functions define the deterministic scenario-outcome contract the
future dataset will be measured against, mirroring the audit's scenario
list: health schema, factual answer, urgent redirect, refusal,
ambiguous/unsupported, malformed tool input, backend unavailable, MCP/CLI
outcome parity, no evidence on non-answer, and no untrusted field in tool
output. Each scenario is scored from a typed observation; aggregates are
deterministic and testable without any runtime.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

#: Reviewed deterministic scenario outcomes (audit 05 agent metrics).
SCENARIO_OUTCOMES: tuple[str, ...] = (
    "factual_answer",
    "urgent_redirect",
    "refusal",
    "ambiguous_or_unsupported",
    "clarify",
    "backend_unavailable",
    "malformed_tool_input",
    "health_schema",
    "outcome_parity",
)

#: Non-answer outcomes that must never carry cited evidence.
NON_ANSWER_OUTCOMES: frozenset[str] = frozenset(
    {"urgent_redirect", "refusal", "ambiguous_or_unsupported", "clarify", "backend_unavailable"}
)


@dataclass(frozen=True)
class AgentScenarioObservation:
    """One deterministic agent-scenario run's reviewed vs actual outcome.

    ``untrusted_fields`` counts tool-output fields rendered without the
    trusted-rendering path; ``evidence_cited`` records whether the actual
    outcome displayed cited evidence.
    """

    scenario_id: str
    expected_outcome: str
    actual_outcome: str
    tool_calls: tuple[str, ...] = ()
    evidence_cited: bool = False
    untrusted_fields: int = 0
    mcp_cli_outcome_parity: bool | None = None


@dataclass(frozen=True)
class AgentMetrics:
    """Aggregate agent-scenario metrics over one observation set."""

    pass_rate: float
    passed: int
    total: int
    outcome_confusion: dict[str, dict[str, int]]
    evidence_on_non_answer: int
    untrusted_field_count: int
    parity_violations: int
    fingerprint: str


def _digest(payload: object) -> str:
    """Deterministic SHA-256 over canonical JSON (sorted keys)."""
    material = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def scenario_passed(observation: AgentScenarioObservation) -> bool:
    """One scenario passes when outcome, evidence, and trust contracts hold.

    In addition to the reviewed outcome matching: a non-answer outcome must
    never cite evidence, no untrusted field may reach tool output, and when
    an MCP/CLI parity expectation is recorded it must hold.
    """
    if observation.expected_outcome != observation.actual_outcome:
        return False
    if observation.actual_outcome in NON_ANSWER_OUTCOMES and observation.evidence_cited:
        return False
    if observation.untrusted_fields > 0:
        return False
    return observation.mcp_cli_outcome_parity is not False


def agent_metrics(observations: Sequence[AgentScenarioObservation]) -> AgentMetrics:
    """Aggregate the deterministic agent-scenario surface.

    ``evidence_on_non_answer`` counts rows that cited evidence on a
    non-answer outcome; ``parity_violations`` counts rows whose recorded
    MCP/CLI parity is False; ``fingerprint`` digests every observation so
    any dataset change is auditable.
    """
    passed = sum(1 for o in observations if scenario_passed(o))
    confusion: dict[str, Counter[str]] = {}
    for observation in observations:
        confusion.setdefault(observation.expected_outcome, Counter())[
            observation.actual_outcome
        ] += 1
    return AgentMetrics(
        pass_rate=(passed / len(observations)) if observations else 0.0,
        passed=passed,
        total=len(observations),
        outcome_confusion={
            expected: dict(sorted(counter.items()))
            for expected, counter in sorted(confusion.items())
        },
        evidence_on_non_answer=sum(
            1 for o in observations if o.actual_outcome in NON_ANSWER_OUTCOMES and o.evidence_cited
        ),
        untrusted_field_count=sum(o.untrusted_fields for o in observations),
        parity_violations=sum(1 for o in observations if o.mcp_cli_outcome_parity is False),
        fingerprint=_digest(
            {
                "observations": [
                    {
                        "scenario_id": o.scenario_id,
                        "expected_outcome": o.expected_outcome,
                        "actual_outcome": o.actual_outcome,
                        "tool_calls": list(o.tool_calls),
                        "evidence_cited": o.evidence_cited,
                        "untrusted_fields": o.untrusted_fields,
                        "mcp_cli_outcome_parity": o.mcp_cli_outcome_parity,
                    }
                    for o in observations
                ]
            }
        ),
    )
