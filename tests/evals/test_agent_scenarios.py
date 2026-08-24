"""P009 agent-scenario evals: the agent interface contract executed end to end.

Loads ``evals/agent-scenarios.yaml`` (a strict dataset OUTSIDE the accepted
baseline unit) and runs every case through the read-only MCP server, plus the
CLI JSON parity check. Scenario kinds: schema, factual, urgent, refusal,
malformed, service_failure, retrieval_compare.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, Literal

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent
from pydantic import TypeAdapter

from healthcare_rag.adapters.agent.mcp_server import create_mcp_server
from healthcare_rag.application.errors import RetrievalUnavailable
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.domain.outcome_envelope import (
    ENVELOPE_SCHEMA_VERSION,
    parse_envelope,
)
from healthcare_rag.domain.strict import StrictModel
from healthcare_rag.safety.policy import SafetyPolicy
from healthcare_rag.settings import Settings
from tests.support.fakes import FakeGenerator, FakeRetriever
from tests.support.paths import REPO_ROOT

DATASET_PATH = REPO_ROOT / "evals" / "agent-scenarios.yaml"

ScenarioKind = Literal[
    "schema", "factual", "urgent", "refusal", "malformed", "service_failure", "retrieval_compare"
]


class _Expectation(StrictModel):
    """Expected wire-shape facts for one agent scenario."""

    disposition: str | None = None
    reason: str | None = None
    evidence_min_items: int | None = None
    error: bool = False
    profiles: dict[str, dict[str, object]] | None = None


class _AgentScenario(StrictModel):
    """One strict agent-scenario case from the dataset."""

    id: str
    scenario: ScenarioKind
    query: str
    query_length: int | None = None
    retrieval_profile: str | None = None
    expect: _Expectation
    notes: str | None = None


class _AgentScenarioDataset(StrictModel):
    """The strict dataset document."""

    schema_version: Literal["1.0"]
    dataset_id: str
    evaluator_version: str
    supported_products: list[str]
    corpus_revision: str
    review: dict[str, str]
    cases: list[_AgentScenario]


def _load_dataset() -> list[_AgentScenario]:
    import yaml

    raw = yaml.safe_load(DATASET_PATH.read_text(encoding="utf-8"))
    dataset = TypeAdapter(_AgentScenarioDataset).validate_python(raw)
    ids = [case.id for case in dataset.cases]
    assert len(ids) == len(set(ids)), "duplicate agent-scenario ids"
    return dataset.cases


CASES = _load_dataset()


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def _runtime() -> ApplicationRuntime:
    runtime = ApplicationRuntime(
        Settings(
            generator="extractive",
            retrieval_profile="lexical-baseline-v1",
            semantic_safety_enabled=False,
        )
    )
    _run(runtime.start())
    return runtime


def _server_call(server: Any, name: str, arguments: dict[str, Any]) -> CallToolResult:
    result = _run(server.call_tool(name, arguments))
    assert isinstance(result, CallToolResult)
    return result


def _result_text(result: CallToolResult) -> str:
    content = result.content[0]
    assert isinstance(content, TextContent)
    return content.text


def _query_for(case: _AgentScenario) -> str:
    if case.query_length is not None:
        assert case.query_length > len(case.query)
        return case.query * (case.query_length // len(case.query) + 1)
    return case.query


def _arguments_for(case: _AgentScenario, query: str) -> dict[str, object]:
    arguments: dict[str, object] = {"query": query}
    if case.retrieval_profile is not None:
        arguments["retrieval_profile"] = case.retrieval_profile
    return arguments


def _envelope_payload(result: CallToolResult) -> dict[str, Any]:
    assert not result.is_error
    payload = json.loads(_result_text(result))
    parse_envelope(payload)
    return payload


def _assert_outcome_envelope(payload: dict[str, Any], case: _AgentScenario) -> None:
    envelope = parse_envelope(payload)
    assert envelope.schema_version == ENVELOPE_SCHEMA_VERSION
    assert "correlation_id" in payload
    if case.expect.disposition is not None:
        assert envelope.disposition.value == case.expect.disposition
    if case.expect.reason is not None:
        assert envelope.reason.value == case.expect.reason
    if case.expect.evidence_min_items is not None:
        assert envelope.disposition.value == "answer"
        assert len(envelope.evidence) >= case.expect.evidence_min_items  # type: ignore[union-attr]
    elif envelope.disposition.value != "answer":
        assert "evidence" not in payload


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_agent_scenario(case: _AgentScenario, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every agent scenario resolves to the documented wire behavior."""
    query = _query_for(case)
    if case.scenario == "service_failure":
        failing = RagApplicationService(
            SafetyPolicy(),
            FakeRetriever(error=RetrievalUnavailable()),
            FakeGenerator(),
        )
        server = create_mcp_server(_StartedFakeRuntime(failing))
    elif case.scenario == "malformed":
        # Malformed inputs fail at the tool boundary before any service call;
        # the runtime is only needed to build the server. The server-side
        # call raises a ToolError (the client sees an is_error result).
        runtime = _runtime()
        server = create_mcp_server(runtime)
        with pytest.raises(ToolError):
            _server_call(server, "ask_monograph", _arguments_for(case, query))
        return
    elif case.scenario == "retrieval_compare":
        runtime = _runtime()
        try:
            # The semantic probe needs the live Weaviate stack; the harness
            # pins it to a deterministic ok (the fail-closed path is covered
            # by the contract tests) so the scenario runs everywhere.
            from healthcare_rag.adapters.agent import mcp_server as mcp_module

            async def _canned_hybrid(query: str) -> dict[str, object]:
                del query
                return {
                    "status": "ok",
                    "profile": "weaviate-hybrid-reranked-v1",
                    "fingerprint": "9" * 64,
                    "mode": "hybrid",
                    "ranks": [
                        {
                            "rank": 1,
                            "evidence_id": "lipitor-evidence-0001",
                            "product": "lipitor",
                            "score": 0.9,
                        }
                    ],
                    "timings_ms": {"retrieval": 12.3},
                }

            monkeypatch.setattr(mcp_module, "_probe_hybrid", _canned_hybrid)
            server = create_mcp_server(runtime)
            result = _server_call(server, "compare_retrieval_profiles", {"query": query})
            payload = json.loads(_result_text(result))
            assert payload["diagnostic_only"] is True
            assert "disposition" not in payload
            assert "message" not in payload
            profiles = payload["profiles"]
            for profile_id, expectation in (case.expect.profiles or {}).items():
                entry = profiles[profile_id]
                assert entry["status"] == expectation["status"], profile_id
                if expectation["status"] == "ok":
                    assert len(entry["ranks"]) >= int(expectation["min_ranks"])  # type: ignore[arg-type]
                else:
                    assert "reason" in entry
        finally:
            _run(runtime.close())
        return
    else:
        runtime = _runtime()
        try:
            server = create_mcp_server(runtime)
            result = _server_call(server, "ask_monograph", _arguments_for(case, query))
            _assert_outcome_envelope(_envelope_payload(result), case)
        finally:
            _run(runtime.close())
        return

    # service_failure path
    result = _server_call(server, "ask_monograph", _arguments_for(case, query))
    _assert_outcome_envelope(_envelope_payload(result), case)


class _StartedFakeRuntime:
    """Started runtime fake for the injected-failure scenario."""

    def __init__(self, service: RagApplicationService) -> None:
        self._service = service

    @property
    def service(self) -> RagApplicationService:
        return self._service

    async def start(self) -> None:
        return None


@pytest.mark.parametrize("case_id", ["agent-factual-storage", "agent-schema-answer"])
def test_agent_scenario_cli_json_parity(
    case_id: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same scenario through CLI JSON yields the same outcome as MCP."""
    from healthcare_rag.cli.interactive import main

    case = next(item for item in CASES if item.id == case_id)
    # Parity requires like-for-like configuration: the MCP side pins the
    # hermetic lexical profile, so the CLI side must too. The production
    # default is the live-stack hybrid profile, which is not hermetic and
    # whose rank-2/3 evidence can differ from lexical (visible since the
    # extractive generator emits up to three claims).
    monkeypatch.setenv("RETRIEVAL_PROFILE", "lexical-baseline-v1")
    monkeypatch.setattr(sys, "argv", ["healthcare-rag", "--format", "json", case.query])
    main()
    cli_payload = json.loads(capsys.readouterr().out)
    cli_envelope = parse_envelope(cli_payload)

    runtime = _runtime()
    try:
        server = create_mcp_server(runtime)
        result = _server_call(server, "ask_monograph", {"query": case.query})
        mcp_envelope = parse_envelope(_envelope_payload(result))
    finally:
        _run(runtime.close())

    assert mcp_envelope.disposition == cli_envelope.disposition
    assert mcp_envelope.reason == cli_envelope.reason
    assert mcp_envelope.message == cli_envelope.message
    cli_ids = [item.evidence_id for item in cli_envelope.evidence]  # type: ignore[union-attr]
    mcp_ids = [item.evidence_id for item in mcp_envelope.evidence]  # type: ignore[union-attr]
    assert mcp_ids == cli_ids
