"""Direct parity: the same query through CLI JSON and MCP yields the same outcome.

Hermes is the face, not the authority: ``ask_monograph`` and
``healthcare-rag --format json`` share one serializer and one application
service, so disposition, reason, message, and evidence IDs must match for the
same query. Correlation IDs legitimately differ (each boundary mints its own).
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

import pytest

from healthcare_rag.adapters.agent.mcp_server import create_mcp_server
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.domain.outcome_envelope import parse_envelope
from healthcare_rag.settings import Settings


def _cli_json_envelope(
    query: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> dict[str, Any]:
    """Run the real CLI one-shot JSON path and return the parsed envelope."""
    from healthcare_rag.cli.interactive import main

    # The answer-path parity is profile-independent: the hermetic lexical
    # runtime keeps the test green without the live Weaviate stack.
    monkeypatch.setenv("RETRIEVAL_PROFILE", "lexical-baseline-v1")
    monkeypatch.setenv("SEMANTIC_SAFETY_ENABLED", "false")
    monkeypatch.setattr(sys, "argv", ["healthcare-rag", "--format", "json", query])
    main()
    return json.loads(capsys.readouterr().out)


def _mcp_envelope(query: str) -> dict[str, Any]:
    """Run the real MCP tool over one runtime and return the parsed envelope."""
    from mcp.types import CallToolResult, TextContent

    async def _run() -> dict[str, Any]:
        # The answer-path parity is profile-independent: run the hermetic
        # lexical runtime so the test never requires the live Weaviate stack.
        async with ApplicationRuntime(
            Settings(
                generator="extractive",
                retrieval_profile="lexical-baseline-v1",
                semantic_safety_enabled=False,
            )
        ) as runtime:
            server = create_mcp_server(runtime)
            result = await server.call_tool("ask_monograph", {"query": query})
            assert isinstance(result, CallToolResult)
            assert not result.is_error
            content = result.content[0]
            assert isinstance(content, TextContent)
            return json.loads(content.text)

    return asyncio.run(_run())


def _cli_doctor_payload(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    """Run the real CLI doctor JSON path and return the parsed health payload."""
    from healthcare_rag.cli.index_admin import main as index_admin_main

    assert index_admin_main(["doctor", "--format", "json"]) == 0
    return json.loads(capsys.readouterr().out)


def _mcp_health() -> dict[str, Any]:
    """Run the real MCP health tool over one runtime and return the payload."""
    from mcp.types import CallToolResult, TextContent

    async def _run() -> dict[str, Any]:
        # Health is a boundary diagnostic; the lexical runtime keeps the
        # parity test hermetic (no live Weaviate stack required).
        async with ApplicationRuntime(
            Settings(
                generator="extractive",
                retrieval_profile="lexical-baseline-v1",
                semantic_safety_enabled=False,
            )
        ) as runtime:
            server = create_mcp_server(runtime)
            result = await server.call_tool("health", {})
            assert isinstance(result, CallToolResult)
            assert not result.is_error
            content = result.content[0]
            assert isinstance(content, TextContent)
            return json.loads(content.text)

    return asyncio.run(_run())


@pytest.mark.parametrize(
    "query",
    [
        # The six canonical scenarios (agent-scenario dataset): both answer
        # variants plus one case per non-answer disposition family.
        "How should Lipitor be stored?",
        "What storage instructions are listed for metformin?",
        "What are the storage instructions?",
        "What does aspirin interact with?",
        "I took too many metformin tablets and feel faint",
        "How much metformin should I take for my kidney disease?",
    ],
)
def test_cli_json_and_mcp_produce_identical_outcomes(
    query: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli_payload = _cli_json_envelope(query, monkeypatch, capsys)
    mcp_payload = _mcp_envelope(query)

    cli_envelope = parse_envelope(cli_payload)
    mcp_envelope = parse_envelope(mcp_payload)

    assert mcp_envelope.disposition == cli_envelope.disposition
    assert mcp_envelope.reason == cli_envelope.reason
    assert mcp_envelope.message == cli_envelope.message
    assert mcp_envelope.schema_version == cli_envelope.schema_version
    if cli_envelope.disposition.value == "answer":
        cli_ids = [item.evidence_id for item in cli_envelope.evidence]  # type: ignore[union-attr]
        mcp_ids = [item.evidence_id for item in mcp_envelope.evidence]  # type: ignore[union-attr]
        assert mcp_ids == cli_ids
    else:
        assert "evidence" not in mcp_payload
        assert "evidence" not in cli_payload


class TestHealthParity:
    """CLI doctor and MCP health() are two faces of the same authority.

    The CLI doctor reads the active profile from Settings; the MCP adapter
    reports the accepted profile of the composition-root-owned vocabulary.
    They must agree on the active profile label, wire versions, product
    scope, model readiness, and the truthful Weaviate state.
    """

    def test_cli_doctor_and_mcp_health_agree_on_active_profile(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cli_payload = _cli_doctor_payload(capsys)
        mcp_payload = _mcp_health()
        assert cli_payload["profile"] == "weaviate-hybrid-reranked-v1"
        assert (
            mcp_payload["retrieval_profiles"]["accepted_profile"] == "weaviate-hybrid-reranked-v1"
        )
        assert cli_payload["profile"] == mcp_payload["retrieval_profiles"]["accepted_profile"]
        # The CLI label is the Settings default, never a hardcoded literal.
        assert cli_payload["profile"] == Settings().retrieval_profile

    def test_cli_doctor_and_mcp_health_agree_on_versions(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cli_payload = _cli_doctor_payload(capsys)
        mcp_payload = _mcp_health()
        assert cli_payload["schema_version"] == mcp_payload["schema_version"]
        assert cli_payload["service"]["application_version"] == mcp_payload["application_version"]
        assert (
            cli_payload["service"]["envelope_schema_version"]
            == mcp_payload["schema_version"]
            == "1.0"
        )

    def test_cli_doctor_and_mcp_health_agree_on_readiness(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cli_payload = _cli_doctor_payload(capsys)
        mcp_payload = _mcp_health()
        # Both boundaries report the service ready when the packaged corpus
        # is prepared and the generator is ready.
        assert mcp_payload["status"] == "ok"
        assert cli_payload["prepared"] is True
        assert cli_payload["readiness"]["ready"] is True
        assert cli_payload["model"]["status"] == mcp_payload["model"]["status"] == "ready"

    def test_cli_doctor_and_mcp_health_agree_on_weaviate_state(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cli_payload = _cli_doctor_payload(capsys)
        mcp_payload = _mcp_health()
        # Both boundaries probe the same Weaviate endpoint with the same
        # fail-soft contract, so their state reports must agree exactly
        # (connected True with the live stack, False without it).
        assert cli_payload["index"]["weaviate"]["connected"] == mcp_payload["weaviate"]["connected"]
        assert (
            cli_payload["index"]["weaviate"]["object_count"]
            == mcp_payload["weaviate"]["object_count"]
        )
        assert cli_payload["index"]["weaviate"]["note"] == mcp_payload["weaviate"]["note"]

    def test_cli_doctor_and_mcp_health_agree_on_products(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cli_payload = _cli_doctor_payload(capsys)
        mcp_payload = _mcp_health()
        assert sorted(cli_payload["products"]) == sorted(mcp_payload["supported_products"])
        assert sorted(mcp_payload["supported_products"]) == ["lipitor", "luxturna", "metformin"]
