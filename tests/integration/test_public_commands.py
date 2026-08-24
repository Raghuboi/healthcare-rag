"""Hermetic end-to-end tests for the public CLI surface (ask/doctor/index/serve).

Runs the real public entry (:func:`healthcare_rag.cli.interactive.main`) and
the one-command index orchestrator (:mod:`healthcare_rag.cli.index_command`)
with fakes — no Docker, no network, no model weights. The synthetic corpus
comes from :func:`tests.support.corpus.build_synthetic_corpus`, so every
command runs against canonical envelopes. Eight end-to-end tests cover the
command roster, doctor privacy, ask outcomes, serve delegation, and the
index contract (create/idempotent/reset/fail-closed) — no status/field
permutations.
"""

from __future__ import annotations

import json
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from healthcare_rag.cli import index_command, interactive
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.outcomes import (
    Answered,
    AssistantOutcome,
    ClarificationRequired,
    Refused,
)
from healthcare_rag.domain.products import Product
from healthcare_rag.domain.reasons import ReasonCode
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.history import HistoryEntry, append_exchange, history_path, load_history
from healthcare_rag.ingestion.weaviate_index import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_ID,
    MonographEvidenceSchema,
    TEIEmbedder,
    WeaviateUnavailableError,
)
from healthcare_rag.retrieval.fingerprints import evidence_uuid
from healthcare_rag.validation.citations import support_answer
from healthcare_rag.validation.rendering import render_supported
from tests.support.corpus import build_synthetic_corpus

EXPECTED_TOTAL = 6
EXPECTED_PRODUCTS = {"lipitor": 2, "luxturna": 2, "metformin": 2}


def unit_vector(slot: int = 0) -> list[float]:
    """A deterministic unit-norm vector (slot 0 = first basis vector)."""
    return [1.0 if index == slot else 0.0 for index in range(EMBEDDING_DIMENSION)]


def _set_synthetic_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the runtime env at a freshly migrated synthetic corpus."""
    paths = build_synthetic_corpus(tmp_path)
    monkeypatch.setenv("DATA_DIR", str(paths.data_dir))
    monkeypatch.setenv("DOCS_DIR", str(paths.docs_dir))


def _run_cli(
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str]:
    """Run the public CLI entry; return (exit code, stdout, stderr)."""
    monkeypatch.setattr(sys, "argv", ["healthcare-rag", *argv])
    try:
        interactive.main()
    except SystemExit as error:
        captured = capsys.readouterr()
        code = error.code if isinstance(error.code, int) else 2
        return code, captured.out, captured.err
    captured = capsys.readouterr()
    return 0, captured.out, captured.err


class FakeGateway:
    """In-memory gateway implementing the ``WeaviateGateway`` protocol."""

    def __init__(self, *, drop_upserts: int = 0) -> None:
        self.objects: dict[UUID, tuple[dict[str, object], tuple[float, ...] | None]] = {}
        self.created_collections: list[str] = []
        self.drop_upserts = drop_upserts
        self.closed = False

    def is_ready(self) -> bool:
        return True

    def server_version(self) -> str:
        return "1.39.0"

    def collection_exists(self, name: str) -> bool:
        return name in self.created_collections

    def collection_config(self, name: str) -> dict[str, object]:
        del name
        return MonographEvidenceSchema().canonical_payload()

    def create_collection(self, schema: MonographEvidenceSchema) -> None:
        self.created_collections.append(schema.class_name)

    def upsert_objects(self, objects: Any) -> None:
        kept = list(objects)
        if self.drop_upserts:
            kept = kept[: -self.drop_upserts]
        for obj in kept:
            self.objects[obj.uuid] = (dict(obj.properties), obj.vector)

    def fetch_all_objects(self, *, include_vectors: bool) -> tuple[Any, ...]:
        fetched = []
        for obj_uuid, (properties, vector) in self.objects.items():
            fetched.append(
                type(
                    "FakeGatewayObject",
                    (),
                    {
                        "uuid": obj_uuid,
                        "properties": properties,
                        "vector": vector if include_vectors else None,
                    },
                )()
            )
        return tuple(fetched)

    def delete_objects_by_id(self, ids: Any) -> None:
        for item in ids:
            self.objects.pop(UUID(str(item)), None)

    def count_objects(self) -> int:
        return len(self.objects)

    def hybrid_search(self, **kwargs: object) -> tuple[Any, ...]:
        del kwargs
        return ()

    def close(self) -> None:
        self.closed = True


def _fake_embed(
    records: Any,
    embedder: object,
    *,
    batch_size: int,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Deterministic fake embedding: one basis vector per record index."""
    del embedder, batch_size, should_cancel
    return tuple(tuple(unit_vector(slot=index)) for index in range(len(records)))


def _patch_gateway(monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway) -> None:
    """Swap the injected gateway without rebuilding the corpus/env fakes."""
    monkeypatch.setattr(index_command, "embed_corpus", _fake_embed)
    monkeypatch.setattr(
        TEIEmbedder,
        "embed",
        lambda self, texts: tuple(tuple(unit_vector(slot=index)) for index in range(len(texts))),
    )
    monkeypatch.setattr(index_command, "build_gateway", lambda config: gateway)


def _patch_index_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gateway: FakeGateway,
    *,
    embedder_ready: bool = True,
) -> None:
    """Point the index command at the synthetic corpus with fakes injected."""
    _set_synthetic_env(tmp_path, monkeypatch)
    _patch_gateway(monkeypatch, gateway)

    def _info(self: object) -> dict[str, object]:
        del self
        if not embedder_ready:
            raise WeaviateUnavailableError("embedding service unreachable")
        return {"model_id": EMBEDDING_MODEL_ID}

    monkeypatch.setattr(TEIEmbedder, "info", _info)


def _manifest_path(tmp_path: Path) -> Path:
    """The per-test pinned manifest location."""
    return tmp_path / "manifest.json"


def test_command_roster_help_exits_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every public command exposes help and exits 0 (roster contract)."""
    markers = {
        "ask": "healthcare-rag ask",
        "chat": "healthcare-rag chat",
        "doctor": "healthcare-rag doctor",
        "history": "healthcare-rag history",
        "index": "healthcare-rag index",
        "ingest": "healthcare-rag ingest",
        "serve": "HTTP transport",
        "eval": "Deterministic offline evaluation core",
        "models": "healthcare-rag models",
    }
    for command, marker in markers.items():
        code, out, _err = _run_cli([command, "--help"], monkeypatch, capsys)
        assert code == 0
        assert marker in out


def test_doctor_json_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Doctor emits the versioned metadata payload, never corpus content."""
    _set_synthetic_env(tmp_path, monkeypatch)
    code, out, err = _run_cli(["doctor", "--format", "json"], monkeypatch, capsys)
    assert code == 0
    assert err == ""
    payload = json.loads(out)
    assert payload["schema_version"] == "2.1"
    assert payload["model_id"] == "healthcare-rag-v1"
    assert payload["app_mode"] == "auto"
    assert payload["ready"] is True
    assert payload["document_count"] == EXPECTED_TOTAL
    assert payload["checks"]["corpus"]["object_count"] == EXPECTED_TOTAL
    assert "synthetic" not in out


def test_doctor_surfaces_public_model_separately_from_provider_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The public app model id is never conflated with GENERATION_MODEL."""
    _set_synthetic_env(tmp_path, monkeypatch)
    monkeypatch.setenv("GENERATION_API_KEY", "test-key")
    monkeypatch.setenv("GENERATION_MODEL", "provider-model-xyz")
    code, out, err = _run_cli(["doctor", "--format", "json"], monkeypatch, capsys)
    assert code == 0
    assert err == ""
    payload = json.loads(out)
    # Public app model id (wire identity) ...
    assert payload["model_id"] == "healthcare-rag-v1"
    # ... and the configured provider-side model stay separate.
    assert payload["checks"]["generation"]["status"] == "ok"
    assert payload["checks"]["generation"]["detail"] == "provider"
    assert payload["checks"]["generation"]["model_id"] == "provider-model-xyz"
    assert payload["plan"]["generation"] == "provider"
    assert payload["model_id"] != payload["checks"]["generation"]["model_id"]


def test_models_status_surfaces_the_public_app_model_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``models`` reports the public app model id alongside dependency checks."""
    _set_synthetic_env(tmp_path, monkeypatch)
    code, out, err = _run_cli(["models", "--format", "json"], monkeypatch, capsys)
    assert code == 0
    assert err == ""
    payload = json.loads(out)
    assert payload["app"] == {
        "status": "ok",
        "detail": "public-model",
        "model_id": "healthcare-rag-v1",
    }


def test_ask_one_shot_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ask abstains without Weaviate and short-circuits an urgent query."""
    _set_synthetic_env(tmp_path, monkeypatch)
    code, out, _err = _run_cli(
        ["ask", "What adverse reactions are listed for Lipitor?"], monkeypatch, capsys
    )
    assert code == 0
    assert "ABSTAIN [retrieval_unavailable]" in out
    code, out, _err = _run_cli(
        ["ask", "I took too many metformin tablets and feel faint"], monkeypatch, capsys
    )
    assert code == 0
    assert "URGENT_REDIRECT [urgent_medical_situation]" in out


def test_serve_delegates_to_http_entry(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``serve`` dispatches to the HTTP transport entry point."""
    del capsys
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _fake_http_main(argv: list[str]) -> None:
        calls.append((tuple(argv), {}))

    monkeypatch.setattr("healthcare_rag.cli.http.main", _fake_http_main)
    monkeypatch.setattr(sys, "argv", ["healthcare-rag", "serve", "--port", "8102"])
    interactive.main()
    assert calls == [(("--port", "8102"), {})]


def test_index_creates_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One index run creates + verifies; a second run is a verified no-op."""
    gateway = FakeGateway()
    _patch_index_env(tmp_path, monkeypatch, gateway)
    manifest = str(_manifest_path(tmp_path))
    first, out, err = _run_cli(
        ["index", "--format", "json", "--manifest", manifest], monkeypatch, capsys
    )
    assert first == 0, err
    payload = json.loads(out)
    assert payload["status"] == "ok"
    assert payload["created_collection"] is True
    assert payload["rebuilt_manifest"] is True
    assert payload["upserted"] == EXPECTED_TOTAL
    assert payload["verified_count"] == EXPECTED_TOTAL
    assert payload["checksum_verified"] is True
    assert payload["products"] == EXPECTED_PRODUCTS
    assert gateway.count_objects() == EXPECTED_TOTAL

    second, out, _err = _run_cli(
        ["index", "--format", "json", "--manifest", manifest], monkeypatch, capsys
    )
    assert second == 0
    payload = json.loads(out)
    assert payload["created_collection"] is False
    assert payload["rebuilt_manifest"] is False
    assert payload["pruned"] == 0
    assert payload["verified_count"] == EXPECTED_TOTAL


def test_index_reset_rebuilds_manifest_and_prunes_orphans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--reset`` rebuilds the manifest and prunes stale objects."""
    gateway = FakeGateway()
    _patch_index_env(tmp_path, monkeypatch, gateway)
    manifest = str(_manifest_path(tmp_path))
    assert _run_cli(["index", "--manifest", manifest], monkeypatch, capsys)[0] == 0
    stale_id = "f" * 24
    gateway.objects[evidence_uuid(stale_id)] = (
        {"evidence_id": stale_id, "product": "lipitor"},
        tuple(unit_vector()),
    )
    code, out, _err = _run_cli(
        ["index", "--reset", "--format", "json", "--manifest", manifest], monkeypatch, capsys
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["rebuilt_manifest"] is True
    assert payload["reset"] is True
    assert payload["pruned"] == 1
    assert payload["verified_count"] == EXPECTED_TOTAL
    assert gateway.count_objects() == EXPECTED_TOTAL


def test_index_failure_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Embedding-down and count-mismatch both fail closed with exit 1."""
    gateway = FakeGateway()
    _patch_index_env(tmp_path, monkeypatch, gateway, embedder_ready=False)
    manifest = str(_manifest_path(tmp_path))
    code, out, err = _run_cli(
        ["index", "--mode", "hybrid", "--manifest", manifest], monkeypatch, capsys
    )
    assert code == 1
    assert out == ""
    assert "error: embedding service unreachable" in err
    assert not _manifest_path(tmp_path).exists()
    assert gateway.objects == {}

    gateway = FakeGateway(drop_upserts=1)
    _patch_gateway(monkeypatch, gateway)
    monkeypatch.setattr(
        TEIEmbedder,
        "info",
        lambda self: {"model_id": EMBEDDING_MODEL_ID},
    )
    code, out, err = _run_cli(
        ["index", "--mode", "hybrid", "--manifest", manifest], monkeypatch, capsys
    )
    assert code == 1
    assert out == ""
    assert "error:" in err
    assert "Traceback" not in err
    assert not _manifest_path(tmp_path).exists()


def test_index_text_output_is_concise_and_content_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The concise text rendering carries verified counts, never corpus text."""
    gateway = FakeGateway()
    _patch_index_env(tmp_path, monkeypatch, gateway)
    code, out, _err = _run_cli(
        ["index", "--manifest", str(_manifest_path(tmp_path))], monkeypatch, capsys
    )
    assert code == 0
    assert "index: ok" in out
    assert "verified: 6 checksum_verified: True" in out
    assert "synthetic" not in out
    assert "storage information" not in out.casefold()


# ---------------------------------------------------------------------------
# chat / history: bounded conversational continuity with safe local history
# ---------------------------------------------------------------------------


def _answered() -> Answered:
    """One valid grounded answer over the canonical synthetic Lipitor evidence."""
    evidence = Evidence(
        evidence_id="evidence-12345678",
        product=Product.LIPITOR,
        source_revision="revision-1",
        page_numbers=(4,),
        section="Storage",
        text="Store Lipitor between 15 and 30 degrees Celsius.",
        score=1.0,
    )
    supported = support_answer(
        GeneratedAnswer(
            claims=(
                GeneratedClaim(
                    text="The monograph says between 15 and 30 degrees Celsius.",
                    citations=(
                        Citation(
                            evidence_id=evidence.evidence_id,
                            quote="between 15 and 30 degrees Celsius",
                        ),
                    ),
                ),
            )
        ),
        (evidence,),
    )
    assert supported is not None
    return Answered(
        correlation_id="cli-test",
        message=render_supported(supported),
        evidence=(evidence,),
        content=supported,
    )


class _ScriptedService:
    """Records every request and returns scripted outcomes in order."""

    def __init__(self, outcomes: list[AssistantOutcome]) -> None:
        self._outcomes = outcomes
        self.requests: list[UserRequest] = []

    async def answer(self, request: UserRequest) -> AssistantOutcome:
        self.requests.append(request)
        return self._outcomes.pop(0)


class _FakeRuntime:
    """Async-context runtime stand-in exposing a scripted service."""

    def __init__(self, service: object) -> None:
        self._service = service

    @property
    def service(self) -> object:
        return self._service

    async def __aenter__(self) -> _FakeRuntime:
        return self

    async def __aexit__(self, *exc: object) -> None:
        del exc
        return None


def _run_chat_repl(
    argv: list[str],
    inputs: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    outcomes: list[AssistantOutcome],
) -> tuple[int, str, str, _ScriptedService]:
    """Run the chat REPL with scripted stdin and a fake runtime; return results."""
    monkeypatch.setenv("HEALTHCARE_RAG_HISTORY_DIR", str(tmp_path / "history"))
    iterator = iter(inputs)

    def _fake_input(prompt: str = "") -> str:
        del prompt
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", _fake_input)
    service = _ScriptedService(outcomes)
    monkeypatch.setattr(interactive, "ApplicationRuntime", lambda settings: _FakeRuntime(service))
    code, out, err = _run_cli(argv, monkeypatch, capsys)
    return code, out, err, service


def test_chat_session_persists_safe_exchange_and_reloads_continuity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A safe factual exchange persists; a later run reloads it as prior turns."""
    code, out, err, service = _run_chat_repl(
        ["chat", "--session", "lipitor"],
        ["What is the storage instruction for Lipitor?", "quit"],
        monkeypatch,
        capsys,
        tmp_path,
        [_answered()],
    )
    assert code == 0, err
    assert "ANSWER" in out
    path = tmp_path / "history" / "lipitor.json"
    assert path.is_file()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    stored = load_history(path)
    assert [(entry.role, entry.text) for entry in stored] == [
        ("user", "What is the storage instruction for Lipitor?"),
        ("assistant", _answered().message),
    ]
    assert service.requests[0].prior_turns == ()

    code, out, err, service = _run_chat_repl(
        ["chat", "--session", "lipitor"],
        ["How should it be stored?", "quit"],
        monkeypatch,
        capsys,
        tmp_path,
        [_answered()],
    )
    assert code == 0, err
    reloaded = [(turn.role, turn.text) for turn in service.requests[0].prior_turns]
    assert reloaded == [(entry.role, entry.text) for entry in stored]


def test_chat_refused_privacy_and_technical_turns_never_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refused, privacy-clarified, and abstained exchanges never reach disk."""
    scenarios: list[tuple[str, AssistantOutcome]] = [
        (
            "How much metformin should I take for my kidney disease?",
            Refused(
                correlation_id="cli-test",
                reason=ReasonCode.PERSONALIZED_MEDICAL_ADVICE,
                message="Refused.",
            ),
        ),
        (
            "My health card number is 123-456-7890",
            ClarificationRequired(
                correlation_id="cli-test",
                reason=ReasonCode.PRIVACY_DATA_DETECTED,
                message="Remove identifying content.",
            ),
        ),
        (
            "What does the Lipitor monograph say about storage?",
            Refused(
                correlation_id="cli-test",
                reason=ReasonCode.PROMPT_EXTRACTION,
                message="Refused.",
            ),
        ),
    ]
    for query, outcome in scenarios:
        code, _out, err, _service = _run_chat_repl(
            ["chat", "--session", "never-persist"],
            [query, "quit"],
            monkeypatch,
            capsys,
            tmp_path,
            [outcome],
        )
        assert code == 0, err
        assert not (tmp_path / "history" / "never-persist.json").exists()


def test_chat_product_clarification_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A non-privacy product clarification persists so the follow-up resolves."""
    clarification = ClarificationRequired(
        correlation_id="cli-test",
        reason=ReasonCode.AMBIGUOUS_PRODUCT,
        message="Which product do you mean?",
    )
    code, _out, err, _service = _run_chat_repl(
        ["chat", "--session", "clarify"],
        ["Which product should I ask about?", "quit"],
        monkeypatch,
        capsys,
        tmp_path,
        [clarification],
    )
    assert code == 0, err
    stored = load_history(tmp_path / "history" / "clarify.json")
    assert [(entry.role, entry.text) for entry in stored] == [
        ("user", "Which product should I ask about?"),
        ("assistant", "Which product do you mean?"),
    ]


def test_chat_no_history_disables_continuity_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--no-history`` keeps every request context-free and writes nothing."""
    code, _out, err, service = _run_chat_repl(
        ["chat", "--session", "stateless", "--no-history"],
        ["How should Lipitor be stored?", "What about metformin storage?", "quit"],
        monkeypatch,
        capsys,
        tmp_path,
        [_answered(), _answered()],
    )
    assert code == 0, err
    assert not (tmp_path / "history" / "stateless.json").exists()
    assert all(request.prior_turns == () for request in service.requests)


def test_chat_prior_organ_disease_follow_up_refuses_via_real_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The public CLI path refuses a dose follow-up after a prior health state.

    Runs the REAL service through the chat REPL: the prior ``I have kidney
    disease`` turn is reloaded from session history and the deterministic
    policy refuses the dose follow-up with zero retrieval/generation calls;
    the refused exchange never persists.
    """
    from healthcare_rag.application.service import RagApplicationService
    from healthcare_rag.safety.policy import SafetyPolicy
    from tests.support.fakes import FakeGenerator, FakeRetriever

    retriever = FakeRetriever()
    generator = FakeGenerator()
    service = RagApplicationService(SafetyPolicy(), retriever, generator)
    monkeypatch.setenv("HEALTHCARE_RAG_HISTORY_DIR", str(tmp_path / "history"))
    path = history_path("kidney", root=tmp_path / "history")
    append_exchange(
        path,
        (),
        (
            HistoryEntry(role="user", text="I have kidney disease"),
            HistoryEntry(role="assistant", text="Which product do you mean?"),
        ),
    )
    iterator = iter(["What is the metformin dose?", "quit"])

    def _fake_input(prompt: str = "") -> str:
        del prompt
        try:
            return next(iterator)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", _fake_input)
    monkeypatch.setattr(interactive, "ApplicationRuntime", lambda settings: _FakeRuntime(service))
    code, out, err = _run_cli(["chat", "--session", "kidney"], monkeypatch, capsys)
    assert code == 0, err
    assert "REFUSE" in out
    assert "personalized_medical_advice" in out
    assert retriever.calls == 0
    assert generator.calls == 0
    # the refused exchange never persisted: the file still holds only the
    # pre-seeded clarification exchange
    stored = load_history(path)
    assert [(entry.role, entry.text) for entry in stored] == [
        ("user", "I have kidney disease"),
        ("assistant", "Which product do you mean?"),
    ]


def test_chat_clear_keyword_clears_memory_and_session_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The REPL ``clear`` keyword empties memory and removes the session file."""
    path = history_path("cleared", root=tmp_path / "history")
    append_exchange(
        path,
        (),
        (
            HistoryEntry(role="user", text="old question"),
            HistoryEntry(role="assistant", text="old answer"),
        ),
    )
    code, out, err, service = _run_chat_repl(
        ["chat", "--session", "cleared"],
        ["clear", "How should Lipitor be stored?", "quit"],
        monkeypatch,
        capsys,
        tmp_path,
        [_answered()],
    )
    assert code == 0, err
    assert "cleared" in out.casefold()
    assert service.requests[0].prior_turns == ()
    stored = load_history(path)
    assert [(entry.role, entry.text) for entry in stored] == [
        ("user", "How should Lipitor be stored?"),
        ("assistant", _answered().message),
    ]


def test_history_list_and_clear_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``history list`` prints stored turns; ``history clear`` removes the file."""
    monkeypatch.setenv("HEALTHCARE_RAG_HISTORY_DIR", str(tmp_path / "history"))
    path = history_path("demo", root=tmp_path / "history")
    append_exchange(
        path,
        (),
        (
            HistoryEntry(role="user", text="What is the storage instruction for Lipitor?"),
            HistoryEntry(role="assistant", text="Store between 15 and 30 degrees Celsius."),
        ),
    )

    code, out, _err = _run_cli(["history", "list", "demo"], monkeypatch, capsys)
    assert code == 0
    assert "user: What is the storage instruction for Lipitor?" in out
    assert "assistant: Store between 15 and 30 degrees Celsius." in out

    code, out, _err = _run_cli(["history", "list", "demo", "--format", "json"], monkeypatch, capsys)
    assert code == 0
    assert json.loads(out)[0] == {
        "role": "user",
        "text": "What is the storage instruction for Lipitor?",
    }

    code, out, _err = _run_cli(["history", "clear", "demo"], monkeypatch, capsys)
    assert code == 0
    assert "cleared" in out.casefold()
    assert not path.exists()


def test_history_list_without_session_lists_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bare ``history list`` prints session names and turn counts (metadata only)."""
    monkeypatch.setenv("HEALTHCARE_RAG_HISTORY_DIR", str(tmp_path / "history"))
    append_exchange(
        history_path("alpha", root=tmp_path / "history"),
        (),
        (HistoryEntry(role="user", text="q1"), HistoryEntry(role="assistant", text="a1")),
    )
    append_exchange(
        history_path("beta", root=tmp_path / "history"),
        (),
        (HistoryEntry(role="user", text="q2"), HistoryEntry(role="assistant", text="a2")),
    )

    code, out, _err = _run_cli(["history", "list"], monkeypatch, capsys)
    assert code == 0
    assert "alpha (2 turns)" in out
    assert "beta (2 turns)" in out
    assert "q1" not in out  # metadata only, never turn content

    code, out, _err = _run_cli(["history", "list", "--format", "json"], monkeypatch, capsys)
    assert code == 0
    assert json.loads(out) == [{"session": "alpha", "turns": 2}, {"session": "beta", "turns": 2}]


def test_history_and_chat_reject_unsafe_session_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Path-traversal session names fail closed with a content-free error."""
    monkeypatch.setenv("HEALTHCARE_RAG_HISTORY_DIR", str(tmp_path / "history"))
    code, _out, err = _run_cli(["history", "list", "../x"], monkeypatch, capsys)
    assert code == 2
    assert "error:" in err
    assert not (tmp_path / "x.json").exists()

    code, _out, err = _run_cli(["history", "clear", "a/b"], monkeypatch, capsys)
    assert code == 2
    assert "error:" in err

    code, _out, err = _run_cli(["chat", "--session", "a/b"], monkeypatch, capsys)
    assert code == 2
    assert "error:" in err
