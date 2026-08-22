"""Adapter failure translation contract tests (Plan 004).

Every documented SDK / filesystem / schema fault must translate narrowly to a
typed operational error with the original cause preserved via ``raise ... from``.
Unexpected defects (RuntimeError, TypeError) must propagate untouched.
"""

import json

import pytest

pytest.importorskip("openai")  # optional generation-openai group (Plan 012)

from httpx2 import Request, Response
from openai import (
    APIConnectionError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    ContentFilterFinishReasonError,
    LengthFinishReasonError,
    PermissionDeniedError,
    RateLimitError,
)
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from pydantic import ValidationError

from healthcare_rag.adapters.generation.openai import OpenAIAnswerGenerator
from healthcare_rag.adapters.retrieval.local_bm25 import load_local_corpus
from healthcare_rag.application.errors import (
    CorpusUnavailable,
    GenerationRateLimited,
    GenerationTimedOut,
    GenerationUnavailable,
    ModelOutputInvalid,
    ProviderAuthenticationError,
)
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.domain.products import Product
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim


def _evidence() -> Evidence:
    return Evidence(
        evidence_id="evidence-12345678",
        product=Product.LIPITOR,
        source_revision="revision-1",
        page_numbers=(4,),
        section="Storage",
        text="Store Lipitor between 15 and 30 degrees Celsius.",
        score=1.0,
    )


def _generated() -> GeneratedAnswer:
    return GeneratedAnswer(
        claims=(
            GeneratedClaim(
                text="The monograph says between 15 and 30 degrees Celsius.",
                citations=(
                    Citation(
                        evidence_id="evidence-12345678",
                        quote="between 15 and 30 degrees Celsius",
                    ),
                ),
            ),
        )
    )


class _FakeMessage:
    def __init__(self, parsed_error: Exception | None = None) -> None:
        self._parsed_error = parsed_error

    @property
    def parsed(self) -> GeneratedAnswer:
        if self._parsed_error is not None:
            raise self._parsed_error
        return _generated()


class _FakeCompletion:
    def __init__(self, parsed_error: Exception | None = None) -> None:
        self.choices = (_FakeChoice(_FakeMessage(parsed_error)),)


class _FakeChoice:
    def __init__(self, message: _FakeMessage) -> None:
        self.message = message


class _FakeCompletions:
    def __init__(
        self, error: Exception | None = None, parsed_error: Exception | None = None
    ) -> None:
        self._error = error
        self._parsed_error = parsed_error

    async def parse(self, **kwargs: object) -> _FakeCompletion:
        del kwargs
        if self._error is not None:
            raise self._error
        return _FakeCompletion(self._parsed_error)


class _FakeBeta:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.chat = _FakeChat(completions)


class _FakeChat:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.completions = completions


class _FakeClient:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.beta = _FakeBeta(completions)


def _request() -> Request:
    return Request("POST", "https://api.openai.com/v1/chat/completions")


def _pydantic_validation_error() -> ValidationError:
    return ValidationError.from_exception_data(
        "GeneratedAnswer",
        [
            {
                "type": "missing",
                "loc": ("claims",),
                "msg": "Field required",
                "input": {},
            }
        ],
    )


def _length_completion() -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-test",
        choices=[
            Choice(
                finish_reason="length",
                index=0,
                message=ChatCompletionMessage(content="x", role="assistant"),
            )
        ],
        created=0,
        model="test-model",
        object="chat.completion",
    )


_SDK_MAPPING = [
    (APITimeoutError(request=_request()), GenerationTimedOut),
    (
        AuthenticationError("unauthorized", response=Response(401, request=_request()), body=None),
        ProviderAuthenticationError,
    ),
    (
        PermissionDeniedError("forbidden", response=Response(403, request=_request()), body=None),
        ProviderAuthenticationError,
    ),
    (
        RateLimitError("rate limited", response=Response(429, request=_request()), body=None),
        GenerationRateLimited,
    ),
    (APIConnectionError(request=_request()), GenerationUnavailable),
    (
        APIStatusError("upstream", response=Response(500, request=_request()), body=None),
        GenerationUnavailable,
    ),
    (
        APIStatusError("upstream", response=Response(502, request=_request()), body=None),
        GenerationUnavailable,
    ),
    (
        APIResponseValidationError(Response(200, request=_request()), None),
        ModelOutputInvalid,
    ),
    (_pydantic_validation_error(), ModelOutputInvalid),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("sdk_error", "expected"), _SDK_MAPPING)
async def test_sdk_fault_maps_and_chains_cause(
    sdk_error: Exception, expected: type[Exception]
) -> None:
    generator = OpenAIAnswerGenerator(_FakeClient(_FakeCompletions(error=sdk_error)))
    with pytest.raises(expected) as info:
        await generator.generate("How should Lipitor be stored?", (_evidence(),))
    assert type(info.value.__cause__) is type(sdk_error)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parsed_error", "expected"),
    [
        (LengthFinishReasonError(completion=_length_completion()), ModelOutputInvalid),
        (ContentFilterFinishReasonError(), ModelOutputInvalid),
    ],
)
async def test_finish_reason_faults_map_to_model_output_invalid(
    parsed_error: Exception, expected: type[Exception]
) -> None:
    generator = OpenAIAnswerGenerator(_FakeClient(_FakeCompletions(parsed_error=parsed_error)))
    with pytest.raises(expected) as info:
        await generator.generate("How should Lipitor be stored?", (_evidence(),))
    assert type(info.value.__cause__) is type(parsed_error)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("boom"), TypeError("boom")])
async def test_unexpected_errors_propagate(error: Exception) -> None:
    generator = OpenAIAnswerGenerator(_FakeClient(_FakeCompletions(error=error)))
    with pytest.raises(type(error)):
        await generator.generate("How should Lipitor be stored?", (_evidence(),))


def test_missing_corpus_file_maps_to_corpus_unavailable(tmp_path: object) -> None:
    import pathlib

    data_dir = pathlib.Path(str(tmp_path)) / "data"
    with pytest.raises(CorpusUnavailable) as info:
        load_local_corpus(data_dir=data_dir, docs_dir=pathlib.Path(str(tmp_path)) / "docs")
    assert isinstance(info.value.__cause__, OSError)


def test_invalid_json_maps_to_corpus_unavailable(tmp_path: object) -> None:
    import pathlib

    data_dir = pathlib.Path(str(tmp_path)) / "data"
    data_dir.mkdir()
    (data_dir / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(CorpusUnavailable) as info:
        load_local_corpus(data_dir=data_dir, docs_dir=pathlib.Path(str(tmp_path)) / "docs")
    assert isinstance(info.value.__cause__, json.JSONDecodeError)


def test_schema_fault_maps_to_corpus_unavailable(tmp_path: object) -> None:
    import pathlib

    data_dir = pathlib.Path(str(tmp_path)) / "data"
    data_dir.mkdir()
    (data_dir / "manifest.json").write_text(json.dumps({"chunks": "not-a-list"}), encoding="utf-8")
    with pytest.raises(CorpusUnavailable) as info:
        load_local_corpus(data_dir=data_dir, docs_dir=pathlib.Path(str(tmp_path)) / "docs")
    assert isinstance(info.value.__cause__, ValidationError)


def test_corpus_error_message_never_contains_corpus_content(tmp_path: object) -> None:
    import pathlib

    data_dir = pathlib.Path(str(tmp_path)) / "data"
    data_dir.mkdir()
    secret = "SECRET_MEDICAL_EVIDENCE_PAYLOAD"
    # Malformed corpus whose raw payload contains secret content: the typed
    # error message must stay content-free.
    (data_dir / "manifest.json").write_text(f'{{"{secret}": "broken json', encoding="utf-8")
    with pytest.raises(CorpusUnavailable) as info:
        load_local_corpus(data_dir=data_dir, docs_dir=pathlib.Path(str(tmp_path)) / "docs")
    assert secret not in str(info.value)
