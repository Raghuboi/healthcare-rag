"""Provider-neutral generation: json_object requests, strict local validation.

The adapter must request ``json_object`` (never the SDK json_schema mode
DeepSeek rejects), treat provider content as untrusted, and parse it only
with ``GeneratedAnswer.model_validate_json``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("openai")

from httpx2 import Request, Response
from openai import (
    APIConnectionError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from healthcare_rag.application.errors import (
    GenerationRateLimitedError,
    GenerationTimedOutError,
    GenerationUnavailableError,
    ModelOutputInvalidError,
    ProviderAuthenticationError,
)
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.generation.openai_compatible import OpenAIAnswerGenerator


def _valid_json() -> str:
    claim = {
        "text": "Lipitor should be stored between 15 and 30 degrees Celsius.",
        "citations": [
            {"evidence_id": "evidence-12345678", "quote": "between 15 and 30 degrees Celsius"}
        ],
    }
    return json.dumps({"claims": [claim]})


_INVALID_CONTENT = [
    "{not json",  # malformed JSON
    '{"claims": 42}',  # claims is not an array
    '{"claims": [{"text": "x"}], "extra": 1}',  # unknown field and missing citations
    '{"claims": [{"text": "x", "citations": []}]}',  # citations must be non-empty
    None,  # missing content
    "",  # empty content
    123,  # non-string content
]


class _FakeClient:  # no beta surface: proves chat.completions.create
    def __init__(
        self,
        content: object = None,
        finish_reason: object = "stop",
        error: Exception | None = None,
        *,
        empty_choices: bool = False,
    ) -> None:
        self.captured: dict[str, object] = {}
        self._content = content
        self._finish_reason = finish_reason
        self._error = error
        self._empty_choices = empty_choices
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: object) -> SimpleNamespace:
        self.captured.update(kwargs)
        if self._error is not None:
            raise self._error
        message = SimpleNamespace(content=self._content)
        choice = SimpleNamespace(finish_reason=self._finish_reason, message=message)
        return SimpleNamespace(choices=[] if self._empty_choices else [choice])


async def _generate(client: _FakeClient, evidence: Evidence):
    return await OpenAIAnswerGenerator(client, model="deepseek-chat").generate(
        "How should Lipitor be stored?", (evidence,)
    )


@pytest.mark.asyncio
async def test_generate_requests_json_object_with_full_evidence(evidence: Evidence) -> None:
    client = _FakeClient(content=_valid_json())
    result = await _generate(client, evidence)
    assert client.captured["model"] == "deepseek-chat"
    assert client.captured["temperature"] == 0
    assert client.captured["response_format"] == {"type": "json_object"}
    user_content = str(client.captured["messages"][1]["content"])
    assert "evidence-12345678" in user_content
    assert "15 and 30 degrees Celsius" in user_content
    assert result.claims[0].citations[0].evidence_id == "evidence-12345678"
    assert result.claims[0].citations[0].quote == "between 15 and 30 degrees Celsius"


@pytest.mark.asyncio
@pytest.mark.parametrize("content", _INVALID_CONTENT)
async def test_generate_rejects_untrusted_content(content: object, evidence: Evidence) -> None:
    with pytest.raises(ModelOutputInvalidError):
        await _generate(_FakeClient(content=content), evidence)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["length", "content_filter", "tool_calls", None])
async def test_generate_rejects_non_stop_finish_reason(
    finish_reason: object, evidence: Evidence
) -> None:
    with pytest.raises(ModelOutputInvalidError):
        await _generate(_FakeClient(content=_valid_json(), finish_reason=finish_reason), evidence)


@pytest.mark.asyncio
async def test_generate_rejects_missing_choice(evidence: Evidence) -> None:
    with pytest.raises(ModelOutputInvalidError):
        await _generate(_FakeClient(empty_choices=True), evidence)


def _request() -> Request:
    return Request("POST", "https://api.deepseek.com/v1/chat/completions")


def _status_error(message: str, status: int, kind: type[APIStatusError]) -> APIStatusError:
    return kind(message, response=Response(status, request=_request()), body=None)


_SDK_MAPPING = [
    (APITimeoutError(request=_request()), GenerationTimedOutError),
    (_status_error("unauthorized", 401, AuthenticationError), ProviderAuthenticationError),
    (_status_error("rate limited", 429, RateLimitError), GenerationRateLimitedError),
    (APIConnectionError(request=_request()), GenerationUnavailableError),
    (_status_error("upstream", 502, APIStatusError), GenerationUnavailableError),
    (APIResponseValidationError(Response(200, request=_request()), None), ModelOutputInvalidError),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("sdk_error", "expected"), _SDK_MAPPING)
async def test_sdk_faults_map_to_typed_errors(
    sdk_error: Exception, expected: type[Exception], evidence: Evidence
) -> None:
    with pytest.raises(expected) as info:
        await _generate(_FakeClient(error=sdk_error), evidence)
    assert type(info.value.__cause__) is type(sdk_error)
