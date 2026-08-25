from __future__ import annotations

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

VALID_JSON = (
    '{"claims":[{"text":"Lipitor should be stored between 15 and 30 degrees Celsius.",'
    '"citations":[{"evidence_id":"evidence-12345678",'
    '"quote":"between 15 and 30 degrees Celsius"}]}]}'
)


class _FakeClient:
    def __init__(
        self,
        content: object = None,
        finish_reason: object = "stop",
        error: Exception | None = None,
        *,
        choices: int = 1,
    ) -> None:
        self.captured: dict[str, object] = {}
        self.values = content, finish_reason, error, choices
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: object) -> SimpleNamespace:
        self.captured.update(kwargs)
        content, finish_reason, error, choices = self.values
        if error is not None:
            raise error
        choice = SimpleNamespace(
            finish_reason=finish_reason,
            message=SimpleNamespace(content=content),
        )
        return SimpleNamespace(choices=[choice] * choices)


async def _generate(client: _FakeClient, evidence: Evidence):
    return await OpenAIAnswerGenerator(client, model="deepseek-v4-flash").generate(
        "How should Lipitor be stored?", (evidence,)
    )


@pytest.mark.asyncio
async def test_generate_requests_json_object_with_full_evidence(evidence: Evidence) -> None:
    client = _FakeClient(content=VALID_JSON)
    result = await _generate(client, evidence)
    assert (
        client.captured["model"],
        client.captured["temperature"],
        client.captured["max_tokens"],
        client.captured["response_format"],
        client.captured["extra_body"],
    ) == (
        "deepseek-v4-flash",
        0,
        1024,
        {"type": "json_object"},
        {"thinking": {"type": "disabled"}},
    )
    user_content = str(client.captured["messages"][1]["content"])
    assert all(value in user_content for value in ("evidence-12345678", "15 and 30 degrees"))
    citation = result.claims[0].citations[0]
    assert (citation.evidence_id, citation.quote) == (
        "evidence-12345678",
        "between 15 and 30 degrees Celsius",
    )


_INVALID_OUTPUTS = [
    {"content": "{not json"},
    {"content": '{"claims":42}'},
    {"content": '{"claims":[{"text":"x"}],"extra":1}'},
    {"content": '{"claims":[{"text":"x","citations":[]}]}'},
    {"content": None},
    {"content": ""},
    {"content": 123},
    *({"content": VALID_JSON, "finish_reason": reason} for reason in ("length", "content_filter")),
    {"content": VALID_JSON, "finish_reason": "tool_calls"},
    {"content": VALID_JSON, "finish_reason": None},
    {"choices": 0},
    {"choices": 2},
]


@pytest.mark.asyncio
@pytest.mark.parametrize("values", _INVALID_OUTPUTS)
async def test_generate_rejects_invalid_output(
    values: dict[str, object], evidence: Evidence
) -> None:
    with pytest.raises(ModelOutputInvalidError):
        await _generate(_FakeClient(**values), evidence)


REQUEST = Request("POST", "https://api.deepseek.com/v1/chat/completions")


def _status_error(message: str, status: int, kind: type[APIStatusError]) -> APIStatusError:
    return kind(message, response=Response(status, request=REQUEST), body=None)


_SDK_MAPPING = [
    (APITimeoutError(request=REQUEST), GenerationTimedOutError),
    (_status_error("unauthorized", 401, AuthenticationError), ProviderAuthenticationError),
    (_status_error("rate limited", 429, RateLimitError), GenerationRateLimitedError),
    (APIConnectionError(request=REQUEST), GenerationUnavailableError),
    (_status_error("upstream", 502, APIStatusError), GenerationUnavailableError),
    (APIResponseValidationError(Response(200, request=REQUEST), None), ModelOutputInvalidError),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("sdk_error", "expected"), _SDK_MAPPING)
async def test_sdk_faults_map_to_typed_errors(
    sdk_error: Exception, expected: type[Exception], evidence: Evidence
) -> None:
    with pytest.raises(expected) as info:
        await _generate(_FakeClient(error=sdk_error), evidence)
    assert type(info.value.__cause__) is type(sdk_error)
