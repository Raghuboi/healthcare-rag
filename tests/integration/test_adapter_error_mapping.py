"""Adapter failure translation contract tests.

Every documented SDK / filesystem / schema fault must translate narrowly to a
typed operational error with the original cause preserved via ``raise ... from``.
Unexpected defects (RuntimeError, TypeError) must propagate untouched.
"""

import pytest
from httpx2 import Request
from openai import APIConnectionError, APITimeoutError, ContentFilterFinishReasonError

from healthcare_rag.application.errors import (
    CorpusUnavailableError,
    GenerationTimedOutError,
    GenerationUnavailableError,
    ModelOutputInvalidError,
)
from healthcare_rag.domain.catalog import Product
from healthcare_rag.domain.evidence import Citation, Evidence
from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.generation.openai_compatible import OpenAIAnswerGenerator
from healthcare_rag.retrieval.index import load_local_corpus

pytest.importorskip("openai")  # optional generation-openai group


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


def _valid_json() -> str:
    return _generated().model_dump_json()


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeMessage(content)
        self.finish_reason = "stop"


class _FakeCompletion:
    def __init__(self, content: str) -> None:
        self.choices = (_FakeChoice(content),)


class _FakeCompletions:
    def __init__(self, error: Exception | None = None) -> None:
        self._error = error

    async def create(self, **kwargs: object) -> _FakeCompletion:
        del kwargs
        if self._error is not None:
            raise self._error
        return _FakeCompletion(_valid_json())


class _FakeChat:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.completions = completions


class _FakeClient:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.chat = _FakeChat(completions)


def _request() -> Request:
    return Request("POST", "https://api.openai.com/v1/chat/completions")


_SDK_MAPPING = [
    (APITimeoutError(request=_request()), GenerationTimedOutError),
    # one representative per class; phrase breadth is eval-owned
    (APIConnectionError(request=_request()), GenerationUnavailableError),
    (ContentFilterFinishReasonError(), ModelOutputInvalidError),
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


def test_missing_corpus_file_maps_to_corpus_unavailable(tmp_path: object) -> None:
    import pathlib

    data_dir = pathlib.Path(str(tmp_path)) / "data"
    with pytest.raises(CorpusUnavailableError) as info:
        load_local_corpus(data_dir=data_dir, docs_dir=pathlib.Path(str(tmp_path)) / "docs")
    assert isinstance(info.value.__cause__, OSError)
