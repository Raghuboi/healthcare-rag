"""OpenAI-compatible provider generation client (the only provider SDK link)."""

from __future__ import annotations

from openai import (
    APIConnectionError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    ContentFilterFinishReasonError,
    LengthFinishReasonError,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import ValidationError

from healthcare_rag.application.errors import (
    GenerationRateLimitedError,
    GenerationTimedOutError,
    GenerationUnavailableError,
    ModelOutputInvalidError,
    ProviderAuthenticationError,
)
from healthcare_rag.domain.evidence import Evidence
from healthcare_rag.generation.contracts import (
    OUTPUT_SCHEMA_VERSION,
    GeneratedAnswer,
)
from healthcare_rag.generation.prompts import (
    SYSTEM_PROMPT_ID,
    USER_PROMPT_ID,
    format_evidence_blocks,
    get_prompt,
    render_prompt,
)


class OpenAIAnswerGenerator:
    """Generate typed claims while leaving validation to trusted application code."""

    def __init__(self, client: AsyncOpenAI, model: str = "gpt-4o-mini") -> None:
        self._client = client
        self._model = model
        self._system_prompt = render_prompt(SYSTEM_PROMPT_ID)
        declared = get_prompt(SYSTEM_PROMPT_ID).output_schema_version
        if declared != OUTPUT_SCHEMA_VERSION:
            raise RuntimeError(
                "prompt output schema version mismatch: "
                f"resources declare {declared}, contracts require {OUTPUT_SCHEMA_VERSION}"
            )

    async def generate(self, query: str, evidence: tuple[Evidence, ...]) -> GeneratedAnswer:
        """Call the provider and translate known failures to content-free typed errors."""
        try:
            completion = await self._client.chat.completions.create(
                model=self._model,
                temperature=0,
                max_tokens=1024,
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {
                        "role": "user",
                        "content": render_prompt(
                            USER_PROMPT_ID,
                            query=query,
                            evidence=format_evidence_blocks(evidence),
                        ),
                    },
                ],
                # Provider-neutral JSON mode: broadly compatible endpoints
                # (including DeepSeek) accept json_object, while the SDK
                # json_schema mode is rejected with 400. The strict local
                # Pydantic parse below is the single authority on structure.
                response_format={"type": "json_object"},
                # DeepSeek V4 defaults to high-effort thinking. Disable it for
                # this bounded extraction task so reasoning tokens cannot
                # consume the output budget before the JSON object is emitted.
                extra_body=(
                    {"thinking": {"type": "disabled"}}
                    if self._model.startswith("deepseek-v4-")
                    else None
                ),
            )
            if len(completion.choices) != 1:
                raise ModelOutputInvalidError("model output invalid")
            choice = completion.choices[0]
            if choice.finish_reason != "stop":
                raise ModelOutputInvalidError("model output invalid")
            content = choice.message.content
            if not isinstance(content, str) or not content:
                raise ModelOutputInvalidError("no structured answer returned")
            parsed = GeneratedAnswer.model_validate_json(content)
        except APITimeoutError as error:
            raise GenerationTimedOutError("generation timed out") from error
        except (AuthenticationError, PermissionDeniedError) as error:
            raise ProviderAuthenticationError("provider authentication failed") from error
        except RateLimitError as error:
            raise GenerationRateLimitedError("generation rate limited") from error
        except APIConnectionError as error:
            raise GenerationUnavailableError("generation unavailable") from error
        except APIStatusError as error:
            raise GenerationUnavailableError("generation unavailable") from error
        except (
            APIResponseValidationError,
            LengthFinishReasonError,
            ContentFilterFinishReasonError,
            ValidationError,
        ) as error:
            raise ModelOutputInvalidError("model output invalid") from error
        return parsed


class OwnedOpenAIGenerator:
    """Adapter-owned generator wrapping a provider client it alone closes."""

    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self._client = client
        self.generator = OpenAIAnswerGenerator(client, model=model)

    async def close(self) -> None:
        """Close the adapter-owned SDK client deterministically."""
        await self._client.close()


def create_owned_generator(
    api_key: str,
    model: str,
    *,
    base_url: str | None = None,
    timeout: float = 8.0,
) -> OwnedOpenAIGenerator:
    """Create an adapter-owned generator; the wrapper owns the client lifecycle."""
    return OwnedOpenAIGenerator(
        AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
        ),
        model=model,
    )
