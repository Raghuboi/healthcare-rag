"""OpenAI-compatible structured-output answer generator (opt-in).

Builds its messages from the versioned prompt resources in
``healthcare_rag/resources/prompts`` (rendered deterministically, with
evidence serialized as untrusted JSON records between fixed sentinels),
requests structured :class:`GeneratedAnswer` output, and leaves validation to
trusted application code.

Only documented provider faults are translated to the typed application
errors; unexpected defects (``RuntimeError``, ``TypeError``,
``asyncio.CancelledError``) propagate. Provider SDK types stay inside this
module. :class:`OwnedOpenAIGenerator` owns its provider client and closes it
exactly once through the adapter factory :func:`create_owned_generator`, so
the composition root never imports or references the provider SDK.
"""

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
    GenerationRateLimited,
    GenerationTimedOut,
    GenerationUnavailable,
    ModelOutputInvalid,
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
    """Generate typed claims while leaving validation to trusted application code.

    Construction verifies the prompt resources once: the declared output
    schema version must match :data:`OUTPUT_SCHEMA_VERSION`, otherwise the
    adapter refuses to run (fail closed on resource drift).
    """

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
            completion = await self._client.beta.chat.completions.parse(
                model=self._model,
                temperature=0,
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
                response_format=GeneratedAnswer,
            )
            parsed: GeneratedAnswer | None = completion.choices[0].message.parsed
        except APITimeoutError as error:
            raise GenerationTimedOut("generation timed out") from error
        except (AuthenticationError, PermissionDeniedError) as error:
            raise ProviderAuthenticationError("provider authentication failed") from error
        except RateLimitError as error:
            raise GenerationRateLimited("generation rate limited") from error
        except APIConnectionError as error:
            raise GenerationUnavailable("generation unavailable") from error
        except APIStatusError as error:
            raise GenerationUnavailable("generation unavailable") from error
        except (
            APIResponseValidationError,
            LengthFinishReasonError,
            ContentFilterFinishReasonError,
            ValidationError,
        ) as error:
            raise ModelOutputInvalid("model output invalid") from error
        if parsed is None:
            raise ModelOutputInvalid("no structured answer returned")
        return parsed


class OwnedOpenAIGenerator:
    """Adapter-owned generator wrapping a provider client it alone closes.

    Holds the provider client privately and exposes the public
    ``.generator`` attribute; ``close`` closes the client exactly once per
    call. The composition root borrows ``.generator`` and never touches the
    provider SDK.
    """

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
    """Create an adapter-owned generator; the wrapper owns the client lifecycle.

    The client is bounded and non-retrying: ``max_retries=0`` keeps every
    request at exactly ONE provider call, and ``timeout`` is the bounded SDK
    timeout the composition root validates strictly below the generation
    stage budget. ``base_url`` points the transport at any OpenAI-compatible
    endpoint (``GENERATION_BASE_URL``); ``None`` uses the provider SDK
    default.
    """
    return OwnedOpenAIGenerator(
        AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=0,
        ),
        model=model,
    )
