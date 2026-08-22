# Application package guide

Read root, package, and domain guides first.

## Owns

`service.py` (`RagApplicationService`): the single answer/refuse/abstain use
case. `ports.py` defines the external dependency contracts (`Retriever`,
`AnswerGenerator`, `ConversationStore`; `NoOpConversationStore` is the default).
`validation.py` performs exact-span evidence validation and trusted rendering
(`normalize_span`, `support_answer`, `render_supported`). `errors.py` defines
the content-free typed operational taxonomy with stable `ReasonCode` metadata
(`CorpusUnavailable`, `RetrievalUnavailable`, `GenerationUnavailable` and its
subtypes `GenerationTimedOut`/`GenerationRateLimited`/`ProviderAuthenticationError`,
`ModelOutputInvalid`, `StoreUnavailable`).

## Rules

- No concrete adapter, provider SDK, CLI, filesystem, or environment import.
- Flow remains: policy -> retrieval -> sufficiency -> generation -> validation
  -> final outcome; policy and validation are deterministic and trusted.
- Catch only repository-owned typed operational errors; unexpected programming
  defects and `asyncio.CancelledError` propagate to the interface/process
  boundary. History swallows only `StoreUnavailable` (log-only, sanitized).
- A dependency failure can only reduce authority to `abstain`.
- No rendering to terminal, prompt construction, corpus parsing, or provider
  lifecycle here.
- `render_supported` builds final user text from validated exact evidence
  quotations, never from untrusted model claim text.
- Recording fakes in tests must prove calls that do not happen (zero
  retriever/generator calls on refused/urgent paths).

## Focused verification

```bash
uv run pytest tests/test_application.py tests/test_validation.py -q
uv run mypy src/healthcare_rag/application
make check
```
