# Application package guide

Read root, package, and domain guides first.

## Owns

`service.py` (`RagApplicationService`): the single answer/refuse/abstain use
case. `ports.py` defines the external dependency contracts (`Retriever`,
`AnswerGenerator`, `ConversationStore`; `NoOpConversationStore` is the default).
`validation.py` performs exact-span evidence validation (`normalize_span`,
`validate_answer`, `render_answer`). `errors.py` defines the typed operational
failures (`RetrievalFailure`, `GenerationFailure`).

## Rules

- No concrete adapter, provider SDK, CLI, filesystem, or environment import.
- Flow remains: policy -> retrieval -> sufficiency -> generation -> validation
  -> final outcome; policy and validation are deterministic and trusted.
- Catch only repository-owned typed operational errors; unexpected programming
  defects propagate to the interface/process boundary.
- A dependency failure can only reduce authority to `abstain`.
- No rendering to terminal, prompt construction, corpus parsing, or provider
  lifecycle here.
- `render_answer` builds final user text from validated exact evidence
  quotations, never from untrusted model claim text.
- Recording fakes in tests must prove calls that do not happen (zero
  retriever/generator calls on refused/urgent paths).

## Focused verification

```bash
uv run pytest tests/test_application.py tests/test_validation.py -q
uv run mypy healthcare_rag/application
make check
```
