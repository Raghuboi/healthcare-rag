# Domain package guide

Read root and package `AGENTS.md` first.

## Owns

`models.py` defines the trust boundary: `Disposition`, `ReasonCode`, `Product`,
`UserRequest`, `PolicyDecision`, `Evidence`, `Citation`, `Claim`,
`GeneratedAnswer`, and `AssistantResponse`.

## Rules

- No imports from application, safety, adapters, CLI, provider SDKs,
  filesystem, or environment.
- Boundary models are strict Pydantic models (`StrictModel`): frozen, reject
  extra fields, and validate on parse.
- Model absence as an explicit state when absence changes product meaning
  (e.g. missing evidence must not be coerced into a supported answer).
- Generated content (`GeneratedAnswer`) and supported content
  (`AssistantResponse` with validated `Claim`/`Citation`) are separate types;
  do not merge them.
- Sensitive text is excluded from `repr` and operational serialization.
- Keep the disposition/reason-code vocabulary stable; renaming a value is a
  cross-cutting change (see package guide).

## Focused verification

```bash
uv run pytest tests/test_validation.py tests/test_application.py -q
uv run mypy healthcare_rag/domain
```
