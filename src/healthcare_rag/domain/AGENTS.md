# Domain package guide

Read root and package `AGENTS.md` first.

## Owns

Small modules, one responsibility each:

| Module | Owns |
| --- | --- |
| `strict.py` | `StrictModel` (frozen, strict, extra=forbid) |
| `products.py` | `Product` |
| `requests.py` | `UserRequest` |
| `reasons.py` | `Disposition`, `ReasonCode` |
| `evidence.py` | `Evidence`, `Citation` |
| `claims.py` | `GeneratedClaim`, `GeneratedAnswer` (untrusted); `SupportedClaim`, `SupportedAnswer` (trusted) |
| `outcomes.py` | `Answered`, `ClarificationRequired`, `Abstained`, `Refused`, `UrgentRedirect`, `AssistantOutcome` (discriminated union), `OUTCOME_ADAPTER` |

## Rules

- No imports from application, safety, adapters, CLI, provider SDKs,
  filesystem, or environment.
- Boundary models are strict Pydantic models (`StrictModel`): frozen, reject
  extra fields, and validate on parse.
- Domain types carry no behavior: deterministic validation and trusted
  rendering live in `application/validation.py`; the final outcome union is
  the only public result type.
- Generated content (`GeneratedClaim`/`GeneratedAnswer`) and supported
  content (`SupportedClaim`/`SupportedAnswer`) are separate types; strict
  mode rejects foreign model instances, and the only production construction
  path for supported content is validation.
- Final outcomes encode valid disposition/reason/evidence/content
  combinations in their field types: `Answered` requires non-empty evidence
  and supported content; non-answer variants expose no evidence or content.
  Impossible combinations cannot be constructed or parsed.
- Model absence as an explicit state when absence changes product meaning
  (e.g. missing evidence must not be coerced into a supported answer).
- Sensitive text is excluded from `repr` and operational serialization.
- Keep the disposition/reason-code vocabulary stable; renaming a value is a
  cross-cutting change (see package guide).

## Focused verification

```bash
uv run pytest tests/test_domain_outcomes.py tests/test_domain_claims.py \
  tests/test_domain_imports.py tests/test_validation.py -q
uv run mypy src/healthcare_rag/domain
uv run ruff check src/healthcare_rag/domain
```
