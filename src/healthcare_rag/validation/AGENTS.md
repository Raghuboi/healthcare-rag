# Validation package guide

Read root, package, and domain guides first.

## Owns

The deterministic trust transition from untrusted generated content to
trusted supported content:

- `domain/supported.py` (in `healthcare_rag.domain`): `SupportedClaim`,
  `SupportedAnswer` — the only content types the renderer accepts; this
  package consumes them and `citations.py` is their only production
  constructor.
- `normalization.py`: `normalize_span` — deterministic whitespace/case
  normalization for exact-span matching.
- `citations.py`: `support_answer` (creates `SupportedAnswer` only when every
  claim cites known evidence IDs with exact normalized spans of raw
  authority `Evidence.text`, citation IDs are unique within each claim,
  every cited evidence matches a single answer-wide product/source-revision
  authority, and no prompt/system-instruction content is embedded in any
  supplied evidence or quote), `contains_prompt_instruction`.
- `rendering.py`: `render_supported` — accepts `SupportedAnswer` only and
  emits validated quotes plus evidence markers; never generated claim text.

## Rules

- Deterministic only: no LLM judge, no randomness, no network.
- `SupportedAnswer` has exactly one factory: `support_answer`. Any
  requirement failure returns `None` (fail closed); callers lower authority
  to an abstention instead of rendering untrusted text.
- Every supplied evidence item is rejected up front if it embeds
  prompt/system-instruction content — uncited malicious evidence must fail
  closed because it still entered the prompt.
- `rendering.py` never imports generation types, so a draft or unvalidated
  claim cannot even type-check at the renderer.
- Never weaken a span, provenance, uniqueness, or injection check to make a
  fixture pass; the canonical corpus is verified instruction-free by tests.
- No provider SDK, adapter, or application import here.

## Focused verification

```bash
uv run pytest tests/unit/validation -q
uv run mypy src/healthcare_rag/validation
make check
```
