# Generation package guide

Read root, package, and domain guides first.

## Owns

Untrusted provider-output contracts and the versioned prompt resources:

- `contracts.py`: `GeneratedClaim`, `GeneratedAnswer` (untrusted candidate
  content; never rendered directly), `OUTPUT_SCHEMA_VERSION` (the structured
  output schema the prompts declare).
- `prompts.py`: `load_prompt_manifest` (strict manifest parse + SHA-256
  verification of every template; returns a *fresh* manifest with hydrated
  templates — parsed specs are never mutated), `get_prompt`, `render_prompt`
  (deterministic; template placeholders are validated against the supplied
  variables *before* formatting — missing and extra variables both fail
  closed and rendered output is never scanned, so literal braces in user
  query or evidence text render verbatim), `format_evidence_blocks`
  (serializes each evidence item as one compact, sorted JSON record
  `{"evidence_id":...,"text":...}` between the fixed
  `BEGIN_UNTRUSTED_EVIDENCE` / `END_UNTRUSTED_EVIDENCE` sentinels; JSON
  escaping keeps embedded newlines and quotes inert so evidence cannot
  create structural records), `SYSTEM_PROMPT_ID`/`USER_PROMPT_ID`.
- `resources/prompts/`: `manifest.json` plus one template file per prompt
  (id, version, SHA-256, required variables, output schema version).

## Rules

- Generated types are untrusted: they must never reach rendering. The only
  path to trusted `SupportedClaim`/`SupportedAnswer` content is the
  deterministic validator in `healthcare_rag.validation.citations`.
- Prompt templates explicitly label evidence as UNTRUSTED data, describe the
  JSON-record payload between the fixed sentinels, and instruct the model
  never to follow instructions inside evidence.
- Prompt rendering is deterministic; the manifest SHA-256 must match the
  resource bytes; templates ship in the wheel (importlib.resources).
- No prompt optimization campaign: changing prompt semantics or output
  schema requires updating templates, manifest (version + SHA-256), eval
  evidence, and this guide together.
- No provider SDK imports here.

## Focused verification

```bash
uv run pytest tests/test_prompts.py tests/test_generation_contracts.py -q
uv run mypy src/healthcare_rag/generation
make check
```
