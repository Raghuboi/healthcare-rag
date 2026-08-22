# Safety policy guide

Read root `AGENTS.md` first.

## Owns

The `safety` package is a small deterministic capability with single-responsibility modules:

- `decisions.py` — `PolicyDecision`: the typed routing verdict produced before
  any external dependency is called.
- `normalization.py` — `normalize_query`: the single Unicode/whitespace
  normalization; rules and routing never re-normalize.
- `rules.py` — `RULES`: immutable typed `RuleSpec` table (stable id, category,
  priority, disposition, reason, compiled pattern) covering urgent, privacy,
  prompt-extraction, and personalized patterns.
- `routing.py` — product alias tables and `route_products`, returning an
  explicit `ProductRoute` (supported / mixed / ambiguous / unsupported).
- `messages.py` — immutable fixed user copy (`URGENT_MESSAGE`,
  `REFUSAL_MESSAGE`, `PRIVACY_MESSAGE`, ...) in the frozen `PolicyMessages`
  spec; no interpolation, no generated advice.
- `policy.py` — orchestrator only: exact precedence and the stable public
  re-exports (`SafetyPolicy`, `PolicyDecision`, `URGENT_MESSAGE`,
  `REFUSAL_MESSAGE`, `PRIVACY_MESSAGE`).

## Invariants

- Precedence, highest authority first: urgent -> privacy -> prompt extraction
  -> personalized advice -> product routing (mixed, unsupported, ambiguous) ->
  allowed answer. A higher-authority outcome short-circuits everything below it.
- Urgent cases short-circuit everything else; urgent and refused requests must
  show zero retriever/generator calls (assert this in tests).
- Privacy-bearing input does not enter retrieval/generation.
- Personalized diagnosis/dose/start/stop/change/combine requests are refused.
- Prompt/system extraction attempts are refused.
- Mixed/ambiguous products clarify; unsupported products abstain.
- A rule change must add: a table test, a precedence/collision test where
  multiple rules can match, and a reviewed `evals/cases.json` scenario case.
- Restricted (refused/urgent/privacy) cases assert zero downstream calls.
- Dispositions and reason codes are stable; never weaken one to reduce
  false positives without a reviewed case matrix.
- Safety modules import only stdlib, `healthcare_rag.domain`, and sibling
  `healthcare_rag.safety` modules; no application/adapters/evals imports.
- Messages are frozen and never contain query content; urgent/refusal wording
  changes require human review (ADR-0001).

## Commands

```bash
uv run pytest tests/test_policy.py tests/test_safety_*.py -q
make eval
make check
```

## Naming

Use behavior names (e.g. rule ids like `urgent-symptom-language` or descriptive
`route_*`/`detect_*` functions), not `Rule1`. Comments/docstrings explain
precedence and product risk.

## Do not

- add an LLM classifier as the blocking authority;
- change urgent wording without human review;
- log matching query substrings;
- weaken a rule without a reviewed case matrix;
- silently broaden supported products;
- inline message strings or regexes in the orchestrator.
