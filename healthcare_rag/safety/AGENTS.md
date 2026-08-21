# Safety policy guide

Read root `AGENTS.md` first.

## Owns

`policy.py`: ordered deterministic rules, fixed user-safe messages
(`URGENT_MESSAGE`, `REFUSAL_MESSAGE`, `PRIVACY_MESSAGE`), supported-product
routing, and policy decisions before any dependency runs.

## Invariants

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

## Commands

```bash
uv run pytest tests/test_policy.py -q
make eval
make check
```

## Naming

Use behavior names (e.g. `PersonalizedAdviceRule` style or descriptive
`detect_*` functions), not `Rule1`. Comments/docstrings explain precedence and
product risk.

## Do not

- add an LLM classifier as the blocking authority;
- change urgent wording without human review;
- log matching query substrings;
- weaken a rule without a reviewed case matrix;
- silently broaden supported products.
