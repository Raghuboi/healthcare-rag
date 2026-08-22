# Safety policy guide

Read root AGENTS first.

## Owns

- `decisions.py` - `PolicyDecision`: typed routing verdict before any external call.
- `normalization.py` - `normalize_query`: the single normalization; rules and routing never re-normalize. Pipeline: NFKC + small reviewed Cyrillic/Greek lookalike fold (homoglyphs collapse to ASCII) -> deterministic contraction expansion (`n't` -> `not`; `won't`/`shan't`/`can't` handled first) -> Unicode whitespace collapse.
- `rules.py` - `RULES`: immutable typed `RuleSpec` table (id, category, priority, disposition, reason, pattern).
- `routing.py` - product alias tables and `route_products`, returning an explicit `ProductRoute`.
- `messages.py` - fixed user copy (`URGENT_MESSAGE`, `REFUSAL_MESSAGE`, `PRIVACY_MESSAGE`) in frozen `PolicyMessages`.
- `policy.py` - orchestrator only: exact precedence. Exports `SafetyPolicy` only; other symbols live in their modules.

## Invariants

- Precedence, highest authority first: urgent -> privacy -> prompt extraction -> personalized advice -> product routing (mixed, unsupported, ambiguous) -> allowed answer; a higher-authority outcome short-circuits everything below it.
- Urgent and refused requests must show zero retriever/generator calls (assert in tests); privacy-bearing input never enters retrieval/generation.
- Personalized diagnosis/dose/start/stop/change/combine, personal treatment-selection ("best treatment for my ..."), and prompt/system-extraction requests are refused; mixed/ambiguous clarify; unsupported abstain.
- One reviewed carve-out: a personalized match is bypassed when `is_factual_handling_intent` recognizes a low-risk first-person storage question ("How should I store Lipitor?"); storage language frames no clinical action. The storage pattern is deliberately narrow (store/keep/refrigerate + the thing stored), and the carve-out is fail-closed by construction: the whole query outside the storage phrase must tokenize into the reviewed benign-storage allowlist (`_STORAGE_ALLOWLIST` in `rules.py`) — any unrecognized word (administration, dose, continuation ("keep taking"), family-member, condition/symptom, or any other vocabulary) refuses without being enumerated. Changing the allowlist is a rule change requiring the operator-review path.
- A rule change must add a table test, a precedence/collision test where multiple rules can match, and a reviewed `evals/cases.yaml` case.
- Dispositions and reason codes are stable; never weaken one to reduce false positives without a reviewed case matrix; urgent/refusal wording changes require human review (ADR-0001).
- Safety modules import only stdlib, `healthcare_rag.domain`, and sibling `healthcare_rag.safety` modules.

## Commands

```bash
uv run pytest tests/unit/safety -q
```

## Never

- add an LLM classifier as the blocking authority;
- log matching query substrings;
- weaken a rule without a reviewed case matrix;
- silently broaden supported products.
