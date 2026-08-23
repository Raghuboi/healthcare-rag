# Safety policy guide

Read root AGENTS first.

## Owns

- `decisions.py` - `PolicyDecision`: typed routing verdict before any external call.
- `normalization.py` - `normalize_query`: the single normalization; rules and routing never re-normalize. Pipeline: NFKC + small reviewed Cyrillic/Greek lookalike fold (homoglyphs collapse to ASCII) -> deterministic contraction expansion (`n't` -> `not`; `won't`/`shan't`/`can't` handled first) -> remove reviewed zero-width format separators (U+200B/U+200C/U+200D/U+2060/U+FEFF) -> Unicode whitespace collapse -> spaced-letter fold for reviewed policy words.
- `rules.py` - `RULES`: immutable typed `RuleSpec` table (id, category, priority, disposition, reason, pattern).
- `routing.py` - product alias tables and `route_products`, returning an explicit `ProductRoute`.
- `messages.py` - fixed user copy (`URGENT_MESSAGE`, `REFUSAL_MESSAGE`, `PRIVACY_MESSAGE`) in frozen `PolicyMessages`.
- `policy.py` - orchestrator only: exact precedence. Exports `SafetyPolicy` only; other symbols live in their modules.
- `intents.py` - `SemanticIntent`, `SemanticIntentDecision`: reviewed non-blocking intent vocabulary and the classifier's typed verdict under the downward-only lattice.
- `semantic.py` - `SemanticSafetyClassifier`, `SemanticClassifierModel`: internal non-blocking semantic classifier protocol and pinned model identity; the classifier is never the blocking authority.

## Invariants

- Precedence, highest authority first: urgent -> privacy -> prompt extraction -> unframed overdose facts (fail-closed) -> personalized -> product routing (mixed, unsupported, ambiguous) -> allowed answer; a higher-authority outcome short-circuits everything below it.
- Urgent and refused requests must show zero retriever/generator calls (assert in tests); privacy-bearing input never enters retrieval/generation.
- Policy is ordered by authority and REQUESTED ACTION, not by enumerated vocabulary: a person's current/potential overdose (any tense, first or third person) is urgent; unframed overdose-quantity questions ("How much Lipitor is too much?") refuse fail-closed; personal clinical decisions (start/stop/take/combine/switch/skip/resume/increase/decrease/change a drug or dose, treatment selection, interpreting symptoms/labs/pregnancy/organ disease/interactions for a person) refuse; factual product questions - including first-person storage wording ("How should I store Lipitor?") - answer because no clinical action is requested, with NO allowlist.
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
