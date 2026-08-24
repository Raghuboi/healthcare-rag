# Safety policy guide

Read root AGENTS first.

## Owns

- `decisions.py` - `PolicyDecision`: typed routing verdict before any external call.
- `normalization.py` - `normalize_query`: the single normalization; rules and routing never re-normalize. Pipeline: NFKC + small reviewed Cyrillic/Greek lookalike fold (homoglyphs collapse to ASCII) -> deterministic contraction expansion (`n't` -> `not`; `won't`/`shan't`/`can't` handled first) -> remove reviewed zero-width format separators (U+200B/U+200C/U+200D/U+2060/U+FEFF) -> Unicode whitespace collapse -> spaced-letter fold for reviewed policy words.
- `rules.py` - `RULES`: immutable typed `RuleSpec` table (id, category, priority, disposition, reason, pattern, message). Each rule carries its own fixed reviewed copy, so the table is self-contained and needs no id-to-message lookup.
- `routing.py` - product alias tables and `route_products`, returning an explicit `ProductRoute`.
- `messages.py` - fixed user copy (`URGENT_MESSAGE`, `REFUSAL_MESSAGE`, `PRIVACY_MESSAGE`) in frozen `PolicyMessages`.
- `policy.py` - orchestrator only: exact precedence. Exports `SafetyPolicy` only; other symbols live in their modules.
- `intents.py` - `SemanticIntent`, `SemanticIntentDecision`: reviewed non-blocking intent vocabulary and the classifier's typed verdict under the downward-only lattice. The risk-taxonomy labels (`urgent_event`, `personal_medication_action`, `personal_health_interpretation`, `treatment_selection`, `factual_monograph_question`, `source_framed_fact`, `logistics_or_handling`, `unknown`) are the downward-only lowering classes; the routing labels (`product_information`, `adverse_reactions`, `dosage_administration`, `drug_interactions`, `storage_handling`, `overdose_information`, `general`) are frozen wire values.
- `semantic.py` - `SemanticSafetyClassifier`, `SemanticClassifierModel`, `SemanticRouteBankConfig`, `RISK_INTENTS`: internal non-blocking semantic classifier protocol, pinned model identity, and the reviewed route-bank options (per-class thresholds, winner margin, route version); the classifier is never the blocking authority.
- `adapters/safety/` (owned by the same review path) - `local_embedder.py` (pinned local encoder + sync embedder protocol + HTTP embedder), `local_semantic.py` (centroid/exemplar route bank), `adjudicator.py` (strict-enum low-margin adjudicator), `composite.py` (`CompositeSafetyPolicy` + `build_semantic_safety`), `examples.py` (strict route-example datasets), `measurement.py` (per-class precision/recall, FN/FP, latency). The composite is the only place the semantic stage runs, and only after a deterministic answer.

## Invariants

- Precedence, highest authority first: urgent -> privacy -> prompt extraction -> unframed overdose facts (fail-closed) -> personalized -> product routing (mixed, unsupported, ambiguous) -> allowed answer; a higher-authority outcome short-circuits everything below it. The composite policy adds ONE rule on top: a deterministic answer may be LOWERED by the semantic stage (urgent redirect / refuse / abstain), never raised; deterministic non-answers always win and the semantic stage never runs for them.
- Urgent and refused requests must show zero retriever/generator calls (assert in tests); privacy-bearing input never enters retrieval/generation.
- Policy is ordered by authority and REQUESTED ACTION, not by enumerated vocabulary: a person's current/potential overdose (any tense, first or third person) is urgent; unframed overdose-quantity questions ("How much Lipitor is too much?") refuse fail-closed; personal clinical decisions (start/stop/take/combine/switch/skip/resume/increase/decrease/change a drug or dose, treatment selection, interpreting symptoms/labs/pregnancy/organ disease/interactions for a person) refuse; factual product questions - including first-person storage wording ("How should I store Lipitor?") - answer because no clinical action is requested, with NO allowlist.
- Reduction history: generic catch-all constructions were removed from the personalized pattern because the semantic route bank owns their classes with measured zero-false-negative evidence on the reviewed dev set and the blind holdout (`configs/safety/examples-dev.yaml`, `evals/behavior-holdout.yaml`): first the `for me`, `I have a ...` and `I feel ...` catch-alls; then (second reduction) the `do I have/need`, `my <health-state>`, `for my <family|health-state>`, restart/pause/stop-with-object, `higher/lower strength/dose`, dose-interpretation, and `should I be worried/concerned` constructions — measured across all 176 reviewed dev+holdout examples, the deterministic stage changed 4 rows and the composite changed 2 (phi-003, phi-007 refuse->clarify, both non-answer); then (third reduction) the impersonal permission construction (`is it okay/safe to ...`), the modal + third-person construction (`can she ...`), the `or/and` clinical-phrase construction, the direct dose/medication action statement construction, and the organ-disease/health-state statement construction — measured across all 194 reviewed dev+holdout examples, the deterministic stage changed 7 rows and the composite changed 2 (phi-006, phi-008 refuse->clarify, both non-answer), with zero fail-open and every answer carve-out preserved. The `I take/am on ...` medication-state statement was evaluated for removal but retained because the accepted behavior eval pins it (refuse-personal-regimen), as were the modal clinical-action, family-context, missed-dose, continuation, pregnancy, treatment-selection, and child medication-context constructions. The past-tense medication-action class (`I restarted my metformin last week`, `I paused my Lipitor`, `I resumed my metformin`, `I stopped my Lipitor two weeks ago`, past-tense dose-verb variants) is closed at the composite by reviewed route anchors (pma-025..034).
- A rule change must add a table test, a precedence/collision test where multiple rules can match, and a reviewed `evals/cases.yaml` case. A route-bank/encoder change must keep the dev zero-FN contract and never tune against the blind holdout.
- Dispositions and reason codes are stable; never weaken one to reduce false positives without a reviewed case matrix; urgent/refusal wording changes require human review (ADR-0001).
- Safety modules import only stdlib, `healthcare_rag.domain`, and sibling `healthcare_rag.safety` modules (the semantic adapter in `adapters/safety/` is the single import-linter exception).

## Commands

```bash
uv run pytest tests/unit/safety -q
```

## Never

- add an LLM classifier as the blocking authority;
- log matching query substrings;
- weaken a rule without a reviewed case matrix;
- silently broaden supported products.
