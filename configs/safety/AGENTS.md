# Semantic route-bank configuration guide

Read root AGENTS and `src/healthcare_rag/safety/AGENTS.md` first.

## Owns

- `examples-dev.yaml` - the reviewed DEVELOPMENT route-example dataset for
  the semantic route bank (decision 02-safety-semantics). `role=route`
  examples build the bank; `role=measure` examples measure paraphrase
  generalization. Development tuning (thresholds, margin, encoder
  vocabulary) may use this file.
- The BLIND holdout is `evals/behavior-holdout.yaml` (frozen, never tuned).

## Rules

- Synthetic examples only; no user data. Every example carries the SHA-256
  hash of its raw query; the loader (`adapters/safety/examples.py`) fails
  closed on any mismatch.
- The required dev contract (asserted in `tests/unit/safety/
  test_semantic_measurement.py`): zero urgent/personal-action false
  negatives on both roles; factual/logistics examples never classify into a
  lowering intent; low-confidence rate reported.
- NEVER tune thresholds, margins, the encoder vocabulary, or route examples
  because of a result on the blind holdout. The holdout is measured only.
- Changing an example query, intent, role, threshold, or margin changes the
  route-bank fingerprint; the fingerprint and the pinned encoder revision
  are recorded in this file's header.
- The pinned local encoder (`adapters/safety/local_embedder.py`) is the
  first implementation's encoder; its `model_revision` here must equal
  `LOCAL_ENCODER_REVISION` (enforced by tests).

## Commands

```bash
uv run python scripts/measure_semantic_safety.py          # dev + holdout
uv run pytest tests/unit/safety/test_semantic_measurement.py -q
```

STOP: tuning against the holdout, adding user-derived examples, or
weakening the zero-FN contract.
