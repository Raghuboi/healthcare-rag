# Healthcare RAG

A fail-closed, monograph-grounded information assistant for the bundled Canadian Lipitor and metformin product monographs.

It answers factual, non-personalized questions only after evidence validation. It does not diagnose, interpret an individual's symptoms or laboratory values, recommend treatment, personalize dosing, or replace a clinician or pharmacist. Urgent requests receive fixed escalation language before retrieval or generation.

## Product boundary

Every request ends in one explicit disposition:

- `answer`: every factual claim cites an exact normalized span from retrieved evidence;
- `clarify`: the product is ambiguous/mixed or identifying data should be removed;
- `abstain`: evidence or infrastructure cannot support a reliable answer;
- `refuse`: the request asks for personalized advice or prompt extraction;
- `urgent_redirect`: possible overdose, self-harm, or emergency language.

Policy is deterministic and runs before dependencies. Retrieval, generation, parsing, and citation failures can only reduce authority to `abstain`. Raw health content is not logged, and the product retains no conversation state.

## Architecture summary

```text
CLI
 -> SafetyPolicy (trusted deterministic code)
 -> product routing on the untouched original query
 -> bounded deterministic query planning (original V0 + at most 3 reviewed lexical variants)
 -> LocalBM25Retriever (deterministic routing + immutable startup index)
 -> weighted RRF fusion (k=60, variant weight 0.25) over independently ranked BM25 lists
 -> AnswerGenerator (extractive default or optional OpenAI)
 -> exact-span citation validator
 -> final AssistantOutcome renderer (exhaustive match on the discriminated union)
```

Query planning is pure lexical expansion: the original query is mandatory and always ranked first; variants come from reviewed morphological families and monograph section intents; empty, duplicate, overlong, instruction-like, or product-changing variants are rejected; `mode='none'` restores byte-identical original-only BM25 behavior.

Application-owned `Protocol` ports keep provider details outside the domain; the product retains no conversation state.

The composition root (`bootstrap.py`) builds the dependency graph once and closes only the clients it creates. The wheel includes the reviewed corpus and eval dataset, so the CLI and offline eval also run from a non-editable install outside the checkout (`scripts/smoke_wheel.py` proves this).

## Install and run

Prerequisites: Git, uv 0.12+, and Python 3.12 (uv can install it).

```bash
git clone https://github.com/Raghuboi/healthcare-rag.git
cd healthcare-rag
uv python install 3.12
uv sync --locked
make check
```

No API key, Docker service, model download, or network call is required after dependency installation for the default test/eval/runtime path.

One-shot local answer:

```bash
uv run healthcare-rag "What adverse reactions are listed for Lipitor?"
```

Interactive mode:

```bash
uv run healthcare-rag
```

The default `extractive` generator quotes bounded local evidence. Optional OpenAI generation uses the same trusted policy and validator:

```bash
export OPENAI_API_KEY=...
GENERATOR=openai uv run healthcare-rag "How should metformin be stored?"
```

Model output cannot bypass hard policy or exact-span citation validation.

Migrate a reviewed legacy chunk file to the canonical provenance envelope:

```bash
uv run healthcare-rag-migrate-chunks /tmp/legacy-lipitor.json docs/lipitor.pdf /tmp/out.json --product lipitor
```

## Local quality and evaluation

```bash
make check             # format, Ruff lint + import contracts, strict mypy, docstrings, tests,
                       # offline eval, query-planning comparison (dev + holdout),
                       # baseline verification, secret scan, wheel smoke
make eval              # full offline suite -> ignored artifacts/evals/latest
make verify-baseline   # compare the fresh report against the accepted baseline
make eval-accept       # explicit, review-gated baseline update
make compare-query-planning  # original-only vs planned ablation on the development suite
                       # AND the independent retrieval holdout -> artifacts/evals/query-planning
make audit             # explicit network-dependent dependency vulnerability scan
```

`make check` is authoritative, hermetic, and offline after dependency installation. It requires no API key, Docker service, model download, or live database; `make audit` is the only network-dependent gate and is run explicitly.

`evals/cases.yaml` and the tracked `evals/baseline.json` are one reviewed evidence unit. `docs/evaluation.md` records the accepted retrieval profile (`bm25-planned-v1` — BM25 with bounded deterministic query planning, fingerprinted by `planner_version`/`planner_sha256` and the retrieval configuration), the independent 6-case retrieval holdout (`evals/cases-holdout.yaml`, measured separately by `make compare-query-planning` with development and holdout results reported side by side), and the measured rejections. After changing a case or evaluator, run `make eval`; accept a new baseline only through the explicit review-gated `make eval-accept`. With unchanged inputs, `make check` rewrites identical bytes and leaves the tree clean.

Blocking tests are hermetic. `pyproject.toml` and `uv.lock` are the dependency source of truth. Importable code lives under `src/healthcare_rag/`; the repository root contains no shadowing package directory, so an uninstalled import cannot accidentally resolve against the checkout.

## Retrieval experiments (rejected)

Dense retrieval, reciprocal-rank fusion, and reranking were measured as
explicit experiments against the same frozen reviewed suite and never became
the default: the dense and equal-weight RRF candidates failed the blocking
retrieval gates, and the bounded CrossEncoder candidate improved hit@5 but
regressed MRR/top-1, retained one blocking miss, and exceeded the latency
budget. Structured chunking (Docling) was likewise measured and rejected; the
legacy chunking remains the default. No dense model, embedding matrix, or
reranker ships in the default wheel. Decision records and measured results:
`docs/adr/0006-retain-bm25-after-dense-rrf.md`,
`docs/adr/0007-reject-cross-encoder-promotion.md`, and
`docs/evaluation.md`.

## Known limitations

- Only the bundled Lipitor and metformin monographs are supported.
- Source currency is represented by content hashes; this repository does not automatically fetch newer regulatory documents.
- Query planning is bounded lexical expansion (morphological families and monograph section intents); it does not add semantic understanding.
- The accepted local retrieval baseline (local BM25 with bounded deterministic query planning) is measured by reviewed cases but is not a clinical evaluation.
- No claim of clinical validation, regulatory compliance, production hosting, or patient-record suitability is made.

## References

- `docs/adr/` — accepted architecture decisions (0001-0008: product boundary, fail-closed flow, reproducible baseline, measured retrieval scope, chunking/BM25 retention, CrossEncoder rejection, eval orchestration).
- `docs/evaluation.md` — the accepted retrieval profile and the measured rejections.
- `AGENTS.md` — contributor instructions. Nested `AGENTS.md` files exist under `docs/`, `evals/`, `tests/`, and each `src/healthcare_rag/*` package; read the nearest one before editing a path.
