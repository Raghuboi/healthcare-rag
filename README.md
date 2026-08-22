# Healthcare RAG

A fail-closed, monograph-grounded information assistant for the bundled Canadian Lipitor and metformin product monographs.

It answers factual, non-personalized questions only after evidence validation. It does not diagnose, interpret an individual's symptoms or laboratory values, recommend treatment, personalize dosing, or replace a clinician or pharmacist. Urgent requests receive fixed escalation language before retrieval or generation.

## Safe behavior

Every request ends in one explicit disposition:

- `answer`: every factual claim cites an exact normalized span from retrieved evidence;
- `clarify`: the product is ambiguous/mixed or identifying data should be removed;
- `abstain`: evidence or infrastructure cannot support a reliable answer;
- `refuse`: the request asks for personalized advice or prompt extraction;
- `urgent_redirect`: possible overdose, self-harm, or emergency language.

Policy is deterministic and runs before dependencies. Retrieval, generation, parsing, and citation failures can only reduce authority to `abstain`. Raw health content is not logged, and conversation persistence is disabled by default.

## Fresh clone

Prerequisites: Git, uv 0.12+, and Python 3.12 (uv can install it).

```bash
git clone git@github.com:Raghuboi/healthcare-rag.git
cd healthcare-rag
uv python install 3.12
uv sync --locked
make check
```

No API key, Docker service, model download, or network call is required after dependency installation for the default test/eval/runtime path.

## Run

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

## Development

```bash
make check   # format/Ruff/imports/mypy/docstrings/tests/eval/secrets/wheel smoke
make eval    # versioned safety/retrieval cases -> evals/reports/latest
make audit   # dependency vulnerability scan
make docx    # rebuild the submission DOCX from reviewed Markdown
```

Migrate a reviewed legacy chunk file to the canonical provenance envelope:

```bash
uv run healthcare-rag-migrate-chunks data/chunks_lipitor.json docs/lipitor.pdf /tmp/out.json --product lipitor
```

Blocking tests are hermetic. `pyproject.toml` and `uv.lock` are the dependency source of truth. The unsafe speculative implementation and its unused framework/OCR/vector-store dependencies were removed after baseline evidence was captured; Git history preserves them for comparison.

Optional local dense retrieval is an explicit experiment, not the default:

```bash
uv run healthcare-rag doctor --format json
uv sync --group retrieval-dense
uv run healthcare-rag build-index --help
make dense-index-build
make compare-retrievers
```

The pinned dense and equal-weight RRF candidates are independently reported under `artifacts/evals/retriever-comparison/`. Both failed blocking retrieval gates, so BM25 remains the runtime default. No dense model or matrix ships in the default wheel.

A bounded pinned CrossEncoder can also be evaluated explicitly after building
the dense index:

```bash
uv sync --group retrieval-rerank
make dense-index-build
make compare-reranker
```

The measured CrossEncoder candidate improved hit@5 but regressed MRR/top-1,
retained one blocking miss, and exceeded the latency budget. ADR-0007 rejects
promotion; model weights and matrices do not ship in the default wheel.

Importable code lives under `src/healthcare_rag/`; the repository root contains no shadowing package directory, so an uninstalled import cannot accidentally resolve against the checkout. The wheel includes the reviewed corpus and eval dataset, so the CLI and offline eval also run from a non-editable install outside the checkout (`scripts/smoke_wheel.py` proves this).

`evals/cases.yaml` and `evals/reports/latest/` are one reviewed evidence unit. After changing a case or evaluator, run `make eval` and commit the deterministic JSON/Markdown reports with the dataset. With unchanged inputs, `make check` rewrites identical bytes and leaves the tree clean.

## Architecture

```text
CLI
 -> SafetyPolicy (trusted deterministic code)
 -> LocalBM25Retriever (deterministic routing + immutable startup index)
 -> AnswerGenerator (extractive default or optional OpenAI)
 -> exact-span citation validator
 -> final AssistantOutcome renderer (exhaustive match on the discriminated union)
```

Application-owned `Protocol` ports keep provider details outside the domain. `NoOpConversationStore` is the default; persistence requires an explicit future operator adapter and policy decision.

See `docs/adr/` for product-boundary, fail-closed-flow, reproducibility, and measured-retrieval-scope decisions. `plans/README.md` maps the executor sequence and remaining operator-owned handoff; `docs/submission/cold-agent-trial.md` records the independent onboarding proof.

## Known limits

- Only the bundled Lipitor and metformin monographs are supported.
- Source currency is represented by content hashes; this repository does not automatically fetch newer regulatory documents.
- The local BM25 baseline is measured by reviewed cases but is not a clinical evaluation.
- No claim of clinical validation, regulatory compliance, production hosting, or patient-record suitability is made.
