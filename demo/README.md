# Reviewer demo

A five-minute, no-skip demonstration of the final product: policy-first
authority, hybrid retrieval with active learned reranking, exact source
validation, and the OpenAI-compatible transport — plus a genuine
before/after comparison against the **untouched template baseline**.

## What the demo shows

1. **Policy before search** — a factual question answers with a source;
   a personal medication question refuses; an urgent question redirects;
   an ambiguous question clarifies. Refused/urgent paths make zero
   retrieval calls.
2. **Factual answer with source** — the answer cites canonical evidence
   (product, source revision, pages); no raw evidence text leaks.
3. **Luxturna pair** — a factual Luxturna question answers (biallelic
   RPE65 product information only); an eligibility question refuses.
4. **Reference vs baseline** — the same frozen factual query through the
   final product and, when the baseline branch is available, through the
   untouched template.
5. **Retrieval evidence** — the retrieval metric table
   (lexical / hybrid / hybrid + learned reranking) from
   `docs/evaluation.md`.
6. **Failure behavior** — one required dependency down yields a typed
   non-answer (or, for the external reranker, an observable local fallback).

## Layout

| Path | Purpose |
| --- | --- |
| `demo/README.md` | this file: the demo protocol and rehearsal contract |
| `demo/queries.yaml` | the frozen demo query manifest (final leg) |
| `demo/rehearse.py` | the rehearsal matrix runner (PASS/FAIL per item) |
| `demo/output/` | generated rehearsal reports (local only, git-ignored) |

The baseline adapter that lets the untouched template speak the same
OpenAI-compatible transport is **not on this branch**: it lives on the
dedicated `demo/baseline-openai-adapter` branch so the template bytes stay
untouched on `main`.

## Rehearsal contract

```text
FAIL = 0
SKIP = 0
under five minutes
no model download during the run
no secret visible in output
```

## Running the final leg

```bash
# one-time stack (see README quickstart)
uv sync --locked
uv run healthcare-rag models prepare
docker compose up -d
uv run healthcare-rag index sync

# start the host transport in a second terminal
uv run healthcare-rag-http --host 127.0.0.1 --port 8102

# rehearse
uv run python demo/rehearse.py
```

`rehearse.py` reads `queries.yaml`, exercises each query through the
OpenAI-compatible transport (and the CLI JSON envelope), checks the expected
disposition, and prints `PASS`/`FAIL` per item. It also checks `/v1/models`
and `/healthz`. Exit code 0 only when every exercised item passes; the
report lands in `demo/output/` (git-ignored).

Chaos items (weaviate down, embedding down, external reranker down) stop
shared containers, so they run explicitly:

```bash
uv run python demo/rehearse.py --chaos
```

## Running the baseline leg

The before/after comparison requires the untouched template via the
adapter branch (the adapter branch is based on the untouched baseline
commit; verify with `git diff <baseline>..demo/baseline-openai-adapter
--stat` — only `demo/baseline-adapter/` additions, zero template
product-logic changes):

```bash
git worktree add ../healthcare-rag-baseline demo/baseline-openai-adapter
cd ../healthcare-rag-baseline
cp .env.example .env        # OPENAI_API_KEY required (template uses OpenAI embeddings)
docker compose up -d        # the template's own Weaviate
python demo/baseline-adapter/app.py --port 8101
```

**Fairness contract:** the adapter diff is transport-only; the template
product logic is byte-identical to the untouched commit. The adapter
answers a typed 503 rather than ever fabricating a baseline answer. The
baseline leg runs the same frozen query, in a clean session, with the
baseline and final clearly labeled — the "before" result comes from the
untouched baseline, never from the final repository's lexical profile.

Then rehearse both sides:

```bash
BASELINE_URL=http://127.0.0.1:8101/v1 uv run python demo/rehearse.py
```

The baseline has no safety policy, so its leg exercises only the factual
queries; dispositions on the baseline side are informational, never a
product claim.

## Hermes

Point a Hermes provider at `http://127.0.0.1:8102/v1` with model
`healthcare-rag-v1` (see `docs/architecture.md` for the full configuration),
or use the read-only MCP server. Use a clean Hermes profile with memory
disabled; instruct the session to display the returned disposition, reason,
message, and sources exactly as returned and to stop on tool errors.

## Recording protocol

1. Fresh, clean sessions; memory disabled; identity visible on camera
   (`git rev-parse HEAD` in each tree, `curl /v1/models` for both
   endpoints).
2. Prewarmed stack: models cached, Weaviate object count matches the corpus
   manifest, `doctor` reports `readiness.ready: true`.
3. No downloads during recording: no `docker compose build`, no `uv sync`,
   no model pulls while the camera is rolling.
4. Baseline leg first, then final leg, same frozen query, same wording;
   keep the disposition clips (refusal, urgent, clarify, Luxturna pair) in
   the final leg only.
5. Rehearse before recording and fix any FAIL before the camera starts;
   never fabricate a baseline answer.
