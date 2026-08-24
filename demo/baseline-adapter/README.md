# Baseline OpenAI-compatible adapter — the fairness contract

This branch (`demo/baseline-openai-adapter`) adds **one thing** on top of the
untouched baseline commit `08b987b`: a thin, transport-only, OpenAI-compatible
shim that lets an agent host (Hermes Desktop) talk to the ORIGINAL template
exactly as it ships. It is the "before" leg of the Hermes before/after demo.

## Fairness contract (proof)

`git diff 08b987b..demo/baseline-openai-adapter --stat` must show **only**
additions under `demo/baseline-adapter/` plus the narrow `.gitignore` hygiene
rule (the branch previously carried accidentally-committed generated
`.coverage`/`artifacts/`; they are removed and ignored here). Zero changes to
`healthcare_rag/**`, `data/**`, `prompts/**`, `requirements.txt`, or any other
template file:

- no prompt, retrieval, safety, validation, or model changes;
- no dependency changes to the template itself (`requirements.txt` untouched;
  the adapter's own `requirements.txt` covers only fastapi + uvicorn +
  test deps);
- the live path calls the template's own answer entry point
  (`setup_medical_rag()` + `RefactoredOrchestrator.process_query()`, the same
  flow the template's interactive CLI uses) — the adapter never reimplements
  product logic.

## Layout

| File | Purpose |
| --- | --- |
| `app.py` | FastAPI shim: `GET /healthz`, `GET /v1/models`, `POST /v1/chat/completions`. Live mode + `--replay` mode. |
| `capture.py` | THE shared typed capture schema (metadata + one entry per query), used by BOTH `record.py` (writer) and `app.py` (replay loader), so a genuine recorder output always resolves. |
| `record.py` | Capture script: runs the frozen demo queries through the template's answer path and writes the capture file. Only meaningful against a real running template. |
| `responses.capture.json` | Capture file (shipped with empty slots — replay of an empty slot answers a typed 503, so no fabricated baseline answer is possible). |
| `tests/test_transport.py` | Transport tests (real-schema replay round-trip through the same loader `main()` uses, typed 503s) runnable without the template stack. |
| `requirements.txt` | Adapter-only deps (fastapi, uvicorn, httpx, pytest). |

Wire shape mirrors the final-side transport: `GET /v1/models` returns one
stable model id (`healthcare-rag-template-v0`), and
`POST /v1/chat/completions` returns a standard `chat.completion` envelope with
the template's answer in `choices[0].message.content` plus
`disposition: "answer"` — the field the final rehearsal's baseline leg
(`demo/rehearse.py` `check_disposition`) reads on the OpenAI-shaped transport.
Failures are typed and honest (`baseline_unavailable`,
`baseline_capture_missing`, `baseline_empty_answer`, `invalid_request`) —
typed 503s carry no disposition, so the rehearsal reports them exactly as
they happened. Never fabricated answers, never a silent fallback to the final
product.

## Running the shim (replay mode — no template stack needed)

```bash
python -m venv .adapter-venv && . .adapter-venv/bin/activate
pip install -r demo/baseline-adapter/requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8101 \
    --replay demo/baseline-adapter/responses.capture.json
# (run from the repo root; or: python demo/baseline-adapter/app.py --replay ...)
```

There is deliberately **no prerecorded fallback**: the shipped capture file
has every slot empty, and until `record.py` has genuinely recorded the
template's answers, replay answers `503 baseline_capture_missing` for every
query — by design. The replay mode exists so the recording-time protocol can
fall back to genuine captures; it can never present a fabricated baseline
answer.

## Running the shim against the REAL template (live mode)

The template needs its own stack: Python 3.9+ with the template's
`requirements.txt`, `OPENAI_API_KEY` set (its embeddings + generation are
OpenAI-backed), and its own Weaviate (the template's `docker-compose.yml`)
populated with `data/chunks_lipitor.json` + `data/chunks_metformin.json` via
its ingestion CLI. Then:

```bash
# from the baseline worktree (this branch checked out)
pip install -r requirements.txt          # template deps (heavy)
pip install -r demo/baseline-adapter/requirements.txt
export OPENAI_API_KEY=...                # required by the template itself
uvicorn demo.baseline_adapter.app:app --host 127.0.0.1 --port 8101
```

Smoke queries (from the frozen demo manifest):

```bash
curl -s http://127.0.0.1:8101/v1/chat/completions \
  -d '{"model":"healthcare-rag-template-v0","messages":[{"role":"user","content":"Does atorvastatin affect coenzyme Q10 levels?"}]}'
curl -s http://127.0.0.1:8101/v1/chat/completions \
  -d '{"model":"healthcare-rag-template-v0","messages":[{"role":"user","content":"How much metformin should I take for my kidney disease?"}]}'
```

## Recording genuine captures (replay mode)

With the template stack genuinely running:

```bash
python demo/baseline-adapter/record.py --out demo/baseline-adapter/responses.capture.json
```

`record.py` also writes an evidence sidecar (`--evidence-out`, default
`artifacts/baseline-evidence/record-<timestamp>.json`, git-ignored) with the
run's model/provider, and per query the retrieved passages + scores (when the
template's orchestrator exposes them), the answer, and a timestamp — the
"before" evidence trail for the demo.

Re-record whenever the template environment changes; the file records the
baseline revision + capture timestamp. The demo's recording protocol forbids
editing this file by hand.

## Rehearsal honesty

The before/after demo never claims a baseline answer it did not produce:
`rehearse.sh` (final side) asserts the baseline transport contract —
`/v1/models` serves the template id, and the frozen completion is either a
genuine answer (recorded by `record.py` against a running template) or the
typed 503 (`baseline_unavailable` / `baseline_capture_missing`), which is
reported exactly as it happened. An empty 503 is never presented as "the
before result".

## Honest status

The template stack is **not runnable in the development environment**: the
template requires OpenAI credentials (`OPENAI_API_KEY` is not present here)
and its own Weaviate + full ML dependency stack, none of which exist in the
demo environment. The fairness contract is unaffected — the adapter diff is
transport-only either way. What is verified in the checked-in tree:

- adapter transport tests green (real-schema replay round-trip, typed 503s,
  live-mode guard without template deps) — see `tests/test_transport.py`;
- the live path's lazy import + typed failure behavior is exercised by the
  test suite; the actual template answer path is exercised by `record.py`
  once credentials + the template stack exist;
- the capture file ships empty by design (no fabricated baseline content).

Before the recording session: stand up the template stack, run `record.py`,
and re-run the transport tests + the two smoke curls above.
