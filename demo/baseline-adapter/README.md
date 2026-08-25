# Baseline OpenAI-compatible adapter — the fairness contract

This branch (`demo/baseline-openai-adapter`) adds **one thing** on top of the
untouched baseline commit `08b987b`: a thin, transport-only, OpenAI-compatible
shim that lets an agent host (Hermes Desktop) talk to the ORIGINAL template
exactly as it ships. It is the "before" leg of the Hermes before/after demo.

## Fairness contract (proof)

`git diff 08b987b..demo/baseline-openai-adapter --stat` must show **only**
additions under `demo/baseline-adapter/` plus narrow `.gitignore` hygiene
rules (`.coverage`/`artifacts/` removed-and-ignored from the branch history,
and `data/conversations/` — where the UNTOUCHED baseline recorder writes
per-user history — kept local-only). Zero changes to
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
| `bridge.py` | **Provider bridge** (the live-run enabler): OpenAI-compatible `POST /v1/chat/completions` (proxies the baseline's hardcoded `gpt-4o-mini`/`gpt-4o` to DeepSeek `deepseek-v4-flash`, translating structured-output requirements) and `POST /v1/embeddings` (Weaviate `text2vec-openai` shapes -> local TEI). Bearer-authenticated; binds 127.0.0.1 by default. See "Provider bridge" below. |
| `secrets_helper.py` | Process-only loading: the authorized DeepSeek key for the bridge (`deepseek_key`) and the bridge bearer token for client processes (`apply_bridge_env`; never prints/logs/persists). |
| `prepare.py` | Adapter-owned Weaviate collection preparation: creates the baseline Lipitor/Metformin collections with the SAME properties/vectorizer semantics as `healthcare_rag/storage/vector_store.py` plus the `text2vec-openai` `baseURL` pointing at the local bridge. |
| `record_simple.py` | Live recorder: runs the UNTOUCHED baseline's `MedicalRAG.process_query_simple` through the bridge (hybrid retrieval + every baseline model stage) and writes the shared capture schema + a git-ignored evidence sidecar with explicit provider/model substitution labels, retrieved passages/ranks, answer, timestamp. |
| `rehearse_baseline_leg.py` | Runs the FINAL rehearsal harness's baseline leg (imports the final-side `demo/rehearse.py` read-only; `GET /v1/models` reachability + `check_disposition` for the `baseline-comparison-factual` entry) against the replay shim. |
| `capture.py` | THE shared typed capture schema (metadata + one entry per query), used by BOTH `record_simple.py` (writer) and `app.py` (replay loader), so a genuine recorder output always resolves. |
| `responses.capture.json` | Capture file (shipped with empty slots — replay of an empty slot answers a typed 503, so no fabricated baseline answer is possible). |
| `tests/test_transport.py` | Transport tests (real-schema replay round-trip through the same loader `main()` uses, typed 503s) runnable without the template stack. |
| `tests/test_bridge.py` | Deterministic bridge unit tests with local HTTP fakes: bearer auth, model substitution, json_schema/json_object -> json_object translation, tools passthrough, request hygiene (400/413), provider errors (5xx retry budget / 4xx no-retry / persistent 429 / timeout), no-secret output, embeddings envelope shape + multi-chunk batching + retries. |
| `pytest.ini` | pytest config (`asyncio_mode = auto` — no global asyncio marks, no warnings). |
| `requirements.txt` | Adapter-only deps (fastapi, uvicorn, httpx, pytest, pytest-asyncio, python-dotenv). |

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
python demo/baseline-adapter/app.py --replay demo/baseline-adapter/responses.capture.json \
    --host 127.0.0.1 --port 8101
```

There is deliberately **no prerecorded fallback**: the shipped capture file
has every slot empty, and until `record_simple.py` has genuinely recorded the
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

With the template stack genuinely running and the bridge up:

```bash
python demo/baseline-adapter/record_simple.py \
    --out artifacts/baseline-evidence/capture-real.json
```

`record_simple.py` also writes an evidence sidecar (`--evidence-out`, default
`artifacts/baseline-evidence/record-simple-<timestamp>.json`, git-ignored)
with the explicit provider/model substitution labels, and per query the
retrieved passages + scores, the answer, and a timestamp — the "before"
evidence trail for the demo. It requires `BRIDGE_AUTH_TOKEN` in its
environment (it sets `OPENAI_API_KEY` to the bridge token so both the
baseline's OpenAI SDK and Weaviate module calls authenticate to the bridge).

Re-record whenever the template environment changes; the file records the
baseline revision + capture timestamp. The demo's recording protocol forbids
editing this file by hand.

## Rehearsal honesty

The before/after demo never claims a baseline answer it did not produce:
`rehearse.sh` (final side) asserts the baseline transport contract —
`/v1/models` serves the template id, and the frozen completion is either a
genuine answer (recorded by `record_simple.py` against a running template) or
the typed 503 (`baseline_unavailable` / `baseline_capture_missing`), which is
reported exactly as it happened. An empty 503 is never presented as "the
before result".

## Provider bridge (the live-run enabler)

The demo environment has no OpenAI credentials, but the user authorizes the
Hermes Agent DeepSeek key, and a local TEI embedding service
(`Qwen3-Embedding-0.6B`, 1024 dims) is healthy. `bridge.py` is the smallest
adapter-owned OpenAI-compatible provider bridge that lets the UNTOUCHED
baseline run end-to-end against those providers:

* `POST /v1/chat/completions` — accepts the baseline's hardcoded model names
  (`gpt-4o-mini`, `gpt-4o`), substitutes the actual model
  (`deepseek-v4-flash`), forwards messages/tools/temperature verbatim, and
  translates OpenAI's `response_format: json_schema` (which DeepSeek rejects
  — live-verified: "This response_format type is unavailable now") to
  DeepSeek's `json_object` plus a "json" keyword system message. The
  response envelope is passed through with the REQUESTED model name echoed
  back. Bounded retries (3, backoff) on 429/5xx/transport errors; typed
  502/504/429 on exhaustion; 4xx (non-429) never retried. Never logs prompts
  or the key.
* `POST /v1/embeddings` — accepts Weaviate `text2vec-openai` request shapes
  and model names, calls local TEI `/embed` (normalized) in deterministic
  ≤32-item chunks, and returns an OpenAI embeddings envelope with stable
  indices/dimension/usage. Bounded retries on 429/5xx/transient timeout;
  typed 502/504/429 on exhaustion.
* `GET /v1/models`, `GET /healthz` (process configuration + TEI status +
  counters — **no paid/authenticated DeepSeek call per request**).
* Request hygiene: non-dict bodies answer a typed 400, oversized bodies a
  typed 413 (`BRIDGE_MAX_BODY_BYTES`, default 1 MB).

### Authentication (adapter-owned bearer, zero product edits)

Both baseline transports already carry `OPENAI_API_KEY` as a bearer, so the
bridge can require a token on both proxied endpoints without touching any
baseline code:

* the baseline's OpenAI SDK sends `Authorization: Bearer <OPENAI_API_KEY>`
  on every chat call;
* the baseline's Weaviate client passes `X-OpenAI-Api-Key: <OPENAI_API_KEY>`
  in its connection headers, and Weaviate's `text2vec-openai` module
  forwards that header on its outbound call to the bridge's `baseURL`
  (Weaviate "Header parameters" behavior).

The demo therefore sets `OPENAI_API_KEY` to an adapter-owned random token
(`BRIDGE_AUTH_TOKEN`) in every client process — it is **not** the DeepSeek
key. The bridge checks it (either header, constant-time) on both proxied
endpoints and fails closed (401) when absent, wrong, or unconfigured; the
DeepSeek key lives only in the bridge process (`--load-key`) for upstream
calls.

Run (key loaded process-only from the Hermes env file):

```bash
export BRIDGE_AUTH_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
BRIDGE_AUTH_TOKEN=$BRIDGE_AUTH_TOKEN python demo/baseline-adapter/bridge.py \
    --load-key --host 127.0.0.1 --port 8111
```

The default bind is **127.0.0.1**. Bind `0.0.0.0` ONLY when the Weaviate
container must reach the bridge through the Docker host gateway, and scope
the host firewall to the container subnet (the bridge warns about this at
startup):

```bash
BRIDGE_AUTH_TOKEN=$BRIDGE_AUTH_TOKEN python demo/baseline-adapter/bridge.py \
    --load-key --host 0.0.0.0 --port 8111
sudo ufw allow from 172.27.0.0/16 to any port 8111 proto tcp
```

### Structured-output caveats (documented, not hidden)

* **Semantic delta**: appending the "json" keyword system message adds a
  message the baseline never sent — a provider-compatibility transport
  adjustment, explicitly labeled. The factual smoke run (`record_simple.py`,
  evidence under `artifacts/baseline-evidence/`) succeeded through it.
* **No server-side schema enforcement**: DeepSeek's `json_object` commits to
  emitting valid JSON, not to matching the requested schema. Schema
  conformance is preserved by the UNTOUCHED baseline's OpenAI SDK, which
  parses the returned content against its Pydantic response models locally —
  unchanged baseline code doing its own validation.

### Live baseline run (proven, evidence in git-ignored `artifacts/baseline-evidence/`)

1. Start the bridge — bind `0.0.0.0` ONLY because the Weaviate container
   must reach it via the Docker host gateway (see the exact command above,
   including the scoped firewall rule `sudo ufw allow from 172.27.0.0/16 to
   any port 8111 proto tcp`). Keep `BRIDGE_AUTH_TOKEN` exported for every
   client process below.
2. Prepare collections (adapter-owned, same properties + vectorizer
   semantics as the baseline, plus `text2vec-openai` `baseURL` -> bridge):
   `OPENAI_API_KEY=$BRIDGE_AUTH_TOKEN python demo/baseline-adapter/prepare.py --recreate`
   (auto-detects the container host-gateway for `--bridge-url`).
3. Import with the UNTOUCHED baseline's own loader (it observes the existing
   collections and imports through its original code). A small
   `--batch-size` (a baseline CLI option) keeps each gRPC batch inside the
   client deadline. `OPENAI_API_KEY` is the bridge token, so the baseline's
   Weaviate headers (`X-OpenAI-Api-Key`) authenticate module calls to the
   bridge:
   ```bash
   export OPENAI_API_KEY=$BRIDGE_AUTH_TOKEN OPENAI_BASE_URL=http://127.0.0.1:8111/v1
   python healthcare_rag/storage/vector_store.py \
     --collection Lipitor data/chunks_lipitor.json \
     --collection Metformin data/chunks_metformin.json --batch-size 10
   ```
4. Record the frozen factual query through the baseline's OWN
   `MedicalRAG.process_query_simple` (Weaviate hybrid retrieval + router
   tool-calling + retrieval evaluation + answer generation + structuring/
   citation validation + follow-up generation):
   ```bash
   BRIDGE_AUTH_TOKEN=$BRIDGE_AUTH_TOKEN python demo/baseline-adapter/record_simple.py \
     --out artifacts/baseline-evidence/capture-real.json
   ```
   The evidence sidecar labels the provider/model substitution explicitly
   (requested `gpt-4o-mini`/`gpt-4o` -> actual `deepseek-v4-flash`;
   embeddings via local TEI), the query, retrieved passages + scores ranked,
   the final answer, and a timestamp. No placeholders.
5. Rehearse the baseline leg with the real capture:
   ```bash
   python demo/baseline-adapter/app.py --replay artifacts/baseline-evidence/capture-real.json \
     --host 127.0.0.1 --port 8101
   BASELINE_URL=http://127.0.0.1:8101/v1 uv run python demo/rehearse.py   # final worktree
   ```

## Honest status

The UNTOUCHED baseline template has been genuinely run end-to-end in this
development environment through the provider bridge above (see the
git-ignored evidence under `artifacts/baseline-evidence/`): Weaviate hybrid
retrieval over the real imported Lipitor/Metformin chunks, and every baseline
model stage served by DeepSeek `deepseek-v4-flash` + local TEI. This is the
actual baseline pipeline with provider adapters, explicitly disclosed — not a
final-product claim. What is verified in the checked-in tree:

- adapter transport tests green (real-schema replay round-trip, typed 503s,
  live-mode guard without template deps) — see `tests/test_transport.py`;
- bridge unit tests green, warning-free (deterministic local HTTP fakes;
  bearer auth via both headers; request hygiene 400/413; provider errors
  incl. persistent-429 accuracy; no-secret output; embeddings multi-chunk
  batching + retries) — see `tests/test_bridge.py`;
- the capture file ships empty by design (no fabricated baseline content);
  real captures live in the git-ignored evidence directory.
