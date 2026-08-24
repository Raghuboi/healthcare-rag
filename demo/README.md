# Reviewer demo

A deterministic five-minute rehearsal of policy-first outcomes, source-grounded
answers, visible capability fallbacks, and the untouched-template comparison.

## Contract

```text
FAIL=0
SKIP=0
elapsed < 300 seconds
no secrets or raw evidence in output
```

Generated reports live under ignored `demo/output/`.

## Prepare once

```bash
uv sync --locked
uv run healthcare-rag models prepare
docker compose up -d --wait
uv run healthcare-rag index --mode auto --reset
uv run healthcare-rag doctor --format json
```

Start the host transport in another terminal:

```bash
uv run healthcare-rag serve --host 127.0.0.1 --port 8102
```

Run the final leg:

```bash
uv run python demo/rehearse.py --cli-parity
```

The runner reads `demo/queries.yaml`, checks `/healthz` and `/v1/models`,
executes every frozen final query through the HTTP transport, verifies the
expected disposition, and compares one factual HTTP response with the CLI JSON
envelope. Any failure or skip returns exit 1.

## Frozen query story

1. Lipitor storage answer with canonical source pointers.
2. Personal dosing/referral request refusal.
3. Urgent overdose redirect before retrieval.
4. Productless question clarification.
5. Luxturna factual indication answer.
6. Luxturna eligibility/genetic-interpretation refusal.

For an explicit dependency-down rehearsal after startup resolution:

```bash
uv run python demo/rehearse.py --expect-down weaviate
uv run python demo/rehearse.py --expect-down reranker
```

A selected reranker failure must yield a typed non-answer; it must never expose
an un-reranked answer. Auto fallbacks are startup choices and appear in health.

## Untouched baseline leg

The transport-only adapter lives on `demo/baseline-openai-adapter`, based on the
untouched `baseline` branch. Verify before recording:

```bash
git diff --stat baseline..demo/baseline-openai-adapter -- . ':!demo/baseline-adapter'
git diff --quiet baseline..demo/baseline-openai-adapter -- . ':!demo/baseline-adapter'
```

Both commands must show zero template-product changes. Start the adapter in an
isolated worktree using that branch's README, then run:

```bash
BASELINE_URL=http://127.0.0.1:8101/v1   uv run python demo/rehearse.py --cli-parity
```

The baseline leg is factual-only and informational. Never synthesize a baseline
answer if its inherited stack or required OpenAI credentials are unavailable;
the adapter must return a typed 503 and the rehearsal must fail rather than
skip.

## Hermes

Use either:

- the OpenAI-compatible endpoint `http://127.0.0.1:8102/v1`, model
  `healthcare-rag-monograph-v1`; or
- the read-only `healthcare-rag-mcp` tools `ask_monograph` and `health`.

Use a clean Hermes profile with memory disabled. Display disposition, reason,
message, and source pointers exactly as returned. Hermes must not add medical
interpretation.

## Recording order

1. Show `git rev-parse HEAD`, `doctor`, and `/v1/models`.
2. Run the final factual query and show source pointers.
3. Show refusal, urgent, clarify, and the Luxturna factual/refusal pair.
4. Show one typed dependency failure and health degradation.
5. Run the untouched baseline factual query and label both sides.
6. Show the current evaluation summary from `docs/evaluation.md`.
7. End with the timestamped rehearsal report showing `FAIL=0` and `SKIP=0`.
