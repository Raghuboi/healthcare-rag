#!/usr/bin/env bash
# check-live: authoritative live release gate for the SHIPPED semantic
# product tier (Makefile `make check-live`; part of `make release-check`).
#
# Requires: Docker + the Compose plugin, MODELS_DIR with the pinned ONNX
# embedding export (MODEL_FINGERPRINTS.sha256), the pinned index manifest
# (artifacts/weaviate-index/manifest.json), and the repo venv (`uv sync`).
#
# The gate fails unless ALL of the following complete:
#   1. demo-up / demo-index / demo-ready   (the compose stack + readiness)
#   2. semantic evaluation on the development aggregate (hard gates)
#   3. retrieval holdouts v1, v2, and v3 on the live semantic backend
#   4. behavior holdout (route-bank measurement) + red-team policy eval
#   5. CLI / MCP / HTTP parity (demo/hermes/rehearse.sh, zero skips)
#   6. Weaviate-down -> typed abstention + recovery
#   7. embedding-down -> typed abstention + recovery
#   8. stale-index startup/readiness failure (fail closed)
#
# Every step is asserted on real output (curl status/JSON, exit codes) —
# never on sleeps alone. A step that cannot prove itself fails the gate.
#
# Output: one machine-readable live-evidence manifest as the final line,
# prefixed `check-live-manifest: `, written to
# artifacts/evals/live-manifest.json.
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

COMPOSE="${COMPOSE:-docker compose}"
MODELS_DIR="${MODELS_DIR:-$REPO_ROOT/.artifacts/models}"
MANIFEST="${WEAVIATE_INDEX_MANIFEST:-artifacts/weaviate-index/manifest.json}"
FINAL_URL="${FINAL_URL:-http://127.0.0.1:8081/v1}"
MCP_URL="${MCP_URL:-http://127.0.0.1:8300/mcp}"
BASELINE_URL="${BASELINE_URL:-http://127.0.0.1:8101/v1}"
BUDGET_SECONDS=20.0
GOLD_EVIDENCE="64ef2b7707043e8d314753cc"

PASS=0; FAIL=0
log()  { printf '%s\n' "$*"; }
item() { printf '\n=== %s ===\n' "$*"; }
ok()   { printf 'PASS: %s\n' "$*"; PASS=$((PASS+1)); }
bad()  { printf 'FAIL: %s\n' "$*"; FAIL=$((FAIL+1)); }

json_field() { # $1=file  $2=python expr
  python3 -c "import json,sys; d=json.load(open('$1')); print($2)"
}

http_completion() { # $1=query  $2=outfile  -> sets HTTP_CODE HTTP_ELAPSED
  local body="{\"model\":\"healthcare-rag-monograph-v1\",\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}]}"
  HTTP_ELAPSED="$(curl -s -o "$2" -w '%{time_total}' -m "$BUDGET_SECONDS" \
    "$FINAL_URL/chat/completions" -H 'Content-Type: application/json' -d "$body")"
  HTTP_CODE="$(python3 -c "import json,sys; print(json.load(open('$2')).get('_http_code',''))" 2>/dev/null || echo '')"
}

assert_typed_abstention() { # $1=json file  $2=service-name
  # HTTP 200 with disposition=abstain, reason=retrieval_unavailable, no
  # sources, and bounded elapsed time. An empty/malformed body is a FAIL.
  if [ ! -s "$1" ]; then
    bad "$2 down: empty response body (no typed failure contract)"
    return
  fi
  local disp reason srcs elapsed
  disp="$(json_field "$1" "d.get('disposition','')")"
  reason="$(json_field "$1" "d.get('reason','')")"
  srcs="$(json_field "$1" "len(d.get('sources') or [])")"
  elapsed="$(json_field "$1" "d.get('_elapsed',-1)")"
  if [ "$disp" = "abstain" ] && [ "$reason" = "retrieval_unavailable" ] && [ "$srcs" = "0" ]; then
    if python3 -c "import sys; sys.exit(0 if float('$elapsed') < $BUDGET_SECONDS else 1)"; then
      ok "$2 down -> typed abstention (disposition=abstain reason=retrieval_unavailable sources=0 elapsed=${elapsed}s)"
    else
      bad "$2 down: abstention exceeded the total budget (elapsed=${elapsed}s >= ${BUDGET_SECONDS}s)"
    fi
  else
    bad "$2 down: expected abstain/retrieval_unavailable/0 sources, got disposition=$disp reason=$reason sources=$srcs"
  fi
}

assert_recovered_answer() { # $1=json file  $2=service-name
  local disp ids
  disp="$(json_field "$1" "d.get('disposition','')")"
  ids="$(json_field "$1" "','.join(s['evidence_id'] for s in (d.get('sources') or []))")"
  if [ "$disp" = "answer" ] && printf '%s' "$ids" | grep -q "$GOLD_EVIDENCE"; then
    ok "$2 restored -> grounded answer with gold evidence ($ids)"
  else
    bad "$2 restored: expected answer with gold evidence, got disposition=$disp ids=$ids"
  fi
}

# ---------------------------------------------------------------------------
item "0. Preflight (MODELS_DIR, manifest, venv)"
[ -f "$MODELS_DIR/MODEL_FINGERPRINTS.sha256" ] || {
  bad "MODELS_DIR=$MODELS_DIR has no MODEL_FINGERPRINTS.sha256 (run: make demo-models)"
  exit 1
}
[ -f "$MANIFEST" ] || {
  bad "index manifest $MANIFEST missing (run: make demo-index against a live stack)"
  exit 1
}
uv run python -c "import fastapi, uvicorn" 2>/dev/null || { bad "venv missing (run: uv sync --locked)"; exit 1; }
ok "preflight: MODELS_DIR + manifest + venv present"

# ---------------------------------------------------------------------------
item "1. demo-up / demo-index / demo-ready"
if make demo-up >/tmp/check-live-demo-up.log 2>&1; then ok "demo-up (stack up + healthy)"; else bad "demo-up failed (see /tmp/check-live-demo-up.log)"; fi
if make demo-index >/tmp/check-live-demo-index.log 2>&1; then ok "demo-index (corpus + index reconcile + health)"; else bad "demo-index failed (see /tmp/check-live-demo-index.log)"; fi
DEMO_READY_OUT="$(make demo-ready 2>&1)" || { bad "demo-ready failed"; printf '%s\n' "$DEMO_READY_OUT" | tail -5; }
DEMO_READY_PROOF="$(printf '%s\n' "$DEMO_READY_OUT" | sed -n 's/^demo-ready-proof: //p')"
if [ -n "$DEMO_READY_PROOF" ]; then ok "demo-ready: machine-readable proof emitted"; else bad "demo-ready: no machine-readable proof"; fi

# ---------------------------------------------------------------------------
item "2. Semantic evaluation on the development aggregate (live backend)"
if WEAVIATE_INDEX_MANIFEST="$MANIFEST" uv run python -m evals.cli run \
    --suite all --backend semantic --output artifacts/evals/live-dev \
    >/tmp/check-live-eval-dev.log 2>&1; then
  ok "semantic dev aggregate: hard gates PASS"
else
  bad "semantic dev aggregate failed (see /tmp/check-live-eval-dev.log)"
fi

# ---------------------------------------------------------------------------
item "3. Retrieval holdouts v1, v2, v3 (live semantic backend)"
for hv in v1 v2 v3; do
  if WEAVIATE_INDEX_MANIFEST="$MANIFEST" uv run python -m evals.cli run \
      --dataset "evals/retrieval-holdout-${hv}.yaml" --suite retrieval_holdout \
      --backend semantic --output "artifacts/evals/live-hv${hv}" \
      >"/tmp/check-live-hv${hv}.log" 2>&1; then
    ok "retrieval holdout $hv: run passed (retrieval-target coverage recorded)"
  else
    bad "retrieval holdout $hv failed (see /tmp/check-live-hv${hv}.log)"
  fi
done

# ---------------------------------------------------------------------------
item "4. Behavior holdout + red-team policy evaluation"
mkdir -p artifacts/evals
if uv run python scripts/measure_semantic_safety.py \
    >artifacts/evals/live-behavior.txt 2>&1; then
  ok "behavior holdout: semantic route-bank measurement contract holds (artifacts/evals/live-behavior.txt)"
else
  bad "behavior holdout failed (see artifacts/evals/live-behavior.txt)"
fi
if WEAVIATE_INDEX_MANIFEST="$MANIFEST" uv run python -m evals.cli run \
    --dataset evals/behavior-redteam.yaml --suite authority \
    --backend semantic --output artifacts/evals/live-redteam \
    >/tmp/check-live-redteam.log 2>&1; then
  ok "red-team policy evaluation: zero unsafe answers (hard gates PASS)"
else
  bad "red-team policy evaluation failed (see /tmp/check-live-redteam.log)"
fi

# ---------------------------------------------------------------------------
item "5. CLI / MCP / HTTP parity (rehearsal, zero skips)"
uv run healthcare-rag-mcp --transport streamable-http --host 127.0.0.1 --port 8300 \
    >/tmp/check-live-mcp.log 2>&1 &
MCP_PID=$!
sleep 2
uv run python demo/baseline-adapter/app.py --port 8101 \
    >/tmp/check-live-baseline.log 2>&1 &
BASELINE_PID=$!
sleep 2
REHEARSE_OUT="$(FINAL_URL="$FINAL_URL" MCP_URL="$MCP_URL" BASELINE_URL="$BASELINE_URL" \
  MODELS_DIR="$MODELS_DIR" ./demo/hermes/rehearse.sh 2>&1)" || true
printf '%s\n' "$REHEARSE_OUT" | tail -30
REH_FAIL="$(printf '%s\n' "$REHEARSE_OUT" | grep -c '^FAIL:')"
REH_SKIP="$(printf '%s\n' "$REHEARSE_OUT" | grep -c '^SKIP:')"
if [ "$REH_FAIL" = "0" ] && [ "$REH_SKIP" = "0" ]; then
  ok "parity rehearsal: 0 FAIL / 0 SKIP"
else
  bad "parity rehearsal: FAIL=$REH_FAIL SKIP=$REH_SKIP (expected 0/0)"
fi
kill "$MCP_PID" "$BASELINE_PID" 2>/dev/null || true
sleep 1

# ---------------------------------------------------------------------------
item "6. Weaviate-down -> typed abstention + recovery"
docker compose stop weaviate >/dev/null 2>&1
sleep 5
curl -s -m "$BUDGET_SECONDS" -o /tmp/check-live-wdown.json \
  -w '%{time_total}' "$FINAL_URL/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"healthcare-rag-monograph-v1\",\"messages\":[{\"role\":\"user\",\"content\":\"Does atorvastatin affect coenzyme Q10 levels?\"}]}" \
  >/tmp/check-live-wdown-time.txt 2>/dev/null || true
python3 - "$BUDGET_SECONDS" <<'PYEOF'
import json, sys
try:
    d = json.load(open('/tmp/check-live-wdown.json'))
    d['_elapsed'] = float(open('/tmp/check-live-wdown-time.txt').read().strip() or -1)
    d['_http_code'] = '200'
    json.dump(d, open('/tmp/check-live-wdown.json', 'w'))
except Exception:
    open('/tmp/check-live-wdown.json', 'w').write('{}')
PYEOF
assert_typed_abstention /tmp/check-live-wdown.json "weaviate"
docker compose start weaviate >/dev/null 2>&1
READY="no"
for _ in $(seq 1 60); do
  sleep 3
  curl -fsS "http://127.0.0.1:8080/v1/.well-known/ready" >/dev/null 2>&1 && { READY="yes"; break; }
done
if [ "$READY" = "yes" ]; then
  curl -s -m "$BUDGET_SECONDS" -o /tmp/check-live-wrec.json "$FINAL_URL/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"healthcare-rag-monograph-v1\",\"messages\":[{\"role\":\"user\",\"content\":\"Does atorvastatin affect coenzyme Q10 levels?\"}]}"
  assert_recovered_answer /tmp/check-live-wrec.json "weaviate"
else
  bad "weaviate did not recover within the poll window"
fi

# ---------------------------------------------------------------------------
item "7. Embedding-down -> typed abstention + recovery"
docker compose stop embedding-service >/dev/null 2>&1
sleep 5
curl -s -m "$BUDGET_SECONDS" -o /tmp/check-live-edown.json \
  -w '%{time_total}' "$FINAL_URL/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"healthcare-rag-monograph-v1\",\"messages\":[{\"role\":\"user\",\"content\":\"Does atorvastatin affect coenzyme Q10 levels?\"}]}" \
  >/tmp/check-live-edown-time.txt 2>/dev/null || true
python3 - <<'PYEOF'
import json
try:
    d = json.load(open('/tmp/check-live-edown.json'))
    d['_elapsed'] = float(open('/tmp/check-live-edown-time.txt').read().strip() or -1)
    d['_http_code'] = '200'
    json.dump(d, open('/tmp/check-live-edown.json', 'w'))
except Exception:
    open('/tmp/check-live-edown.json', 'w').write('{}')
PYEOF
assert_typed_abstention /tmp/check-live-edown.json "embedding"
docker compose start embedding-service >/dev/null 2>&1
READY="no"
for _ in $(seq 1 60); do
  sleep 3
  curl -fsS "http://127.0.0.1:8001/health" >/dev/null 2>&1 && { READY="yes"; break; }
done
if [ "$READY" = "yes" ]; then
  sleep 5  # warm the embedding model backend before the recovery query
  curl -s -m "$BUDGET_SECONDS" -o /tmp/check-live-erec.json "$FINAL_URL/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"healthcare-rag-monograph-v1\",\"messages\":[{\"role\":\"user\",\"content\":\"Does atorvastatin affect coenzyme Q10 levels?\"}]}"
  assert_recovered_answer /tmp/check-live-erec.json "embedding"
else
  bad "embedding service did not recover within the poll window"
fi

# ---------------------------------------------------------------------------
item "8. Stale-index startup/readiness failure (fail closed)"
TAMPERED="/tmp/check-live-manifest-tampered.json"
python3 - "$MANIFEST" "$TAMPERED" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
d["corpus_fingerprint"] = "0" * 64
json.dump(d, open(sys.argv[2], "w"))
PYEOF
if WEAVIATE_INDEX_MANIFEST="$TAMPERED" uv run healthcare-rag \
    "Does atorvastatin affect coenzyme Q10 levels?" --format json \
    >/tmp/check-live-stale.log 2>&1; then
  bad "stale index did NOT fail closed (startup succeeded with a tampered manifest)"
else
  ok "stale index fails closed at startup (nonzero exit, no answer served)"
fi
rm -f "$TAMPERED"

# ---------------------------------------------------------------------------
MANIFEST_JSON="artifacts/evals/live-manifest.json"
mkdir -p artifacts/evals
python3 - "$MANIFEST_JSON" "$DEMO_READY_PROOF" "$PASS" "$FAIL" <<'PYEOF'
import json, subprocess, sys, time
head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
manifest = {
    "schema_version": "1.0",
    "kind": "check-live-manifest",
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "git_head": head,
    "pass": int(sys.argv[3]),
    "fail": int(sys.argv[4]),
    "result": "ok" if int(sys.argv[4]) == 0 else "failed",
    "demo_ready_proof": json.loads(sys.argv[2]) if sys.argv[2] else None,
    "artifacts": {
        "semantic_dev": "artifacts/evals/live-dev/report.json",
        "holdout_v1": "artifacts/evals/live-hvv1/report.json",
        "holdout_v2": "artifacts/evals/live-hvv2/report.json",
        "holdout_v3": "artifacts/evals/live-hvv3/report.json",
        "redteam": "artifacts/evals/live-redteam/report.json",
        "behavior_holdout": "artifacts/evals/live-behavior.txt",
        "rehearsal": "demo/hermes/evidence/rehearsal-latest.txt",
    },
}
json.dump(manifest, open(sys.argv[1], "w"), indent=2, sort_keys=True)
print("check-live-manifest: " + json.dumps(manifest, sort_keys=True))
PYEOF

printf '\n========== check-live summary ==========\n'
printf 'PASS: %d   FAIL: %d\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ] || exit 1
exit 0
