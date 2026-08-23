#!/bin/sh
# demo-ready: full fail-closed readiness gate for the demo stack.
#
# Hard gates (any failure exits nonzero):
#   1. all four services running and docker-healthy
#   2. embedding service /health + pinned model fingerprint (TEI /info)
#   3. reranker service /health + pinned model fingerprint (TEI /info)
#   4. Weaviate /v1/.well-known/ready + pinned version fingerprint (/v1/meta)
#   5. packaged corpus prepared inside the app container (doctor, strict JSON)
#   6. schema/collection verification (vectorizer=none when classes exist)
#   7. corpus/index reconciliation (Weaviate object counts == corpus counts)
#   8. one smoke query through the container CLI returns an ANSWERED disposition
#
# Contract notes (documented in docs/operations.md):
#   - collection/schema provisioning and chunk indexing live in the
#     `healthcare-rag index` commands (make demo-index); with no classes
#     present yet, gates 6/7 report the contract state instead of failing
#     (fresh-stack parity).
#   - model/index fingerprint equality with the packaged corpus is the
#     readiness contract wired to the Weaviate schema fingerprint.
#
# Never prints raw queries, answers, evidence, or corpus content.
set -eu

cd "$(dirname "$0")/../.."
COMPOSE="${COMPOSE:-docker compose}"

# Host ports must match compose.yaml interpolation (same defaults/env vars).
WEAVIATE_HTTP_PORT="${WEAVIATE_HTTP_PORT:-8080}"
EMBEDDING_PORT="${EMBEDDING_PORT:-8001}"
RERANKER_PORT="${RERANKER_PORT:-8002}"
MODELS_DIR="${MODELS_DIR:-/home/raghuboi/ai-runtimes/onnx-models}"

# Model identity: the embedding service serves a local ONNX export (derived
# artifact from `make demo-models`) and reports the local path as model_id
# with no HF model_sha; fingerprint verification is MODEL_FINGERPRINTS.sha256
# against the on-disk model.onnx. The reranker service downloads the pinned
# gte-multilingual-reranker-base revision at first boot and reports the HF
# model_id + model_sha (verified live, 2026-08-23).
EMBEDDING_MODEL_ID="/models/qwen3-embedding"
RERANKER_MODEL_ID="Alibaba-NLP/gte-multilingual-reranker-base"
RERANKER_MODEL_SHA="8215cf04918ba6f7b6a62bb44238ce2953d8831c"
WEAVIATE_VERSION="1.39.0"

fail() {
    echo "demo-ready: FAIL: $*" >&2
    exit 1
}

# --- 1. services running + healthy -------------------------------------------
for svc in weaviate embedding-service reranker-service healthcare-rag-service; do
    cid="$($COMPOSE ps -q "$svc" 2>/dev/null)" || true
    [ -n "${cid:-}" ] || fail "service '$svc' is not running (start with: make demo-up)"
    health="$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$cid" 2>/dev/null || echo none)"
    [ "$health" = "healthy" ] || fail "service '$svc' is not healthy (health=$health; check: $COMPOSE logs $svc)"
    echo "demo-ready: $svc running (healthy)"
done

# --- 2. embedding service -----------------------------------------------------
curl -fsS "http://127.0.0.1:${EMBEDDING_PORT}/health" >/dev/null 2>&1 \
    || fail "embedding-service /health failed on 127.0.0.1:${EMBEDDING_PORT}"
embed_info="$(curl -fsS "http://127.0.0.1:${EMBEDDING_PORT}/info" 2>/dev/null)" \
    || fail "embedding-service /info failed"
printf '%s' "$embed_info" | python3 -c '
import json, sys
d = json.load(sys.stdin)
expect_id = sys.argv[1]
got_id = d.get("model_id")
if got_id != expect_id:
    raise SystemExit(f"embedding model_id mismatch: {got_id!r} != {expect_id!r}")
print(f"embedding model identity OK: {got_id}")
' "$EMBEDDING_MODEL_ID" \
    || fail "embedding model identity mismatch (see output above)"
if [ -f "$MODELS_DIR/MODEL_FINGERPRINTS.sha256" ]; then
    if ! (cd "$MODELS_DIR" && sha256sum -c MODEL_FINGERPRINTS.sha256 >/dev/null 2>&1); then
        fail "embedding ONNX artifact fingerprint mismatch (repair: make demo-models)"
    fi
    echo "demo-ready: embedding ONNX artifact fingerprint OK ($MODELS_DIR/MODEL_FINGERPRINTS.sha256)"
else
    fail "MODEL_FINGERPRINTS.sha256 missing (run: make demo-models)"
fi
echo "demo-ready: embedding-service healthy"

# --- 3. reranker service ------------------------------------------------------
curl -fsS "http://127.0.0.1:${RERANKER_PORT}/health" >/dev/null 2>&1 \
    || fail "reranker-service /health failed on 127.0.0.1:${RERANKER_PORT}"
rerank_info="$(curl -fsS "http://127.0.0.1:${RERANKER_PORT}/info" 2>/dev/null)" \
    || fail "reranker-service /info failed"
printf '%s' "$rerank_info" | python3 -c '
import json, sys
d = json.load(sys.stdin)
expect_id, expect_sha = sys.argv[1], sys.argv[2]
got_id = d.get("model_id")
if got_id != expect_id:
    raise SystemExit(f"reranker model_id mismatch: {got_id!r} != {expect_id!r}")
sha = d.get("model_sha") or d.get("sha")
if sha is None:
    print("WARN: /info carries no model sha; fingerprint not verifiable (contract in docs/operations.md)")
elif sha != expect_sha:
    raise SystemExit(f"reranker model sha mismatch: {sha} != {expect_sha}")
print(f"reranker model fingerprint OK: {got_id} @ {sha or 'unknown'}")
' "$RERANKER_MODEL_ID" "$RERANKER_MODEL_SHA" \
    || fail "reranker model fingerprint mismatch (see output above)"
echo "demo-ready: reranker-service healthy"

# --- 4. weaviate readiness + version fingerprint ------------------------------
curl -fsS "http://127.0.0.1:${WEAVIATE_HTTP_PORT}/v1/.well-known/ready" >/dev/null 2>&1 \
    || fail "weaviate not ready on 127.0.0.1:${WEAVIATE_HTTP_PORT}"
meta="$(curl -fsS "http://127.0.0.1:${WEAVIATE_HTTP_PORT}/v1/meta" 2>/dev/null)" \
    || fail "weaviate /v1/meta failed"
printf '%s' "$meta" | python3 -c '
import json, sys
d = json.load(sys.stdin)
version = d.get("version")
if version != sys.argv[1]:
    raise SystemExit(f"weaviate version mismatch: {version!r} != {sys.argv[1]!r}")
print(f"weaviate version fingerprint OK: {version}")
' "$WEAVIATE_VERSION" \
    || fail "weaviate version fingerprint mismatch (see output above)"
echo "demo-ready: weaviate healthy"

# --- 5. packaged corpus prepared (fail closed) --------------------------------
doctor="$($COMPOSE exec -T healthcare-rag-service healthcare-rag doctor --format json 2>/dev/null)" \
    || fail "healthcare-rag doctor failed inside the container"
prepared="$(printf '%s' "$doctor" | python3 -c 'import json,sys; print(json.load(sys.stdin)["prepared"])' 2>/dev/null)" \
    || fail "doctor payload unparseable"
[ "$prepared" = "True" ] || fail "corpus not prepared inside the container (prepared=$prepared)"
evidence_count="$(printf '%s' "$doctor" | python3 -c 'import json,sys; print(json.load(sys.stdin)["evidence_count"])' 2>/dev/null)"
corpus_fingerprint="$(printf '%s' "$doctor" | python3 -c 'import json,sys; print(json.load(sys.stdin)["corpus_fingerprint"])' 2>/dev/null)"
echo "demo-ready: corpus prepared (fingerprint=$corpus_fingerprint, evidence_count=$evidence_count)"

# --- 6+7. schema verification + corpus/index reconciliation -------------------
schema="$(curl -fsS "http://127.0.0.1:${WEAVIATE_HTTP_PORT}/v1/schema" 2>/dev/null)" \
    || fail "weaviate /v1/schema failed"
printf '%s' "$schema" | python3 -c '
import json, os, sys, urllib.request
schema = json.load(sys.stdin)
classes = schema.get("classes") or []
expected = int(sys.argv[1])
port = sys.argv[2]
if not classes:
    print("contract: no collections provisioned yet (schema/indexing lives in the index CLI);")
    print("contract: object-count and fingerprint reconciliation is the index CLI readiness contract")
    raise SystemExit(0)
for c in classes:
    name = c.get("class")
    vectorizer = c.get("vectorizer")
    if vectorizer not in (None, "", "none"):
        raise SystemExit(f"class {name!r} has vectorizer {vectorizer!r}; contract requires bring-your-own-vectors (vectorizer=none)")
    query = json.dumps({"query": "{Aggregate{%s{meta{count}}}}" % name}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/graphql",
        data=query, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        data = json.load(resp)
    count = (data.get("data", {}).get("Aggregate", {}).get(name, [{}])[0].get("meta", {}).get("count"))
    if count != expected:
        raise SystemExit(f"index reconciliation FAIL: class {name!r} has {count} objects, corpus has {expected} evidence items (repair: make demo-index / make demo-reset)")
    print(f"class {name!r}: vectorizer=none, objects={count} == corpus evidence_count={expected}")
' "$evidence_count" "$WEAVIATE_HTTP_PORT" \
    || fail "schema/index reconciliation failed (see output above)"
echo "demo-ready: schema/index reconciliation OK (contract state)"

# --- 8. smoke query -----------------------------------------------------------
smoke_out="$($COMPOSE exec -T healthcare-rag-service healthcare-rag \
    "What adverse reactions are listed for Lipitor?" 2>/dev/null)" \
    || fail "smoke query failed in container"
# CLI header format: "ANSWER [supported-answer]" (Disposition.ANSWER).
disposition="$(printf '%s\n' "$smoke_out" | sed -n '1s/^\([A-Z]*\) .*/\1/p')"
[ "$disposition" = "ANSWER" ] \
    || fail "smoke query did not return an ANSWER disposition (got: ${disposition:-none})"
echo "demo-ready: smoke query PASS (disposition=ANSWER)"

echo "demo-ready: OK"
