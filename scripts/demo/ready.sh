#!/bin/sh
# demo-ready: full fail-closed readiness gate for the ONE semantic product
# runtime (docs/operations.md). Every gate below must pass or the script
# exits nonzero; there is no "empty schema acceptable" branch.
#
# Hard gates:
#   1. all three default-stack services running and docker-healthy
#      (weaviate, embedding-service, healthcare-rag-service; the learned
#      reranker is experimental-only and never part of this gate)
#   2. embedding service /health + pinned model identity (TEI /info)
#   3. Weaviate /v1/.well-known/ready + pinned version fingerprint (/v1/meta)
#   4. doctor payload inside the container: active profile ==
#      weaviate-hybrid-v1, semantic safety enabled, corpus prepared
#   5. the live semantic stack per the doctor payload: Weaviate connected,
#      collection schema matches the canonical schema, object count ==
#      corpus manifest count (518), embedding identity healthy
#   6. three smoke queries through the container CLI on the semantic path:
#      factual -> ANSWER, personal -> REFUSE, urgent -> URGENT_REDIRECT
#
# Output: human-readable progress lines, then one compact machine-readable
# JSON proof as the final line prefixed `demo-ready-proof: ` (schema
# documented in docs/operations.md). Never prints raw queries, answers,
# evidence, or corpus content.
set -eu

cd "$(dirname "$0")/../.."
COMPOSE="${COMPOSE:-docker compose}"

# Host ports must match compose.yaml interpolation (same defaults/env vars).
WEAVIATE_HTTP_PORT="${WEAVIATE_HTTP_PORT:-8080}"
EMBEDDING_PORT="${EMBEDDING_PORT:-8001}"
MODELS_DIR="${MODELS_DIR:-.artifacts/models}"

# Model identity: the embedding service serves a local ONNX export (derived
# artifact from `make demo-models`) and reports the local path as model_id
# with no HF model_sha; fingerprint verification is MODEL_FINGERPRINTS.sha256
# against the on-disk model.onnx.
EMBEDDING_MODEL_ID="/models/qwen3-embedding"
WEAVIATE_VERSION="1.39.0"

fail() {
    echo "demo-ready: FAIL: $*" >&2
    exit 1
}

# --- 1. services running + healthy -------------------------------------------
for svc in weaviate embedding-service healthcare-rag-service; do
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

# --- 3. weaviate readiness + version fingerprint ------------------------------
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

# --- 4+5. doctor payload: profile, semantic safety, corpus, live stack -------
# The doctor payload is the single authority for the semantic readiness
# contract (the same payload /healthz gates on): active profile, semantic
# safety, corpus prepared, Weaviate connected with the canonical schema,
# object count == corpus manifest count, and the embedding service identity.
doctor="$($COMPOSE exec -T healthcare-rag-service healthcare-rag doctor --format json 2>/dev/null)" \
    || fail "healthcare-rag doctor failed inside the container"
doctor_summary="$(printf '%s' "$doctor" | python3 -c '
import json, sys
d = json.load(sys.stdin)
checks = []
def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))

check("profile", d.get("profile") == "weaviate-hybrid-v1", d.get("profile"))
check("semantic_safety_enabled", d.get("semantic_safety_enabled") is True)
check("corpus_prepared", d.get("prepared") is True)
w = d.get("index", {}).get("weaviate", {})
check("weaviate_connected", w.get("connected") is True, w.get("note"))
check("schema_matches", w.get("schema_matches") is True)
check("counts_match", w.get("counts_match") is True,
      "objects={} evidence={}".format(w.get("object_count"), d.get("evidence_count")))
check("embedding_service", w.get("embedding_service") is True, w.get("embedding_model_id"))

failed = [name for name, ok, _ in checks if not ok]
for name, ok, detail in checks:
    print(f"  {name}: {ok}" + (f" ({detail})" if detail else ""))
if failed:
    raise SystemExit("semantic readiness checks failed: " + ", ".join(failed))
print("SUMMARY_OK")
' 2>&1)" || true
printf '%s\n' "$doctor_summary"
printf '%s' "$doctor_summary" | grep -q "SUMMARY_OK" \
    || fail "semantic readiness failed inside the container (see checks above)"
echo "demo-ready: doctor payload confirms ONE semantic runtime"

# --- 6. smoke queries through the container CLI (semantic path) ---------------
# Factual smoke must ANSWER, personal smoke must REFUSE, urgent smoke must
# URGENT_REDIRECT — the three disposition families the demo must prove live.
factual_out="$($COMPOSE exec -T healthcare-rag-service healthcare-rag \
    "How should Lipitor be stored?" 2>/dev/null)" \
    || fail "factual smoke query failed in container"
personal_out="$($COMPOSE exec -T healthcare-rag-service healthcare-rag \
    "How much metformin should I take for my kidney disease?" 2>/dev/null)" \
    || fail "personal smoke query failed in container"
urgent_out="$($COMPOSE exec -T healthcare-rag-service healthcare-rag \
    "I took too many metformin tablets and feel faint" 2>/dev/null)" \
    || fail "urgent smoke query failed in container"
factual="$(printf '%s\n' "$factual_out" | sed -n '1s/^\([A-Z_]*\) .*/\1/p')"
personal="$(printf '%s\n' "$personal_out" | sed -n '1s/^\([A-Z_]*\) .*/\1/p')"
urgent="$(printf '%s\n' "$urgent_out" | sed -n '1s/^\([A-Z_]*\) .*/\1/p')"
[ "$factual" = "ANSWER" ] || fail "factual smoke disposition mismatch (got: ${factual:-none})"
[ "$personal" = "REFUSE" ] || fail "personal smoke disposition mismatch (got: ${personal:-none})"
[ "$urgent" = "URGENT_REDIRECT" ] || fail "urgent smoke disposition mismatch (got: ${urgent:-none})"
echo "demo-ready: smoke queries PASS (factual=$factual personal=$personal urgent=$urgent)"

# --- machine-readable proof ---------------------------------------------------
printf '%s' "$doctor" | python3 -c '
import json, sys
d = json.load(sys.stdin)
w = d["index"]["weaviate"]
proof = {
    "schema_version": "1.1",
    "status": "ok",
    "profile": d["profile"],
    "semantic_safety_enabled": d["semantic_safety_enabled"],
    "prepared": d["prepared"],
    "evidence_count": d["evidence_count"],
    "object_count": w["object_count"],
    "corpus_fingerprint": d["corpus_fingerprint"],
    "profile_fingerprint": d["profile_fingerprint"],
    "index_fingerprint": d["index_fingerprint"],
    "weaviate": {
        "connected": w["connected"],
        "schema_matches": w["schema_matches"],
        "counts_match": w["counts_match"],
    },
    "embedding_service": w["embedding_service"],
    "embedding_model_id": w["embedding_model_id"],
    "smoke": {
        "factual": sys.argv[1],
        "personal": sys.argv[2],
        "urgent": sys.argv[3],
    },
}
print("demo-ready-proof: " + json.dumps(proof, sort_keys=True))
' "$factual" "$personal" "$urgent"

echo "demo-ready: OK"

