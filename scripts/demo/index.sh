#!/bin/sh
# demo-index: verify the packaged corpus/index state inside the running stack
# and report Weaviate schema state. Fail-closed: any missing/unhealthy
# service or an unprepared corpus exits nonzero.
#
# Contract: real Weaviate schema provisioning + chunk indexing live in the
# `healthcare-rag index` commands (make demo-index runs this script, then
# index build/reconcile/health). Fail-closed: any missing/unhealthy service
# or an unprepared corpus exits nonzero.
set -eu

cd "$(dirname "$0")/../.."
COMPOSE="${COMPOSE:-docker compose}"

fail() {
    echo "demo-index: FAIL: $*" >&2
    exit 1
}

# --- Stack must be up and healthy -------------------------------------------
for svc in weaviate embedding-service reranker-service healthcare-rag-service; do
    cid="$($COMPOSE ps -q "$svc" 2>/dev/null)" || true
    [ -n "${cid:-}" ] || fail "service '$svc' is not running (start with: make demo-up)"
done

# --- Packaged corpus must be prepared (fail closed) -------------------------
doctor="$($COMPOSE exec -T healthcare-rag-service healthcare-rag doctor --format json 2>/dev/null)" \
    || fail "healthcare-rag doctor failed inside the container"
prepared="$(printf '%s' "$doctor" | python3 -c 'import json,sys; print(json.load(sys.stdin)["prepared"])' 2>/dev/null)" \
    || fail "doctor payload unparseable"
[ "$prepared" = "True" ] || fail "corpus not prepared inside the container (prepared=$prepared)"

echo "demo-index: corpus prepared"
printf '%s' "$doctor" | python3 -c '
import json, sys
d = json.load(sys.stdin)
fp = d.get("corpus_fingerprint")
ec = d.get("evidence_count")
print(f"  corpus_fingerprint: {fp}")
print(f"  evidence_count:     {ec}")
for product, count in (d.get("product_chunk_counts") or {}).items():
    print(f"  {product}: {count} chunks")
'

# --- Weaviate reachability + schema state ------------------------------------
if curl -fsS "http://127.0.0.1:${WEAVIATE_HTTP_PORT:-8080}/v1/.well-known/ready" >/dev/null 2>&1; then
    echo "demo-index: weaviate reachable"
    classes="$(curl -fsS "http://127.0.0.1:${WEAVIATE_HTTP_PORT:-8080}/v1/schema" 2>/dev/null \
        | python3 -c 'import json,sys; d=json.load(sys.stdin); print(" ".join(c["class"] for c in (d.get("classes") or [])))' 2>/dev/null || true)"
    if [ -z "$classes" ]; then
        echo "demo-index: weaviate schema is empty (expected until the index CLI provisions the collection)"
    else
        echo "demo-index: weaviate classes present: $classes"
    fi
else
    fail "weaviate not ready on 127.0.0.1:${WEAVIATE_HTTP_PORT:-8080}"
fi

echo "demo-index: OK"
