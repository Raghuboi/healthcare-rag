#!/bin/sh
# Fail-closed readiness probe for the healthcare-rag container.
#
# `healthcare-rag doctor` exits 0 even when the corpus is missing or stale,
# so this probe gates on the JSON payload instead of the exit code. For the
# semantic product profile (weaviate-hybrid-v1, the Settings
# default), readiness.ready is true only when the corpus is prepared AND the
# live semantic stack is healthy — Weaviate connected, collection schema
# matches the canonical schema, object count == corpus manifest count, and
# the embedding service identity matches its pin (see
# src/healthcare_rag/cli/health.py). The learned reranker is not part of the
# shipped stack and is never probed here. The probe never prints corpus
# content.
set -eu

out="$(healthcare-rag doctor --format json 2>/dev/null)" || exit 1
printf '%s\n' "$out" | python3 -c '
import json, sys
payload = json.load(sys.stdin)
readiness = payload.get("readiness", {})
ready = readiness.get("ready") is True and payload.get("profile") == "weaviate-hybrid-v1"
sys.exit(0 if ready else 1)
'
