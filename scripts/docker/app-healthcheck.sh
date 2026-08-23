#!/bin/sh
# Fail-closed readiness probe for the healthcare-rag container.
#
# `healthcare-rag doctor` exits 0 even when the corpus is missing or stale, so
# this probe gates on the JSON payload instead of the exit code: the packaged
# corpus must report prepared=true. Never prints corpus content.
set -eu

out="$(healthcare-rag doctor --format json 2>/dev/null)" || exit 1
printf '%s\n' "$out" | grep -q '"prepared": true'
