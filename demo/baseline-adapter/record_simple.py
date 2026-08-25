"""Capture a REAL answer from the UNTOUCHED baseline through the provider bridge.

This recorder drives the baseline's own ``MedicalRAG.process_query_simple``
(``healthcare_rag/pipeline/medical_rag.py``, frozen at ``08b987b``) end to
end: Weaviate hybrid retrieval (QueryRouter -> text2vec-openai vectorizer ->
adapter bridge -> local TEI embeddings), retrieval evaluation, plain answer
generation, structuring + citation validation (gpt-4o stage), and follow-up
question generation — every baseline model stage, through the adapter bridge.

Provider substitution (explicitly disclosed in the evidence sidecar):
* the baseline's hardcoded ``gpt-4o-mini``/``gpt-4o`` chat model names are
  served by the adapter bridge from DeepSeek ``deepseek-v4-flash``;
* the baseline's ``text2vec-openai`` embeddings are served by the adapter
  bridge from the local TEI service (Qwen3-Embedding-0.6B, 1024 dims).

Nothing is fabricated: the answer is whatever the genuinely running baseline
pipeline produced. The recorder writes:

* a typed capture file (the SHARED schema in ``capture.py`` — the same schema
  ``app.py --replay`` loads), and
* a git-ignored evidence sidecar with query, retrieved passages + scores
  (ranked), final answer, timestamp, and the provider substitution labels.

Usage (bridge running, template env ready, BRIDGE_AUTH_TOKEN exported)::

    BRIDGE_AUTH_TOKEN=$BRIDGE_AUTH_TOKEN python demo/baseline-adapter/record_simple.py \\
        --out artifacts/baseline-evidence/capture-real.json \\
        --evidence-out artifacts/baseline-evidence/record-simple-<ts>.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

# The template package lives at the repository root; when this file is run as
# a script sys.path[0] is this directory, so put the repo root on the path.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_ADAPTER_DIR = Path(__file__).resolve().parent
if str(_ADAPTER_DIR) not in sys.path:
    sys.path.insert(0, str(_ADAPTER_DIR))

from secrets_helper import apply_bridge_env  # noqa: E402
from capture import new_capture_file, save_capture_file, utc_now  # noqa: E402

BASELINE_REVISION = "08b987b6c4c0e9d40b4cc48786ab8ebb72162f85"

#: The frozen factual query the final rehearsal's baseline leg uses
#: (manifest entry baseline-comparison-factual).
FROZEN_QUERY = "Does atorvastatin affect coenzyme Q10 levels?"

#: Explicit provider/model substitution labels (transport disclosure).
SUBSTITUTION = {
    "requested_llm_models": ["gpt-4o-mini", "gpt-4o"],
    "actual_llm_model": "deepseek-v4-flash",
    "llm_provider": "DeepSeek API (via demo/baseline-adapter/bridge.py)",
    "requested_embedding": "text2vec-openai (Weaviate module, model name passthrough)",
    "actual_embedding": "Qwen/Qwen3-Embedding-0.6B (local TEI, 1024 dims, normalized)",
    "note": (
        "The baseline's own code and prompts run UNCHANGED; only the transport "
        "is adapted: OPENAI_BASE_URL points at the adapter bridge, which proxies "
        "chat to DeepSeek deepseek-v4-flash and embeddings to local TEI. "
        "This is not a final-product claim — it is the untouched baseline pipeline "
        "with provider adapters, explicitly disclosed."
    ),
}

_SNIPPET_CHARS = 500


def _retrieval_evidence(router: Any) -> list[dict[str, Any]]:
    """Best-effort extraction of retrieved passages + scores per source.

    The recorder wraps ``router.route_query_async`` (adapter-process runtime
    wrapper, zero baseline edits) to capture the QueryResultList the baseline
    produced; this renders it into the evidence sidecar. Read-only.
    """
    if router is None:
        return []
    captured = getattr(router, "_captured_results", None)
    if not captured:
        return []
    evidence: list[dict[str, Any]] = []
    for result in captured.results:
        docs = list(getattr(result, "docs", None) or [])
        ranked = sorted(
            (
                {
                    "doc_id": doc.doc_id,
                    "source": getattr(doc, "source_name", None),
                    "page_numbers": list(doc.page_numbers or []),
                    "score": doc.score,
                    "snippet": (doc.content or "")[:_SNIPPET_CHARS],
                }
                for doc in docs
            ),
            key=lambda d: d["score"],
            reverse=True,
        )
        evidence.append(
            {
                "source": getattr(result, "source", None),
                "query": getattr(result, "query", None),
                "docs_ranked_by_score": ranked,
            }
        )
    return evidence


def _run(query: str, user_id: str) -> tuple[str, list[dict[str, Any]], Any]:
    """Run the baseline's own process_query_simple, capturing retrieval."""

    async def _main() -> tuple[str, list[dict[str, Any]], Any]:
        from healthcare_rag.config import setup_medical_rag

        rag = await setup_medical_rag()
        original_route = rag.router.route_query_async

        async def _wrapped(user_query: str):
            result = await original_route(user_query)
            rag.router._captured_results = result  # transparent evidence capture
            return result

        rag.router.route_query_async = _wrapped  # adapter-process runtime wrapper
        answer, _follow_ups = await rag.process_query_simple(
            user_id=user_id, user_query=query, use_history=False
        )
        return (answer or ""), _retrieval_evidence(rag.router), rag

    return asyncio.run(_main())


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--query", default=FROZEN_QUERY)
    parser.add_argument("--user-id", default="hermes-demo-baseline")
    parser.add_argument("--out", type=Path, default=Path("artifacts/baseline-evidence/capture-real.json"))
    parser.add_argument(
        "--evidence-out",
        type=Path,
        default=Path("artifacts/baseline-evidence") / f"record-simple-{int(time.time())}.json",
    )
    args = parser.parse_args()

    # Process-only env: OPENAI_API_KEY = the bridge bearer token (BRIDGE_AUTH_TOKEN),
    # OPENAI_BASE_URL = the bridge. The bridge's own DeepSeek key comes from --load-key.
    apply_bridge_env()
    import os
    print(f"OPENAI_BASE_URL={os.environ.get('OPENAI_BASE_URL')} "
          f"OPENAI_API_KEY={'set (length %d)' % len(os.environ.get('OPENAI_API_KEY', ''))}",
          file=sys.stderr)

    try:
        import healthcare_rag  # noqa: F401
    except Exception as exc:
        print(f"ERROR: baseline template not importable here ({exc}).", file=sys.stderr)
        return 1

    print(f"capturing (process_query_simple): {args.query}", file=sys.stderr)
    try:
        content, retrieval, _rag = _run(args.query, args.user_id)
    except Exception as exc:
        print(f"ERROR: baseline answer path failed ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 1
    if not content.strip():
        print("ERROR: baseline returned an empty answer", file=sys.stderr)
        return 1

    now = utc_now()
    capture = new_capture_file(BASELINE_REVISION, [args.query])
    entry = capture.queries[0]
    entry.content = content
    entry.captured = True
    entry.captured_at = now
    capture.metadata.captured_at = now
    save_capture_file(args.out, capture)

    evidence = {
        "schema": "healthcare-rag-baseline-evidence/1",
        "baseline_revision": BASELINE_REVISION,
        "captured_at": now,
        "substitution": SUBSTITUTION,
        "queries": [
            {
                "query": args.query,
                "answer": content,
                "retrieved": retrieval,
                "timestamp": now,
            }
        ],
    }
    args.evidence_out.parent.mkdir(parents=True, exist_ok=True)
    args.evidence_out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {args.out} (1 capture)", file=sys.stderr)
    print(f"wrote evidence {args.evidence_out}", file=sys.stderr)
    print(f"answer[:200]={content[:200]!r}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
