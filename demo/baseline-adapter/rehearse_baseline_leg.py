"""Run the FINAL rehearsal harness's baseline leg against a live adapter.

This is the exact code path the final-side harness
(``<healthcare-rag>/demo/rehearse.py``) executes for its baseline leg:
``GET /v1/models`` on the baseline URL (unreachable -> SKIP), then
``check_disposition`` for every manifest entry with ``leg: baseline``
(``baseline-comparison-factual``, expected disposition ``answer``).

The harness module is IMPORTED read-only from the final worktree (never
modified); its own ``ok``/``bad``/``skip`` counters produce the result. This
driver only replaces the harness's ``main()`` orchestration so the baseline
leg can be exercised without requiring the final product transport (whose
index/stack is the parent's domain).

Usage (shim running in replay mode on 8101)::

    python demo/baseline-adapter/rehearse_baseline_leg.py \
        --harness /home/raghuboi/Desktop/projects/healthcare-rag/demo/rehearse.py \
        --baseline-url http://127.0.0.1:8101/v1
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def load_harness(path: Path):
    """Import the final-side harness module (read-only) from its file path."""
    spec = importlib.util.spec_from_file_location("final_rehearse", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load harness from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["final_rehearse"] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--harness",
        type=Path,
        default=Path("/home/raghuboi/Desktop/projects/healthcare-rag/demo/rehearse.py"),
        help="path to the final-side demo/rehearse.py",
    )
    parser.add_argument("--baseline-url", default="http://127.0.0.1:8101/v1")
    args = parser.parse_args()

    rh = load_harness(args.harness)
    manifest = rh.yaml.safe_load(rh.MANIFEST.read_text())

    baseline_url = args.baseline_url
    baseline_model = "healthcare-rag-template-v0"
    status, _ = rh.http_json(f"{baseline_url.rstrip('/')}/models")
    if status != 200:
        rh.skip("baseline leg (adapter not reachable)")
    else:
        rh.log("=== baseline leg (untouched template via adapter) ===")
        for entry in manifest["queries"]:
            if entry.get("leg") == "baseline":
                rh.check_disposition(
                    baseline_url,
                    baseline_model,
                    entry["query"],
                    entry["expected_disposition"],
                    f"baseline {entry['id']}",
                )

    rh.log(f"\n=== rehearsal result: PASS={rh.PASS} FAIL={rh.FAIL} SKIP={rh.SKIP} ===")
    return 0 if rh.FAIL == 0 and rh.SKIP == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
