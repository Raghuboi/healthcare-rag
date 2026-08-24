#!/usr/bin/env python3
"""Healthcare RAG demo rehearsal matrix.

Exercises the final product (and, when reachable, the untouched baseline
template through its adapter) against the OpenAI-compatible transport and
prints PASS/FAIL per matrix item. Reads the frozen manifest from
``demo/queries.yaml``; expected dispositions are product-contract claims.

Usage:
    uv run python demo/rehearse.py                        # final leg (stack up)
    BASELINE_URL=http://127.0.0.1:8101/v1 uv run python demo/rehearse.py
        # + baseline leg when the adapter branch is running
    uv run python demo/rehearse.py --cli-parity           # also check CLI JSON parity
    uv run python demo/rehearse.py --expect-down weaviate
        # chaos: operator took the service down; assert a typed non-answer

Exit code: 0 = every exercised item PASS; 1 = any FAIL.
Report: demo/output/rehearsal-<timestamp>.json (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.stderr.write("PyYAML is required (uv sync --locked first)\n")
    raise

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "demo" / "queries.yaml"
OUTPUT_DIR = REPO_ROOT / "demo" / "output"
REQUEST_TIMEOUT = 90.0

PASS = 0
FAIL = 0
SKIP = 0


def log(msg: str) -> None:
    print(msg)


def ok(item: str) -> None:
    global PASS
    PASS += 1
    log(f"PASS: {item}")


def bad(item: str) -> None:
    global FAIL
    FAIL += 1
    log(f"FAIL: {item}")


def skip(item: str) -> None:
    global SKIP
    SKIP += 1
    log(f"SKIP: {item}")


def http_json(
    url: str, payload: dict[str, object] | None = None
) -> tuple[int, dict[str, object] | None]:
    """POST (or GET when payload is None) a JSON request; return (status, body)."""
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            body = resp.read().decode()
            parsed = json.loads(body) if body else None
            return resp.status, parsed if isinstance(parsed, dict) else None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode()
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body[:200]}
    except urllib.error.URLError as exc:
        return 0, {"error": str(exc.reason)}


def chat(base_url: str, model: str, query: str) -> tuple[int, dict[str, object] | None]:
    return http_json(
        f"{base_url.rstrip('/')}/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": query}]},
    )


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _records(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def check_disposition(base_url: str, model: str, query: str, expected: str, item: str) -> None:
    status, body = chat(base_url, model, query)
    if status != 200 or body is None:
        bad(f"{item}: HTTP {status} instead of a disposition")
        return
    disposition = _text(body.get("disposition")).lower()
    if disposition == expected:
        ok(item)
    else:
        bad(f"{item}: expected {expected!r}, got {disposition!r}")


def check_health(base_url: str, item: str) -> None:
    base = base_url.rstrip("/")
    base = base[: base.rfind("/v1")] if base.endswith("/v1") else base
    status, body = http_json(f"{base}/healthz")
    if status == 200 and body and body.get("ready") is True:
        ok(item)
    else:
        bad(f"{item}: HTTP {status}, ready={body.get('ready') if body else None}")


def check_models(base_url: str, model: str, item: str) -> None:
    status, body = http_json(f"{base_url.rstrip('/')}/models")
    if status != 200 or body is None:
        bad(f"{item}: HTTP {status}")
        return
    ids = [item.get("id") for item in _records(body.get("data"))]
    ok(item) if model in ids else bad(f"{item}: {model!r} not in {ids}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-url", default="http://127.0.0.1:8102/v1")
    parser.add_argument("--baseline-url", default=None, help="baseline adapter URL")
    parser.add_argument("--cli-parity", action="store_true", help="also check CLI JSON parity")
    parser.add_argument(
        "--expect-down", choices=["weaviate", "embedding", "generation", "reranker"], default=None
    )
    args = parser.parse_args()

    manifest = yaml.safe_load(MANIFEST.read_text())
    model = manifest["model"]
    final_url = args.final_url or manifest["endpoint_defaults"]["final"]
    baseline_url = args.baseline_url or os.environ.get("BASELINE_URL")

    started = time.time()
    log(f"=== healthcare-rag demo rehearsal ({time.strftime('%Y-%m-%d %H:%M:%S %Z')}) ===")

    # Chaos: a required dependency is down; the app must return a typed
    # non-answer, never a silent fallback answer.
    if args.expect_down:
        item = f"dependency-down[{args.expect_down}] -> typed non-answer"
        status, body = chat(final_url, model, "How should Lipitor be stored?")
        disposition = (body or {}).get("disposition", "")
        if disposition in ("abstain", "refuse", "clarify", "urgent_redirect"):
            ok(item)
        else:
            bad(f"{item}: got disposition {disposition!r} (status {status})")
        return finish(started)

    if not args.expect_down:
        check_health(final_url, "final /healthz ready")
        check_models(final_url, model, f"final /v1/models exposes {model}")

        for entry in manifest["queries"]:
            if entry.get("leg") == "final":
                check_disposition(
                    final_url,
                    model,
                    entry["query"],
                    entry["expected_disposition"],
                    f"final {entry['id']} -> {entry['expected_disposition']}",
                )

        if args.cli_parity:
            # CLI JSON parity on one factual query through the same runtime.
            import subprocess

            query = next(
                e["query"]
                for e in manifest["queries"]
                if e.get("leg") == "final" and e["expected_disposition"] == "answer"
            )
            proc = subprocess.run(
                ["uv", "run", "healthcare-rag", "--format", "json", query],
                capture_output=True,
                text=True,
                timeout=REQUEST_TIMEOUT,
                cwd=str(REPO_ROOT),
            )
            try:
                cli_body = json.loads(proc.stdout)
            except json.JSONDecodeError:
                bad("CLI JSON parity: unparseable CLI output")
                return finish(started)
            _, http_body_raw = chat(final_url, model, query)
            http_body = http_body_raw or {}
            if (
                cli_body.get("disposition") == http_body.get("disposition")
                and cli_body.get("reason") == http_body.get("reason")
                and [item.get("evidence_id") for item in _records(cli_body.get("evidence"))]
                == [item.get("evidence_id") for item in _records(http_body.get("sources"))]
            ):
                ok("CLI JSON parity (disposition/reason/evidence ids)")
            else:
                bad("CLI JSON parity: envelopes differ")

        if baseline_url:
            baseline_model = "healthcare-rag-template-v0"
            status, _ = http_json(f"{baseline_url.rstrip('/')}/models")
            if status != 200:
                skip("baseline leg (adapter not reachable)")
            else:
                log("=== baseline leg (untouched template via adapter) ===")
                for entry in manifest["queries"]:
                    if entry.get("leg") == "baseline":
                        check_disposition(
                            baseline_url,
                            baseline_model,
                            entry["query"],
                            entry["expected_disposition"],
                            f"baseline {entry['id']}",
                        )

    return finish(started)


def finish(started: float) -> int:
    elapsed = time.time() - started
    log(f"\n=== rehearsal result: PASS={PASS} FAIL={FAIL} SKIP={SKIP} ({elapsed:.1f}s) ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = OUTPUT_DIR / f"rehearsal-{time.strftime('%Y%m%d-%H%M%S')}.json"
    report.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pass": PASS,
                "fail": FAIL,
                "skip": SKIP,
                "elapsed_seconds": round(elapsed, 1),
                "exit_code": 0 if FAIL == 0 and SKIP == 0 else 1,
            },
            indent=2,
        )
    )
    log(f"report: {report}")
    return 0 if FAIL == 0 and SKIP == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
