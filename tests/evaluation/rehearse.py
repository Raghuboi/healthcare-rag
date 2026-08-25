import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "tests" / "evaluation" / "cases" / "demo.yaml"
OUT = REPO / "artifacts" / "rehearsal"
TIMEOUT = 90.0
SCRUB = ("GENERATION_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY", "VIRTUAL_ENV")
SERVE = ["uv", "run", "healthcare-rag", "serve", "--host", "127.0.0.1", "--port"]
ITEMS: list[tuple[str, str, str, str]] = []
LEG_OK: dict[str, bool] = {}
ENVS: dict[str, Any] = {}
PROC: subprocess.Popen[bytes] | None = None


def record(leg: str, label: str, status: str, detail: str = "") -> None:
    ITEMS.append((leg, label, status, detail[:300]))
    LEG_OK[leg] = LEG_OK.get(leg, True) and status == "PASS"


def make_env(mode: str | None) -> dict[str, str] | None:
    if not mode:
        return None
    env = {k: v for k, v in os.environ.items() if k not in SCRUB}
    for key, value in ENVS[mode].items():
        env[key] = os.environ[value[1:]] if str(value).startswith("$") else str(value)
    return env


def http(url: str, data: bytes | None = None) -> tuple[int, Any]:
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            body = resp.read().decode("utf-8")
        return resp.status, json.loads(body or "null")
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8")
        try:
            return error.code, json.loads(body)
        except json.JSONDecodeError:
            return error.code, None
    except urllib.error.URLError:
        return 0, None


def val(cfg: dict[str, Any], value: Any) -> Any:
    return cfg[value] if isinstance(value, str) and value in cfg else value


def run_one(row: list[Any], cfg: dict[str, Any]) -> None:
    global PROC
    leg, label, kind, need, *x = row
    if need and not LEG_OK.get(need):
        record(leg, label, "SKIP", f"prereq {need} not green")
        return
    if kind == "need":
        what, target = x
        good = os.environ.get(target) if what == "env" else (REPO / target).is_file()
        why = f"{target} not set" if what == "env" else f"missing {REPO / target}"
        record(leg, label, "PASS" if good else "SKIP", "" if good else why)
    elif kind == "cmd":
        argv, timeout, mode, *expected = x
        expected_exit = int(expected[0]) if expected else 0
        argv = [val(cfg, item) for item in argv]
        try:
            p = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=REPO,
                env=make_env(mode),
            )
        except subprocess.TimeoutExpired:
            record(leg, label, "FAIL", "timeout")
        else:
            good = p.returncode == expected_exit
            detail = f"command failed rc={p.returncode}" if not good else ""
            record(
                leg,
                label,
                "PASS" if good else "FAIL",
                detail,
            )
    elif kind == "serve":
        if PROC is not None:
            PROC.terminate()
            PROC.wait(timeout=15.0)
        port, mode = x
        PROC = subprocess.Popen(
            [*SERVE, str(val(cfg, port))],
            cwd=REPO,
            env=make_env(mode),
            stdout=None,
            stderr=None,
        )
        record(leg, label, "PASS", "process started; readiness is verified by the next row")
    elif kind == "probe":
        url, path, want = x
        status, body = http(val(cfg, url) + path)
        good = status == 200 and want in json.dumps(body or {})
        record(leg, label, "PASS" if good else "FAIL", "" if good else f"http {status}")
    elif kind == "chat":
        url, model, qid, want, reason, *proof = x
        url, model = val(cfg, url), val(cfg, model)
        case = next(q for q in cfg["queries"] if q["id"] == qid)
        messages = case.get("messages") or [{"role": "user", "content": case["query"]}]
        payload = json.dumps({"model": model, "messages": messages}).encode()
        status, body = http(f"{url.rstrip('/')}/chat/completions", payload)
        got = (body or {}).get("disposition")
        good = got == want and (reason is None or (body or {}).get("reason") == reason)
        sources = (body or {}).get("sources") or []
        if proof and proof[0] == "grounded":
            choices = (body or {}).get("choices") or []
            good = good and bool(choices and choices[0]["message"]["content"] and sources)
        if len(proof) > 1:
            good = good and proof[1] in {source.get("evidence_id") for source in sources}
        detail = f"http {status} got {got!r}/{(body or {}).get('reason')!r}"
        record(leg, label, "PASS" if good else "FAIL", "" if good else detail)


def main() -> int:
    smoke = "--smoke" in sys.argv
    if "--baseline-url" in sys.argv:
        os.environ["BASELINE_URL"] = sys.argv[sys.argv.index("--baseline-url") + 1]
    cfg = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))["rehearsal"]
    cfg["baseline_url"] = os.environ.get("BASELINE_URL") or cfg["baseline_url"]
    global ENVS
    ENVS = cfg["envs"]
    started = time.monotonic()
    try:
        for row in cfg["rows"]:
            if not smoke or row[0] == "static/package":
                run_one(row, cfg)
    finally:
        if PROC is not None:
            PROC.terminate()
            PROC.wait(timeout=15.0)
        if not smoke:
            restored = subprocess.run(
                ["docker", "compose", "start", "weaviate", "reranker-service"],
                cwd=REPO,
                env=make_env("compose"),
            )
            record(
                "restore",
                "required services started",
                "PASS" if restored.returncode == 0 else "FAIL",
            )
    elapsed = time.monotonic() - started
    if elapsed > 300.0:
        record("budget", "under five minutes", "FAIL", f"elapsed {elapsed:.1f}s")
    passed = sum(1 for _, _, s, _ in ITEMS if s == "PASS")
    failed = sum(1 for _, _, s, _ in ITEMS if s == "FAIL")
    skipped = sum(1 for _, _, s, _ in ITEMS if s == "SKIP")
    print(f"=== rehearsal: PASS={passed} FAIL={failed} SKIP={skipped} ({elapsed:.1f}s) ===")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"rehearsal-{time.strftime('%Y%m%d-%H%M%S')}.json"
    payload = {
        "schema_version": 1,
        "smoke": smoke,
        "pass": passed,
        "fail": failed,
        "skip": skipped,
        "exit_code": 0 if passed > 0 and failed == 0 and skipped == 0 else 1,
        "elapsed_seconds": round(elapsed, 1),
        "within_budget": elapsed <= 300.0,
        "items": [
            {"leg": leg, "label": label, "status": status, "detail": detail}
            for leg, label, status, detail in ITEMS
        ],
    }
    path.write_text(json.dumps(payload, indent=2))
    print(f"evidence: {path}")
    return 0 if passed > 0 and failed == 0 and skipped == 0 else 1


if __name__ == "__main__":
    sys.exit(main() if "--help" not in sys.argv else print(__doc__) or 0)
