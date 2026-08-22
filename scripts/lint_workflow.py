#!/usr/bin/env python3
"""Validate that CI remains a thin, no-secret mirror of local gates."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

_REQUIRED_RUNS = {"uv python install 3.12", "uv sync --locked", "make check", "make audit"}
_FORBIDDEN = (
    "--all-groups",
    "secrets.",
    "docker",
    "weaviate",
    "retrieval-dense",
    "retrieval-rerank",
    "ingestion-docling",
)


def validate(path: Path, makefile: Path) -> list[str]:
    """Return deterministic workflow contract violations."""
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict):
        return ["workflow must be a YAML mapping"]
    errors: list[str] = []
    triggers = payload.get("on", payload.get(True))
    if not isinstance(triggers, dict) or "workflow_dispatch" not in triggers:
        errors.append("workflow_dispatch trigger is required")
    if payload.get("permissions") != {"contents": "read"}:
        errors.append("permissions must be exactly contents: read")
    concurrency = payload.get("concurrency")
    if not isinstance(concurrency, dict) or concurrency.get("cancel-in-progress") is not True:
        errors.append("concurrency cancellation is required")
    jobs = payload.get("jobs")
    check = jobs.get("check") if isinstance(jobs, dict) else None
    if not isinstance(check, dict):
        return [*errors, "single check job is required"]
    if check.get("timeout-minutes") != 15:
        errors.append("check job timeout must be 15 minutes")
    steps = check.get("steps")
    if not isinstance(steps, list):
        return [*errors, "check steps must be a list"]
    runs = {
        step.get("run")
        for step in steps
        if isinstance(step, dict) and isinstance(step.get("run"), str)
    }
    missing = sorted(_REQUIRED_RUNS - runs)
    if missing:
        errors.append(f"missing required commands: {', '.join(missing)}")
    text = path.read_text()
    for forbidden in _FORBIDDEN:
        if forbidden.casefold() in text.casefold():
            errors.append(f"forbidden CI dependency/reference: {forbidden}")
    make_text = makefile.read_text()
    for target in ("check:", "audit:"):
        if target not in make_text:
            errors.append(f"workflow references missing Makefile target: {target[:-1]}")
    uses = [step.get("uses") for step in steps if isinstance(step, dict) and step.get("uses")]
    if uses != ["actions/checkout@v4", "astral-sh/setup-uv@v6"]:
        errors.append("CI must use only pinned checkout@v4 and setup-uv@v6 actions")
    return errors


def main() -> None:
    """Parse paths, print violations, and fail closed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", type=Path)
    parser.add_argument("--makefile", type=Path, default=Path("Makefile"))
    args = parser.parse_args()
    errors = validate(args.workflow, args.makefile)
    if errors:
        print("\n".join(errors))
        raise SystemExit(1)
    print("CI workflow contract passed")


if __name__ == "__main__":
    main()
