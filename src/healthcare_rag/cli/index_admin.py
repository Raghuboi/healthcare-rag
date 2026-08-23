"""Explicit local retrieval-index administration and diagnostics commands.

Every command is a read-only diagnostic over the packaged corpus and the
runtime's Settings — never the network. The active retrieval profile is
reported from Settings (see :mod:`healthcare_rag.cli.health`), so a future
default-profile change is reflected automatically and no profile label is
ever hardcoded here. Invalid Settings fail closed with a content-free
error; unexpected defects are reported generically without stack traces.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from healthcare_rag.application.errors import CorpusUnavailable
from healthcare_rag.cli.health import (
    HealthPayload,
    build_health_payload,
    build_smoke_payload,
)
from healthcare_rag.settings import Settings

logger = logging.getLogger("healthcare_rag.cli")


def doctor_payload() -> dict[str, object]:
    """Serialize the settings-driven health payload for the local runtime.

    Reports presence, chunk counts per product, corpus/index fingerprints,
    the active profile (from Settings), and per-stage readiness. Missing,
    stale, or malformed local state fails closed with ``prepared`` false;
    the payload never carries raw corpus content or queries.
    """
    return build_health_payload(Settings()).model_dump(mode="json")


def _emit_json(payload: object) -> None:
    """Print any diagnostic payload as sorted, indented JSON."""
    print(json.dumps(payload, indent=2, sort_keys=True))


def _render_doctor(payload: HealthPayload) -> str:
    """Content-free human rendering of the health payload."""
    chunks = ", ".join(
        f"{product}={count}" for product, count in sorted(payload.product_chunk_counts.items())
    )
    lines = [
        f"profile: {payload.profile} (fingerprint {payload.profile_fingerprint}, "
        f"query planning={payload.profile_query_planning_mode})",
        f"corpus: prepared={payload.prepared} present={payload.corpus_present} "
        f"fingerprint={payload.corpus_fingerprint} evidence={payload.evidence_count}"
        + (f" ({chunks})" if chunks else ""),
        f"index: {payload.index.backend} {payload.index.status} ({payload.index.weaviate.note})",
        f"model: {payload.model.kind} {payload.model.status}",
        f"service: {payload.service.name} {payload.service.application_version} "
        f"envelope={payload.service.envelope_schema_version} {payload.service.status}",
        f"readiness: ready={payload.readiness.ready} "
        f"(corpus={payload.readiness.checks.corpus} index={payload.readiness.checks.index} "
        f"model={payload.readiness.checks.model})",
    ]
    return "\n".join(lines)


def _render_index_status(payload: HealthPayload) -> str:
    """Content-free human rendering focused on the index stage."""
    chunks = ", ".join(
        f"{product}={count}" for product, count in sorted(payload.product_chunk_counts.items())
    )
    lines = [
        f"index: {payload.index.backend} {payload.index.status}",
        f"corpus_fingerprint: {payload.corpus_fingerprint}",
        f"index_fingerprint: {payload.index_fingerprint}",
        f"evidence_count: {payload.evidence_count}" + (f" ({chunks})" if chunks else ""),
        f"weaviate: {payload.index.weaviate.note}",
    ]
    return "\n".join(lines)


def _render_reconcile(payload: HealthPayload) -> str:
    """Fail-closed reconcile verdict; exit code carries the result."""
    if payload.prepared:
        return f"index reconcile: OK (corpus prepared, fingerprint {payload.corpus_fingerprint})"
    return "index reconcile: FAIL (corpus not prepared; repair per docs/operations.md)"


def _render_smoke(payload: dict[str, object]) -> str:
    """Content-free smoke result: disposition, reason, timing."""
    return (
        f"service smoke: {payload['status']} disposition={payload['disposition']} "
        f"reason={payload['reason']} elapsed_ms={payload['elapsed_ms']}"
    )


def _run_doctor(args: argparse.Namespace) -> int:
    """Run the doctor command; exits 0 even when unprepared (payload gates)."""
    payload = build_health_payload(Settings())
    if args.format == "json":
        _emit_json(payload.model_dump(mode="json"))
    else:
        print(_render_doctor(payload))
    return 0


def _run_index_status(args: argparse.Namespace) -> int:
    """Report the local index state; same versioned payload as doctor."""
    payload = build_health_payload(Settings())
    if args.format == "json":
        _emit_json(payload.model_dump(mode="json"))
    else:
        print(_render_index_status(payload))
    return 0


def _run_index_reconcile(args: argparse.Namespace) -> int:
    """Verify the packaged index; exits 1 (fail closed) when unprepared."""
    payload = build_health_payload(Settings())
    if args.format == "json":
        _emit_json(payload.model_dump(mode="json"))
    else:
        print(_render_reconcile(payload))
    return 0 if payload.prepared else 1


def _run_service_smoke(args: argparse.Namespace) -> int:
    """Run the content-free end-to-end probe through the real runtime."""
    payload = build_smoke_payload(Settings()).model_dump(mode="json")
    if args.format == "json":
        _emit_json(payload)
    else:
        print(_render_smoke(payload))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the read-only diagnostics command parser."""
    parser = argparse.ArgumentParser(prog="healthcare-rag")
    subparsers = parser.add_subparsers(dest="command", required=True)
    doctor = subparsers.add_parser(
        "doctor", help="inspect runtime health: profile, corpus, index, model, service"
    )
    doctor.add_argument("--format", choices=("json", "text"), default="text")
    index = subparsers.add_parser("index", help="local index diagnostics")
    index_sub = index.add_subparsers(dest="index_command", required=True)
    status = index_sub.add_parser(
        "status", help="report local index state (same versioned payload as doctor)"
    )
    status.add_argument("--format", choices=("json", "text"), default="text")
    reconcile = index_sub.add_parser(
        "reconcile", help="fail-closed verify: exit 0 only when the packaged index is prepared"
    )
    reconcile.add_argument("--format", choices=("json", "text"), default="text")
    service = subparsers.add_parser("service", help="service diagnostics")
    service_sub = service.add_subparsers(dest="service_command", required=True)
    smoke = service_sub.add_parser(
        "smoke", help="content-free end-to-end probe through the real runtime"
    )
    smoke.add_argument("--format", choices=("json", "text"), default="text")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch read-only diagnostics without implicit model preparation.

    Invalid configuration (for example a retrieval profile with no adapter)
    fails closed with a content-free error and exit code 2; unexpected
    defects are logged by type only and reported generically.
    """
    args = build_parser().parse_args(argv)
    try:
        if args.command == "doctor":
            return _run_doctor(args)
        if args.command == "index":
            if args.index_command == "status":
                return _run_index_status(args)
            if args.index_command == "reconcile":
                return _run_index_reconcile(args)
            return 2
        if args.command == "service":
            if args.service_command == "smoke":
                return _run_service_smoke(args)
            return 2
        return 2
    except ValidationError as error:
        # Settings construction failed (e.g. a vocabulary profile with no
        # adapter). Print only the clean per-field message: never the
        # multi-line validation dump, input values, or a traceback.
        details = error.errors()
        message = str(details[0]["msg"]) if details else "invalid configuration"
        print(f"error: {message.removeprefix('Value error, ')}", file=sys.stderr)
        return 2
    except (OSError, ValueError, CorpusUnavailable) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except Exception as error:
        # Process boundary: unexpected defects never reach the user. Log only
        # the exception type; emit one generic message and exit non-zero.
        logger.error("unexpected_failure error_type=%s", type(error).__name__)
        print(
            "error: unexpected technical failure; no diagnostic output was produced.",
            file=sys.stderr,
        )
        return 2
