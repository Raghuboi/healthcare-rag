"""Public CLI adapter that renders only final policy-checked responses.

The reviewer surface is six host-Python commands:

- ``healthcare-rag ask "<query>"`` — one-shot ask (bare ``healthcare-rag
  "<query>"`` and the no-argument REPL remain as the backward-compatible
  entry; ``ask`` with no query also starts the REPL);
- ``healthcare-rag doctor [--format json]`` — diagnostics (profile, corpus,
  index, model, service; the versioned payload from
  :mod:`healthcare_rag.cli.health`);
- ``healthcare-rag index [--reset]`` — the one-command Weaviate index
  (load / create-or-reconcile / embed-if-capable / upsert-prune /
  count+identity verify; see :mod:`healthcare_rag.cli.index_command`);
- ``healthcare-rag serve [--host H] [--port P]`` — the OpenAI-compatible
  HTTP transport;
- ``healthcare-rag eval ...`` — deterministic evaluation commands;
- ``healthcare-rag models`` — content-free endpoint and model status.

A stable machine format (``--format json``) serializes every final outcome
through :func:`healthcare_rag.domain.outcome_envelope.serialize_outcome`;
the text format remains the default and is byte-for-byte unchanged.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import uuid
from typing import assert_never

from pydantic import ValidationError

from healthcare_rag.application.errors import CorpusUnavailable
from healthcare_rag.bootstrap import ApplicationRuntime
from healthcare_rag.cli.health import (
    HealthPayload,
    build_health_payload,
    health_exit_code,
    render_human,
)
from healthcare_rag.domain.outcome_envelope import serialize_outcome
from healthcare_rag.domain.outcomes import (
    Abstained,
    Answered,
    AssistantOutcome,
    ClarificationRequired,
    Refused,
    UrgentRedirect,
)
from healthcare_rag.domain.requests import UserRequest
from healthcare_rag.retrieval.capabilities import CapabilityResolutionError
from healthcare_rag.settings import Settings

logger = logging.getLogger("healthcare_rag.cli")

#: The public subcommand vocabulary; anything else is a legacy bare query.
_PUBLIC_COMMANDS = ("ask", "doctor", "index", "serve", "eval", "models")


def _render(response: AssistantOutcome) -> str:
    """Render any final outcome; a new outcome variant fails type checking here."""
    header = f"{response.disposition.value.upper()} [{response.reason.value}]"
    match response:
        case Answered():
            lines = [header, response.message]
            if response.evidence:
                lines.append("\nSources:")
                for item in response.evidence:
                    pages = ",".join(map(str, item.page_numbers)) or "unknown"
                    lines.append(
                        f"- {item.product.value} revision={item.source_revision} "
                        f"pages={pages} evidence={item.evidence_id}"
                    )
            return "\n".join(lines)
        case ClarificationRequired() | Abstained() | Refused() | UrgentRedirect():
            return f"{header}\n{response.message}"
        case _:
            assert_never(response)


async def _run_query(query: str, settings: Settings) -> AssistantOutcome:
    """Run one query inside a deterministic runtime lifecycle."""
    async with ApplicationRuntime(settings) as runtime:
        return await runtime.service.answer(
            UserRequest(query=query, correlation_id=f"cli-{uuid.uuid4().hex[:12]}")
        )


async def _interactive(settings: Settings, output_format: str = "text") -> None:
    """Serve the local prompt loop until EOF or an explicit quit command."""
    async with ApplicationRuntime(settings) as runtime:
        print("Monograph information assistant. Type 'quit' to exit.")
        print(
            "Supported sources: Lipitor, metformin, and Luxturna. "
            "No diagnosis or personalized advice."
        )
        while True:
            try:
                query = input("\n> ").strip()
            except EOFError:
                return
            if query.casefold() in {"quit", "exit", "q"}:
                return
            if not query:
                continue
            response = await runtime.service.answer(
                UserRequest(query=query, correlation_id=f"cli-{uuid.uuid4().hex[:12]}")
            )
            print(_emit(response, output_format))


def _emit(response: AssistantOutcome, output_format: str) -> str:
    """Render one final outcome in the requested format; exhaustive match."""
    if output_format == "json":
        return json.dumps(serialize_outcome(response).model_dump(mode="json"), sort_keys=True)
    return _render(response)


def _parser(prog: str = "healthcare-rag") -> argparse.ArgumentParser:
    """Build the query parser shared by the legacy entry and the ``ask`` command."""
    epilog = None
    if prog == "healthcare-rag":
        epilog = (
            "commands:\n"
            "  ask      query the monographs\n"
            "  doctor   show content-free readiness and fallbacks\n"
            "  index    build or verify the Weaviate index\n"
            "  serve    run the loopback OpenAI-compatible API\n"
            "  eval     run deterministic evaluations\n"
            "  models   inspect or prepare required models"
        )
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Fail-closed monograph information assistant",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("query", nargs="?", help="Run one question and exit")

    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format: human text (default) or the stable versioned JSON envelope",
    )
    return parser


def _execute(query: str | None, settings: Settings, output_format: str) -> None:
    """Run one query or the interactive loop; process-boundary errors exit nonzero."""
    try:
        if query:
            print(_emit(asyncio.run(_run_query(query, settings)), output_format))
        else:
            asyncio.run(_interactive(settings, output_format))
    except (OSError, ValueError, CapabilityResolutionError) as error:
        raise SystemExit(f"Configuration error: {error}") from error
    except Exception as error:
        # Process boundary: unexpected defects never reach the user. Log only
        # the exception type and content-free metadata; emit one generic
        # technical-failure message and exit non-zero.
        logger.error("unexpected_failure error_type=%s", type(error).__name__)
        raise SystemExit(
            "A technical failure prevented answering; no response was produced."
        ) from error
    except KeyboardInterrupt as error:
        raise SystemExit(130) from error


def _ask(rest: list[str]) -> None:
    """Run the explicit ``ask`` command: one query, or the REPL with no query."""
    args = _parser(prog="healthcare-rag ask").parse_args(rest)
    logging.basicConfig(level=logging.WARNING)
    settings = Settings()
    _execute(args.query, settings, args.format)


def _render_doctor(payload: HealthPayload) -> str:
    """Content-free human rendering of the health payload (metadata only)."""
    return render_human(payload)


def _run_doctor(rest: list[str]) -> None:
    """Run the doctor diagnostics command; exits 0 even when unprepared."""
    parser = argparse.ArgumentParser(prog="healthcare-rag doctor")
    parser.add_argument("--format", choices=("json", "text"), default="text")
    args = parser.parse_args(rest)
    try:
        payload = build_health_payload(Settings())
    except ValidationError as error:
        # Settings construction failed; print only the clean per-field message,
        # never the multi-line validation dump, input values, or a traceback.
        details = error.errors()
        message = str(details[0]["msg"]) if details else "invalid configuration"
        print(f"error: {message.removeprefix('Value error, ')}", file=sys.stderr)
        raise SystemExit(2) from error
    except (OSError, ValueError, CorpusUnavailable) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    except Exception as error:
        logger.error("unexpected_failure error_type=%s", type(error).__name__)
        print(
            "error: unexpected technical failure; no diagnostic output was produced.",
            file=sys.stderr,
        )
        raise SystemExit(2) from error
    if args.format == "json":
        print(json.dumps(payload.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        print(_render_doctor(payload))
    raise SystemExit(health_exit_code(payload))


def _run_models(rest: list[str]) -> None:
    """Report model and endpoint status without secrets."""
    parser = argparse.ArgumentParser(prog="healthcare-rag models")
    parser.add_argument("action", choices=("status", "prepare"), nargs="?", default="status")
    parser.add_argument("--format", choices=("json", "text"), default="text")
    args = parser.parse_args(rest)
    if args.action == "prepare":
        from healthcare_rag.adapters.retrieval.flashrank import FlashRankReranker

        settings = Settings()
        try:
            FlashRankReranker(
                model_name=settings.flashrank_model,
                cache_dir=settings.flashrank_cache_dir,
            ).prepare()
        except Exception as error:
            logger.error("model_prepare_failed error_type=%s", type(error).__name__)
            print("error: local reranker preparation failed", file=sys.stderr)
            raise SystemExit(1) from error
        print(f"prepared: {settings.flashrank_model}")
        raise SystemExit(0)
    payload = build_health_payload(Settings())
    models = {
        name: check.model_dump(mode="json")
        for name, check in payload.checks.items()
        if name in {"embedding", "reranker", "generation"}
    }
    if args.format == "json":
        print(json.dumps(models, indent=2, sort_keys=True))
    else:
        for name, status in models.items():
            print(f"{name}: {status['status']} ({status['detail']})")
    raise SystemExit(0)


def _run_eval(rest: list[str]) -> None:
    """Delegate to the deterministic evaluation CLI."""
    import importlib

    eval_cli = importlib.import_module("evals.cli")
    raise SystemExit(eval_cli.main(rest))


def _dispatch_public(command: str, rest: list[str]) -> None:
    """Route one public subcommand; every branch terminates the process."""
    if command == "doctor":
        _run_doctor(rest)
        return
    if command == "index":
        from healthcare_rag.cli.index_command import main as index_command_main

        raise SystemExit(index_command_main(rest))
    if command == "serve":
        from healthcare_rag.cli.http import main as http_main

        http_main(rest)
        return
    if command == "eval":
        _run_eval(rest)
        return
    if command == "models":
        _run_models(rest)
        return
    if command == "ask":
        _ask(rest)
        return
    raise SystemExit(2)


def main() -> None:
    """Run the public CLI or the legacy bare-query/REPL entry.

    ``doctor`` renders the health payload from :mod:`healthcare_rag.cli.health`;
    ``index`` runs the one-command index orchestrator; ``serve`` runs the HTTP
    transport until interrupted; ``ask`` and any non-command argument run the
    one-shot or interactive assistant.
    """
    argv = sys.argv[1:]
    if argv and argv[0] in _PUBLIC_COMMANDS:
        _dispatch_public(argv[0], argv[1:])
        return
    args = _parser().parse_args()
    logging.basicConfig(level=logging.WARNING)
    settings = Settings()
    _execute(args.query, settings, args.format)


if __name__ == "__main__":
    main()
