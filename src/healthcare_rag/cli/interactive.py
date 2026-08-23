"""CLI adapter that renders only final policy-checked responses.

Supports a stable machine format (``--format json``) that serializes every
final outcome through :func:`healthcare_rag.domain.outcome_envelope.serialize_outcome`;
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

from healthcare_rag.bootstrap import ApplicationRuntime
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
from healthcare_rag.settings import Settings

logger = logging.getLogger("healthcare_rag.cli")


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
        print("Supported sources: Lipitor and metformin. No diagnosis or personalized advice.")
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


def _parser() -> argparse.ArgumentParser:
    """Build the backward-compatible query/generator parser."""
    parser = argparse.ArgumentParser(description="Fail-closed monograph information assistant")
    parser.add_argument("query", nargs="?", help="Run one question and exit")
    parser.add_argument(
        "--generator",
        choices=("extractive", "openai"),
        help="Override GENERATOR (default: extractive)",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format: human text (default) or the stable versioned JSON envelope",
    )
    return parser


def main() -> None:
    """Dispatch index/service diagnostics or run the one-shot/interactive assistant."""
    if len(sys.argv) > 1 and sys.argv[1] in {"doctor", "index", "service"}:
        from healthcare_rag.cli.index_admin import main as index_admin_main

        raise SystemExit(index_admin_main(sys.argv[1:]))
    args = _parser().parse_args()
    logging.basicConfig(level=logging.WARNING)
    settings = Settings()
    if args.generator:
        settings = settings.model_copy(update={"generator": args.generator})
    try:
        if args.query:
            print(_emit(asyncio.run(_run_query(args.query, settings)), args.format))
        else:
            asyncio.run(_interactive(settings, args.format))
    except (OSError, ValueError) as error:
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


if __name__ == "__main__":
    main()
