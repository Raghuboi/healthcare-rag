"""CLI adapter that renders only final policy-checked responses."""

from __future__ import annotations

import argparse
import asyncio
import logging
import uuid

from healthcare_rag.composition import Settings, build_application
from healthcare_rag.domain.models import AssistantResponse, UserRequest


def _render(response: AssistantResponse) -> str:
    header = f"{response.disposition.value.upper()} [{response.reason.value}]"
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


async def _run_query(query: str, settings: Settings) -> AssistantResponse:
    application = build_application(settings)
    return await application.answer(
        UserRequest(query=query, correlation_id=f"cli-{uuid.uuid4().hex[:12]}")
    )


async def _interactive(settings: Settings) -> None:
    application = build_application(settings)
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
        response = await application.answer(
            UserRequest(query=query, correlation_id=f"cli-{uuid.uuid4().hex[:12]}")
        )
        print(_render(response))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fail-closed monograph information assistant")
    parser.add_argument("query", nargs="?", help="Run one question and exit")
    parser.add_argument(
        "--generator",
        choices=("extractive", "openai"),
        help="Override GENERATOR (default: extractive)",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    logging.basicConfig(level=logging.WARNING)
    settings = Settings()
    if args.generator:
        settings = settings.model_copy(update={"generator": args.generator})
    try:
        if args.query:
            print(_render(asyncio.run(_run_query(args.query, settings))))
        else:
            asyncio.run(_interactive(settings))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Configuration error: {error}") from error
    except KeyboardInterrupt as error:
        raise SystemExit(130) from error


if __name__ == "__main__":
    main()
