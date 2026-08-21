# CLI guide

Read root and package `AGENTS.md` first.

## Owns

`interactive.py`: the process boundary — argparse entry point, one-shot query
mode, interactive loop, and final rendering of `AssistantResponse`.

## Rules

- The CLI is the interface/process boundary: unexpected programming defects are
  reported here and must not be swallowed into a plausible answer.
- Never render preliminary, raw, streaming, or unvalidated model output.
- Final user text comes from the application's validated rendering path
  (`application/validation.render_answer`), not from re-formatting model text.
- No raw health queries or answers are logged; keep the process boundary quiet
  about sensitive content.
- `composition.build_application` owns wiring; the CLI does not construct
  adapters directly.

## Focused verification

```bash
uv run pytest tests/test_cli.py -q
uv run healthcare-rag "What adverse reactions are listed for Lipitor?"
uv run healthcare-rag --help
make check
```
