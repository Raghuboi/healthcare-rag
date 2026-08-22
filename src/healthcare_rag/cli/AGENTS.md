# CLI guide

Read root and package `AGENTS.md` first.

## Owns

`interactive.py`: the process boundary — argparse entry point, one-shot query
mode, interactive loop, and final rendering of `AssistantOutcome` (the
discriminated union of `Answered`, `ClarificationRequired`, `Abstained`,
`Refused`, `UrgentRedirect`). `_render` matches exhaustively and calls
`assert_never` on the catch-all, so a new outcome variant fails type
checking until it is rendered.

`index_admin.py`: the `doctor` (read-only index status) and `build-index`
(explicit dense-index build) subcommands used by the optional retrieval
experiments.

## Rules

- The CLI is the interface/process boundary: unexpected programming defects are
  reported here and must not be swallowed into a plausible answer.
- Never render preliminary, raw, streaming, or unvalidated model output.
- Final user text comes from the validated rendering path
  (`healthcare_rag.validation.rendering.render_supported`), not from
  re-formatting model text.
- No raw health queries or answers are logged; keep the process boundary quiet
  about sensitive content.
- `bootstrap.ApplicationRuntime` (an async context manager) owns wiring and
  closes only clients it creates; the CLI does not construct adapters directly.
  At the process boundary the CLI catches unexpected `Exception`, logs only the
  exception type (content-free), emits one generic technical-failure message,
  and exits non-zero; configuration errors and `KeyboardInterrupt` (exit 130)
  remain unchanged.

## Focused verification

```bash
uv run pytest tests/contract/test_cli.py tests/contract/test_cli_failures.py \
  tests/contract/test_index_admin.py -q
uv run healthcare-rag "What adverse reactions are listed for Lipitor?"
uv run healthcare-rag --help
make check
```
