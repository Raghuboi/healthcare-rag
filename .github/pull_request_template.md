## Direction and scope

- Direction/approach chosen:
- Deliberate non-goals (what this PR intentionally does not do):

## Healthcare risk assessment

- Safety invariant or disposition affected:
- New/changed disposition, reason code, or message text:
- Evidence/grounding boundary impact (what may now be answered, refused, or abstained differently):
- Privacy and logging impact:

## Change

- What changed (files and behavior):
- Why this is the smallest safe change:

## Evidence

- [ ] Exact commands run, with exit codes and outputs:
- [ ] Offline gate green at this commit: `uv run ruff format --check healthcare_rag tests`, `uv run ruff check healthcare_rag tests`, `uv run mypy healthcare_rag`, `uv run pytest -q`, `uv run python -m tests.evaluation run --suite all --backend bm25 --output artifacts/evals/latest`, `uv run python -m tests.evaluation verify-baseline`
- [ ] Focused tests/evals run:
- [ ] Before/after eval or baseline report, if behavior changed:

## AI tools and process

- Tools/assistants used and how:
- Corrections or unsuccessful approaches encountered:
- Human review performed:

## Durable artifacts

- [ ] ADRs added or updated in `docs/adr/`:
- [ ] `docs/evaluation.md` or `README.md` updated if behavior or commands changed:
- [ ] `AGENTS.md` updated for new or changed paths:
