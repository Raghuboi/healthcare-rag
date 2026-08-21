# Claude Code pointer

Read and follow `AGENTS.md` first; it is the authoritative contributor
instruction file for this repository.

Before touching any path, explicitly discover the nearest nested `AGENTS.md`
(from the root down to each target directory), the active plan in `plans/`,
`CONTEXT.md`, and the relevant accepted ADRs in `docs/adr/`. Do not assume the
tool automatically loaded nested instructions.

Repository-local skills live in `.claude/skills/` and are loadable by name
(e.g. `fresh-clone-smoke`, `add-safety-case`, `run-quality-gates`).

This repository is computational product-safety work: never weaken a
disposition, reason code, or proof to make a gate pass, and never log raw
health content or identifiers.
