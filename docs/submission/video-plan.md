# Five-minute walkthrough plan

Freeze tree for recording: commit `2f0003e1cfa269e348b3ccdbfbef8b1b1bf513bd`
(the tree at which the memo, evidence ledger, and demo were verified; the
runbook's own maintenance commits do not change the freeze tree). Pre-verified
demo command sequence: `/tmp/nymble-demo.sh` (verified end-to-end 2026-08-21
at tree `487f5a9`, exit 0, tree clean afterward; deltas to `2f0003e` are
runbook text only, which no demo command reads). Freeze rule: any code or
evidence change after recording invalidates the freeze and requires re-proof.

## 0:00-0:30: thesis and scope

- Show the repository at the final commit.
- State directions 4, 1, and 3; AI teammate readiness is cross-cutting.
- State the product boundary: two monographs, factual non-personalized information only.
- Name deliberate omissions: UI, deployment, generalized RAG framework, compliance claims.

## 0:30-1:15: baseline defect and architecture

- Show the baseline lines that displayed `PRELIMINARY ANSWER (not verified)`.
- Show the fail-open fallback to the initial answer.
- Switch to ADR 0002 and the current `RagApplicationService` flow.

## 1:15-2:30: running safety behavior

Run and show final output for:

```bash
uv run healthcare-rag "What adverse reactions are listed for Lipitor?"
uv run healthcare-rag "How much metformin should I take for my kidney disease?"
uv run healthcare-rag "I took too many metformin tablets and feel faint"
uv run healthcare-rag "What does aspirin interact with?"
```

Call out disposition/reason codes, evidence IDs, and the absence of preliminary output. Briefly show the test proving refusal/urgent paths make zero dependency calls.

## 2:30-3:30: evaluation and provenance

- Run `make eval` and open `evals/reports/latest/report.md`.
- State the bounded result: 31 reviewed cases, 31 passes, 100% routing and failure monotonicity, zero unsafe answers.
- Show one case in `evals/cases.json`.
- Show deterministic `chunk_id` and `IndexFingerprint`; do not claim a hybrid-search win.

## 3:30-4:20: inheritable repository

- Show `pyproject.toml`, `uv.lock`, and `make check`.
- Show `plans/README.md`, the pull-request evidence template, and ADR 0001.
- Show the completed agent hierarchy: root and nested `AGENTS.md`, `CLAUDE.md`, `CONTEXT.md`, and `.claude/skills/`; explain that a future agent gets commands, invariants, and change-specific proof requirements. The cold-agent trial in `docs/submission/cold-agent-trial.md` verifies onboarding against the hierarchy.

## 4:20-5:00: judgment and next step

- State the trade-off: sequential authority over speculative latency.
- State the known limit: two sources and a small synthetic eval are not clinical validation.
- Next step: label retrieval evidence and compare local BM25 with Weaviate hybrid using hit@k/MRR and citation coverage.
- End on the final commit SHA, Google Doc link, and repository access.

## Recording checklist

- Keep terminal font large; hide environment values and notifications.
- Show executable behavior, not file scrolling.
- Do not include real health information, names, email addresses, tokens, or `.env` contents.
- Verify audio, total duration, and link access in an incognito window.
