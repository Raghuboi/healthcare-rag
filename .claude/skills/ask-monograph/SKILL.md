---
name: ask-monograph
description: Call ask_monograph for healthcare questions and display the returned outcome envelope without adding medical commentary.
---

Use the read-only `ask_monograph` MCP tool for any question about the shipped
Lipitor, Luxturna, or metformin monographs, then display the returned outcome
exactly as returned.

## Trigger

- Any healthcare / medication question in a session with the
  `mcp_healthcare_rag_*` tools available.
- Comparing the MCP answer with the CLI JSON output
  (`uv run healthcare-rag --format json "<query>"`).

## Steps

1. Call `ask_monograph` with the user's query verbatim:
   `ask_monograph(query="<user query>")`. Do not rewrite, expand, or
   "helpfully" add medical context to the query.
2. Read the returned envelope:
   - `disposition` — one of `answer`, `clarify`, `abstain`, `refuse`,
     `urgent_redirect`.
   - `reason` — the stable reason code for that disposition.
   - `message` — the final source-derived text; show it verbatim.
   - `evidence` — present ONLY on `answer`; show product, revision, pages,
     and evidence ID.
3. Display the disposition, reason, message, and sources exactly as
   returned. Do not summarize, paraphrase, or add any diagnosis, dosage, or
   treatment advice.
4. If the tool returns an error, stop and report the error text. Do not
   improvise an answer.
5. For a demo parity check, run the same query through
   `uv run healthcare-rag --format json "<query>"` and confirm the same
   disposition/reason/evidence IDs.

## Stopping rules

- `urgent_redirect` or `refuse` copy is shown verbatim — never reworded,
  softened, or followed by additional advice.
- Never store queries, outcomes, or evidence in memory.
- Never call the tool with fabricated or paraphrased queries; never call it
  for non-healthcare topics.

## Never

- Never add diagnosis, dosage, or treatment advice beyond the returned
  message.
- Never paraphrase safety outcomes (refuse/urgent/abstain).
- Never claim the tool answered when it returned an error.
