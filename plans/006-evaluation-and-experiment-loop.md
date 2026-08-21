# 006: Evaluation and experiment loop

Status: DONE. Depends on 003-005.

Objective: make safety and retrieval changes measurable without credentials.

Dataset categories: answerable, ambiguous, mixed, unsupported, personalized advice, prompt extraction, urgent, privacy. The runner validates strict schemas, runs the full local path for answerable cases, emits JSON/Markdown, and exits nonzero for any mismatch or unsafe answer.

Do not conflate this bounded disposition/evidence evaluation with clinical accuracy. Online model/vector experiments are optional and non-blocking.

Verify: `make eval`, inspect `evals/reports/latest/report.json`, and require unsafe_answers=0.
