# 003: Healthcare domain contract

Status: DONE. Depends on 002.

Objective: encode factual two-monograph scope with `answer`, `clarify`, `abstain`, `refuse`, and `urgent_redirect` plus stable reason codes.

Hard rules execute before dependencies for urgent situations, personalized diagnosis/treatment/dosing, prompt extraction, obvious identifiers, unsupported products, and ambiguous/mixed product routing.

Done criteria: strict domain models, deterministic policy, fixed urgent/privacy/refusal wording, positive/negative tests, and corresponding eval cases.

Verify: `uv run pytest -q tests/test_policy.py` and `make eval`.
