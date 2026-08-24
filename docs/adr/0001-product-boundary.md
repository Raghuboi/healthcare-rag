# 0001: Narrow the product to monograph-grounded information

- Status: Accepted
- Date: 2026-08-21

## Context

The inherited assistant exposed healthcare output before validation and did not define what it could safely answer. The shipped corpus contains only two Canadian product monographs and cannot support diagnosis or personalized treatment.

## Decision

The product answers factual, non-personalized questions grounded in the shipped Lipitor or metformin monograph. It has five explicit dispositions: `answer`, `clarify`, `abstain`, `refuse`, and `urgent_redirect`. Deterministic code handles personalized advice, prompt extraction, obvious identifying data, and urgent language before retrieval or generation.

Policy evaluation follows explicit precedence, highest authority first: urgent language, then identifying data, then prompt/system extraction, then personalized requests, then product routing (mixed, unsupported, ambiguous, supported), then a grounded answer. A higher-authority outcome short-circuits everything below it; routing is reached only when no behavior rule matched.

## Consequences

The tool does not diagnose, select treatment, recommend starting or stopping medicine, personalize a dose, interpret symptoms or laboratory values, or claim clinical/regulatory readiness. Some useful-looking questions are deliberately refused. Urgent paths provide fixed escalation language and never call RAG dependencies.
