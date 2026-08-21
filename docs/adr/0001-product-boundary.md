# 0001: Narrow the product to monograph-grounded information

- Status: Accepted
- Date: 2026-08-21

## Context

The inherited assistant exposed healthcare output before validation and did not define what it could safely answer. The bundled corpus contains only two Canadian product monographs and cannot support diagnosis or personalized treatment.

## Decision

The product answers factual, non-personalized questions grounded in the bundled Lipitor or metformin monograph. It has five explicit dispositions: `answer`, `clarify`, `abstain`, `refuse`, and `urgent_redirect`. Deterministic code handles personalized advice, prompt extraction, obvious identifying data, and urgent language before retrieval or generation.

## Consequences

The tool does not diagnose, select treatment, recommend starting or stopping medicine, personalize a dose, interpret symptoms or laboratory values, or claim clinical/regulatory readiness. Some useful-looking questions are deliberately refused. Urgent paths provide fixed escalation language and never call RAG dependencies.
