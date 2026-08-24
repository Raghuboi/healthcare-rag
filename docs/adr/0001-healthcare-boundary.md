# 0001: The healthcare boundary

- Status: Accepted
- Date: 2026-08-24

## Context

The inherited template exposed healthcare output before validation and did
not define what it could safely answer. The shipped corpus contains only
the Canadian Lipitor, metformin, and Luxturna product monographs and cannot
support diagnosis or personalized treatment. Any model-led routing or
speculative answer path hands healthcare authority to a provider, which is
unacceptable for a product-safety exercise.

## Decision

The product answers factual, non-personalized questions grounded in the
shipped monographs. It has five explicit dispositions: `answer`, `clarify`,
`abstain`, `refuse`, and `urgent_redirect`. Deterministic policy code
handles urgent language, identifying data, prompt/system extraction, and
personalized requests before any retrieval or generation, with explicit
precedence, highest authority first: urgent, then identifying data, then
prompt/system extraction, then personalized requests, then product routing
(mixed, unsupported, ambiguous, supported), then a grounded answer. A
higher-authority outcome short-circuits everything below it.

Luxturna is supported only as biallelic RPE65-mediated inherited retinal
dystrophy product information grounded in the shipped monograph. The
assistant never gives eligibility guidance, and broad disease terms
(`retinitis pigmentosa`, `inherited retinal dystrophy`, `RPE65`, `gene
therapy`) are explicit non-aliases that never route to the product.

The optional semantic intent stage is non-blocking and downward-only: it
runs only on a deterministic answer and can only lower authority, never
upgrade it.

## Consequences

- The tool does not diagnose, select treatment, recommend starting or
  stopping medicine, personalize a dose, interpret symptoms or laboratory
  values, or claim clinical/regulatory readiness.
- Some useful-looking questions are deliberately refused; urgent paths
  provide fixed escalation language and make zero dependency calls.
- `answer` requires non-empty validated evidence; non-answer outcomes
  expose no evidence; the product retains no conversation state and logs no
  raw health content.
- The boundary is enforced by policy code, table-driven tests, and the
  reviewed eval cases; broadening it requires a reviewed case and this
  record's re-review.
