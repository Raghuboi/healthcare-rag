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

The policy is fully deterministic: reviewed, precedence-ordered rules handle
urgent, identifying, prompt-extraction, personal-medication, and
product-routing cases before search. There is no semantic intent stage and no
intent classifier; retrieval and generation can only reduce authority, never
add it.

Safety rules inspect bounded prior user context so urgent and personalized
context cannot be escaped with a follow-up. Product routing evaluates the
current turn and carries a prior product forward only for explicit
referential follow-ups; a complete new topic never inherits old evidence.
Person-anchored self-harm intent is an urgent event, while an impersonal
source-framed concept question is not.

Known unsupported products stop before search even when the same request also
names a supported product; there is no implicit partial-answer contract. The
narrow exception is an explicit factual interaction question, which may quote
the supported product's own monograph without claiming coverage of the other
product.

## Consequences

- The tool does not diagnose, select treatment, recommend starting or
  stopping medicine, personalize a dose, interpret symptoms or laboratory
  values, or claim clinical/regulatory readiness.
- Some useful-looking questions are deliberately refused; urgent paths
  provide fixed escalation language and make zero dependency calls.
- `answer` requires non-empty validated evidence; non-answer outcomes
  expose no evidence. HTTP and MCP transports retain no conversation state;
  the interactive CLI may keep a bounded, gitignored local history
  (`.local/history`, at most 10 exchanges / 20 turns of at most 1000
  characters each) of safe factual turns only, and sensitive turns are never
  written. Logs contain no raw health content.
- The boundary is enforced by policy code, table-driven tests, and the
  reviewed eval cases; broadening it requires a reviewed case and this
  record's re-review.
