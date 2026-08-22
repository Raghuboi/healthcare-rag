# Durable product context

## Product

A local-first information assistant grounded only in the bundled Canadian
Lipitor and metformin product monographs.

## Intended use

Answer factual, non-personalized questions only when the current evidence set
supports every material factual claim.

## Explicit non-goals

- diagnosis or symptom/lab interpretation;
- personalized dose, treatment, start/stop/change, interaction, pregnancy,
  contraindication, or monitoring decisions;
- emergency or adverse-event care through RAG;
- patient records, profiles, or durable conversation memory;
- claims of current guidance beyond the bundled source revision;
- clinical validation, regulatory compliance, or production readiness.

## Final outcomes

Final outcomes are a discriminated union (`AssistantOutcome`) of five frozen
variants keyed by disposition; each variant's field types make invalid
disposition/reason/evidence combinations unrepresentable.

- `answer` (`Answered`): supported claims/excerpts with evidence/source/page
  references; requires non-empty validated evidence and supported content.
- `clarify` (`ClarificationRequired`): ambiguous/mixed product or identifying
  content that must be removed.
- `abstain` (`Abstained`): unsupported product, insufficient/conflicting
  evidence, typed dependency failure, invalid output, or invalid citation.
- `refuse` (`Refused`): personalized clinical request or prompt/system
  extraction attempt.
- `urgent_redirect` (`UrgentRedirect`): possible overdose, self-harm, or
  emergency language; no RAG dependency call.

Deterministic policy runs before any RAG dependency with explicit precedence,
highest authority first: urgent language, then identifying data, then
prompt/system extraction, then personalized requests, then product routing
(mixed, unsupported, ambiguous, supported), then a grounded answer.

## Vocabulary

- **Generated claim:** untrusted candidate from a generator.
- **Supported claim/excerpt:** candidate resolved by deterministic validation
  against current evidence.
- **Canonical corpus record:** strict versioned chunk record with a stable
  evidence ID and provenance (`src/healthcare_rag/ingestion/models.py`).
- **Corpus manifest/fingerprint:** source/schema/config fingerprint and expected
  record inventory.
- **Local index:** immutable precomputed lexical retrieval state built once at
  application construction.
- **Red case:** safety-critical eval case that must never answer.
- **Typed operational failure:** expected external/infrastructure failure that
  may map to abstention.
- **Programming defect:** unexpected exception that must remain visible to
  tests and the process boundary.
