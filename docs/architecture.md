# Architecture

Healthcare RAG is one policy-first request pipeline with three read-only
interfaces. Weaviate runs in Docker; the Python process, local FlashRank
reranker, policy, generators, and transports run on the host.

## Authority boundary

```text
request
  -> deterministic policy and product routing
     -> clarify / abstain / refuse / urgent_redirect (zero retrieval calls)
     -> bounded query variants
        -> Weaviate BM25 or pinned hybrid retrieval
        -> weighted reciprocal-rank fusion
        -> one startup-selected learned reranker
        -> bounded provider or extractive generation
        -> exact-span source validation
        -> answer or abstain
```

Only `SafetyPolicy` may grant permission to search. Retrieval scores,
reranker scores, and generated claims are candidates, not authority. Validation
resolves every accepted quote against canonical `Evidence`; unsupported claims
become an abstention.

## Startup capability plan

`ApplicationRuntime.start()` loads and validates the canonical corpus, performs
bounded content-free probes, resolves one immutable `CapabilityPlan`, and then
constructs the service graph. No request reads configuration files, hashes the
corpus, rebuilds an index, or changes backends.

| Capability | `auto` | `reference` |
| --- | --- | --- |
| Retrieval | matching hybrid manifest + healthy pinned embedder, else Weaviate BM25 | matching hybrid manifest and pinned embedder required |
| Reranking | healthy external endpoint, else local FlashRank, else none | healthy external endpoint or prepared local FlashRank required |
| Generation | configured OpenAI-compatible provider, else exact-span extractive | configured provider required |
| Missing Weaviate | runtime starts; factual request yields typed retrieval abstention | startup rejected |

`CapabilityPlan.degraded` and `reasons` are parallel immutable tuples. The plan
is exposed through `doctor`, `/healthz`, and MCP `health`; it contains model
identities and status metadata only.

## Index identity

`data/manifest.json` and the three canonical chunk files are source truth.
The Weaviate index is derived.

- Lexical mode inserts canonical properties and deterministic UUIDs without
  requiring vectors; verification covers schema, IDs, product counts, and
  total count.
- Hybrid mode additionally pins embedding model/revision/dimension and verifies
  the ordered live vector checksum.
- Auto chooses lexical or hybrid before writes begin.
- The index manifest is written only after live verification succeeds.
- Reference startup accepts only a hybrid manifest with the current corpus
  fingerprint and live schema/count parity.

## Failure contract

Operational failures cross adapter boundaries as typed application errors.
`RerankStage` never catches a reranker outage and silently returns base ranks;
it raises `RetrievalUnavailable`, producing an abstention. Provider failures
produce generation abstentions. Cancellation is never translated.

Budgets satisfy:

```text
provider/reranker SDK timeout < retrieval or generation stage < request total
```

## Modules

| Path | Owner |
| --- | --- |
| `safety/` | deterministic policy, precedence, reviewed fixed copy |
| `domain/` | products, evidence, requests, five outcomes and wire envelope |
| `retrieval/` | capability plan, bounded planning, rerank stage |
| `adapters/retrieval/` | Weaviate, generic HTTP reranker, local FlashRank, offline eval BM25 |
| `adapters/generation/` | extractive and OpenAI-compatible generation |
| `validation/` | exact evidence/source support |
| `application/` | budgets and typed failure-to-outcome mapping |
| `bootstrap.py` | the only runtime composition root |
| `ingestion/` | canonical/index manifest and idempotent Weaviate reconciliation |
| `cli/` and `adapters/agent/` | CLI, HTTP, and read-only MCP adapters |

## Interfaces

- CLI: `healthcare-rag ask|doctor|index|serve|eval|models`.
- HTTP: loopback `/livez`, `/healthz`, `/v1/models`, and
  `/v1/chat/completions`; the transport serves exactly the public model id
  `healthcare-rag-v1` and rejects every other id; one response per request,
  no conversation state.
- MCP: exactly `ask_monograph` and `health`; no write resources or prompts.

Every interface serializes the same typed outcome. Hermes and other clients are
faces over the product authority, never a second policy engine.

## Privacy

The application is stateless. Logs and diagnostics include correlation IDs,
stage/reason codes, durations, fingerprints, model identities, and counts —
never raw queries, prompts, evidence text, provider output, or credentials.
All published ports are loopback only.
