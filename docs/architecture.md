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

The root package is `healthcare_rag/`.

| Path | Owner |
| --- | --- |
| `safety/` | deterministic policy, precedence, reviewed fixed copy |
| `domain/` | products, evidence, requests, five outcomes and wire envelope |
| `retrieval/` | capability plan, bounded planning, Weaviate, lexical BM25, reranking, embedding, fingerprints, index |
| `generation/` | extractive and OpenAI-compatible generation |
| `validation/` | exact evidence/source support |
| `application/` | budgets and typed failure-to-outcome mapping |
| `app.py` | the only runtime composition root (probe, capability plan, lifecycle) |
| `wire.py` | the single public model id `healthcare-rag-v1` |
| `config.py` / `diagnostics.py` | typed settings / content-free health payload |
| `history.py` | bounded, gitignored local CLI session history |
| `ingestion.py` | optional Docling ingestion for the canonical corpus |
| `cli.py`, `http.py`, `mcp.py` | CLI, loopback HTTP, and read-only MCP transports |

## Interfaces

- CLI: `healthcare-rag ask|chat|doctor|history|index|ingest|serve|models`.
  Evaluation is a separate entrypoint: `healthcare-rag-eval
  run|compare-query-planning|verify-baseline|eval-accept|validate|schema|compare`.
- HTTP: loopback `/livez`, `/healthz`, `/v1/models`, and
  `/v1/chat/completions`; the transport serves exactly the public model id
  `healthcare-rag-v1` and rejects every other id; one response per request,
  no conversation state.
- MCP: exactly `ask_monograph` and `health`; no write resources or prompts.

Every interface serializes the same typed outcome. Hermes and other clients are
faces over the product authority, never a second policy engine.

## Privacy

HTTP and MCP transports are stateless. The interactive CLI may keep a bounded,
gitignored local history (`.local/history`, at most 10 exchanges / 20 turns of
at most 1000 characters each) of safe factual turns only; urgent, identifying,
prompt-extraction, and personal-medication turns are never written, and
`healthcare-rag history list|clear` manages sessions. Prior assistant messages
are never treated as monograph evidence. Logs and diagnostics include
correlation IDs, stage/reason codes, durations, fingerprints, model
identities, and counts — never raw queries, prompts, evidence text, provider
output, or credentials. All published ports are loopback only.
