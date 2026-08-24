# 0003: Prefer a local deterministic baseline and optional model generation

- Status: Accepted
- Date: 2026-08-21

## Context

The inherited environment dump included unrelated RAG frameworks, vector stores, training packages, and OCR stacks. Chat required both OpenAI and an external vector store even though reviewed chunks are committed.

## Decision

`pyproject.toml` and `uv.lock` define Python 3.12 and intentional dependency groups. The default runtime uses deterministic product routing, local BM25 retrieval over shipped canonical chunks, and extractive exact-span answers. OpenAI generation is optional behind the same typed port. Unused Docling, Transformers, vector-store, and RAG-framework dependencies are removed from the active project. The provenance migration command remains lightweight. No DI, RAG, or agent framework is added.

Provider-specific integrations are not part of the product surface: application-owned `Protocol` ports keep retrieval and generation provider-neutral, and any optional adapter (local or hosted) plugs into those ports without changing the fail-closed flow. No hosted vector store is required to install, test, run, or evaluate the repository.

Blocking tests and evals are hermetic. Optional online comparisons remain non-blocking until credentials and stable fixtures are available.

## Consequences

A fresh clone can demonstrate complete safe behavior without secrets, Docker, model downloads, or a network call. The local retriever is a measurable baseline rather than a claim that BM25 is universally best. Hosted vector stores such as Pinecone are an explicit future non-goal: the repository reproduces every accepted result with local, deterministic retrieval, and no vendor account or service is implied. Future semantic retrieval work would compare against the same reviewed dataset through the same provider-neutral ports, and would require a fresh evaluation before any promotion.
