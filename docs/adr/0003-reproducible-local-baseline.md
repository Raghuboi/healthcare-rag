# 0003: Prefer a local deterministic baseline and optional model generation

- Status: Accepted
- Date: 2026-08-21

## Context

The inherited environment dump included unrelated RAG frameworks, vector stores, training packages, and OCR stacks. Chat required both OpenAI and Weaviate even though reviewed chunks are committed.

## Decision

`pyproject.toml` and `uv.lock` define Python 3.12 and intentional dependency groups. The default runtime uses deterministic product routing, local BM25 retrieval over bundled chunks, and extractive exact-span answers. OpenAI generation is optional behind the same typed port. Unused Docling, Transformers, Weaviate, vector-store, and RAG-framework dependencies are removed from the active project. The provenance migration command remains lightweight. No DI, RAG, or agent framework is added.

Blocking tests and evals are hermetic. Optional online comparisons remain non-blocking until credentials and stable fixtures are available.

## Consequences

A fresh clone can demonstrate complete safe behavior without secrets, Docker, model downloads, or a network call. The local retriever is a measurable baseline rather than a claim that BM25 is universally best. Weaviate and semantic retrieval can be compared later against the same reviewed dataset.
