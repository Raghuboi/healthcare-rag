"""Bounded answer generators, one module per adapter.

The extractive adapter is the default runtime path. The OpenAI adapter is an
opt-in extra (``generation-openai`` group): its module imports the provider
SDK, so it is never imported at package load — the composition root imports
it lazily only when ``GENERATOR=openai`` is configured. Provider SDK types
never leave ``openai.py``.
"""

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator

__all__ = ["ExtractiveAnswerGenerator"]
