"""Bounded answer generators, one module per adapter.

The OpenAI-compatible adapter owns all provider-SDK imports and provider types
never leave ``openai.py``. The composition root constructs it only when the
startup capability plan selects provider generation.
"""

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator

__all__ = ["ExtractiveAnswerGenerator"]
