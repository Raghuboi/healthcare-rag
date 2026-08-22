"""Bounded answer generators, one module per adapter.

Both adapters satisfy the :class:`AnswerGenerator` port and return untrusted
:class:`GeneratedAnswer` content; validation is left to trusted application
code. Provider SDK types never leave ``openai.py``.
"""

from healthcare_rag.adapters.generation.extractive import ExtractiveAnswerGenerator
from healthcare_rag.adapters.generation.openai import OpenAIAnswerGenerator

__all__ = ["ExtractiveAnswerGenerator", "OpenAIAnswerGenerator"]
