"""Untrusted generation contracts and versioned prompt resources.

``contracts`` carries the untrusted provider output types; ``prompts`` loads
and renders the versioned prompt templates shipped as package resources
under ``healthcare_rag/resources/prompts``.
"""

from healthcare_rag.generation.contracts import GeneratedAnswer, GeneratedClaim
from healthcare_rag.generation.prompts import (
    format_evidence_blocks,
    get_prompt,
    load_prompt_manifest,
    render_prompt,
)

__all__ = [
    "GeneratedAnswer",
    "GeneratedClaim",
    "format_evidence_blocks",
    "get_prompt",
    "load_prompt_manifest",
    "render_prompt",
]
