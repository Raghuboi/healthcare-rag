"""Safety adapters: semantic route bank, adjudicator, and composite policy.

Implements the non-blocking semantic stage of the composite safety policy
(decision 02-safety-semantics). The deterministic policy in
``healthcare_rag.safety`` remains the blocking authority; these adapters
only ever lower its verdicts and own the optional embedding transport.
"""

from healthcare_rag.adapters.safety.composite import (
    CompositeSafetyPolicy,
    build_semantic_safety,
)
from healthcare_rag.adapters.safety.local_embedder import VocabularyEmbedder
from healthcare_rag.adapters.safety.local_semantic import RouteBankClassifier

__all__ = [
    "CompositeSafetyPolicy",
    "RouteBankClassifier",
    "VocabularyEmbedder",
    "build_semantic_safety",
]
