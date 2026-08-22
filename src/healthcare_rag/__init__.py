"""Core package for the fail-closed healthcare assistant."""

from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.outcomes import AssistantOutcome
from healthcare_rag.domain.reasons import Disposition, ReasonCode

__all__ = ["AssistantOutcome", "Disposition", "RagApplicationService", "ReasonCode"]
