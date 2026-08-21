"""Core package for the fail-closed healthcare assistant."""

from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.domain.models import AssistantResponse, Disposition, ReasonCode

__all__ = ["AssistantResponse", "Disposition", "RagApplicationService", "ReasonCode"]
