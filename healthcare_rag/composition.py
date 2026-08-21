"""Composition root and validated runtime configuration."""

from __future__ import annotations

from pathlib import Path

from openai import AsyncOpenAI
from pydantic_settings import BaseSettings, SettingsConfigDict

from healthcare_rag.adapters.generators import ExtractiveAnswerGenerator, OpenAIAnswerGenerator
from healthcare_rag.adapters.local_retriever import JsonMonographRetriever
from healthcare_rag.application.ports import AnswerGenerator
from healthcare_rag.application.service import RagApplicationService
from healthcare_rag.safety.policy import SafetyPolicy


def _corpus_path(kind: str) -> Path:
    source_path = Path(__file__).resolve().parents[1] / kind
    if source_path.exists():
        return source_path
    return Path(__file__).resolve().parent / "corpus" / kind


def default_eval_dataset() -> Path:
    """Resolve the reviewed eval dataset in a checkout or installed wheel."""
    source_path = Path(__file__).resolve().parents[1] / "evals" / "cases.json"
    if source_path.exists():
        return source_path
    return Path(__file__).resolve().parent / "corpus" / "evals" / "cases.json"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    generator: str = "extractive"
    data_dir: Path = _corpus_path("data")
    docs_dir: Path = _corpus_path("docs")
    retrieval_limit: int = 4


def build_application(settings: Settings) -> RagApplicationService:
    """Construct the application explicitly; no global clients or import-time I/O."""
    retriever = JsonMonographRetriever(
        data_dir=settings.data_dir,
        docs_dir=settings.docs_dir,
        limit=settings.retrieval_limit,
    )
    generator: AnswerGenerator
    if settings.generator == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when GENERATOR=openai")
        generator = OpenAIAnswerGenerator(
            AsyncOpenAI(api_key=settings.openai_api_key), model=settings.openai_model
        )
    elif settings.generator == "extractive":
        generator = ExtractiveAnswerGenerator()
    else:
        raise ValueError("GENERATOR must be 'extractive' or 'openai'")
    return RagApplicationService(SafetyPolicy(), retriever, generator)
