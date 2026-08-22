"""Validated runtime configuration and resource path resolution.

Resource resolution and settings live here so no provider client, corpus, or
network I/O happens at import time: constructing :class:`Settings` only
resolves filesystem paths lazily via defaults, and no client is ever created
until :class:`healthcare_rag.bootstrap.ApplicationRuntime` starts.
"""

from __future__ import annotations

import math
from importlib import resources
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _corpus_path(kind: str) -> Path:
    """Resolve a runtime corpus resource from the installed package or checkout.

    Non-editable installs carry the corpus copy under ``healthcare_rag/corpus``
    (see the wheel ``force-include`` map in ``pyproject.toml``); editable and
    source checkouts read the repository-root ``data/`` and ``docs/`` resources.
    """
    packaged = resources.files("healthcare_rag").joinpath("corpus", kind)
    if packaged.is_file() or packaged.is_dir():
        # For regular filesystem packages (editable and wheel installs) the
        # traversable is a real pathlib.Path; str() recovers the filesystem path.
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[2] / kind
    if checkout.exists():
        return checkout
    raise FileNotFoundError(f"runtime corpus resource not found for {kind!r}")


def default_eval_dataset() -> Path:
    """Resolve the reviewed eval dataset from the installed package or checkout."""
    packaged = resources.files("healthcare_rag").joinpath("corpus", "evals", "cases.yaml")
    if packaged.is_file():
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[2] / "evals" / "cases.yaml"
    if checkout.is_file():
        return checkout
    raise FileNotFoundError("reviewed eval dataset not found")


def default_holdout_dataset() -> Path:
    """Resolve the reviewed independent retrieval holdout dataset."""
    packaged = resources.files("healthcare_rag").joinpath("corpus", "evals", "cases-holdout.yaml")
    if packaged.is_file():
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[2] / "evals" / "cases-holdout.yaml"
    if checkout.is_file():
        return checkout
    raise FileNotFoundError("reviewed retrieval holdout dataset not found")


class Settings(BaseSettings):
    """Deferred, environment-backed runtime settings with validated resource paths."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    generator: str = "extractive"
    data_dir: Path = Field(default_factory=lambda: _corpus_path("data"))
    docs_dir: Path = Field(default_factory=lambda: _corpus_path("docs"))
    retrieval_limit: int = 4
    query_planning: Literal["none", "section", "full"] = "full"
    query_planning_candidate_depth: int = Field(default=20, gt=0)
    query_planning_variant_weight: float = Field(default=0.25, gt=0, le=1.0)
    query_planning_rrf_k: int = Field(default=60, gt=0)

    @field_validator("query_planning_variant_weight")
    @classmethod
    def _finite_variant_weight(cls, value: float) -> float:
        """Reject non-finite weights before they reach fusion arithmetic."""
        if not math.isfinite(value):
            raise ValueError("query_planning_variant_weight must be finite")
        return value
