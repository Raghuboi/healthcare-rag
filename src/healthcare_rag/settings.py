"""Validated runtime configuration and resource path resolution.

Resource resolution and settings live here so no provider client, corpus, or
network I/O happens at import time: constructing :class:`Settings` only
resolves filesystem paths lazily via defaults, and no client is ever created
until :class:`healthcare_rag.bootstrap.ApplicationRuntime` starts.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from pydantic import Field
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


class Settings(BaseSettings):
    """Deferred, environment-backed runtime settings with validated resource paths."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    generator: str = "extractive"
    data_dir: Path = Field(default_factory=lambda: _corpus_path("data"))
    docs_dir: Path = Field(default_factory=lambda: _corpus_path("docs"))
    retrieval_limit: int = 4
