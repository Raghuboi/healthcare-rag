"""Settings endpoint semantics: blank env values mean NOT configured."""

from __future__ import annotations

from healthcare_rag.settings import Settings


def test_default_embedding_endpoint_is_loopback() -> None:
    """No env at all keeps the legacy loopback default (probe 8001)."""
    assert Settings(_env_file=None).embedding_base_url == "http://127.0.0.1:8001"


def test_blank_embedding_endpoint_means_unset() -> None:
    """The compose .env.example ships EMBEDDING_BASE_URL= blank; that must not
    become a malformed URL or probe an unselected service."""
    assert Settings(_env_file=None, embedding_base_url="").embedding_base_url is None
    assert Settings(_env_file=None, embedding_base_url="  ").embedding_base_url is None


def test_blank_reranker_endpoint_means_unset() -> None:
    assert Settings(_env_file=None).reranker_base_url is None
    assert Settings(_env_file=None, reranker_base_url="").reranker_base_url is None


def test_unset_embedding_endpoint_flows_into_index_config() -> None:
    settings = Settings(_env_file=None, embedding_base_url="")
    config = settings.build_weaviate_index_config()
    assert config.embedding_base_url is None
