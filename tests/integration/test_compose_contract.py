"""Focused compose contract for the opt-in ``models`` profile. The default stack must stay exactly
the digest-pinned loopback Weaviate service; the optional ``models`` profile adds the CPU embedding
and reranker services with the runtime's pinned TEI contracts. These assertions read
``docker-compose.yml`` directly (hermetic, no Docker daemon needed) and, when the Docker Compose CLI
is available, re-check the authoritative rendered config. Adding a service to the default roster,
publishing a port off loopback, dropping a digest pin, or embedding a credential in
``docker-compose.yml`` fails here before it can silently change the reviewer path.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Any

import pytest
import yaml

from tests.fixtures import REPO_ROOT

COMPOSE_PATH = REPO_ROOT / "docker-compose.yml"

#: Every image must be pinned by tag AND digest; no :latest tags.
_DIGEST_PIN = re.compile(r"^[^@]+@sha256:[0-9a-f]{64}$")

#: Credential-shaped names must never appear in compose environment entries.
_CREDENTIAL = re.compile(r"(api[_-]?key|token|password|secret)")

#: The runtime's pinned model identities (healthcare_rag ingestion and retrieval constants).
_EMBEDDING_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
_EMBEDDING_REVISION = "c54f2e6e80b2d7b7de06f51cec4959f6b3e03418"
_RERANKER_MODEL_ID = "Alibaba-NLP/gte-multilingual-reranker-base"
_RERANKER_REVISION = "8215cf04918ba6f7b6a62bb44238ce2953d8831c"

#: The one service that starts on `docker compose up` (default roster); the
#: rest are gated behind the opt-in ``models`` profile.
_DEFAULT_SERVICES = {"weaviate"}
_PROFILE_SERVICES = {"embedding-service", "reranker-service"}
_PROFILE_NAME = "models"


def _docker_compose_available() -> bool:
    """True when the `docker compose` plugin subcommand actually runs."""
    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(
        ["docker", "compose", "version"], capture_output=True, text=True, check=False
    )
    return probe.returncode == 0


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))


_docker_compose_required = pytest.mark.skipif(
    not _docker_compose_available(),
    reason="docker compose (plugin subcommand) unavailable; hermetic YAML assertions still run",
)


def _services(compose: dict[str, Any]) -> dict[str, dict[str, Any]]:
    services = compose.get("services")
    assert isinstance(services, dict) and services, "docker-compose.yml must define services"
    return services


def _command(service: dict[str, Any]) -> tuple[str, ...]:
    command = service.get("command")
    if isinstance(command, list):
        return tuple(str(item) for item in command)
    if isinstance(command, str):
        return tuple(command.split())
    return ()


def test_no_fixed_names_or_restart_policies(compose: dict[str, Any]) -> None:
    """No pinned project name, no fixed volume names, no unless-stopped restart."""
    assert "name" not in compose or compose["name"] is None
    assert all(spec is None for spec in (compose.get("volumes") or {}).values())
    for name, service in _services(compose).items():
        assert service.get("restart") != "unless-stopped", (
            f"{name} must not set restart: unless-stopped"
        )
        environment = service.get("environment") or {}
        entries = environment.items() if isinstance(environment, dict) else environment
        assert not any(_CREDENTIAL.search(str(key)) for key, _ in entries), (
            f"{name} declares credential env"
        )
        command = " ".join(_command(service))
        assert "HF_TOKEN" not in command and "${HF_TOKEN" not in command, f"{name} token in command"


def test_roster_default_and_profile_gated(compose: dict[str, Any]) -> None:
    """One compose file: weaviate (default) + two profile-gated model services."""
    services = _services(compose)
    assert set(services) == _DEFAULT_SERVICES | _PROFILE_SERVICES
    assert {name for name, svc in services.items() if "profiles" not in svc} == _DEFAULT_SERVICES
    assert {
        name: tuple(svc.get("profiles", ())) for name, svc in services.items() if "profiles" in svc
    } == {"embedding-service": (_PROFILE_NAME,), "reranker-service": (_PROFILE_NAME,)}
    assert not any("generation" in name or "app" in name for name in services)
    assert "healthcare-rag-service" not in services


def test_images_and_model_identities_are_pinned(compose: dict[str, Any]) -> None:
    """No :latest tags; the model services serve the runtime's pinned identities."""
    services = _services(compose)
    for name, service in services.items():
        image = service.get("image")
        assert isinstance(image, str), f"{name} must declare an image"
        assert _DIGEST_PIN.match(image), f"{name} image is not digest-pinned: {image}"
    for name, model_id, revision in (
        ("embedding-service", _EMBEDDING_MODEL_ID, _EMBEDDING_REVISION),
        ("reranker-service", _RERANKER_MODEL_ID, _RERANKER_REVISION),
    ):
        command = _command(services[name])
        assert model_id in command and revision in command and "80" in command
        assert "/health" in str((services[name].get("healthcheck") or {}).get("test", ()))


def test_ports_bind_loopback_only(compose: dict[str, Any]) -> None:
    """No published port may bind 0.0.0.0; everything stays on 127.0.0.1."""
    for name, service in _services(compose).items():
        for entry in service.get("ports", []):
            published = entry.partition(":")[0] if isinstance(entry, str) else entry.get("host_ip")
            assert published == "127.0.0.1", f"{name} publishes off loopback"


@_docker_compose_required
def test_docker_compose_config_roster_and_loopback() -> None:
    """`docker compose config` renders only weaviate by default, three with models."""
    assert _compose_config(["--services"]) == ["weaviate"]
    assert _compose_config(["--profiles"]) == [_PROFILE_NAME]
    services = _compose_config(["--services"], profile=_PROFILE_NAME)
    assert sorted(services) == sorted(_DEFAULT_SERVICES | _PROFILE_SERVICES) and len(services) == 3
    rendered = _compose_config(["--format", "json"], profile=_PROFILE_NAME)
    assert isinstance(rendered, dict)
    for name, service in rendered["services"].items():
        for entry in service.get("ports", []):
            assert entry["host_ip"] == "127.0.0.1", f"{name} publishes off loopback"


def _compose_config(args: list[str], *, profile: str | None = None) -> Any:
    """Run `docker compose config` with the given args and parse the output."""
    command = ["docker", "compose", *(["--profile", profile] if profile else []), "config", *args]
    result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    output = result.stdout.strip()
    if "--format" in args:
        return yaml.safe_load(output)
    return [line.strip() for line in output.splitlines() if line.strip()]
