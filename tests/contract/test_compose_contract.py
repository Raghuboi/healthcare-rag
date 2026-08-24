"""Focused compose contract for the opt-in ``models`` profile.

The default stack must stay exactly the digest-pinned loopback Weaviate
service; the optional ``models`` profile adds the CPU embedding and reranker
services with the runtime's pinned TEI contracts. These assertions read
``docker-compose.yml`` directly (hermetic, no Docker daemon needed) and, when
the Docker Compose CLI is available, re-check the authoritative rendered
config.

Adding a service to the default roster, publishing a port off loopback,
dropping a digest pin, or embedding a credential in ``docker-compose.yml``
fails here before it can silently change the reviewer path.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Any

import pytest
import yaml

from tests.support.paths import REPO_ROOT

COMPOSE_PATH = REPO_ROOT / "docker-compose.yml"

#: Every image must be pinned by tag AND digest; no :latest tags.
_DIGEST_PIN = re.compile(r"^[^@]+@sha256:[0-9a-f]{64}$")

#: Credential-shaped names must never appear in compose environment entries.
_CREDENTIAL = re.compile(r"(api[_-]?key|token|password|secret)")

#: The runtime's pinned model identities (src/healthcare_rag ingestion and
#: retrieval constants) that the profile services must serve.
_EMBEDDING_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
_EMBEDDING_REVISION = "c54f2e6e80b2d7b7de06f51cec4959f6b3e03418"
_RERANKER_MODEL_ID = "Alibaba-NLP/gte-multilingual-reranker-base"
_RERANKER_REVISION = "8215cf04918ba6f7b6a62bb44238ce2953d8831c"

#: The one service that starts on `docker compose up` (default roster).
_DEFAULT_SERVICES = {"weaviate"}
#: The services gated behind the opt-in profile.
_PROFILE_SERVICES = {"embedding-service", "reranker-service"}
_PROFILE_NAME = "models"


def _docker_compose_available() -> bool:
    """True when the `docker compose` plugin subcommand actually runs."""
    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(
        ["docker", "compose", "version"],
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.returncode == 0


pytestmark = pytest.mark.skipif(
    not _docker_compose_available(),
    reason="docker compose (plugin subcommand) unavailable",
)


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    """Load docker-compose.yml once per module (hermetic YAML, no Docker)."""
    return yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))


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


def test_no_fixed_project_name(compose: dict[str, Any]) -> None:
    """The compose file must not pin a project name (compose derives it)."""
    assert "name" not in compose or compose["name"] is None


def test_service_roster(compose: dict[str, Any]) -> None:
    """One compose file: weaviate (default) + two profile-gated model services."""
    assert set(_services(compose)) == _DEFAULT_SERVICES | _PROFILE_SERVICES


def test_default_roster_stays_weaviate_only(compose: dict[str, Any]) -> None:
    """`docker compose up` must not start the model services by default."""
    default = {
        name: service for name, service in _services(compose).items() if "profiles" not in service
    }
    assert set(default) == _DEFAULT_SERVICES


def test_models_profile_gates_both_model_services(compose: dict[str, Any]) -> None:
    """Both model services live only behind the `models` profile."""
    gated = {
        name: tuple(service.get("profiles", ()))
        for name, service in _services(compose).items()
        if "profiles" in service
    }
    assert gated == {
        "embedding-service": (_PROFILE_NAME,),
        "reranker-service": (_PROFILE_NAME,),
    }


def test_no_fixed_volume_names(compose: dict[str, Any]) -> None:
    """Volumes are project-scoped: no fixed names in the file."""
    volumes = compose.get("volumes") or {}
    for name, spec in volumes.items():
        assert spec is None, f"volume {name} must not pin a fixed name"


def test_no_restart_unless_stopped(compose: dict[str, Any]) -> None:
    """No service may use `restart: unless-stopped` (compose cleanup contract)."""
    for name, service in _services(compose).items():
        assert service.get("restart") != "unless-stopped", (
            f"{name} must not set restart: unless-stopped"
        )


def test_all_images_are_digest_pinned(compose: dict[str, Any]) -> None:
    """No :latest tags: every image carries a full sha256 digest pin."""
    for name, service in _services(compose).items():
        image = service.get("image")
        assert isinstance(image, str), f"{name} must declare an image"
        assert _DIGEST_PIN.match(image), f"{name} image is not digest-pinned: {image}"


def test_all_published_ports_bind_loopback_only(compose: dict[str, Any]) -> None:
    """No published port may bind 0.0.0.0; everything stays on 127.0.0.1."""
    for name, service in _services(compose).items():
        for entry in service.get("ports", []):
            if isinstance(entry, str):
                published, _, _ = entry.partition(":")
                assert published == "127.0.0.1", f"{name} publishes off loopback: {entry}"
            elif isinstance(entry, dict):
                assert entry.get("host_ip") == "127.0.0.1", f"{name} publishes off loopback"


def test_no_app_or_generation_container(compose: dict[str, Any]) -> None:
    """The profile adds model services only, never an app/generation container."""
    names = set(_services(compose))
    assert not any("generation" in name or "app" in name for name in names)
    assert "healthcare-rag-service" not in names


def test_no_credentials_in_compose(compose: dict[str, Any]) -> None:
    """docker-compose.yml carries no credential-shaped env keys or token passthrough."""
    for name, service in _services(compose).items():
        environment = service.get("environment") or {}
        entries = environment.items() if isinstance(environment, dict) else environment
        for key, _value in entries:
            key_text = str(key)
            assert not _CREDENTIAL.search(key_text), f"{name} declares credential env {key_text}"
        command = " ".join(_command(service))
        assert "HF_TOKEN" not in command, f"{name} command embeds a token"
        assert "${HF_TOKEN" not in command, f"{name} passes a token through the command"


def test_embedding_service_pins_runtime_identity(compose: dict[str, Any]) -> None:
    """The embedding service serves the pinned model revision on /embed."""
    service = _services(compose)["embedding-service"]
    command = _command(service)
    assert _EMBEDDING_MODEL_ID in command
    assert _EMBEDDING_REVISION in command
    assert "80" in command  # container port matched by the loopback publish
    healthcheck = service.get("healthcheck") or {}
    assert "/health" in str(healthcheck.get("test", ()))


def test_reranker_service_pins_runtime_identity(compose: dict[str, Any]) -> None:
    """The reranker service serves the pinned cross-encoder revision on /rerank."""
    service = _services(compose)["reranker-service"]
    command = _command(service)
    assert _RERANKER_MODEL_ID in command
    assert _RERANKER_REVISION in command
    assert "80" in command
    healthcheck = service.get("healthcheck") or {}
    assert "/health" in str(healthcheck.get("test", ()))


def test_docker_compose_config_renders_default_roster() -> None:
    """`docker compose config` (client-side) renders only weaviate by default."""
    assert _compose_config(["--services"]) == ["weaviate"]


def test_docker_compose_config_profile_roster() -> None:
    """The rendered profile roster is exactly three services with models active."""
    assert _compose_config(["--profiles"]) == [_PROFILE_NAME]
    services = _compose_config(["--services"], profile=_PROFILE_NAME)
    assert sorted(services) == sorted(_DEFAULT_SERVICES | _PROFILE_SERVICES)
    assert len(services) == 3


def test_docker_compose_config_rendered_ports_are_loopback() -> None:
    """The rendered config publishes every port on 127.0.0.1 only."""
    rendered = _compose_config(["--format", "json"], profile=_PROFILE_NAME)
    assert isinstance(rendered, dict)
    for name, service in rendered["services"].items():
        for entry in service.get("ports", []):
            assert entry["host_ip"] == "127.0.0.1", f"{name} publishes off loopback"


def _compose_config(args: list[str], *, profile: str | None = None) -> Any:
    """Run `docker compose config` with the given args and parse the output."""
    command = ["docker", "compose"]
    if profile is not None:
        command.extend(["--profile", profile])
    result = subprocess.run(
        [*command, "config", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    output = result.stdout.strip()
    if "--format" in args:
        return yaml.safe_load(output)
    return [line.strip() for line in output.splitlines() if line.strip()]
