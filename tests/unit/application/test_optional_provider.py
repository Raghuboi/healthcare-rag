"""Optional OpenAI provider selection contract (decision 06).

Selecting ``GENERATOR=openai`` without the optional ``generation-openai``
dependency group installed is a *configuration* error, not an unexpected
defect: the composition root must fail with an actionable
:class:`ValueError` naming the missing group so the CLI reports
``Configuration error: ...`` instead of the generic technical-failure
message.

The SDK is genuinely absent in the default development sync; these tests
simulate the missing import explicitly (via ``builtins.__import__``
interception) so they pass both with and without the group installed.
"""

from __future__ import annotations

import builtins
import sys

import pytest

from healthcare_rag.bootstrap import ApplicationRuntime, create_owned_generator
from healthcare_rag.settings import Settings


def _block_openai_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import openai`` raise ``ModuleNotFoundError`` for this test."""
    real_import = builtins.__import__

    def guarded(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "openai" or name.startswith("openai."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)
    # Force the adapter module to re-execute its imports: if another test in
    # this session already imported it (group installed), the cached module
    # would skip the intercepted ``openai`` import.
    sys.modules.pop("healthcare_rag.adapters.generation.openai", None)


def test_missing_openai_sdk_is_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_openai_sdk(monkeypatch)
    with pytest.raises(ValueError, match="generation-openai") as info:
        create_owned_generator("test-key", "test-model")
    message = str(info.value)
    assert "GENERATOR=openai" in message
    assert "uv sync --locked --group generation-openai" in message
    # The missing SDK is preserved as the cause, not swallowed.
    assert isinstance(info.value.__cause__, ModuleNotFoundError)
    assert info.value.__cause__.name == "openai"


@pytest.mark.asyncio
async def test_runtime_start_reports_missing_sdk_as_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_openai_sdk(monkeypatch)
    runtime = ApplicationRuntime(Settings(generator="openai", openai_api_key="test-key"))
    with pytest.raises(ValueError, match="generation-openai"):
        await runtime.start()
    await runtime.close()


def test_unrelated_missing_module_is_not_reclassified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the missing ``openai`` SDK is a configuration error."""
    real_import = builtins.__import__

    def guarded(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "healthcare_rag.adapters.generation.openai":
            # Simulate a defect where the adapter itself fails to import for
            # an unrelated reason (never the missing SDK).
            raise ModuleNotFoundError(
                "No module named 'some_internal_module'",
                name="some_internal_module",
            )
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(ModuleNotFoundError, match="some_internal_module"):
        create_owned_generator("test-key", "test-model")
