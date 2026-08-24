"""Optional OpenAI provider selection contract.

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

from healthcare_rag.bootstrap import create_owned_generator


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
    sys.modules.pop("healthcare_rag.adapters.generation.openai", None)


def test_missing_openai_sdk_is_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_openai_sdk(monkeypatch)
    with pytest.raises(ValueError, match="generation-openai") as info:
        create_owned_generator("test-key", "test-model")
    message = str(info.value)
    assert "GENERATOR=openai" in message
    assert "uv sync --locked --group generation-openai" in message
    assert isinstance(info.value.__cause__, ModuleNotFoundError)
    assert info.value.__cause__.name == "openai"
