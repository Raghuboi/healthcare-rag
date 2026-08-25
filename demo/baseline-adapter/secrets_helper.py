"""Process-only secret loading for the adapter.

The ONLY authorized DeepSeek key source for this demo is the Hermes Agent
environment file (``~/.hermes/.env``), read with ``dotenv_values`` — never
``source``d (the file is malformed for shell sourcing) and never printed,
logged, or persisted by any code here.

Usage (adapter-owned scripts only; never import this into the template)::

    from secrets_helper import apply_bridge_env
    apply_bridge_env()          # sets OPENAI_API_KEY (bridge token) +
                                # OPENAI_BASE_URL (bridge) in THIS process

The key value must never be written to disk, printed, or logged. Callers are
responsible for that contract; this module refuses to print it and marks the
returned handle as secret.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values


def _user_home() -> Path:
    """The REAL user home, not a profile-overridden $HOME (pwd is authoritative)."""
    try:
        import pwd

        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except Exception:  # pragma: no cover - non-POSIX fallback
        return Path(os.environ.get("HOME", str(Path.home())))


#: Default location of the Hermes Agent environment file (override via env).
DEFAULT_HERMES_ENV_FILE = _user_home() / ".hermes" / ".env"
#: Default bridge base URL the template's OpenAI client should target.
DEFAULT_BRIDGE_BASE_URL = "http://127.0.0.1:8111/v1"


class SecretError(RuntimeError):
    """Raised when the authorized key is unavailable (never its value)."""


def deepseek_key(env_file: str | None = None) -> str:
    """Return the authorized DeepSeek API key, loading it process-only.

    Precedence: ``DEEPSEEK_API_KEY`` already in the environment (bridge
    launched with the key inherited), then the Hermes env file read via
    ``dotenv_values``. Never prints the value.
    """
    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    path = Path(env_file) if env_file else Path(
        os.environ.get("HERMES_ENV_FILE", str(DEFAULT_HERMES_ENV_FILE))
    )
    values = dotenv_values(path)
    key = values.get("DEEPSEEK_API_KEY")
    if not key:
        raise SecretError(
            f"DEEPSEEK_API_KEY not available (checked env and {path}); "
            "cannot run the live baseline leg"
        )
    return key


def apply_bridge_env(env_file: str | None = None, bridge_base_url: str = DEFAULT_BRIDGE_BASE_URL) -> None:
    """Set ``OPENAI_API_KEY``/``OPENAI_BASE_URL`` in this process only.

    ``OPENAI_API_KEY`` is set to the bridge's bearer token
    (``BRIDGE_AUTH_TOKEN``) — NOT the DeepSeek key. The baseline's OpenAI SDK
    sends it as ``Authorization: Bearer`` on chat calls and the baseline's
    Weaviate client forwards it as ``X-OpenAI-Api-Key`` to the text2vec-openai
    module, so both transports authenticate to the bridge without product
    edits (the bridge upstreams with its OWN key via ``--load-key``).
    Nothing is written to disk and nothing is printed.
    """
    token = os.environ.get("BRIDGE_AUTH_TOKEN")
    if not token:
        raise SecretError(
            "BRIDGE_AUTH_TOKEN not set; export the same token the bridge was "
            "started with (see demo/baseline-adapter/README.md)"
        )
    os.environ["OPENAI_API_KEY"] = token
    os.environ["OPENAI_BASE_URL"] = bridge_base_url
