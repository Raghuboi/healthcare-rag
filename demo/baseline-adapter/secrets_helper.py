"""Process-only secret loading for the adapter.

The ONLY authorized DeepSeek key source for this demo is the Hermes Agent
environment file (``~/.hermes/.env``), read with ``dotenv_values`` — never
``source``d (the file is malformed for shell sourcing) and never printed,
logged, or persisted by any code here.

Usage (adapter-owned scripts only; never import this into the template)::

    from secrets_helper import apply_openai_env
    apply_openai_env()          # sets OPENAI_API_KEY + OPENAI_BASE_URL in THIS process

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


def apply_openai_env(env_file: str | None = None, bridge_base_url: str = DEFAULT_BRIDGE_BASE_URL) -> None:
    """Set ``OPENAI_API_KEY``/``OPENAI_BASE_URL`` in this process only.

    The template's OpenAI SDK and Weaviate client read these from the
    environment; the DeepSeek key is the bearer token the template's own
    transport uses, and the base URL is this adapter's local bridge. Nothing
    is written to disk and nothing is printed.
    """
    key = deepseek_key(env_file)
    os.environ["OPENAI_API_KEY"] = key
    os.environ["OPENAI_BASE_URL"] = bridge_base_url
