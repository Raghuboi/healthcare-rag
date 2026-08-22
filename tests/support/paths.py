"""Shared repository-root resolution for tests moved into subdirectories.

Test files under ``tests/<cohort>/`` (and helpers under ``tests/support/``) can
no longer use ``Path(__file__).resolve().parents[1]`` to reach the repository
root.  Import ``REPO_ROOT`` from here instead so a future taxonomy move does
not silently break wheel-build cwd, script-path, or source-tree assertions.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
