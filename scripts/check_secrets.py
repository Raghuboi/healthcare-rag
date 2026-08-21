"""Fail when tracked text files contain high-confidence credential patterns."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_PATTERNS: tuple[tuple[str, re.Pattern[bytes]], ...] = (
    ("OpenAI-style API key", re.compile(rb"sk-[A-Za-z0-9_-]{20,}")),
    ("GitHub token", re.compile(rb"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("AWS access key", re.compile(rb"AKIA[0-9A-Z]{16}")),
    ("private key", re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)
_SKIP_SUFFIXES = {".docx", ".pdf", ".lock", ".png", ".jpg", ".jpeg"}
_SELF = Path("scripts/check_secrets.py")


def candidate_files() -> tuple[Path, ...]:
    commands = (
        ["git", "ls-files", "-z"],
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
    )
    raw_paths: list[bytes] = []
    for command in commands:
        result = subprocess.run(command, check=True, capture_output=True)
        raw_paths.extend(raw for raw in result.stdout.split(b"\0") if raw)
    return tuple(dict.fromkeys(Path(raw.decode()) for raw in raw_paths))


def scan(paths: tuple[Path, ...]) -> list[str]:
    findings: list[str] = []
    for path in paths:
        if path == _SELF or path.suffix.casefold() in _SKIP_SUFFIXES or not path.is_file():
            continue
        content = path.read_bytes()
        if b"\0" in content:
            continue
        for label, pattern in _PATTERNS:
            if pattern.search(content):
                findings.append(f"{path}: possible {label}")
    return findings


def main() -> None:
    findings = scan(candidate_files())
    if findings:
        raise SystemExit("\n".join(findings))
    print("Secret scan passed")


if __name__ == "__main__":
    main()
