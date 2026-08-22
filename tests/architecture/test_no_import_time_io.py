"""No import-time I/O and no top-level data-path assumptions in production.

Protected risks: importing ``healthcare_rag`` must never open files, touch
the network, or construct model clients, and production modules must not
hard-code ``data/``/``docs/`` path literals at import time (resources resolve
through ``settings``/``importlib.resources`` since the ``src/`` layout migration
migration).  Import Linter cannot express either rule -- they are not
dependency-direction contracts -- so these semantic AST scans are the
executable statements of the boundary.

The detector only inspects statements that actually execute at import time:
calls inside function/lambda bodies and ``if __name__ == "__main__":`` guards
are deferred and therefore not violations; decorators, default arguments,
class decorators/bases, and class-body statements DO execute at import time
and are violations.  Every detector distinction is exercised against
deliberate fixture violations below so a regression in the detector itself
fails the suite.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest

from tests.architecture._import_audit import (
    SRC,
    import_time_io_calls,
    import_time_strings,
    looks_like_data_path,
)


def test_no_import_time_file_network_or_model_io() -> None:
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for call_name, lineno in import_time_io_calls(tree):
            violations.append(f"{path.relative_to(SRC)}:{lineno} {call_name}()")
    assert violations == [], "\n".join(violations)


def test_no_top_level_data_path_assumptions_in_production() -> None:
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for text in import_time_strings(tree):
            if looks_like_data_path(text):
                violations.append(f"{path.relative_to(SRC)}: {text!r}")
    assert violations == [], "\n".join(violations)


#: Fixture violations the detector MUST flag, with the exact call sequence.
_FLAGGED_IO_CASES: list[tuple[str, list[str]]] = [
    ("value = open('data.txt').read()\n", ["open", "read"]),
    ("@register(open('registry.txt'))\ndef load() -> None:\n    pass\n", ["open"]),
    ("def load(cache=open('cache.txt').read()) -> None:\n    pass\n", ["open", "read"]),
    ("if __name__ != '__main__':\n    open('a.txt')\n", ["open"]),
    ("value = (lambda: open('x').read())()\n", ["open", "read"]),
]

#: Fixture violations the detector MUST ignore (execution is deferred).
_IGNORED_IO_CASES: list[str] = [
    "def load():\n    return open('data.txt').read()\n",
    'if __name__ == "__main__":\n    open("a.txt")\n',
    'if "__main__" == __name__:\n    open("b.txt")\n',
    "class Thing:\n    def load(self) -> str:\n        return open('x').read()\n",
    "load = lambda: open('x').read()\n",
]


@pytest.mark.parametrize(
    ("source", "expected"),
    _FLAGGED_IO_CASES,
    ids=["top-level", "decorator", "default-arg", "non-equality-guard", "iife-lambda"],
)
def test_detector_flags_import_time_io(source: str, expected: list[str], tmp_path: Path) -> None:
    module = tmp_path / "bad.py"
    module.write_text(source)
    calls = import_time_io_calls(ast.parse(module.read_text()))
    assert Counter(name for name, _ in calls) == Counter(expected), calls


@pytest.mark.parametrize(
    "source",
    _IGNORED_IO_CASES,
    ids=["function-body", "main-guard", "main-guard-reversed", "method-body", "lambda-body"],
)
def test_detector_ignores_deferred_io(source: str, tmp_path: Path) -> None:
    module = tmp_path / "fine.py"
    module.write_text(source)
    assert not import_time_io_calls(ast.parse(module.read_text()))


def test_detector_flags_io_in_class_decorators_bases_and_bodies(tmp_path: Path) -> None:
    module = tmp_path / "bad.py"
    module.write_text(
        "@decorate(open('decorator.txt'))\n"
        "class Thing(Base(open('base.txt'))):\n"
        "    CATALOG = open('catalog.txt').read_text()\n"
    )
    calls = import_time_io_calls(ast.parse(module.read_text()))
    # decorator open, base open, class-body open + read_text
    assert Counter(name for name, _ in calls) == Counter({"open": 3, "read_text": 1}), calls


def test_detector_ignores_io_in_method_bodies_inside_flagged_class(
    tmp_path: Path,
) -> None:
    module = tmp_path / "mixed.py"
    module.write_text(
        "class Thing(Base(open('base.txt'))):\n"
        "    def load(self) -> str:\n"
        "        return open('method.txt').read()\n"
    )
    calls = import_time_io_calls(ast.parse(module.read_text()))
    assert [name for name, _ in calls] == ["open"], calls  # base only, not method body


def test_detector_flags_module_level_data_path(tmp_path: Path) -> None:
    module = tmp_path / "bad.py"
    module.write_text('DATA_PATH = "data/chunks_lipitor.json"\n')
    tree = ast.parse(module.read_text())
    assert any(looks_like_data_path(text) for text in import_time_strings(tree))


def test_detector_ignores_data_path_inside_functions(tmp_path: Path) -> None:
    module = tmp_path / "fine.py"
    module.write_text('def resolve():\n    return Path("data") / "x.json"\n')
    tree = ast.parse(module.read_text())
    assert not any(looks_like_data_path(text) for text in import_time_strings(tree))
