"""No import-time file/network/model I/O in production modules (Plan 011).

Importing ``healthcare_rag`` must never open files, touch the network, or
construct model clients.  The detector is a semantic AST analysis of the
module statements that actually execute at import time: calls inside
function/lambda bodies and ``if __name__ == "__main__":`` guards are
deferred and therefore not violations.  Decorators, default arguments,
class decorators/bases, and class-body statements DO execute at import
time and are violations.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

from tests.architecture._import_audit import SRC, import_time_io_calls


def test_no_import_time_file_network_or_model_io() -> None:
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for call_name, lineno in import_time_io_calls(tree):
            violations.append(f"{path.relative_to(SRC)}:{lineno} {call_name}()")
    assert violations == [], "\n".join(violations)


def test_detector_flags_top_level_io(tmp_path: Path) -> None:
    module = tmp_path / "bad.py"
    module.write_text("value = open('data.txt').read()\n")
    assert import_time_io_calls(ast.parse(module.read_text()))


def test_detector_ignores_io_inside_function_bodies(tmp_path: Path) -> None:
    module = tmp_path / "fine.py"
    module.write_text("def load():\n    return open('data.txt').read()\n")
    assert not import_time_io_calls(ast.parse(module.read_text()))


def test_detector_ignores_io_inside_main_guard(tmp_path: Path) -> None:
    module = tmp_path / "fine.py"
    module.write_text('if __name__ == "__main__":\n    open("data.txt")\n')
    assert not import_time_io_calls(ast.parse(module.read_text()))


def test_detector_ignores_io_inside_class_method_bodies(tmp_path: Path) -> None:
    module = tmp_path / "fine.py"
    module.write_text("class Thing:\n    def load(self) -> str:\n        return open('x').read()\n")
    assert not import_time_io_calls(ast.parse(module.read_text()))


def test_detector_flags_io_in_function_decorators(tmp_path: Path) -> None:
    module = tmp_path / "bad.py"
    module.write_text("@register(open('registry.txt'))\ndef load() -> None:\n    pass\n")
    assert import_time_io_calls(ast.parse(module.read_text()))


def test_detector_flags_io_in_default_args(tmp_path: Path) -> None:
    module = tmp_path / "bad.py"
    module.write_text("def load(cache=open('cache.txt').read()) -> None:\n    pass\n")
    assert import_time_io_calls(ast.parse(module.read_text()))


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


def test_detector_ignores_io_under_both_main_guard_orders(tmp_path: Path) -> None:
    module = tmp_path / "fine.py"
    module.write_text(
        'if __name__ == "__main__":\n'
        '    open("a.txt")\n'
        'if "__main__" == __name__:\n'
        '    open("b.txt")\n'
    )
    assert not import_time_io_calls(ast.parse(module.read_text()))


def test_detector_flags_io_under_non_equality_main_guard(tmp_path: Path) -> None:
    module = tmp_path / "bad.py"
    module.write_text('if __name__ != "__main__":\n    open("a.txt")\n')
    assert import_time_io_calls(ast.parse(module.read_text()))


def test_detector_ignores_io_in_standalone_lambda_bodies(tmp_path: Path) -> None:
    module = tmp_path / "fine.py"
    module.write_text("load = lambda: open('x').read()\n")
    assert not import_time_io_calls(ast.parse(module.read_text()))


def test_detector_flags_io_in_immediately_invoked_lambdas(tmp_path: Path) -> None:
    module = tmp_path / "bad.py"
    module.write_text("value = (lambda: open('x').read())()\n")
    assert import_time_io_calls(ast.parse(module.read_text()))
