"""Shared AST audit helpers for the architecture contract tests (Plan 011).

The detectors here are deliberately semantic (AST walks), never source-text
greps, so docstrings, comments, and variable names cannot accidentally trip
them.  Every detector is exercised against deliberate fixture violations in
its own test module so a regression in the detector itself fails the suite.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from tests.support.paths import REPO_ROOT

SRC = REPO_ROOT / "src" / "healthcare_rag"

#: Provider SDK packages that must live only in named adapter modules.
PROVIDER_MODULES = (
    "openai",
    "docling",
    "docling_core",
    "huggingface_hub",
    "numpy",
    "sentence_transformers",
    "transformers",
    "torch",
    "torchvision",
)

#: Attribute-call names that perform file/network/model I/O at import time.
_IO_ATTR_CALLS = {
    "read_text",
    "read_bytes",
    "write_text",
    "write_bytes",
    "read",
    "write",
    "mkdir",
    "unlink",
    "remove",
    "rename",
    "rmdir",
    "glob",
    "iterdir",
    "listdir",
    "load",
    "dump",
    "connect",
    "run",
    "check_call",
    "check_output",
    "Popen",
    "get",
    "post",
    "request",
    "AsyncOpenAI",
    "OpenAI",
    "Client",
    "touch",
}

#: Bare-name calls that perform file/network/code I/O at import time.
_IO_NAME_CALLS = {"open", "eval", "exec"}

#: Substrings that betray a hard-coded data/docs/corpus path literal.
_DATA_PATH_MARKERS = ("data/", "docs/", "corpus/", "/data", "/docs")


def imported_modules(path: Path) -> list[str]:
    """Every static or literal dynamic import target in ``path``.

    TYPE_CHECKING imports are deliberately NOT skipped: a provider SDK import
    hidden behind ``if TYPE_CHECKING`` still violates the architecture. Literal
    ``import_module("provider")`` calls are included for optional adapters.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
        elif isinstance(node, ast.Call) and node.args:
            is_import_module = (
                isinstance(node.func, ast.Name) and node.func.id == "import_module"
            ) or (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            first_argument = node.args[0]
            if (
                is_import_module
                and isinstance(first_argument, ast.Constant)
                and isinstance(first_argument.value, str)
            ):
                modules.append(first_argument.value)
    return modules


def _is_main_guard(test: ast.expr) -> bool:
    """True when ``test`` defers execution to the ``__main__`` script context.

    Only the equality form in either operand order counts:
    ``__name__ == "__main__"`` or ``"__main__" == __name__``.  A ``!=`` guard
    does NOT defer: when the module is imported, ``__name__ != "__main__"``
    is true and the block executes at import time.
    """
    if not (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and len(test.comparators) == 1
        and isinstance(test.ops[0], ast.Eq)
    ):
        return False
    left, right = test.left, test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    ) or (
        isinstance(left, ast.Constant)
        and left.value == "__main__"
        and isinstance(right, ast.Name)
        and right.id == "__name__"
    )


def _iter_import_time_nodes(tree: ast.Module) -> Iterator[ast.AST]:
    """Yield every node that executes at import time, exactly once.

    Execution-accurate scoping:

    * module top level: ordinary statements, and statements nested inside
      top-level ``if``/``try``/``with``/``for``/``while`` blocks, execute at
      import time;
    * ``def``/``async def``: only decorators, positional/keyword defaults
      and (when evaluated) annotations run at import time -- the body never
      does;
    * ``class``: decorators, bases, keywords, and every class-BODY statement
      run at import time (class bodies execute); methods inside the class
      keep the function rule (decorators/defaults only);
    * lambda: the body is deferred unless the lambda is immediately invoked
      by an import-time call expression; lambda defaults still evaluate at
      creation time;
    * ``if __name__ == "__main__"`` (either operand order, equality only)
      skips the body; the else branch still executes at import time.
    """
    annotations_evaluated = not any(
        isinstance(stmt, ast.ImportFrom)
        and stmt.module == "__future__"
        and any(alias.name == "annotations" for alias in stmt.names)
        for stmt in tree.body
    )

    def walk(node: ast.AST) -> Iterator[ast.AST]:
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                yield from walk(dec)
            for default in node.args.defaults:
                yield from walk(default)
            for default in node.args.kw_defaults:
                if default is not None:
                    yield from walk(default)
            if annotations_evaluated:
                for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                    if arg.annotation is not None:
                        yield from walk(arg.annotation)
                for vararg in (node.args.vararg, node.args.kwarg):
                    if vararg is not None and vararg.annotation is not None:
                        yield from walk(vararg.annotation)
                if node.returns is not None:
                    yield from walk(node.returns)
            return  # never the function body
        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                yield from walk(dec)
            for base in node.bases:
                yield from walk(base)
            for keyword in node.keywords:
                yield from walk(keyword.value)
            for body_stmt in node.body:
                yield from walk(body_stmt)
            return
        if isinstance(node, ast.Lambda):
            # Defaults evaluate when the lambda object is created; the body
            # runs only when the lambda is called later.
            for default in node.args.defaults:
                yield from walk(default)
            for default in node.args.kw_defaults:
                if default is not None:
                    yield from walk(default)
            return
        if isinstance(node, ast.If) and _is_main_guard(node.test):
            for else_stmt in node.orelse:
                yield from walk(else_stmt)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Lambda):
            # An immediately-invoked lambda executes at import time.
            yield from walk(node.func.body)
        for child in ast.iter_child_nodes(node):
            yield from walk(child)

    for stmt in tree.body:
        yield from walk(stmt)


def import_time_io_calls(tree: ast.Module) -> list[tuple[str, int]]:
    """``(call_name, lineno)`` pairs of import-time I/O-like calls."""
    flagged: list[tuple[str, int]] = []
    for node in _iter_import_time_nodes(tree):
        if not isinstance(node, ast.Call):
            continue
        name: str | None = None
        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            name = node.func.attr
        if name is not None and (name in _IO_ATTR_CALLS or name in _IO_NAME_CALLS):
            flagged.append((name, node.lineno))
    return flagged


def import_time_strings(tree: ast.Module) -> list[str]:
    """String constants at import time (module/class level, defaults, etc.)."""
    return [
        node.value
        for node in _iter_import_time_nodes(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def looks_like_data_path(text: str) -> bool:
    """True when ``text`` hard-codes a data/docs/corpus path fragment."""
    lowered = text.lower()
    return any(marker in lowered for marker in _DATA_PATH_MARKERS)


#: Modules allowed to configure the root logger (process entry points only).
ALLOWED_BASIC_CONFIG = {"cli/interactive.py"}


def _is_basic_config_call(call: ast.Call) -> bool:
    """True when ``call`` invokes ``logging.basicConfig`` (any import style)."""
    if isinstance(call.func, ast.Attribute) and call.func.attr == "basicConfig":
        return True
    return isinstance(call.func, ast.Name) and call.func.id == "basicConfig"


def basic_config_calls(root: Path, allowed: set[str]) -> list[tuple[str, int]]:
    """``(relative_path, lineno)`` pairs of ``basicConfig`` calls outside ``allowed``.

    The process boundary owns logging configuration; library modules must use
    named loggers only.  ``cli/interactive.py`` is the interactive process
    entry point and is the single allowed caller.
    """
    offenders: list[tuple[str, int]] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_basic_config_call(node):
                relative = str(path.relative_to(root))
                if relative not in allowed:
                    offenders.append((relative, node.lineno))
    return offenders
