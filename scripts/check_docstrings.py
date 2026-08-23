#!/usr/bin/env python3
"""Fail closed on missing or filler production contract docstrings.

The narrow public-surface rule: documentation is required for the module,
public classes, public top-level functions, and public methods — the
surfaces a reviewer, operator, or caller sees. Private helpers (leading
underscore), dunder methods, properties, abstract methods, overloads, and
ellipsis-only stubs are exempt by design: internal plumbing does not need
contract prose, and requiring it produced churn without review value.

Content expectations beyond presence (healthcare authority rules, trust
transitions, lifecycle ownership, ranking/fusion math, failure mapping,
non-obvious privacy constraints) are documented inline where they exist;
this checker enforces that the public surface is documented at all.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

_EXEMPT_DECORATORS = {"abstractmethod", "overload", "property"}


def _decorator_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _is_private(name: str) -> bool:
    return name.startswith("_")


def _is_exempt(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if _is_private(node.name):
        return True
    if node.name.startswith("__") and node.name.endswith("__"):
        return True
    decorators = {_decorator_name(item) for item in node.decorator_list}
    if decorators & _EXEMPT_DECORATORS:
        return True
    return (
        len(node.body) == 1
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and node.body[0].value.value is Ellipsis
    )


def violations(path: Path) -> list[str]:
    """Return stable violations for the required public surfaces only."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    errors: list[str] = []
    module_doc = ast.get_docstring(tree, clean=True)
    if not module_doc or len(module_doc.strip()) < 15:
        errors.append(f"{path}:1: module docstring missing or filler")

    def inspect_body(body: list[ast.stmt], *, owner: str | None = None) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                if _is_private(node.name):
                    continue
                doc = ast.get_docstring(node, clean=True)
                if not doc or len(doc.strip()) < 15:
                    errors.append(
                        f"{path}:{node.lineno}: class {node.name} docstring missing or filler"
                    )
                inspect_body(node.body, owner=node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _is_exempt(node):
                    continue
                doc = ast.get_docstring(node, clean=True)
                qualified = f"{owner}.{node.name}" if owner else node.name
                if not doc or len(doc.strip()) < 15:
                    errors.append(
                        f"{path}:{node.lineno}: callable {qualified} docstring missing or filler"
                    )

    inspect_body(tree.body)
    return errors


def check(root: Path) -> list[str]:
    """Scan production Python files in stable path order."""
    errors: list[str] = []
    for path in sorted(root.rglob("*.py")):
        errors.extend(violations(path))
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("src/healthcare_rag"))
    args = parser.parse_args()
    errors = check(args.root)
    if errors:
        print("\n".join(errors))
        raise SystemExit(1)
    print("Docstring contract check passed")


if __name__ == "__main__":
    main()
