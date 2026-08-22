#!/usr/bin/env python3
"""Fail closed on missing or filler production contract docstrings."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

_EXEMPT_DECORATORS = {"abstractmethod", "overload"}


def _decorator_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _is_exempt(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if node.name.startswith("__") and node.name.endswith("__"):
        return True
    decorators = {_decorator_name(item) for item in node.decorator_list}
    if decorators & _EXEMPT_DECORATORS:
        return True
    if (
        len(node.body) == 1
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and node.body[0].value.value is Ellipsis
    ):
        return True
    return "property" in decorators and len(node.body) == 1 and isinstance(node.body[0], ast.Return)


def violations(path: Path) -> list[str]:
    """Return stable violations for modules/classes/top-level functions/methods."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    errors: list[str] = []
    module_doc = ast.get_docstring(tree, clean=True)
    if not module_doc or len(module_doc.strip()) < 15:
        errors.append(f"{path}:1: module docstring missing or filler")

    def inspect_body(body: list[ast.stmt], *, owner: str | None = None) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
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
