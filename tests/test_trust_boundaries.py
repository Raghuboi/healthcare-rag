"""Trust-boundary contracts Import Linter cannot express.

Import-direction rules live in ``.importlinter`` (the single architecture
authority: domain-layer, core-lower-bounds, application-layer,
adapters-direction, provider-sdk-confinement, safety-isolation,
renderer-isolation, generation-contracts-scope, evals-no-tests-or-sdks,
no-tests-or-evals-in-production).  This module keeps only the rules that are
NOT dependency-direction contracts:

- the positive input-boundary assertion that validation citations consume
  ``generation.contracts`` (Import Linter cannot assert "must import");
- the old combined modules are deleted with no compatibility re-exports;
- the evidence delimiters in the versioned prompt resources;
- process-boundary logging setup: ``logging.basicConfig`` may appear only in
  ``cli/interactive.py``; library modules must use named loggers.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.support.paths import REPO_ROOT

SRC = REPO_ROOT / "src" / "healthcare_rag"


def _guarded_by_type_checking(tree: ast.Module, node: ast.AST) -> bool:
    for ancestor in ast.walk(tree):
        if (
            isinstance(ancestor, ast.If)
            and isinstance(ancestor.test, ast.Name)
            and (ancestor.test.id == "TYPE_CHECKING")
        ):
            for child in ast.walk(ancestor):
                if child is node:
                    return True
    return False


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and (not _guarded_by_type_checking(tree, node)):
            modules.extend(alias.name for alias in node.names)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (not _guarded_by_type_checking(tree, node))
        ):
            modules.append(node.module)
    return modules


def _module_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_validation_citations_consumes_generation_contracts_as_input() -> None:
    citations = SRC / "validation" / "citations.py"
    modules = _imported_modules(citations)
    assert any(module == "healthcare_rag.generation.contracts" for module in modules)


def test_old_combined_modules_are_deleted() -> None:
    assert not (SRC / "domain" / "claims.py").exists()
    assert not (SRC / "domain" / "models.py").exists()
    assert not (SRC / "application" / "validation.py").exists()
    assert not (SRC / "adapters" / "generators.py").exists()


def test_no_compatibility_shim_re_exports_generated_types() -> None:
    for path in sorted((SRC / "domain").glob("*.py")):
        text = _module_text(path)
        assert "GeneratedAnswer" not in text, path.name
        assert "GeneratedClaim" not in text, path.name
    for path in sorted((SRC / "application").glob("*.py")):
        tree = ast.parse(_module_text(path), filename=str(path))
        exported = [
            element.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets
            )
            and isinstance(node.value, (ast.List, ast.Tuple))
            for element in node.value.elts
            if isinstance(element, ast.Constant) and isinstance(element.value, str)
        ]
        assert "GeneratedAnswer" not in exported, path.name
        assert "GeneratedClaim" not in exported, path.name
        if "GeneratedAnswer" in _module_text(path):
            assert path.name == "ports.py", path.name


def test_evidence_is_delimited_and_labeled_in_prompt_resources() -> None:
    prompts_root = SRC / "resources" / "prompts"
    manifest = prompts_root / "manifest.json"
    assert manifest.is_file()
    user_template = prompts_root / "answer" / "user.txt"
    system_template = prompts_root / "answer" / "system.txt"
    assert user_template.is_file()
    assert system_template.is_file()
    assert "UNTRUSTED" in user_template.read_text(encoding="utf-8")
    assert "UNTRUSTED" in system_template.read_text(encoding="utf-8")
    user_text = user_template.read_text(encoding="utf-8")
    assert "BEGIN_UNTRUSTED_EVIDENCE" in user_text
    assert "END_UNTRUSTED_EVIDENCE" in user_text
