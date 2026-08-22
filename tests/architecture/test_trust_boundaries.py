"""Import/trust-boundary contracts (Plan 007).

The generation/validation split is enforced at the module level: the renderer
never imports generation types, provider SDK runtime imports are confined to
the OpenAI adapter, application never imports adapters, and the old combined
modules are gone with no compatibility re-exports.
"""

import ast
from pathlib import Path

from tests.support.paths import REPO_ROOT

SRC = REPO_ROOT / "src" / "healthcare_rag"

_ALLOWED_FUTURE = "__future__"


def _guarded_by_type_checking(tree: ast.Module, node: ast.AST) -> bool:
    for ancestor in ast.walk(tree):
        if (
            isinstance(ancestor, ast.If)
            and isinstance(ancestor.test, ast.Name)
            and ancestor.test.id == "TYPE_CHECKING"
        ):
            for child in ast.walk(ancestor):
                if child is node:
                    return True
    return False


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and not _guarded_by_type_checking(tree, node):
            modules.extend(alias.name for alias in node.names)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and not _guarded_by_type_checking(tree, node)
        ):
            modules.append(node.module)
    return modules


def _module_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_renderer_never_imports_generation_types() -> None:
    rendering = SRC / "validation" / "rendering.py"
    modules = _imported_modules(rendering)
    assert not any(module.startswith("healthcare_rag.generation") for module in modules)
    text = _module_text(rendering)
    assert "GeneratedAnswer" not in text
    assert "GeneratedClaim" not in text


def test_validation_citations_imports_generation_only_as_input() -> None:
    citations = SRC / "validation" / "citations.py"
    modules = _imported_modules(citations)
    assert any(module == "healthcare_rag.generation.contracts" for module in modules)
    assert not any(module.startswith("healthcare_rag.application") for module in modules)
    assert not any(module.startswith("healthcare_rag.adapters") for module in modules)


def test_generation_contracts_imports_only_domain_and_pydantic() -> None:
    contracts = SRC / "generation" / "contracts.py"
    for module in _imported_modules(contracts):
        assert module.startswith("healthcare_rag.domain") or module in {
            "pydantic",
            "typing",
            _ALLOWED_FUTURE,
        }, f"generation/contracts.py imports {module}"


def test_openai_sdk_runtime_imports_are_confined_to_the_openai_adapter() -> None:
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        modules = _imported_modules(path)
        if any(module == "openai" or module.startswith("openai.") for module in modules):
            relative = path.relative_to(SRC)
            if str(relative) != "adapters/generation/openai.py":
                offenders.append(str(relative))
    assert offenders == [], f"provider SDK imports outside the OpenAI adapter: {offenders}"


def test_application_never_imports_adapters() -> None:
    application = SRC / "application"
    offenders: list[str] = []
    for path in sorted(application.glob("*.py")):
        modules = _imported_modules(path)
        if any(module.startswith("healthcare_rag.adapters") for module in modules):
            offenders.append(path.name)
    assert offenders == []


def test_old_combined_modules_are_deleted() -> None:
    assert not (SRC / "domain" / "claims.py").exists()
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
        # The only legitimate reference is the port return type in ports.py.
        if "GeneratedAnswer" in _module_text(path):
            assert path.name == "ports.py", path.name


def test_bootstrap_has_no_provider_sdk_references() -> None:
    bootstrap = SRC / "bootstrap.py"
    modules = _imported_modules(bootstrap)
    assert not any(module == "openai" or module.startswith("openai.") for module in modules)
    text = _module_text(bootstrap)
    assert "AsyncOpenAI" not in text
    assert "TYPE_CHECKING" not in text
    assert "create_client" not in text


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
