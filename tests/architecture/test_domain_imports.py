"""Domain isolation contract: no application/adapters/provider imports from domain."""

import ast

from tests.support.paths import REPO_ROOT

DOMAIN_DIR = REPO_ROOT / "src" / "healthcare_rag" / "domain"

_FORBIDDEN_PREFIXES = (
    "healthcare_rag.application",
    "healthcare_rag.adapters",
    "healthcare_rag.safety",
    "healthcare_rag.cli",
    "healthcare_rag.bootstrap",
    "healthcare_rag.settings",
    "healthcare_rag.ingestion",
    "openai",
    "pydantic_settings",
)


def _imported_modules(tree: ast.Module) -> list[str]:
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return modules


def test_domain_modules_import_no_application_or_provider_code() -> None:
    violations: list[str] = []
    for path in sorted(DOMAIN_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for module in _imported_modules(tree):
            if module.startswith(_FORBIDDEN_PREFIXES):
                violations.append(f"{path.name}: imports {module}")
    assert not violations, "\n".join(violations)


def test_domain_modules_exist_for_each_responsibility() -> None:
    expected = {
        "strict.py",
        "products.py",
        "requests.py",
        "reasons.py",
        "evidence.py",
        "outcomes.py",
    }
    actual = {path.name for path in DOMAIN_DIR.glob("*.py")}
    assert expected <= actual


def test_domain_does_not_own_claim_types_anymore() -> None:
    # Plan 007 moved untrusted generated claims to generation/contracts.py and
    # trusted supported claims to validation/domain.py; no shim remains here.
    assert not (DOMAIN_DIR / "claims.py").exists()


def test_no_broad_domain_models_module_remains() -> None:
    assert not (DOMAIN_DIR / "models.py").exists()
