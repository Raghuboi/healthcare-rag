"""Domain isolation contract: no application/adapters/provider imports from domain."""

from tests.support.paths import REPO_ROOT

DOMAIN_DIR = REPO_ROOT / "src" / "healthcare_rag" / "domain"


def test_domain_does_not_own_claim_types_anymore() -> None:
    # Plan 007 moved untrusted generated claims to generation/contracts.py;
    # Plan 006 moved trusted supported claims to domain/supported.py (the
    # construction path stays validation.citations.support_answer). No shim
    # remains here.
    assert not (DOMAIN_DIR / "claims.py").exists()


def test_no_broad_domain_models_module_remains() -> None:
    assert not (DOMAIN_DIR / "models.py").exists()
