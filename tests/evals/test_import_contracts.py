"""Eval-package import contracts and policy port annotation.

The evals-never-import-tests-or-SDKs direction rule is the
``evals-no-tests-or-sdks`` Import Linter contract in ``.importlinter``.
"""


def test_evals_package_imports_cleanly() -> None:
    from evals.models import BehaviorCase, EvaluationCase, RetrievalCase, schema_bytes

    assert EvaluationCase is not None
    assert BehaviorCase.model_fields["case_type"].is_required() is True
    assert RetrievalCase.model_fields["case_type"].is_required() is True
    assert schema_bytes().startswith(b"{")
