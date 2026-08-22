"""Provider/model SDK imports are confined to their named optional adapters.

Protected risk: the only provider SDK the runtime links against is OpenAI,
and it belongs in ``adapters/generation/openai.py`` only.  TYPE_CHECKING-guarded
imports are included in the scan on purpose: a hidden provider import outside
the adapter is still a boundary violation.  Import Linter cannot express a
single-exception external-module rule, so this AST contract is the executable
statement of that boundary.

The reranking/dense-retrieval/docling adapters were removed with their
rejected experiments (P004/P005): Docling, Transformers, PyTorch, NumPy,
sentence-transformers, and huggingface-hub are now banned repo-wide, so the
allow-list below names only the OpenAI adapter.
"""

from __future__ import annotations

from pathlib import Path

from tests.architecture._import_audit import PROVIDER_MODULES, SRC, imported_modules


def test_provider_sdk_imports_only_in_named_adapters() -> None:
    allowed = {
        "openai": {"adapters/generation/openai.py"},
    }
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        for module in imported_modules(path):
            if any(
                module == provider or module.startswith(f"{provider}.")
                for provider in PROVIDER_MODULES
            ):
                relative = str(path.relative_to(SRC))
                root = module.split(".", 1)[0]
                if relative not in allowed.get(root, set()):
                    offenders.append(f"{relative}: imports {module}")
    assert offenders == [], "\n".join(offenders)


def test_detector_flags_plain_provider_import_outside_the_adapter(tmp_path: Path) -> None:
    # Deliberate fixture violation: the same detector used for the production
    # scan must flag a plain provider import in a non-adapter module.
    module = tmp_path / "not_the_adapter.py"
    module.write_text("import openai\n")
    assert any(m == "openai" for m in imported_modules(module))


def test_detector_flags_type_checking_guarded_provider_import(tmp_path: Path) -> None:
    # Deliberate fixture violation: a provider import hidden behind
    # ``if TYPE_CHECKING`` must still be flagged by the detector.
    module = tmp_path / "guarded.py"
    module.write_text(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from openai import AsyncOpenAI\n"
    )
    assert any(m == "openai" for m in imported_modules(module))


def test_detector_flags_literal_dynamic_provider_import(tmp_path: Path) -> None:
    module = tmp_path / "dynamic.py"
    module.write_text('from importlib import import_module\nimport_module("docling.chunking")\n')
    assert any(m == "docling.chunking" for m in imported_modules(module))
