from __future__ import annotations

import ast

from tests.fixtures import REPO_ROOT

SRC = REPO_ROOT / "healthcare_rag"

_IO_ROSTER = (
    "read_text read_bytes write_text write_bytes read write mkdir unlink remove rename rmdir glob "
    "iterdir listdir load dump connect run check_call check_output Popen get post request "
    "AsyncOpenAI OpenAI Client touch open eval exec"
)
_IO_CALL_NAMES = set(_IO_ROSTER.split())
_DATA_PATH_MARKERS = ("data/", "docs/", "/data", "/docs")
_SDK_ROSTER = (
    "docling docling_core huggingface_hub numpy sentence_transformers transformers torch "
    "torchvision"
)
_BANNED_SDKS = set(_SDK_ROSTER.split())
_SDK_ALLOWANCES: dict[str, set[str]] = {
    "openai": {"healthcare_rag.generation.openai_compatible"},
    "mcp": {"healthcare_rag.mcp"},
    "weaviate": {"healthcare_rag.retrieval.indexing", "healthcare_rag.retrieval.weaviate"},
    "weaviate_client": {
        "healthcare_rag.retrieval.indexing",
        "healthcare_rag.retrieval.weaviate",
    },
    "pydantic_settings": {"healthcare_rag.config"},
}


def _is_main_guard(test: ast.expr) -> bool:
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    names = {getattr(test.left, "id", None), getattr(test.comparators[0], "id", None)}
    values = {getattr(test.left, "value", None), getattr(test.comparators[0], "value", None)}
    return names == {"__name__"} and values == {"__main__"}


def _iter_import_time_nodes(tree: ast.Module):
    stack: list[ast.AST] = list(tree.body)
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            stack.extend(filter(None, (*node.args.defaults, *node.args.kw_defaults)))
            if not isinstance(node, ast.Lambda):
                stack.extend(node.decorator_list)
        elif isinstance(node, ast.If) and _is_main_guard(node.test):
            stack.extend(node.orelse)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Lambda):
            stack.append(node.func.body)
        else:
            stack.extend(ast.iter_child_nodes(node))


def _import_time_io_and_paths(tree: ast.Module) -> tuple[list[tuple[str, int]], list[str]]:
    calls: list[tuple[str, int]] = []
    strings: list[str] = []
    for node in _iter_import_time_nodes(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name is not None and name in _IO_CALL_NAMES:
                calls.append((name, node.lineno))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.append(node.value)
    return calls, [t for t in strings if any(m in t.lower() for m in _DATA_PATH_MARKERS)]


def _import_target(name: str) -> str:
    return name if name.startswith("healthcare_rag") else name.split(".")[0]


def test_no_import_time_io_or_top_level_data_paths() -> None:
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        io_calls, paths = _import_time_io_and_paths(tree)
        violations += [f"{path.relative_to(SRC)}:{lineno} {name}()" for name, lineno in io_calls]
        violations += [f"{path.relative_to(SRC)}: {t!r}" for t in paths]
    assert violations == [], "\n".join(violations)


def test_runtime_never_imports_tests_and_provider_sdks_confined() -> None:
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        module = f"{SRC.name}.{path.relative_to(SRC).as_posix()[:-3].replace('/', '.')}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(_import_target(a.name) for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(_import_target(node.module))
        for name in sorted(imported & {"tests", "evals"}):
            violations.append(f"{module} -> {name}")
        for sdk in sorted(_BANNED_SDKS & imported):
            violations.append(f"{module} -> {sdk} (banned SDK)")
        for sdk, allowed in sorted(_SDK_ALLOWANCES.items()):
            if sdk in imported and module not in allowed:
                violations.append(f"{module} -> {sdk} (SDK allowed only in {allowed})")
    assert violations == [], "\n".join(violations)


def test_package_wheel_and_import_smoke_ownership() -> None:
    validation = SRC / "validation.py"
    tree = ast.parse(validation.read_text(encoding="utf-8"), filename=str(validation))
    imported = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert "healthcare_rag.generation.contracts" in imported
    stale = (
        *("domain/claims.py", "domain/products.py", "domain/reasons.py"),
        *("application/validation.py", "adapters", "bootstrap.py"),
        *("settings.py", "validation", "ingestion"),
    )
    assert not any((SRC / p).exists() for p in stale)
    for path in sorted((SRC / "domain").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "GeneratedAnswer" not in text and "GeneratedClaim" not in text, path.name
    for path in sorted((SRC / "application").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "GeneratedAnswer" in text:
            assert path.name == "ports.py", path.name
    prompts = SRC / "resources" / "prompts"
    user_template, system_template = (
        prompts / "answer" / "user.txt",
        prompts / "answer" / "system.txt",
    )
    assert prompts.joinpath("manifest.json").is_file()
    assert user_template.is_file() and system_template.is_file()
    user_text = user_template.read_text(encoding="utf-8")
    system_text = system_template.read_text(encoding="utf-8")
    assert "UNTRUSTED" in user_text and "UNTRUSTED" in system_text
    assert "BEGIN_UNTRUSTED_EVIDENCE" in user_text
    assert "END_UNTRUSTED_EVIDENCE" in user_text
