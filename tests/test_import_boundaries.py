from __future__ import annotations

import ast
from pathlib import Path

from tests.fixtures import REPO_ROOT

SRC = REPO_ROOT / "healthcare_rag"

_IO_ROSTER = (
    "read_text read_bytes write_text write_bytes read write mkdir unlink remove rename rmdir glob "
    "iterdir listdir load dump connect run check_call check_output Popen get post request "
    "AsyncOpenAI OpenAI Client touch open eval exec"
)
_IO_CALL_NAMES = set(_IO_ROSTER.split())
_DATA_PATH_MARKERS = ("data/", "docs/", "/data", "/docs")
_ALLOWED_BASIC_CONFIG = {"cli.py"}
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
_ALL_SDK_NAMES = _BANNED_SDKS | set(_SDK_ALLOWANCES)
_CORE_LAYERS = tuple(
    f"healthcare_rag.{name}"
    for name in ("safety", "generation", "validation", "retrieval", "ingestion")
)
_INTERFACE_LAYERS = tuple(
    f"healthcare_rag.{name}" for name in ("http", "mcp", "cli", "diagnostics", "history")
)


def _is_main_guard(test: ast.expr) -> bool:
    if (
        not isinstance(test, ast.Compare)
        or len(test.ops) != 1
        or not isinstance(test.ops[0], ast.Eq)
    ):
        return False
    names = {getattr(test.left, "id", None), getattr(test.comparators[0], "id", None)}
    values = {getattr(test.left, "value", None), getattr(test.comparators[0], "value", None)}
    return names == {"__name__"} and values == {"__main__"}


def _iter_import_time_nodes(tree: ast.Module):
    annotations_live = not any(
        isinstance(stmt, ast.ImportFrom)
        and stmt.module == "__future__"
        and any(alias.name == "annotations" for alias in stmt.names)
        for stmt in tree.body
    )

    def walk(node: ast.AST):
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    yield from walk(default)
            if isinstance(node, ast.Lambda):
                return  # lambda body executes only when called
            for dec in node.decorator_list:
                yield from walk(dec)
            if annotations_live:
                args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                args += (node.args.vararg, node.args.kwarg)
                for arg in args:
                    if arg is not None and arg.annotation is not None:
                        yield from walk(arg.annotation)
                if node.returns is not None:
                    yield from walk(node.returns)
            return
        if isinstance(node, ast.If) and _is_main_guard(node.test):
            for else_stmt in node.orelse:
                yield from walk(else_stmt)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Lambda):
            yield from walk(node.func.body)
        for child in ast.iter_child_nodes(node):
            yield from walk(child)

    yield from walk(tree)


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


def _basic_config_calls(root: Path, allowed: set[str]) -> list[tuple[str, int]]:
    offenders: list[tuple[str, int]] = []
    for path in sorted(root.rglob("*.py")):
        relative = str(path.relative_to(root))
        if relative in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if name == "basicConfig":
                offenders.append((relative, node.lineno))
    return offenders


def _module_graph(root: Path) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for path in sorted(root.rglob("*.py")):
        module = f"{root.name}.{path.relative_to(root).as_posix()[:-3].replace('/', '.')}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(_import_target(a.name) for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(_import_target(node.module))
        graph[module] = imported
    return graph


def _import_target(name: str) -> str:
    return name if name.startswith("healthcare_rag") else name.split(".")[0]


def test_no_import_time_io_or_top_level_data_paths(tmp_path: Path) -> None:
    io_violations: list[str] = []
    path_violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        io_calls, paths = _import_time_io_and_paths(tree)
        io_violations += [f"{path.relative_to(SRC)}:{lineno} {name}()" for name, lineno in io_calls]
        path_violations += [f"{path.relative_to(SRC)}: {t!r}" for t in paths]
    assert io_violations == [], "\n".join(io_violations)
    assert path_violations == [], "\n".join(path_violations)
    offenders = _basic_config_calls(SRC, _ALLOWED_BASIC_CONFIG)
    assert offenders == [], "\n".join(f"{path}:{lineno}" for path, lineno in offenders)
    fixture = tmp_path / "fixture.py"
    fixture.write_text(
        "import logging\nimport os\nfrom pathlib import Path\n"
        "DATA = Path('data/something')\nlogging.basicConfig(level=logging.INFO)\n"
        "OPEN = open('x')\nTEXT = DATA.read_text()\n",
        encoding="utf-8",
    )
    tree = ast.parse(fixture.read_text(encoding="utf-8"), filename=str(fixture))
    io_calls, paths = _import_time_io_and_paths(tree)
    assert any(name in ("open", "read_text") for name, _ in io_calls), io_calls
    assert paths
    assert _basic_config_calls(tmp_path, set()) != []


def test_layer_direction_and_no_test_tree_imports() -> None:
    violations: list[str] = []
    for module, imports in sorted(_module_graph(SRC).items()):
        forbidden = {name for name in imports if name in {"tests", "evals"}}
        if module.startswith("healthcare_rag.domain"):
            forbidden |= {
                name
                for name in imports
                if name.startswith("healthcare_rag.")
                and not name.startswith("healthcare_rag.domain")
            }
        if module.startswith(_CORE_LAYERS):
            forbidden |= {name for name in imports if name.startswith(_INTERFACE_LAYERS)}
            forbidden |= {
                name
                for name in imports
                if name.startswith("healthcare_rag.application")
                and name != "healthcare_rag.application.errors"
            }
        if module.startswith("healthcare_rag.safety"):
            forbidden |= {
                name
                for name in imports
                if name.startswith("healthcare_rag.")
                and not name.startswith(("healthcare_rag.safety", "healthcare_rag.domain"))
            }
        if module.startswith("healthcare_rag.application"):
            forbidden |= {name for name in imports if name.startswith(_INTERFACE_LAYERS)}
        if module == "healthcare_rag.generation.contracts":
            forbidden |= {name for name in imports if name in _ALL_SDK_NAMES}
        violations += [f"{module} -> {name}" for name in sorted(forbidden)]
    assert violations == [], "\n".join(violations)


def test_provider_sdks_are_confined_to_their_named_adapters() -> None:
    violations: list[str] = []
    for module, imported in sorted(_module_graph(SRC).items()):
        if not module.startswith("healthcare_rag"):
            continue
        for sdk in sorted(_BANNED_SDKS & imported):
            violations.append(f"{module} -> {sdk} (banned SDK)")
        for sdk, allowed in sorted(_SDK_ALLOWANCES.items()):
            if sdk in imported and module not in allowed:
                violations.append(f"{module} -> {sdk} (SDK allowed only in {allowed})")
    assert violations == [], "\n".join(violations)


def test_positive_trust_boundary_assertions() -> None:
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
    prompts_root = SRC / "resources" / "prompts"
    manifest = prompts_root / "manifest.json"
    user_template, system_template = (
        prompts_root / "answer" / "user.txt",
        prompts_root / "answer" / "system.txt",
    )
    assert manifest.is_file() and user_template.is_file() and system_template.is_file()
    user_text = user_template.read_text(encoding="utf-8")
    system_text = system_template.read_text(encoding="utf-8")
    assert "UNTRUSTED" in user_text and "UNTRUSTED" in system_text
    assert "BEGIN_UNTRUSTED_EVIDENCE" in user_text
    assert "END_UNTRUSTED_EVIDENCE" in user_text
