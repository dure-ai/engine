"""Import rules between the layers of src/dure_mem (11.3). CI runs this, so a breaking import fails the build.

Rules enforced so far:
- domain imports only the standard library and dure_mem.domain.
- app does not import infra or adapters.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

PACKAGE = "dure_mem"
SRC = Path(__file__).resolve().parents[1] / "src" / PACKAGE


def _module_name(root: Path, path: Path) -> str:
    parts = [PACKAGE, *path.relative_to(root).with_suffix("").parts]
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imports(root: Path, path: Path) -> list[tuple[int, str]]:
    module = _module_name(root, path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - node.level + 1]
                name = ".".join([*base, node.module] if node.module else base)
            else:
                name = node.module or ""
            found.append((node.lineno, name))
    return found


def _layer_of(name: str) -> str | None:
    parts = name.split(".")
    return parts[1] if parts[0] == PACKAGE and len(parts) > 1 else None


def layer_violations(root: Path) -> list[str]:
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        layer = _layer_of(_module_name(root, path))
        for line, name in _imports(root, path):
            top = name.split(".")[0]
            where = f"{path.relative_to(root.parent)}:{line} imports {name}"
            if layer == "domain" and top != PACKAGE and top not in sys.stdlib_module_names:
                violations.append(f"{where}: domain may import only the standard library")
            elif layer == "domain" and top == PACKAGE and _layer_of(name) != "domain":
                violations.append(f"{where}: domain may not import other layers")
            elif layer == "app" and _layer_of(name) in ("infra", "adapters"):
                violations.append(f"{where}: app may not import infra or adapters")
    return violations


def test_source_tree_follows_the_layer_rules() -> None:
    assert layer_violations(SRC) == []


def _plant(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / PACKAGE
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_planted_violations_are_caught(tmp_path: Path) -> None:
    root = _plant(
        tmp_path,
        {
            "domain/__init__.py": "",
            "domain/ok.py": "from __future__ import annotations\nimport dataclasses\nfrom . import other\n",
            "domain/bad_third_party.py": "import psycopg\n",
            "domain/bad_layer.py": "from ..ports import x\n",
            "app/__init__.py": "",
            "app/ok.py": "from dure_mem.ports import y\nfrom dure_mem.domain import z\n",
            "app/bad_infra.py": "from dure_mem.infra.postgres import connection\n",
            "app/bad_relative.py": "from ..adapters import mcp\n",
        },
    )
    found = "\n".join(layer_violations(root))
    assert "bad_third_party.py:1 imports psycopg" in found
    assert "bad_layer.py:1 imports dure_mem.ports" in found
    assert "bad_infra.py:1 imports dure_mem.infra.postgres" in found
    assert "bad_relative.py:1 imports dure_mem.adapters" in found
    assert "ok.py" not in found
