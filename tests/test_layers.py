"""Import rules between the layers of src/dure_mem, as the allowed-imports table in CONVENTIONS.md writes them.

CI runs this, so a breaking import fails the build. When a rule gets in the way, change the table in
CONVENTIONS.md and ALLOWED here together.
"""

import ast
import importlib.util
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

PACKAGE = "dure_mem"
SRC = Path(__file__).resolve().parents[1] / "src" / PACKAGE

# Each layer may import itself and the layers listed with it, and nothing else inside dure_mem.
ALLOWED: Mapping[str, frozenset[str]] = {
    "domain": frozenset({"domain", "errors"}),
    "ports": frozenset({"ports", "domain", "errors"}),
    "app": frozenset({"app", "domain", "ports", "errors"}),
    "infra": frozenset({"infra", "domain", "ports", "errors", "config", "db_url"}),
    "adapters": frozenset({"adapters", "app", "ports", "domain", "errors"}),
    "config": frozenset({"config", "domain", "errors", "db_url"}),
    "db_url": frozenset({"db_url"}),
    "errors": frozenset({"errors"}),
}
# The entry points wire infra into the rest, so they may import every layer.
ENTRY_POINTS = frozenset({f"{PACKAGE}.adapters.mcp.server", f"{PACKAGE}.adapters.cli"})
NO_THIRD_PARTY = frozenset({"domain", "ports", "app", "errors", "db_url"})
# The third-party packages such a layer may import all the same.
THIRD_PARTY_EXCEPTIONS: Mapping[str, frozenset[str]] = {"app": frozenset({"anyio"}), "db_url": frozenset({"psycopg"})}


def _module_name(root: Path, path: Path) -> str:
    parts = [PACKAGE, *path.relative_to(root).with_suffix("").parts]
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _is_module(root: Path, name: str) -> bool:
    rel = Path(*name.split(".")[1:])
    return (root / rel).with_suffix(".py").is_file() or (root / rel / "__init__.py").is_file()


def _imports(root: Path, path: Path) -> list[tuple[int, str]]:
    """(line, module) for every import; `from pkg import mod` names the submodule when mod is one."""
    module = _module_name(root, path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                sub = f"{base}.{alias.name}"
                inside = base.split(".")[0] == PACKAGE
                found.append((node.lineno, sub if inside and _is_module(root, sub) else base))
    return found


def _layer_of(name: str) -> str | None:
    """The layer a dure_mem module belongs to; None for the package root and for anything outside dure_mem."""
    parts = name.split(".")
    return parts[1] if parts[0] == PACKAGE and len(parts) > 1 else None


def layer_violations(root: Path) -> list[str]:
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        module = _module_name(root, path)
        layer = _layer_of(module)
        if layer is None or module in ENTRY_POINTS:
            continue
        for line, name in _imports(root, path):
            where = f"{path.relative_to(root.parent)}:{line} imports {name}"
            top = name.split(".")[0]
            if top != PACKAGE:
                allowed = THIRD_PARTY_EXCEPTIONS.get(layer, frozenset())
                if layer in NO_THIRD_PARTY and top not in sys.stdlib_module_names and top not in allowed:
                    also = "".join(f" and {name}" for name in sorted(allowed))
                    violations.append(f"{where}: {layer} may import only the standard library{also} outside {PACKAGE}")
                continue
            target = _layer_of(name)
            if target not in ALLOWED.get(layer, frozenset()):
                violations.append(f"{where}: {layer} may not import {target or 'the package root'}")
    return violations


def test_source_tree_follows_the_layer_rules() -> None:
    assert layer_violations(SRC) == []


def _plant(tmp_path: Path, files: Mapping[str, str]) -> Path:
    root = tmp_path / PACKAGE
    base = {"__init__.py": "", "errors.py": "", "config.py": "", "db_url.py": "", "infra/postgres/__init__.py": ""}
    for rel, text in {**base, **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


ALLOWED_IMPORTS = {
    "domain/ok.py": "from __future__ import annotations\nimport dataclasses\nfrom . import other\nfrom dure_mem import errors\n",
    "ports/ok.py": "from dure_mem.domain import d\nfrom dure_mem.errors import E\n",
    "app/ok.py": "import anyio\nfrom anyio import to_thread\nfrom dure_mem.ports import y\nfrom dure_mem.domain import z\n",
    "infra/ok.py": "import psycopg\nfrom dure_mem.config import PoolSettings\nfrom dure_mem.db_url import DbUrl\nfrom dure_mem.ports import p\n",
    "config.py": "from dure_mem.db_url import DbUrl\nfrom dure_mem.domain import d\n",
    "db_url.py": "from psycopg import conninfo\n",
    "adapters/ok.py": "import starlette\nfrom dure_mem.app import a\n",
    "adapters/cli.py": "from dure_mem.infra.postgres import connection\nfrom dure_mem import config\n",
    "adapters/mcp/server.py": "from dure_mem.infra import postgres\n",
}


def test_allowed_imports_and_entry_points_pass(tmp_path: Path) -> None:
    assert layer_violations(_plant(tmp_path, ALLOWED_IMPORTS)) == []


@pytest.mark.parametrize(
    ("rel", "text", "expected"),
    [
        (
            "domain/x.py",
            "import psycopg\n",
            "dure_mem/domain/x.py:1 imports psycopg: domain may import only the standard library outside dure_mem",
        ),
        ("domain/x.py", "from ..ports import p\n", "dure_mem/domain/x.py:1 imports dure_mem.ports: domain may not import ports"),
        (
            "ports/x.py",
            "from dure_mem.infra.postgres import connection\n",
            "dure_mem/ports/x.py:1 imports dure_mem.infra.postgres: ports may not import infra",
        ),
        (
            "app/x.py",
            "import httpx\n",
            "dure_mem/app/x.py:1 imports httpx: app may import only the standard library and anyio outside dure_mem",
        ),
        (
            "ports/x.py",
            "import anyio\n",
            "dure_mem/ports/x.py:1 imports anyio: ports may import only the standard library outside dure_mem",
        ),
        (
            "domain/x.py",
            "from anyio import to_thread\n",
            "dure_mem/domain/x.py:1 imports anyio: domain may import only the standard library outside dure_mem",
        ),
        ("app/x.py", "from ..adapters import mcp\n", "dure_mem/app/x.py:1 imports dure_mem.adapters: app may not import adapters"),
        (
            "infra/x.py",
            "from dure_mem.adapters import mcp\n",
            "dure_mem/infra/x.py:1 imports dure_mem.adapters: infra may not import adapters",
        ),
        (
            "adapters/x.py",
            "from dure_mem.infra import postgres\n",
            "dure_mem/adapters/x.py:1 imports dure_mem.infra.postgres: adapters may not import infra",
        ),
        (
            "adapters/x.py",
            "from dure_mem import config\n",
            "dure_mem/adapters/x.py:1 imports dure_mem.config: adapters may not import config",
        ),
        (
            "config.py",
            "from dure_mem.infra.postgres import connection\n",
            "dure_mem/config.py:1 imports dure_mem.infra.postgres: config may not import infra",
        ),
        (
            "db_url.py",
            "import httpx\n",
            "dure_mem/db_url.py:1 imports httpx: db_url may import only the standard library and psycopg outside dure_mem",
        ),
        (
            "db_url.py",
            "from dure_mem import config\n",
            "dure_mem/db_url.py:1 imports dure_mem.config: db_url may not import config",
        ),
        (
            "db_url.py",
            "from dure_mem.errors import DbConnectError\n",
            "dure_mem/db_url.py:1 imports dure_mem.errors: db_url may not import errors",
        ),
        (
            "adapters/x.py",
            "from dure_mem.db_url import DbUrl\n",
            "dure_mem/adapters/x.py:1 imports dure_mem.db_url: adapters may not import db_url",
        ),
        (
            "app/x.py",
            "from dure_mem.db_url import DbUrl\n",
            "dure_mem/app/x.py:1 imports dure_mem.db_url: app may not import db_url",
        ),
        (
            "errors.py",
            "from dure_mem.domain import models\n",
            "dure_mem/errors.py:1 imports dure_mem.domain: errors may not import domain",
        ),
        (
            "errors.py",
            "import psycopg\n",
            "dure_mem/errors.py:1 imports psycopg: errors may import only the standard library outside dure_mem",
        ),
    ],
    ids=[
        "domain-third-party",
        "domain-ports",
        "ports-infra",
        "app-third-party",
        "ports-anyio",
        "domain-anyio",
        "app-adapters",
        "infra-adapters",
        "adapters-infra",
        "adapters-config",
        "config-infra",
        "db-url-third-party",
        "db-url-config",
        "db-url-errors",
        "adapters-db-url",
        "app-db-url",
        "errors-domain",
        "errors-third-party",
    ],
)
def test_an_import_outside_the_table_is_caught(tmp_path: Path, rel: str, text: str, expected: str) -> None:
    assert layer_violations(_plant(tmp_path, {rel: text})) == [expected]


# The lint rule in src/ruff.toml: the sync psycopg pool blocks the event loop everything on the pool runs on.
SYNC_POOL_IMPORT = "from psycopg_pool import ConnectionPool\n"


def _ruff_on(path: str, source: str) -> subprocess.CompletedProcess[str]:
    """ruff check on source as if it were the file at path, with the configuration that file gets."""
    return subprocess.run(  # noqa: S603 - this interpreter running ruff on text the test wrote
        [sys.executable, "-m", "ruff", "check", "--no-cache", "--stdin-filename", path, "-"],
        input=source,
        capture_output=True,
        text=True,
        cwd=SRC.parents[1],
        check=False,
    )


# The same file's rule for urllib's HTTP client: model calls run on the event loop through infra/upstage/transport.py.
URLLIB_REQUEST_IMPORTS = ["import urllib.request\n", "from urllib.request import urlopen\n", "from urllib import request\n"]
BLOCKING_IMPORTS = [SYNC_POOL_IMPORT, *URLLIB_REQUEST_IMPORTS]
BLOCKING_IDS = ["sync-pool", "urllib-request", "urlopen", "urllib-request-module"]


@pytest.mark.parametrize("source", BLOCKING_IMPORTS, ids=BLOCKING_IDS)
def test_a_blocking_client_is_refused_in_src(source: str) -> None:
    result = _ruff_on("src/dure_mem/app/new_service.py", source)

    assert "TID251" in result.stdout


@pytest.mark.parametrize("source", BLOCKING_IMPORTS, ids=BLOCKING_IDS)
def test_a_blocking_client_is_allowed_in_tests(source: str) -> None:
    result = _ruff_on("tests/test_new.py", source)

    assert "TID251" not in result.stdout


def test_urllib_parse_stays_allowed_in_src() -> None:
    """config.py checks the endpoint's URL with urllib.parse, which sends nothing."""
    result = _ruff_on("src/dure_mem/config.py", "import urllib.parse\n")

    assert "TID251" not in result.stdout


def test_no_module_in_src_is_excepted_from_the_sync_pool_rule() -> None:
    excepted = [str(path.relative_to(SRC)) for path in SRC.rglob("*.py") if "TID251" in path.read_text(encoding="utf-8")]

    assert excepted == []


# flake8-bandit (S) in pyproject.toml: on for the package, and for tests except the rules listed there.
SHELL_CALL = "import subprocess\n\nsubprocess.run('ls -l', shell=True, check=True)\n"
ASSERTION = "def checked(value: int) -> None:\n    assert value\n"
QUERY_FROM_A_VALUE = 'def query(table: str) -> str:\n    return f"SELECT * FROM {table}"\n'
QUERY_IN_ADJACENT_LITERALS = 'QUERY = (\n    "SELECT revision_id FROM knowledge_revisions"\n    " WHERE org_id = %(org)s"\n)\n'


@pytest.mark.parametrize(
    ("source", "rule"),
    [(SHELL_CALL, "S602"), (ASSERTION, "S101"), (QUERY_FROM_A_VALUE, "S608")],
    ids=["shell-call", "assert", "query-from-a-value"],
)
def test_an_insecure_pattern_is_reported_in_src(source: str, rule: str) -> None:
    result = _ruff_on("src/dure_mem/app/new_service.py", source)

    assert rule in result.stdout


def test_a_query_split_over_adjacent_literals_is_not_reported_in_src() -> None:
    """The form the store's SQL is written in: one constant, with nothing joined into it."""
    result = _ruff_on("src/dure_mem/infra/postgres/new_repo.py", QUERY_IN_ADJACENT_LITERALS)

    assert result.stdout == "All checks passed!\n"


def test_an_assertion_is_allowed_in_tests() -> None:
    result = _ruff_on("tests/test_new.py", ASSERTION)

    assert result.stdout == "All checks passed!\n"


@pytest.mark.parametrize(
    ("source", "rule"), [(SHELL_CALL, "S602"), (QUERY_FROM_A_VALUE, "S608")], ids=["shell-call", "query-from-a-value"]
)
def test_an_insecure_pattern_is_reported_in_tests_too(source: str, rule: str) -> None:
    result = _ruff_on("tests/test_new.py", source)

    assert rule in result.stdout
