"""rcc imports only what pyproject.toml declares (issue #15).

typer <= 0.25 happened to depend on ``click``; 0.26 vendored it, and a fresh install
of rcc then failed on every command because ``rcc.cli`` imported ``click`` directly.
A transitive import is not a dependency, so every third-party module imported anywhere
in the package is checked against ``[project].dependencies`` here.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "src" / "rcc"


def _imported_roots() -> list[tuple[Path, str]]:
    """``(file, top-level package)`` for every ``import x`` / ``from x import`` in rcc."""
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found.extend((path, alias.name.split(".")[0]) for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.append((path, node.module.split(".")[0]))
    return found


def _requirement_name(requirement: str) -> str:
    return re.split(r"[\[<>=!~;\s]", requirement, maxsplit=1)[0].lower()


def test_every_third_party_import_is_a_declared_dependency():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = {_requirement_name(spec) for spec in pyproject["project"]["dependencies"]}
    undeclared = sorted(
        {root for _path, root in _imported_roots()}
        - declared
        - set(sys.stdlib_module_names)
        - {"rcc"}
    )
    assert not undeclared, f"imported by rcc but not declared in pyproject.toml: {undeclared}"
