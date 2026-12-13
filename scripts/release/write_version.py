#!/usr/bin/env python3
"""Write the release version into the two places the package declares it.

``pyproject.toml`` declares ``[project] version`` and ``src/engrava_integrations/__init__.py``
declares ``__version__``. Both are literals, kept in step by a test between releases and
written together here at release time.

In order, this script:

1. refuses a version that is not a bare ``MAJOR.MINOR.PATCH`` and writes nothing;
2. rewrites each literal in place, touching nothing else in either file, and refuses a file
   in which the literal does not occur exactly once;
3. reads both files back, through a TOML parser and a Python parser rather than the pattern
   that wrote them, and exits non-zero unless both read the argument.

Usage::

    python scripts/release/write_version.py 0.1.0

Exit status: 0 when both literals read back as the argument; 1 otherwise.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
from pathlib import Path

from _release_target import TargetError, repo_root, require_version

PYPROJECT = Path("pyproject.toml")
PACKAGE_INIT = Path("src/engrava_integrations/__init__.py")

# The ``version`` line inside the ``[project]`` table, which ends at the next table header.
_PROJECT_TABLE = re.compile(r"^\[project\][ \t]*\n(?P<body>(?:(?!\[).*\n?)*)", re.MULTILINE)
_PROJECT_VERSION = re.compile(r'^(?P<head>version[ \t]*=[ \t]*")[^"\n]*(?P<tail>")', re.MULTILINE)
_DUNDER_VERSION = re.compile(
    r'^(?P<head>__version__[ \t]*=[ \t]*")[^"\n]*(?P<tail>")', re.MULTILINE
)


class WriteError(RuntimeError):
    """A literal could not be written, or did not read back as written."""


def _rewrite_pyproject(text: str, version: str) -> str:
    table = _PROJECT_TABLE.search(text)
    if table is None:
        message = f"{PYPROJECT} has no [project] table"
        raise WriteError(message)
    body, count = _PROJECT_VERSION.subn(
        lambda match: f"{match['head']}{version}{match['tail']}", table["body"]
    )
    if count != 1:
        message = (
            f"{PYPROJECT} [project] must hold exactly one 'version = \"...\"' line, found {count}"
        )
        raise WriteError(message)
    return text[: table.start("body")] + body + text[table.end("body") :]


def _rewrite_init(text: str, version: str) -> str:
    rewritten, count = _DUNDER_VERSION.subn(
        lambda match: f"{match['head']}{version}{match['tail']}", text
    )
    if count != 1:
        message = (
            f"{PACKAGE_INIT} must hold exactly one '__version__ = \"...\"' line, found {count}"
        )
        raise WriteError(message)
    return rewritten


def _read_pyproject_version(path: Path) -> object:
    return tomllib.loads(path.read_text(encoding="utf-8")).get("project", {}).get("version")


def _read_init_version(path: Path) -> object:
    found: object = None
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__version__"
            and isinstance(node.value, ast.Constant)
        ):
            found = node.value.value
    return found


def write_version(root: Path, version: str) -> None:
    """Write ``version`` into both literals under ``root`` and verify both read back.

    Raises:
        WriteError: a literal is missing or ambiguous, or a read-back differs.

    """
    pyproject = root / PYPROJECT
    package_init = root / PACKAGE_INIT
    new_pyproject = _rewrite_pyproject(pyproject.read_text(encoding="utf-8"), version)
    new_init = _rewrite_init(package_init.read_text(encoding="utf-8"), version)
    pyproject.write_text(new_pyproject, encoding="utf-8")
    package_init.write_text(new_init, encoding="utf-8")
    for path, read in ((pyproject, _read_pyproject_version), (package_init, _read_init_version)):
        observed = read(path)
        if observed != version:
            message = f"{path} reads back {observed!r}, expected {version!r}"
            raise WriteError(message)


def main(argv: list[str] | None = None) -> int:
    """Validate the version, write both literals and report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("version", help="the release version, MAJOR.MINOR.PATCH, without a 'v'")
    arguments = parser.parse_args(argv)
    try:
        version = require_version(arguments.version, what="version")
        write_version(repo_root(), version)
    except (TargetError, WriteError, OSError, SyntaxError, ValueError) as error:
        sys.stderr.write(f"write version: {error}\n")
        return 1
    sys.stdout.write(f"write version: {PYPROJECT} and {PACKAGE_INIT} both read {version}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
