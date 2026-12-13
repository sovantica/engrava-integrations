"""The script that writes the release version into the two places the package declares it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.release._support import copy_scripts, run_script, write

if TYPE_CHECKING:
    from pathlib import Path

PYPROJECT = """\
[build-system]
requires = ["setuptools==1.0.0"]

[tool.other]
version = "9.9.9"

[project]
name = "demo"
version = "0.1.0"
description = "A demo with version = \\"0.1.0\\" in prose"
dependencies = [
    "engrava>=0.7.2,<0.8",
]

[project.urls]
Homepage = "https://example.invalid"
"""

PACKAGE_INIT = '''"""A demo package."""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
'''


def _workspace(
    tmp_path: Path, *, pyproject: str = PYPROJECT, package_init: str = PACKAGE_INIT
) -> Path:
    copy_scripts(tmp_path)
    write(tmp_path / "pyproject.toml", pyproject)
    write(tmp_path / "src" / "engrava_integrations" / "__init__.py", package_init)
    return tmp_path


def _write_version(workspace: Path, version: str) -> tuple[int, str, str]:
    result = run_script("write_version.py", version, root=workspace, cwd=workspace)
    return result.returncode, result.stdout, result.stderr


def test_both_literals_are_written_and_nothing_else_changes(tmp_path: Path) -> None:
    """The version lands in pyproject.toml's [project] table and in __version__, and nowhere else.

    Expected: writing 0.2.0 exits 0, and each file afterwards equals its previous text with only
    the [project] version line, or the __version__ line, changed; a version line in another table
    and a version quoted in prose are untouched.
    Source: the script's contract in scripts/release/write_version.py: it rewrites each literal in
    place, touching nothing else in either file.
    """
    workspace = _workspace(tmp_path)
    status, _, _ = _write_version(workspace, "0.2.0")
    assert status == 0
    assert (workspace / "pyproject.toml").read_text(encoding="utf-8") == PYPROJECT.replace(
        '[project]\nname = "demo"\nversion = "0.1.0"', '[project]\nname = "demo"\nversion = "0.2.0"'
    )
    assert (workspace / "src" / "engrava_integrations" / "__init__.py").read_text(
        encoding="utf-8"
    ) == PACKAGE_INIT.replace('__version__ = "0.1.0"', '__version__ = "0.2.0"')


@pytest.mark.parametrize(
    "version", ["0.2", "v0.2.0", "01.2.3", "0.2.0-rc.1", "0.2.0\n", " 0.2.0", ""]
)
def test_a_version_that_is_not_a_plain_semantic_version_is_refused_and_writes_nothing(
    tmp_path: Path, version: str
) -> None:
    """A malformed version never reaches either file.

    Expected: writing a two-part version, a 'v'-prefixed one, one with a leading zero, a
    prerelease, one with a trailing newline, one with a leading space or an empty string exits 1,
    and both files keep their previous text.
    Source: the script's contract in scripts/release/write_version.py: it refuses a version that
    is not a bare MAJOR.MINOR.PATCH and writes nothing.
    """
    workspace = _workspace(tmp_path)
    status, _, _ = _write_version(workspace, version)
    assert status == 1
    assert (workspace / "pyproject.toml").read_text(encoding="utf-8") == PYPROJECT
    assert (workspace / "src" / "engrava_integrations" / "__init__.py").read_text(
        encoding="utf-8"
    ) == PACKAGE_INIT


def test_a_package_without_the_version_literal_is_refused(tmp_path: Path) -> None:
    """A write that would miss one literal fails instead of leaving the two out of step.

    Expected: when __init__.py declares its version in a form the script does not write, so one
    literal would be missed, writing 0.2.0 exits 1, names the file, and leaves pyproject.toml
    unchanged.
    Source: the script's contract in scripts/release/write_version.py: a file in which the
    literal does not occur exactly once is refused, and both literals must read back as written.
    """
    workspace = _workspace(tmp_path, package_init='__version__: str = "0.1.0"\n')
    status, _, err = _write_version(workspace, "0.2.0")
    assert status == 1
    assert "__init__.py" in err
    assert (workspace / "pyproject.toml").read_text(encoding="utf-8") == PYPROJECT


def test_a_literal_that_occurs_twice_is_refused(tmp_path: Path) -> None:
    """Two matching lines are ambiguous, so the script does not choose one.

    Expected: when __init__.py holds two __version__ lines, writing 0.2.0 exits 1 and names the
    file.
    Source: the script's contract in scripts/release/write_version.py: a file in which the
    literal does not occur exactly once is refused.
    """
    twice = PACKAGE_INIT + '\n__version__ = "0.1.0"\n'
    status, _, err = _write_version(_workspace(tmp_path, package_init=twice), "0.2.0")
    assert status == 1
    assert "__init__.py" in err


def test_a_literal_that_does_not_read_back_is_refused(tmp_path: Path) -> None:
    """A line that looks like the literal but is not an assignment does not satisfy the write.

    Expected: when the only __version__ line in __init__.py sits inside a docstring, writing 0.2.0
    exits 1 and the error output says the file reads back no version.
    Source: the script's contract in scripts/release/write_version.py: both files are read back
    through a parser, and the script exits non-zero unless both read the argument.
    """
    hidden = '"""\n__version__ = "0.1.0"\n"""\n'
    status, _, err = _write_version(_workspace(tmp_path, package_init=hidden), "0.2.0")
    assert status == 1
    assert "reads back None" in err
