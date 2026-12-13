"""The computed-version check against ``release-target.json``."""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

import pytest

from tests.release._support import copy_scripts, run_script, write

if TYPE_CHECKING:
    from pathlib import Path

TARGET = '{\n  "version": "0.1.0"\n}\n'


def _workspace(tmp_path: Path, target: str | None = TARGET) -> Path:
    copy_scripts(tmp_path)
    if target is not None:
        write(tmp_path / "release-target.json", target)
    return tmp_path


def _check(workspace: Path, computed: str) -> tuple[int, str, str]:
    result = run_script("check_target.py", computed, root=workspace, cwd=workspace)
    return result.returncode, result.stdout, result.stderr


def test_a_computed_version_equal_to_the_declared_target_passes(tmp_path: Path) -> None:
    """The check exits 0 and says so when the computed version is the declared one.

    Expected: with release-target.json declaring 0.1.0, running the check with 0.1.0 exits 0 and
    its output says the version equals the declared target.
    Source: the check's contract in scripts/release/check_target.py: exit 0 when the argument
    equals the declared target.
    """
    status, out, _ = _check(_workspace(tmp_path), "0.1.0")
    assert (status, out) == (0, "release target check: 0.1.0 equals the declared target\n")


def test_a_computed_version_that_differs_fails_and_names_both_values(tmp_path: Path) -> None:
    """A computed version that differs from the declared target stops the run.

    Expected: with release-target.json declaring 0.1.0, running the check with 0.1.1 exits 1 and
    its error output names both 0.1.1 and 0.1.0.
    Source: the check's contract in scripts/release/check_target.py: exit 1 when the argument
    differs from the declared target, naming both values.
    """
    status, _, err = _check(_workspace(tmp_path), "0.1.1")
    assert status == 1
    assert "0.1.1" in err
    assert "0.1.0" in err


def test_a_missing_target_file_fails(tmp_path: Path) -> None:
    """A checkout with no release-target.json is a broken checkout, not an unset target.

    Expected: with no release-target.json, running the check with 0.1.0 exits 1 and its error
    output says the file does not exist.
    Source: the check's contract in scripts/release/check_target.py: exit 1 when the target file
    is absent.
    """
    status, _, err = _check(_workspace(tmp_path, target=None), "0.1.0")
    assert status == 1
    assert "does not exist" in err


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="creating a symbolic link needs a privilege Windows runners lack",
)
def test_a_symbolic_link_for_the_target_file_fails(tmp_path: Path) -> None:
    """A symbolic link could point the declaration at a file outside the checkout.

    Expected: with release-target.json a symbolic link to a file that declares 0.1.0, running the
    check with 0.1.0 exits 1 and its error output says the file is a symbolic link.
    Source: the check's contract in scripts/release/check_target.py: exit 1 when the target file
    is a symbolic link.
    """
    workspace = _workspace(tmp_path, target=None)
    real = write(tmp_path / "elsewhere.json", TARGET)
    (workspace / "release-target.json").symlink_to(real)
    status, _, err = _check(workspace, "0.1.0")
    assert status == 1
    assert "symbolic link" in err


@pytest.mark.parametrize("target", ["not json", "[]", '{"version": 1}', "{}"])
def test_an_unreadable_target_file_fails(tmp_path: Path, target: str) -> None:
    """A target that cannot be read as a version declaration declares nothing.

    Expected: with release-target.json holding invalid JSON, a non-object, a non-string version or
    no version at all, running the check with 0.1.0 exits 1 with a refusal message of its own, not
    a traceback.
    Source: the check's contract in scripts/release/check_target.py: exit 1 when the target file
    cannot be parsed.
    """
    status, _, err = _check(_workspace(tmp_path, target), "0.1.0")
    assert status == 1
    assert err.startswith("release target check: ")


@pytest.mark.parametrize(
    "version", ["0.1", "v0.1.0", "01.1.0", "0.1.0-rc.1", "0.1.0 ", "0.1.0\n", ""]
)
def test_a_version_that_is_not_a_plain_version_is_refused_even_when_both_sides_agree(
    tmp_path: Path, version: str
) -> None:
    """Only a bare MAJOR.MINOR.PATCH string is compared, so two equal malformed strings still fail.

    Expected: with the target declaring a two-part version, a 'v'-prefixed one, one with a leading
    zero, a prerelease, one with a trailing space or newline, or an empty string, and the check run
    with that same string, it exits 1 with a refusal message of its own.
    Source: the check's contract in scripts/release/check_target.py: the argument and the target are
    bare MAJOR.MINOR.PATCH versions without a 'v'.
    """
    status, _, err = _check(_workspace(tmp_path, json.dumps({"version": version})), version)
    assert status == 1
    assert err.startswith("release target check: ")
