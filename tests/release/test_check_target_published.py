"""The check that the declared target's tag is reachable from HEAD."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

from tests.release._support import (
    commit_all,
    copy_scripts,
    git,
    init_repo,
    run_script,
    write,
)

if TYPE_CHECKING:
    from pathlib import Path

TARGET = '{\n  "version": "0.1.0"\n}\n'


def _repository(tmp_path: Path, *, target: str | None = TARGET) -> Path:
    """A repository with the scripts and one commit on ``main``."""
    repo = init_repo(tmp_path / "repo")
    copy_scripts(repo)
    if target is not None:
        write(repo / "release-target.json", target)
    commit_all(repo, "chore: start")
    return repo


def _check(repo: Path) -> tuple[int, str, str]:
    result = run_script("check_target_published.py", root=repo, cwd=repo)
    return result.returncode, result.stdout, result.stderr


@pytest.mark.parametrize("annotated", [False, True])
def test_a_tag_for_the_target_reachable_from_head_passes(tmp_path: Path, annotated: bool) -> None:
    """A lightweight or annotated tag on an ancestor of HEAD satisfies the check.

    Expected: with release-target.json declaring 0.1.0 and tag v0.1.0, lightweight or annotated,
    on a commit that is an ancestor of HEAD, the check exits 0 and names the tag.
    Source: the check's contract in scripts/release/check_target_published.py: exit 0 when the
    target's tag names a commit reachable from HEAD.
    """
    repo = _repository(tmp_path)
    tagged = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", *(["-a", "-m", "release"] if annotated else []), "v0.1.0")
    commit_all(repo, "docs: later")
    status, out, _ = _check(repo)
    assert status == 0
    assert out == f"release target tag check: tag v0.1.0 is reachable from HEAD ({tagged})\n"


def test_a_target_with_no_tag_fails(tmp_path: Path) -> None:
    """A run that released nothing, with the target untagged, must not look like a no-op.

    Expected: with release-target.json declaring 0.1.0 and no tag v0.1.0, the check exits 1 and
    its error output names tag v0.1.0.
    Source: the check's contract in scripts/release/check_target_published.py: exit 1 when the
    target's tag is absent.
    """
    status, _, err = _check(_repository(tmp_path))
    assert status == 1
    assert "no tag v0.1.0" in err


def test_a_tag_on_a_commit_outside_the_history_of_head_fails(tmp_path: Path) -> None:
    """A tag that exists on an unrelated branch does not mean this history released the target.

    Expected: with tag v0.1.0 on a commit of another branch that HEAD does not contain, the
    check exits 1 and its error output says the commit is not reachable from HEAD.
    Source: the check's contract in scripts/release/check_target_published.py: exit 1 when the
    target's tag names a commit that is not reachable from HEAD.
    """
    repo = _repository(tmp_path)
    git(repo, "checkout", "-q", "-b", "other")
    elsewhere = commit_all(repo, "docs: elsewhere")
    git(repo, "tag", "v0.1.0")
    git(repo, "checkout", "-q", "main")
    status, _, err = _check(repo)
    assert status == 1
    assert f"names commit {elsewhere}, which is not reachable from HEAD" in err


def test_a_tag_that_names_no_commit_fails(tmp_path: Path) -> None:
    """A tag on a blob is not a release.

    Expected: with tag v0.1.0 naming a blob, the check exits 1 and its error output says no tag
    names a commit.
    Source: the check's contract in scripts/release/check_target_published.py: the tag must peel
    to a commit.
    """
    repo = _repository(tmp_path)
    blob = git(repo, "rev-parse", "HEAD:release-target.json")
    git(repo, "tag", "v0.1.0", blob)
    status, _, err = _check(repo)
    assert status == 1
    assert "no tag v0.1.0 names a commit" in err


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="git writes a symbolic ref under refs/ as a link on Windows runners",
)
def test_a_symbolic_ref_standing_in_for_the_tag_fails(tmp_path: Path) -> None:
    """A symbolic ref named like the tag can resolve to HEAD without any tag existing.

    Expected: with refs/tags/v0.1.0 a symbolic ref to the current branch, the check exits 1 and
    its error output says no tag names a commit.
    Source: the check's contract in scripts/release/check_target_published.py: the tag must be a
    real tag, not a symbolic ref.
    """
    repo = _repository(tmp_path)
    git(repo, "symbolic-ref", "refs/tags/v0.1.0", "refs/heads/main")
    status, _, err = _check(repo)
    assert status == 1
    assert "no tag v0.1.0 names a commit" in err


def test_a_missing_target_file_fails(tmp_path: Path) -> None:
    """A checkout with the check but not the declaration is broken, and must say so.

    Expected: with no release-target.json, the check exits 1 and its error output says the file
    does not exist.
    Source: the check's contract in scripts/release/check_target_published.py: exit 1 when the
    target file cannot be used.
    """
    status, _, err = _check(_repository(tmp_path, target=None))
    assert status == 1
    assert "does not exist" in err
