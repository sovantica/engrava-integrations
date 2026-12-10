"""The check that a release branch carries no merge commit.

The decision function is called on the loaded script with crafted values. Everything that reads
git runs the script as a subprocess in a disposable repository that holds a copy of it. Each
failing case is paired with a passing case of identical file content, so the commit shape is
the only thing that differs.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import TYPE_CHECKING

import pytest

from tests.release._support import copy_scripts, git, init_repo, run_script, script, write

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

SCRIPT = "check_release_branch_merge_discipline.py"
RELEASE = "release/v0.1.0"


@pytest.fixture(scope="module")
def gate() -> ModuleType:
    """Load the script as a module, for its decision function."""
    spec = importlib.util.spec_from_file_location("_release_merge_discipline", script(SCRIPT))
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # the script's dataclass looks its module up by name
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _commit(repo: Path, name: str, message: str) -> None:
    write(repo / name, message + "\n")
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", message)


def _release_branch(tmp_path: Path, *, merge: bool | None) -> Path:
    """A repository with `dev` and a release branch; `merge` says how a fix reached it.

    ``True`` merges the work branch with a merge commit, ``False`` squashes it into one commit,
    ``None`` leaves the release branch with a single direct commit.
    """
    repo = init_repo(tmp_path / "repo")
    copy_scripts(repo)
    git(repo, "commit", "-q", "--allow-empty", "-m", "chore: initial commit")
    git(repo, "branch", "dev")
    git(repo, "checkout", "-q", "-b", RELEASE)
    if merge is None:
        _commit(repo, "thing-1.txt", "feat(adapters): one change")
        return repo
    git(repo, "checkout", "-q", "-b", "fix/thing")
    _commit(repo, "thing-1.txt", "wip one")
    _commit(repo, "thing-2.txt", "wip two")
    git(repo, "checkout", "-q", RELEASE)
    if merge:
        git(repo, "merge", "-q", "--no-ff", "-m", "Merge branch 'fix/thing'", "fix/thing")
    else:
        git(repo, "merge", "-q", "--squash", "fix/thing")
        git(repo, "commit", "-q", "-m", "fix(adapters): the thing")
    return repo


def _check(repo: Path, *arguments: str) -> tuple[int, str, str]:
    result = run_script(SCRIPT, *arguments, root=repo, cwd=repo)
    return result.returncode, result.stdout, result.stderr


def test_no_merge_commit_passes(gate: ModuleType) -> None:
    """With no merge commit collected the decision is PASS.

    Expected: passed is True and a PASS line names the range.
    Source: the script's contract: no commit with two parents in base..branch is a pass.
    """
    passed, messages = gate.run_gate([], base="origin/dev", branch=RELEASE)
    assert passed is True
    assert messages[0] == f"range: origin/dev..{RELEASE}"
    assert any(line.startswith("PASS") for line in messages)


def test_every_merge_commit_is_counted_and_named(gate: ModuleType) -> None:
    """Each merge commit found is listed by short id and subject.

    Expected: passed is False, the FAIL line carries the count, and each commit appears.
    Source: the script's contract: it reports every merge commit in the range.
    """
    commits = [gate.MergeCommit(sha=f"{n}" * 40, subject=f"Merge branch 'x{n}'") for n in (1, 2, 3)]
    passed, messages = gate.run_gate(commits, base="origin/dev", branch=RELEASE)
    assert passed is False
    assert any(line.startswith("FAIL: 3 merge commit(s)") for line in messages)
    for commit in commits:
        assert f"  {commit.short_sha}  {commit.subject}" in messages


def test_a_short_id_is_twelve_characters(gate: ModuleType) -> None:
    """The id shown for a merge commit is its first twelve characters.

    Expected: a sixteen-character id shortens to twelve.
    Source: the script's report format.
    """
    assert gate.MergeCommit(sha="0123456789abcdef", subject="x").short_sha == "0123456789ab"


def test_a_squashed_branch_passes(tmp_path: Path) -> None:
    """A fix that reached the release branch as one squash commit carries no merge commit.

    Expected: exit 0 and a PASS verdict.
    Source: BRANCHING.md: changes land by squash or rebase; no commit in the range is a merge.
    """
    repo = _release_branch(tmp_path, merge=False)
    status, out, err = _check(repo, "--base", "dev", "--branch", RELEASE)
    assert status == 0, out + err
    assert "MERGE DISCIPLINE GATE: PASS" in out
    assert f"PASS: no merge commit in dev..{RELEASE}." in out
    assert "squash" not in out.lower()


def test_a_linear_multi_commit_history_passes(tmp_path: Path) -> None:
    """A rebase-style landing keeps each commit of the work branch and adds no merge commit.

    Expected: with two commits cherry-picked one by one onto the release branch, exit 0.
    Source: the ruleset allows squash and rebase merges; only a merge commit is refused.
    """
    repo = _release_branch(tmp_path, merge=None)
    git(repo, "checkout", "-q", "-b", "fix/rebased", "dev")
    _commit(repo, "r1.txt", "fix(adapters): first rebased change")
    _commit(repo, "r2.txt", "fix(adapters): second rebased change")
    git(repo, "checkout", "-q", RELEASE)
    git(repo, "cherry-pick", "fix/rebased~1", "fix/rebased")
    assert git(repo, "rev-list", "--count", f"dev..{RELEASE}") == "3"
    status, out, err = _check(repo, "--base", "dev", "--branch", RELEASE)
    assert status == 0, out + err
    assert "MERGE DISCIPLINE GATE: PASS" in out


def test_a_regular_merge_fails_and_is_named(tmp_path: Path) -> None:
    """The same content, merged with a merge commit, is refused.

    Expected: exit 1, a FAIL verdict naming the merge commit's subject, and the squash remedy.
    Source: BRANCHING.md: a merge commit drags the work branch's raw commits into the release.
    """
    repo = _release_branch(tmp_path, merge=True)
    status, out, _ = _check(repo, "--base", "dev", "--branch", RELEASE)
    assert status == 1
    assert "MERGE DISCIPLINE GATE: FAIL" in out
    assert "FAIL: 1 merge commit(s) found in dev.." + RELEASE in out
    assert "Merge branch 'fix/thing'" in out
    assert "No commit in that range may be a merge commit" in out
    assert "Land each change by squash or rebase" in out
    assert "must be squash-merged" not in out
    assert "commit-tree" in out


def test_the_release_into_dev_merge_is_outside_the_range(tmp_path: Path) -> None:
    """Merging the release branch into dev is a regular merge by design and is not flagged.

    Expected: after that merge, checking dev..release still passes.
    Source: BRANCHING.md: release/vX.Y.Z to dev is the one edge that is a regular merge; dev is
    the base, so the merge lies outside base..branch.
    """
    repo = _release_branch(tmp_path, merge=None)
    git(repo, "checkout", "-q", "dev")
    git(repo, "merge", "-q", "--no-ff", "-m", "chore(release): 0.1.0", RELEASE)
    status, out, err = _check(repo, "--base", "dev~1", "--branch", RELEASE)
    assert status == 0, out + err
    status, out, err = _check(repo, "--base", "dev", "--branch", RELEASE)
    assert status == 0, out + err


def test_a_merge_below_the_base_is_not_in_the_range(tmp_path: Path) -> None:
    """A merge commit already in the base's own history is not the release branch's doing.

    Expected: with a merge commit on dev before the release branch was cut, exit 0.
    Source: the script's contract: only base..branch is inspected.
    """
    repo = init_repo(tmp_path / "repo")
    copy_scripts(repo)
    git(repo, "commit", "-q", "--allow-empty", "-m", "chore: initial commit")
    git(repo, "checkout", "-q", "-b", "side")
    _commit(repo, "a.txt", "docs: a")
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--no-ff", "-m", "Merge branch 'side'", "side")
    git(repo, "branch", "dev")
    git(repo, "checkout", "-q", "-b", RELEASE)
    _commit(repo, "b.txt", "feat(adapters): b")
    status, out, err = _check(repo, "--base", "dev", "--branch", RELEASE)
    assert status == 0, out + err


def test_the_defaults_are_the_current_branch_against_origin_dev(tmp_path: Path) -> None:
    """With no arguments the check reads the checked-out branch against origin/dev.

    Expected: with refs/remotes/origin/dev set, the squashed repository passes and the merged
    one fails, each reporting the range origin/dev..release/v0.1.0.
    Source: the script's command line defaults.
    """
    for merge, expected in ((False, 0), (True, 1)):
        repo = _release_branch(tmp_path / str(merge), merge=merge)
        git(repo, "update-ref", "refs/remotes/origin/dev", "dev")
        status, out, err = _check(repo)
        assert status == expected, out + err
        assert f"range: origin/dev..{RELEASE}" in out


def test_a_detached_head_is_refused_without_a_branch(tmp_path: Path) -> None:
    """With nothing named and no branch checked out the script asks for one.

    Expected: exit 1 and a message about the detached HEAD, with no verdict.
    Source: the script's contract: it does not guess a branch.
    """
    repo = _release_branch(tmp_path, merge=None)
    git(repo, "checkout", "-q", "--detach")
    status, out, err = _check(repo, "--base", "dev")
    assert status == 1
    assert "detached HEAD" in err
    assert "MERGE DISCIPLINE GATE" not in out


def test_an_unresolvable_base_or_branch_is_a_failure_not_a_pass(tmp_path: Path) -> None:
    """A ref git cannot resolve must not read as an empty, passing range.

    Expected: exit 1 and git's refusal in the message, for a missing base and a missing branch.
    Source: the script's contract: an unresolvable base or branch exits 1.
    """
    repo = _release_branch(tmp_path, merge=None)
    for arguments in (("--base", "origin/dev"), ("--base", "dev", "--branch", "release/v9.9.9")):
        status, out, err = _check(repo, *arguments)
        assert status == 1
        assert "git log --merges" in err
        assert "MERGE DISCIPLINE GATE: PASS" not in out
