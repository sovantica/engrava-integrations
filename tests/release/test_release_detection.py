"""The step that tells whether a run published a version, by comparing tags at HEAD."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from tests.release._support import commit_all, copy_scripts, git, init_repo, run_script

if TYPE_CHECKING:
    from pathlib import Path


def _repository(tmp_path: Path) -> Path:
    repo = init_repo(tmp_path / "repo")
    copy_scripts(repo)
    commit_all(repo, "chore: start")
    return repo


def _record(repo: Path) -> Path:
    recorded = repo.parent / "tags-before.txt"
    result = run_script("detect_release.py", "record", recorded, root=repo, cwd=repo)
    assert result.returncode == 0, result.stderr
    return recorded


def _detect(repo: Path, recorded: Path, output: Path) -> tuple[int, str]:
    env = {**os.environ, "GITHUB_OUTPUT": str(output)}
    result = run_script("detect_release.py", "detect", recorded, root=repo, cwd=repo, env=env)
    return result.returncode, output.read_text(encoding="utf-8") if output.exists() else ""


def test_no_new_tag_reports_no_release(tmp_path: Path) -> None:
    """A run that released nothing leaves the tags at HEAD as they were.

    Expected: after recording the tags at HEAD and changing nothing, detecting exits 0 and writes
    exactly the line published=false.
    Source: the script's contract in scripts/release/detect_release.py: published=true only when a
    version tag now points at HEAD that was not among the recorded ones.
    """
    repo = _repository(tmp_path)
    recorded = _record(repo)
    assert _detect(repo, recorded, tmp_path / "out") == (0, "published=false\n")


def test_a_new_version_tag_at_the_new_head_reports_a_release(tmp_path: Path) -> None:
    """The release commit and its tag appear during the run.

    Expected: after recording the tags at HEAD, committing and tagging that commit v0.1.0,
    detecting exits 0 and writes exactly the lines published=true and version=0.1.0.
    Source: the script's contract in scripts/release/detect_release.py: published=true and the
    version, when a version tag now points at HEAD that was not among the recorded ones.
    """
    repo = _repository(tmp_path)
    recorded = _record(repo)
    commit_all(repo, "chore(release): 0.1.0")
    git(repo, "tag", "v0.1.0")
    assert _detect(repo, recorded, tmp_path / "out") == (0, "published=true\nversion=0.1.0\n")


def test_the_run_started_by_the_release_commit_reports_no_release(tmp_path: Path) -> None:
    """A run on a HEAD that already carries its version tag has released nothing itself.

    Expected: when HEAD already carries v0.1.0 before the run, recording and then detecting with
    no further change exits 0 and writes exactly the line published=false.
    Source: the script's contract in scripts/release/detect_release.py: a version tag counts only
    if it was not among the tags recorded before the run, because the release commit's own push
    starts a run on a HEAD that already carries its tag.
    """
    repo = _repository(tmp_path)
    git(repo, "tag", "v0.1.0")
    recorded = _record(repo)
    assert _detect(repo, recorded, tmp_path / "out") == (0, "published=false\n")


def test_a_new_version_tag_on_an_ancestor_of_head_reports_no_release(tmp_path: Path) -> None:
    """Only a tag at HEAD itself is this run's release; one further back is not.

    Expected: when the run, after the tags at HEAD were recorded, creates v0.1.0 on HEAD's parent,
    detecting exits 0 and writes exactly the line published=false.
    Source: the script's contract in scripts/release/detect_release.py: published=true only when a
    version tag now points at HEAD, not at an ancestor of it.
    """
    repo = _repository(tmp_path)
    commit_all(repo, "chore: second")
    recorded = _record(repo)
    git(repo, "tag", "v0.1.0", "HEAD~1")
    assert _detect(repo, recorded, tmp_path / "out") == (0, "published=false\n")


def test_a_new_version_tag_on_another_branch_reports_no_release(tmp_path: Path) -> None:
    """A tag made elsewhere in the repository is not a release of this HEAD.

    Expected: when the run creates v0.1.0 on a commit of another branch, detecting exits 0 and
    writes exactly the line published=false.
    Source: the script's contract in scripts/release/detect_release.py: published=true only when a
    version tag now points at HEAD, so a tag on another branch does not count.
    """
    repo = _repository(tmp_path)
    recorded = _record(repo)
    git(repo, "switch", "-q", "-c", "elsewhere")
    commit_all(repo, "chore: another branch")
    git(repo, "tag", "v0.1.0")
    git(repo, "switch", "-q", "main")
    assert _detect(repo, recorded, tmp_path / "out") == (0, "published=false\n")


def test_a_new_tag_that_is_not_a_version_reports_no_release(tmp_path: Path) -> None:
    """Only a v<MAJOR>.<MINOR>.<PATCH> tag counts as a release.

    Expected: when a tag named latest and a tag named v0.1 appear at HEAD during the run,
    detecting exits 0 and writes exactly the line published=false.
    Source: the script's contract in scripts/release/detect_release.py: published=true only for a
    v<MAJOR>.<MINOR>.<PATCH> tag.
    """
    repo = _repository(tmp_path)
    recorded = _record(repo)
    git(repo, "tag", "latest")
    git(repo, "tag", "v0.1")
    assert _detect(repo, recorded, tmp_path / "out") == (0, "published=false\n")


def test_two_new_version_tags_are_refused(tmp_path: Path) -> None:
    """One run publishes one version; two new version tags are not a state to report on.

    Expected: when v0.1.0 and v0.2.0 both appear at HEAD during the run, detecting exits 1.
    Source: the script's contract in scripts/release/detect_release.py: exit 1 when more than one
    new version tag points at HEAD.
    """
    repo = _repository(tmp_path)
    recorded = _record(repo)
    git(repo, "tag", "v0.1.0")
    git(repo, "tag", "v0.2.0")
    status, _ = _detect(repo, recorded, tmp_path / "out")
    assert status == 1


def test_without_a_recorded_file_detection_fails(tmp_path: Path) -> None:
    """A detect step that runs without the record step before it cannot tell what is new.

    Expected: detecting against a recorded file that does not exist exits 1.
    Source: the script's contract in scripts/release/detect_release.py: exit 1 when the recorded
    file is missing.
    """
    repo = _repository(tmp_path)
    status, _ = _detect(repo, tmp_path / "never-written.txt", tmp_path / "out")
    assert status == 1
