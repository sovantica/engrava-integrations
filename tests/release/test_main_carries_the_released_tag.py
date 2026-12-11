"""The check that `main` carries the newest version tag.

The pure parsing helpers are called on the loaded script. Everything that reads git runs the
script as a subprocess in a disposable repository that holds a copy of it, which is how the
workflow runs it: the script finds its repository from its own location.
"""

from __future__ import annotations

import importlib.util
import io
import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from tests.release._support import (
    copy_scripts,
    git,
    init_repo,
    run_script,
    script,
)

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

SCRIPT = "check_main_carries_the_released_tag.py"
NBSP = chr(0xA0)


@pytest.fixture(scope="module")
def gate() -> ModuleType:
    """Load the script as a module, for its pure functions."""
    path = script(SCRIPT)
    spec = importlib.util.spec_from_file_location("_main_carries_the_released_tag", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _anchored(tmp_path: Path) -> Path:
    """A repository in the state before 0.1.0: `main` on the empty root, tagged `v0.0.0`."""
    repo = init_repo(tmp_path / "repo")
    git(repo, "commit", "-q", "--allow-empty", "-m", "chore: initial commit")
    git(repo, "tag", "-a", "v0.0.0", "-m", "zero anchor")
    copy_scripts(repo)
    return repo


def _commit(repo: Path, message: str) -> str:
    """An empty commit: the copied scripts stay untracked, so they survive every checkout."""
    git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def _release_on_dev(repo: Path, tag: str) -> str:
    """Commit on a `dev` branch cut from `main` and tag the commit; leave `main` where it was."""
    git(repo, "checkout", "-q", "-B", "dev", "main")
    sha = _commit(repo, f"chore(release): {tag}")
    git(repo, "tag", tag)
    git(repo, "checkout", "-q", "main")
    return sha


def _check(repo: Path, *arguments: str, env: dict[str, str] | None = None) -> tuple[int, str, str]:
    result = run_script(SCRIPT, *arguments, root=repo, cwd=repo, env=env)
    return result.returncode, result.stdout, result.stderr


def _env(**extra: str) -> dict[str, str]:
    return {**os.environ, **extra}


@pytest.mark.parametrize(
    ("tag", "version"),
    [
        ("v0.0.0", (0, 0, 0)),
        ("v1.2.3", (1, 2, 3)),
        ("v0.10.0", (0, 10, 0)),
        ("v123456789012345678.0.0", (123456789012345678, 0, 0)),
    ],
)
def test_a_canonical_version_tag_parses(
    gate: ModuleType, tag: str, version: tuple[int, int, int]
) -> None:
    """A tag of the exact shape v<MAJOR>.<MINOR>.<PATCH> gives its three numbers.

    Expected: the parsed tuple equals the numbers in the name, anchor included.
    Source: the version-tag format of this repository, v<MAJOR>.<MINOR>.<PATCH>.
    """
    assert gate.parse_tag_version(tag) == version


@pytest.mark.parametrize(
    "tag",
    [
        "v1.2",
        "v1.2.3.4",
        "1.2.3",
        "V1.2.3",
        "v01.2.3",
        "v1.02.3",
        "v1.2.03",
        "v1.2.3-rc.1",
        "v1.2.3+build",
        "v1.2.3\n",
        f"v1.2.3{NBSP}",
        f"{NBSP}v1.2.3",
        "v1٢.0.0",
        "v1234567890123456789.0.0",
        "v-1.0.0",
        "",
    ],
)
def test_a_tag_off_the_exact_shape_is_not_a_version(gate: ModuleType, tag: str) -> None:
    """Anything that is not exactly v<MAJOR>.<MINOR>.<PATCH> is excluded from version order.

    Expected: parsing returns None for pre-releases, build metadata, leading zeros, a trailing
    newline, surrounding no-break space, a non-ASCII digit and a component past 18 digits.
    Source: the script's contract: such a spelling must not stand in for the canonical tag.
    """
    assert gate.parse_tag_version(tag) is None


def test_the_newest_tag_is_by_number_not_by_text(gate: ModuleType) -> None:
    """v0.10.0 is newer than v0.9.0 although it sorts earlier as text.

    Expected: the newest of v0.9.0, v0.10.0 and v0.2.0 is v0.10.0, whatever the input order.
    Source: the script's contract: the newest tag is chosen by semantic-version order.
    """
    assert gate.newest_version_tag(["v0.9.0", "v0.10.0", "v0.2.0"]) == "v0.10.0"
    assert gate.newest_version_tag(["v0.2.0", "v0.10.0", "v0.9.0"]) == "v0.10.0"


def test_major_outranks_a_larger_minor_and_patch_breaks_a_tie(gate: ModuleType) -> None:
    """Versions are compared major first, then minor, then patch.

    Expected: v1.0.0 is newer than v0.10.0, and v0.7.1 is newer than v0.7.0 and v0.6.9, in any
    input order; a larger patch also loses to a larger minor (v0.8.0 over v0.7.9).
    Source: semantic-version precedence, which the script's contract names.
    """
    assert gate.newest_version_tag(["v0.10.0", "v1.0.0"]) == "v1.0.0"
    assert gate.newest_version_tag(["v1.0.0", "v0.10.0"]) == "v1.0.0"
    assert gate.newest_version_tag(["v0.7.0", "v0.7.1", "v0.6.9"]) == "v0.7.1"
    assert gate.newest_version_tag(["v0.6.9", "v0.7.1", "v0.7.0"]) == "v0.7.1"
    assert gate.newest_version_tag(["v0.7.9", "v0.8.0"]) == "v0.8.0"
    assert gate.newest_version_tag(["v0.8.0", "v0.7.9"]) == "v0.8.0"
    assert gate.newest_version_tag(["v1.0.0", "v0.99.99"]) == "v1.0.0"


def test_no_version_tag_is_a_refusal(gate: ModuleType) -> None:
    """With no tag of the version shape there is nothing to check, and the script says so.

    Expected: GateInputError naming the missing tag, for an empty list and for a list of
    names that are not versions.
    Source: the script's contract: no vMAJOR.MINOR.PATCH tag found is exit status 1.
    """
    with pytest.raises(gate.GateInputError, match=r"no 'vMAJOR\.MINOR\.PATCH' tag found"):
        gate.newest_version_tag([])
    with pytest.raises(gate.GateInputError, match=r"no 'vMAJOR\.MINOR\.PATCH' tag found"):
        gate.newest_version_tag(["latest", "v1.2.3-rc.1"])


def test_the_anchor_alone_passes_with_main_on_the_root(tmp_path: Path) -> None:
    """Before 0.1.0 the only version tag is the annotated anchor on the root, where main is.

    Expected: exit 0, the report names v0.0.0 as the newest tag, and ends with PASS.
    Source: the repository's state before 0.1.0: v0.0.0 annotated on the empty root commit that
    main points at.
    """
    repo = _anchored(tmp_path)
    status, out, err = _check(repo)
    assert status == 0, out + err
    assert "newest version tag: v0.0.0" in out
    assert "MAIN CARRIES THE VERSION TAG: PASS" in out


def test_a_newer_tag_that_main_does_not_contain_fails(tmp_path: Path) -> None:
    """A release exists on dev and nobody forward-merged it into main.

    Expected: exit 1, the report names v0.1.0 and main, says FAIL, and tells the reader to
    forward-merge dev into main.
    Source: the invariant in BRANCHING.md: after each release main is forward-merged from dev.
    """
    repo = _anchored(tmp_path)
    _release_on_dev(repo, "v0.1.0")
    status, out, _ = _check(repo)
    assert status == 1
    assert "newest version tag: v0.1.0" in out
    assert "FAIL: 'v0.1.0' is not reachable from 'refs/heads/main'" in out
    assert "forward-merge 'dev' into 'main'" in out
    assert "forward-merge 'dev'" in out
    assert "MAIN CARRIES THE VERSION TAG: FAIL" in out


def test_the_forward_merge_closes_the_gap(tmp_path: Path) -> None:
    """The same repository passes once main has been forward-merged from dev.

    Expected: exit 1 before the merge and exit 0 after it, with the same tag newest.
    Source: the invariant in BRANCHING.md: the tagged commit is reachable from main.
    """
    repo = _anchored(tmp_path)
    _release_on_dev(repo, "v0.1.0")
    assert _check(repo)[0] == 1
    git(repo, "merge", "-q", "--no-ff", "-m", "chore(release): promote 0.1.0 to stable", "dev")
    status, out, _ = _check(repo)
    assert status == 0, out
    assert "newest version tag: v0.1.0" in out


def test_only_the_newest_tag_is_checked(tmp_path: Path) -> None:
    """An older unreachable tag does not fail the check; the newest one decides.

    Expected: with v0.1.0 unreachable from main but v0.2.0 reachable, exit 0.
    Source: the script's contract: the newest vMAJOR.MINOR.PATCH tag is the one tested.
    """
    repo = _anchored(tmp_path)
    git(repo, "checkout", "-q", "-b", "side")
    _commit(repo, "chore: side")
    git(repo, "tag", "v0.1.0")
    git(repo, "checkout", "-q", "main")
    _commit(repo, "chore: on main")
    git(repo, "tag", "v0.2.0")
    status, out, _ = _check(repo)
    assert status == 0, out
    assert "newest version tag: v0.2.0" in out


def test_names_that_are_not_versions_are_ignored(tmp_path: Path) -> None:
    """Pre-release and unrelated tags neither pass nor fail the check.

    Expected: with a v0.1.0-rc.1 tag and a v-prefixed non-version tag on an unreachable commit,
    the anchor is still the newest version tag and the check passes.
    Source: the script's contract: only exact vMAJOR.MINOR.PATCH tags take part.
    """
    repo = _anchored(tmp_path)
    git(repo, "checkout", "-q", "-b", "side")
    _commit(repo, "chore: side")
    git(repo, "tag", "v0.1.0-rc.1")
    git(repo, "tag", "vnext")
    git(repo, "checkout", "-q", "main")
    status, out, _ = _check(repo)
    assert status == 0, out
    assert "newest version tag: v0.0.0" in out


def test_a_tag_that_differs_only_by_no_break_space_is_not_the_version(tmp_path: Path) -> None:
    """A look-alike tag reachable from main must not stand in for the real, unreachable one.

    Expected: with v0.1.0 unreachable from main and a tag 'v9.0.0' plus a no-break space on main,
    the check fails on v0.1.0.
    Source: the script's contract: a name is matched exactly, with no whitespace stripped.
    """
    repo = _anchored(tmp_path)
    _release_on_dev(repo, "v0.1.0")
    _commit(repo, "chore: on main")
    git(repo, "tag", f"v9.0.0{NBSP}")
    status, out, _ = _check(repo)
    assert status == 1
    assert "FAIL: 'v0.1.0' is not reachable" in out


def test_a_tag_name_with_a_line_separator_is_not_split(tmp_path: Path) -> None:
    """A tag whose name holds U+0085 must not fall apart into bogus tag names.

    Expected: with v0.1.0 unreachable and a tag named 'v9' + U+0085 + '.0.0', the check fails on
    v0.1.0 instead of raising on a fragment that resolves to nothing.
    Source: the script's contract: git's listing is split on a newline only.
    """
    repo = _anchored(tmp_path)
    _release_on_dev(repo, "v0.1.0")
    git(repo, "tag", "v9\u0085.0.0")
    git(repo, "tag", "v8.0.0\u0085v7.0.0")
    status, out, _ = _check(repo)
    assert status == 1
    assert "FAIL: 'v0.1.0' is not reachable" in out


def _tag_with_a_name_the_file_system_may_refuse(repo: Path, name: bytes, sha: str) -> None:
    """Create a tag by writing it into ``packed-refs``, so no file carries its name.

    A loose tag is a file named after the tag, and a file system may refuse such a name (APFS
    rejects a byte that is not valid UTF-8). A packed ref is only a line inside one file.
    """
    packed = repo / ".git" / "packed-refs"
    assert not packed.exists(), "this helper only creates the file; it does not merge into one"
    packed.write_bytes(
        b"# pack-refs with: peeled fully-peeled sorted \n"
        + sha.encode()
        + b" refs/tags/"
        + name
        + b"\n"
    )


def test_a_tag_name_that_is_not_utf8_does_not_crash_the_check(tmp_path: Path) -> None:
    """Git accepts raw bytes in a tag name; the script must not die decoding one.

    Expected: with a tag whose name holds an undecodable byte, the check still reports the
    anchor as newest and exits 0 with no traceback.
    Source: the script's contract: a name that does not match the version shape is excluded.
    """
    repo = _anchored(tmp_path)
    name = b"v0.0.1\xff"
    _tag_with_a_name_the_file_system_may_refuse(repo, name, git(repo, "rev-parse", "HEAD"))
    # No file carries the name, so the test does not depend on what the file system allows.
    assert not (repo / ".git" / "refs" / "tags" / os.fsdecode(name)).exists()
    assert sorted(path.name for path in (repo / ".git" / "refs" / "tags").iterdir()) == ["v0.0.0"]
    # Git itself lists the tag, so the script is shown a name it has to ignore.
    listed = subprocess.run(  # noqa: S603 -- fixed arguments in a disposable repository
        ["git", "-C", str(repo), "for-each-ref", "--format=%(refname)", "refs/tags"],  # noqa: S607
        check=True,
        capture_output=True,
    ).stdout
    assert b"refs/tags/" + name in listed.split(b"\n")
    status, out, err = _check(repo)
    assert status == 0, out + err
    assert "Traceback" not in err
    assert "newest version tag: v0.0.0" in out


def test_column_display_configuration_does_not_hide_a_tag(tmp_path: Path) -> None:
    """A user's column.tag setting must not pack tag names together and drop a newer one.

    Expected: with column.tag=always and a narrow terminal, an unreachable v0.1.0 is still
    found and the check fails on it.
    Source: the script's contract: tags are read with plumbing, not with `git tag --list`.
    """
    repo = _anchored(tmp_path)
    _release_on_dev(repo, "v0.1.0")
    git(repo, "config", "column.tag", "always")
    git(repo, "config", "column.ui", "always")
    status, out, _ = _check(repo, env=_env(COLUMNS="20"))
    assert status == 1
    assert "FAIL: 'v0.1.0' is not reachable" in out


def test_a_generic_ref_with_the_tags_name_does_not_shadow_the_tag(tmp_path: Path) -> None:
    """The tag is resolved as refs/tags/<name>, so a look-alike ref cannot take its place.

    Expected: with refs/v0.1.0 pointing at main's tip and the real v0.1.0 unreachable, the check
    fails on v0.1.0.
    Source: the script's contract: both sides of the ancestry test are fully qualified refs.
    """
    repo = _anchored(tmp_path)
    _release_on_dev(repo, "v0.1.0")
    git(repo, "update-ref", "refs/v0.1.0", "main")
    status, out, _ = _check(repo)
    assert status == 1
    assert "FAIL: 'v0.1.0' is not reachable" in out


def test_a_full_object_id_is_accepted_as_the_branch(tmp_path: Path) -> None:
    """A 40-character commit id names one commit, so it is a valid thing to check.

    Expected: the check passes for main's id and fails for the id of a commit on dev, naming no
    forward-merge remedy because an id is not a branch.
    Source: the script's contract: a qualified ref path or a full object id is accepted.
    """
    repo = _anchored(tmp_path)
    dev_tip = _release_on_dev(repo, "v0.1.0")
    root = git(repo, "rev-parse", "main")
    assert _check(repo, "--branch", root)[0] == 1
    status, out, _ = _check(repo, "--branch", dev_tip)
    assert status == 0, out
    status, out, _ = _check(repo, "--branch", root.upper())
    assert status == 1
    assert "forward-merge" not in out


@pytest.mark.parametrize(
    "branch",
    ["main", "HEAD", "refs/heads/main^0", "refs/heads/main~1", "refs/heads/ma in", "deadbeef", ""],
)
def test_a_branch_that_is_not_fully_qualified_is_refused(tmp_path: Path, branch: str) -> None:
    """A bare name, HEAD, an abbreviated id or a revision expression is refused outright.

    Expected: exit 1 and a message saying the value is not an accepted ref, with no PASS line.
    Source: the script's contract: git would resolve such a shape by a search order that can pick
    something other than what was meant.
    """
    repo = _anchored(tmp_path)
    status, out, err = _check(repo, "--branch", branch)
    assert status == 1
    assert "is not an accepted ref" in err
    assert "PASS" not in out


def test_a_qualified_ref_that_does_not_exist_is_refused(tmp_path: Path) -> None:
    """A well-formed ref that is not in the repository is named in the refusal.

    Expected: exit 1 and a message saying refs/heads/nope does not exist; the same for a full
    object id that no object has.
    Source: the script's contract: a ref that does not exist is rejected up front.
    """
    repo = _anchored(tmp_path)
    status, _, err = _check(repo, "--branch", "refs/heads/nope")
    assert status == 1
    assert "'refs/heads/nope' does not exist" in err
    status, _, err = _check(repo, "--branch", "0" * 40)
    assert status == 1
    assert "does not exist" in err


def test_a_remote_tracking_branch_is_checked_and_told_what_to_merge(tmp_path: Path) -> None:
    """The workflow reads main through its remote-tracking copy, and the report says what to do.

    Expected: with refs/remotes/origin/main behind the release, exit 1 with FAIL naming that ref,
    and a forward-merge instruction into 'main', the branch, not the ref path.
    Source: the workflow's checkout holds main only as refs/remotes/origin/main on a scheduled
    run; a forward merge goes into the branch.
    """
    repo = _anchored(tmp_path)
    _release_on_dev(repo, "v0.1.0")
    git(repo, "update-ref", "refs/remotes/origin/main", "main")
    status, out, _ = _check(repo, "--branch", "refs/remotes/origin/main")
    assert status == 1
    assert "FAIL: 'v0.1.0' is not reachable from 'refs/remotes/origin/main'" in out
    assert "forward-merge 'dev' into 'main'" in out


def test_a_remote_default_branch_alias_is_resolved_to_its_branch(tmp_path: Path) -> None:
    """refs/remotes/origin/HEAD is a symbolic ref; the remedy names the branch it points at.

    Expected: with origin/HEAD pointing at origin/main, the instruction is a forward merge into
    'main'; with it pointing at a tag, no instruction is given.
    Source: the script's contract: a symbolic ref is resolved before its prefix is judged.
    """
    repo = _anchored(tmp_path)
    _release_on_dev(repo, "v0.1.0")
    git(repo, "update-ref", "refs/remotes/origin/main", "main")
    git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    status, out, _ = _check(repo, "--branch", "refs/remotes/origin/HEAD")
    assert status == 1
    assert "forward-merge 'dev' into 'main'" in out
    git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/tags/v0.0.0")
    status, out, _ = _check(repo, "--branch", "refs/remotes/origin/HEAD")
    assert status == 1
    assert "forward-merge" not in out


def test_a_local_branch_alias_of_a_tag_is_not_offered_a_merge(tmp_path: Path) -> None:
    """A refs/heads name that is a symbolic ref to a tag is not a branch to forward-merge into.

    Expected: exit 1 with FAIL and no forward-merge instruction.
    Source: the script's contract: the symbolic ref is resolved before judging its prefix.
    """
    repo = _anchored(tmp_path)
    _release_on_dev(repo, "v0.1.0")
    git(repo, "symbolic-ref", "refs/heads/alias", "refs/tags/v0.0.0")
    status, out, _ = _check(repo, "--branch", "refs/heads/alias")
    assert status == 1
    assert "FAIL: 'v0.1.0' is not reachable from 'refs/heads/alias'" in out
    assert "forward-merge" not in out


def test_a_branch_name_that_is_not_utf8_is_reported_not_fatal(tmp_path: Path) -> None:
    """A passing check on a branch whose name is not UTF-8 still writes its report.

    Expected: exit 0 with the name backslash-escaped on a strict ASCII stream and no traceback.
    Source: the script's contract: every write goes through one choke point that cannot raise.
    """
    repo = _anchored(tmp_path)
    git(repo, "branch", "café")
    status, out, err = _check(
        repo, "--branch", "refs/heads/café", env=_env(PYTHONIOENCODING="ascii:strict")
    )
    assert status == 0, out + err
    assert "refs/heads/caf\\xe9" in out
    assert "Traceback" not in err


def test_an_argument_error_is_written_through_the_same_choke_point(
    gate: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """argparse's own error text must not raise on a strict stream either.

    Expected: with a strict ASCII standard error, an option that is not valid UTF-8 exits 2 with
    the usage and the escaped argument written, instead of a UnicodeEncodeError.
    Source: the script's contract: argparse's writes go through the sanitising choke point.
    """
    raw = io.BytesIO()
    stderr = io.TextIOWrapper(raw, encoding="ascii", errors="strict")
    monkeypatch.setattr(sys, "stderr", stderr)
    with pytest.raises(SystemExit) as stop:
        gate.main(["--bad-\udcff"])
    stderr.flush()
    assert stop.value.code == 2
    written = raw.getvalue().decode("ascii")
    assert "usage:" in written
    assert "--bad-\\udcff" in written


def test_help_is_written_and_exits_zero(tmp_path: Path) -> None:
    """--help prints the description and the --branch option and exits 0.

    Expected: exit 0 and both in standard output.
    Source: the script's command line.
    """
    repo = _anchored(tmp_path)
    status, out, _ = _check(repo, "--help")
    assert status == 0
    assert "--branch" in out
    assert "newest 'vMAJOR.MINOR.PATCH' tag" in out
