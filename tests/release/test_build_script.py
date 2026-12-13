"""The release build: its working-tree rule, the container it hands the build and the gates to,
their order, and the records it writes on the host only after the container has succeeded.

The container is replaced here by a runner that runs the command on the host, and the gates and the
build step by stubs that report their calls, so these tests need neither Docker nor the package
index. The real container and the real build are in test_build_real.py.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import TYPE_CHECKING

import pytest

from tests.release._build_project import (
    ASSETS,
    GATES,
    SDIST,
    WHEEL,
    build,
    pins,
    project,
    release_edits,
    reported,
)
from tests.release._support import fake_docker, git, linux_only, manifest_for, write

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = linux_only


def _gates_run(output: str) -> list[str]:
    """The names of the gates the stubs reported, in order."""
    return [line.split()[1] for line in reported(output) if line.startswith("GATE check_")]


# -- the order: the container, the build, the gates, then the records ------------------------


def test_the_build_runs_two_containers_the_gates_in_order_and_only_then_writes_the_records(
    tmp_path: Path,
) -> None:
    """The build and the gates run in two container calls; the records come last, on the host.

    Expected: the build exits 0; the runner was called twice. First with the extracted source
    read-only and one output directory read-write, running container_build.sh. Then with the
    source's scripts directory, the output's dist/ and the scanner, every one read-only and no
    read-write mount, running container_gates.sh with the version, dist/ and the scanner. Inside the
    first the build step ran; inside the second the four gates ran in the order cardinality,
    metadata, content, installs, with dist and the version, and the scanner named to the content
    gate. dist/ holds the archives, and release-records/ holds exactly build-tools.txt,
    release-tree.txt and SHA256SUMS.
    Source: the build script's header: the build and the gates run in two containers, the gates on a
    read-only dist/, in this order, and the records are written only after every gate has passed.
    """
    repo = project(tmp_path, stub_build=True)
    release_edits(repo)
    status, out, err = build(repo)
    scanner = re.escape(str(repo / "gitleaks"))
    assert status == 0, err
    calls = reported(out)
    assert re.fullmatch(
        r"RAN in_container\.sh --ro (?P<src>\S+) --rw (?P<out>\S+) -- bash "
        r"(?P=src)/scripts/release/container_build\.sh (?P=src) (?P=out)",
        calls[0],
    )
    assert re.fullmatch(r"GATE build_dist\.sh changelog=\w{12} files=.*", calls[1])
    assert re.fullmatch(
        r"RAN in_container\.sh --ro (?P<src>\S+)/scripts/release --ro (?P<out>\S+)/dist "
        rf"--ro {scanner} -- bash (?P=src)/scripts/release/container_gates\.sh 0\.1\.0 "
        rf"(?P=out)/dist {scanner}",
        calls[2],
    )
    assert calls[3:] == [
        "GATE check_dist_cardinality.py dist 0.1.0",
        "GATE check_dist_metadata.py dist",
        f"GATE check_dist_content.py dist --scanner {repo / 'gitleaks'}",
        "GATE check_installs.py dist 0.1.0",
    ]
    assert sorted(entry.name for entry in (repo / "dist").iterdir()) == [WHEEL, SDIST]
    assert sorted(entry.name for entry in (repo / "release-records").iterdir()) == [
        "SHA256SUMS",
        "build-tools.txt",
        "release-tree.txt",
    ]


def test_the_records_name_the_tree_the_archives_were_built_from_and_their_digests(
    tmp_path: Path,
) -> None:
    """The records let the publish job check the artefact against the build and the tag against the
    tree.

    Expected: release-tree.txt holds a tree that differs from HEAD's tree in the three release
    files, as the working tree has them; build-tools.txt is the four lines the build step wrote;
    SHA256SUMS lists every file in dist/ with its digest as `<sha256>  dist/<name>`, sorted by name.
    Source: the build script's header: the records are the tree T the release commit will hold, the
    tool versions and a SHA256SUMS over every file in dist/.
    """
    repo = project(tmp_path, stub_build=True)
    release_edits(repo)
    status, _, err = build(repo)
    records = repo / "release-records"
    recorded = (records / "release-tree.txt").read_text(encoding="utf-8").strip()
    changed = git(repo, "diff-tree", "-r", "--name-only", "HEAD^{tree}", recorded)
    assert status == 0, err
    assert changed.splitlines() == ASSETS
    for asset in ASSETS:
        assert git(repo, "cat-file", "-p", f"{recorded}:{asset}") + "\n" == (
            repo / asset
        ).read_text(encoding="utf-8")
    setuptools, build_pin = pins()
    assert (records / "build-tools.txt").read_text(encoding="utf-8") == (
        f"python 3.12.0\nsetuptools {setuptools}\nbuild {build_pin}\n"
        "distutils /usr/lib/python3.12/distutils\n"
    )
    assert (records / "SHA256SUMS").read_text(encoding="utf-8") == manifest_for(repo)


def test_the_build_is_given_the_release_tree_and_nothing_else(tmp_path: Path) -> None:
    """The tree the archives are built from is the tree the release commit will hold.

    Expected: the source the build step receives holds exactly the files of the recorded tree, and
    its CHANGELOG.md is the working tree's edited one, not HEAD's; an ignored file such as the
    scanner is not in it.
    Source: the build script's header: the release files are staged in a private index, `git
    write-tree` names the tree T, and `git archive T` is what is built.
    """
    repo = project(tmp_path, stub_build=True)
    release_edits(repo)
    status, out, err = build(repo)
    recorded = (repo / "release-records" / "release-tree.txt").read_text(encoding="utf-8").strip()
    stub_call = next(line for line in reported(out) if line.startswith("GATE build_dist.sh"))
    files = re.search(r"files=(.*)", stub_call)
    assert status == 0, err
    assert files is not None
    assert files[1].split() == git(repo, "ls-tree", "-r", "--name-only", recorded).splitlines()
    edited = git(repo, "hash-object", "CHANGELOG.md")
    assert git(repo, "rev-parse", f"{recorded}:CHANGELOG.md") == edited
    assert git(repo, "rev-parse", "HEAD:CHANGELOG.md") != edited
    received = re.search(r"changelog=(\w+)", stub_call)
    assert received is not None
    assert received[1] == hashlib.sha1((repo / "CHANGELOG.md").read_bytes()).hexdigest()[:12]  # noqa: S324 -- only to compare a digest the stub printed


@pytest.mark.parametrize("gate", ["build_dist.sh", *GATES])
def test_a_refusal_in_the_build_or_a_gate_stops_the_build_before_any_later_gate_and_the_records(
    tmp_path: Path, gate: str
) -> None:
    """Each refusal ends the build with the refusing script's own exit status.

    Expected: with the build step or one gate replaced by a script that exits 23, the build exits
    23, no gate after it ran, and neither dist/ nor release-records/ exists afterwards.
    Source: the build script's header: each step of the container stops the build if it refuses,
    and the archives and records are copied out only after every gate has passed.
    """
    repo = project(tmp_path, refuse=gate, stub_build=True)
    release_edits(repo)
    status, out, _ = build(repo)
    order = ["build_dist.sh", *GATES]
    assert status == 23
    assert [line.split()[1] for line in reported(out) if line.startswith("GATE ")] == order[
        : order.index(gate) + 1
    ]
    assert not (repo / "dist").exists()
    assert not (repo / "release-records").exists()


def test_records_left_by_an_earlier_attempt_are_not_mistaken_for_this_ones(tmp_path: Path) -> None:
    """A refusal must leave no record, even where an earlier run left one.

    Expected: with a SHA256SUMS and a dist/ file left over from an earlier attempt and a gate that
    refuses, the build exits 23 and neither leftover remains.
    Source: the build script's header: a refusal before the records step leaves no record, so
    nothing can be uploaded as if it had passed.
    """
    repo = project(tmp_path, refuse=GATES[0], stub_build=True)
    write(repo / "release-records" / "SHA256SUMS", "stale\n")
    write(repo / "dist" / "stale.whl", "stale")
    status, _, _ = build(repo)
    assert status == 23
    assert not (repo / "release-records").exists()
    assert not (repo / "dist" / "stale.whl").exists()


# -- what the host reads back from the build container ------------------------------------------

TOKEN = "ghs_" + "synthetic0123456789abcdef0123456789ab"
READ_BACK_CASES = {
    "environ_link": "build-tools.txt as a link",
    "dist_link": "dist/ as a link",
    "fifth_line": "does not hold exactly four lines",
    "wrong_setuptools": "line 2 is not 'setuptools",
    "wrong_build": "line 3 is not 'build",
    "no_tools": "no build-tools.txt of a regular file",
    "dir_as_tools": "no build-tools.txt of a regular file",
    "fifo_as_tools": "no build-tools.txt of a regular file",
    "nul_suffix": "holds bytes beyond its four lines",
}


def _files_holding(root: Path, secret: str) -> list[Path]:
    """Every file under ``root`` whose bytes hold ``secret``, links followed as a reader would."""
    needle = secret.encode()
    return [path for path in root.rglob("*") if path.is_file() and needle in path.read_bytes()]


@pytest.mark.parametrize("leave", list(READ_BACK_CASES))
def test_the_host_reads_nothing_back_from_the_build_container_that_it_cannot_vouch_for(
    tmp_path: Path, leave: str
) -> None:
    """A link or a malformed record the container left is refused before anything is read from it.

    Expected: with a synthetic token in the build's environment, and the build step leaving
    build-tools.txt linked to /proc/self/environ, dist/ as a link to a directory of archives,
    build-tools.txt with a fifth line, with another setuptools or build version, missing, a
    directory, a FIFO, or a valid record followed by a NUL byte and more bytes, the build exits 1
    and says which rule it broke, never starts the gates container, writes no record and copies
    out no dist/; in no case does the token appear in any file under the test's directory. The
    build runs under a timeout, so a read that blocks on the FIFO fails the test.
    Source: the build script's header: the host follows no link the container left, because it would
    open the target with its own rights and its own /proc/self, tests the type of build-tools.txt
    before reading it, and accepts only a dist/ of regular files and a build-tools.txt whose bytes
    are the four lines build_dist.sh writes.
    """
    repo = project(tmp_path, stub_build=True, leave=leave)
    release_edits(repo)
    status, out, err = build(repo, {"GITHUB_TOKEN": TOKEN}, timeout=60)
    assert status == 1
    assert READ_BACK_CASES[leave] in err
    assert [
        line for line in reported(out) if line.startswith("RAN") and "container_gates" in line
    ] == []
    assert not (repo / "dist").exists()
    assert not (repo / "release-records").exists()
    assert _files_holding(tmp_path, TOKEN) == []


def test_a_build_tools_record_larger_than_four_kib_is_refused(tmp_path: Path) -> None:
    """The record is four short lines; anything bigger is not what build_dist.sh wrote.

    Expected: with a build-tools.txt of five thousand bytes, the build exits 1, says it is larger
    than 4 KiB, and writes no record.
    Source: the build script's header: build-tools.txt is a regular file of at most 4 KiB.
    """
    repo = project(tmp_path, stub_build=True, leave="fifth_line")
    release_edits(repo)
    stub = repo / "scripts" / "release" / "build_dist.sh"
    stub.write_text(
        stub.read_text(encoding="utf-8") + 'head -c 5000 /dev/zero | tr "\\0" "x" > "$3"\n',
        encoding="utf-8",
    )
    git(repo, "commit", "-q", "-am", "chore: a long record")
    status, _, err = build(repo)
    assert status == 1
    assert "larger than 4 KiB" in err
    assert not (repo / "release-records").exists()


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("python 3.12", "line 1 is not 'python X.Y.Z'"),
        ("distutils relative/path", "line 4 is not 'distutils' and an absolute path"),
        ("distutils /tmp/$(id)/x", "line 4 is not 'distutils' and an absolute path"),
    ],
    ids=["python version", "relative path", "shell characters"],
)
def test_the_python_and_distutils_lines_of_the_record_must_have_the_documented_shape(
    tmp_path: Path, line: str, message: str
) -> None:
    """The two lines the host cannot compare with a pin still have a fixed shape.

    Expected: a first line that is not `python X.Y.Z`, or a last line that is not `distutils` and an
    absolute path of plain characters, makes the build exit 1 with the rule named and no record.
    Source: the build script's header: the four lines are the ones build_dist.sh writes, in order.
    """
    repo = project(tmp_path, stub_build=True)
    release_edits(repo)
    stub = repo / "scripts" / "release" / "build_dist.sh"
    first = line.startswith("python")
    text = stub.read_text(encoding="utf-8")
    old = "python 3.12.0" if first else "distutils /usr/lib/python3.12/distutils"
    assert old in text
    stub.write_text(text.replace(old, line), encoding="utf-8")
    git(repo, "commit", "-q", "-am", "chore: a bad line")
    status, _, err = build(repo)
    assert status == 1
    assert message in err
    assert not (repo / "release-records").exists()


# -- the gates cannot change what the build made ------------------------------------------------


@pytest.mark.parametrize("kind", ["change", "add", "remove"])
def test_a_gate_that_changes_dist_makes_the_build_refuse(tmp_path: Path, kind: str) -> None:
    """The host compares dist/ around the gates, so a gate cannot change what earlier ones passed.

    Expected: when the install gate's stub changes a byte of the wheel, adds a file to dist/ or
    removes the sdist, which the host runner lets it, the build exits 1, says dist/ is not what the
    build container left, and neither dist/ nor release-records/ exists afterwards.
    Source: the build script's header: the host hashes dist/ when the build container exits and
    refuses unless the same files with the same sha256 are there after the gates container.
    """
    repo = project(tmp_path, stub_build=True, tamper=kind)
    release_edits(repo)
    status, out, err = build(repo)
    assert "WRITE-ATTEMPT succeeded" in out
    assert status == 1
    assert "dist/ is not what the build container left" in err
    assert not (repo / "dist").exists()
    assert not (repo / "release-records").exists()


def test_a_dist_with_anything_but_regular_files_is_refused_before_the_gates_run(
    tmp_path: Path,
) -> None:
    """A link, a directory or a device in dist/ would be copied out and hashed as something else.

    Expected: when the build container leaves a symbolic link beside the archives, the build exits
    1, says dist/ is not a directory of regular files, never starts the gates container, and
    writes no record.
    Source: the build script's header: the host hashes every file in dist/, and a non-regular entry
    has no hash that stands for it.
    """
    repo = project(tmp_path, stub_build=True, leave_link=True)
    release_edits(repo)
    status, out, err = build(repo)
    assert status == 1
    assert "no dist/ of regular files" in err
    assert [
        line for line in reported(out) if line.startswith("RAN") and "container_gates" in line
    ] == []
    assert not (repo / "release-records").exists()


def test_a_gates_container_that_refuses_ends_the_build_and_leaves_no_archive_and_no_record(
    tmp_path: Path,
) -> None:
    """The gates container's exit status is the build's, after the build container succeeded.

    Expected: with the build container run and the gates container refusing with 23, the build exits
    23, no gate ran, and neither dist/ nor release-records/ exists.
    Source: the build script's header: records are written only after both containers exited 0.
    """
    repo = project(tmp_path, stub_build=True, refuse_gates_container=True)
    release_edits(repo)
    status, out, _ = build(repo)
    assert status == 23
    assert [line for line in reported(out) if line.startswith("GATE check_")] == []
    assert not (repo / "dist").exists()
    assert not (repo / "release-records").exists()


def test_the_records_hold_the_hashes_taken_before_the_gates_ran(tmp_path: Path) -> None:
    """SHA256SUMS is the hash list of the build container's output, checked against the copy.

    Expected: after a successful build, SHA256SUMS lists each file of dist/ as
    `<sha256>  dist/<name>` sorted by name, and every line verifies against the copied dist/.
    Source: the build script's header: SHA256SUMS is the hash list taken when the build container
    exited, written only after the gates container and the comparison passed.
    """
    repo = project(tmp_path, stub_build=True)
    release_edits(repo)
    status, _, err = build(repo)
    assert status == 0, err
    records = (repo / "release-records" / "SHA256SUMS").read_text(encoding="utf-8")
    assert records == manifest_for(repo)
    assert [line.split("  ")[1] for line in records.splitlines()] == [
        f"dist/{WHEEL}",
        f"dist/{SDIST}",
    ]


# -- the container is the boundary, and its failure is the build's ---------------------------


def _with_fake_docker(tmp_path: Path, status: int) -> tuple[dict[str, str], Path]:
    shims = tmp_path / "shims"
    log = tmp_path / "docker.log"
    log.touch()
    fake_docker(shims, log, status=status)
    return {"PATH": f"{shims}{os.pathsep}{os.environ['PATH']}"}, log


def test_a_container_that_refuses_ends_the_build_and_leaves_no_archive_and_no_record(
    tmp_path: Path,
) -> None:
    """The build calls the real container runner, and the container's exit status is the build's.

    Expected: with the real in_container.sh and a docker that exits 23, the build exits 23, docker
    was started once, and neither dist/ nor release-records/ exists.
    Source: the build script's header: the build and the gates run in containers, and the
    archives and records are written on the host only after both exit 0.
    """
    repo = project(tmp_path, host_runner=False, stub_build=True)
    release_edits(repo)
    environment, log = _with_fake_docker(tmp_path, 23)
    status, _, _ = build(repo, environment)
    assert status == 23
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1
    assert not (repo / "dist").exists()
    assert not (repo / "release-records").exists()


def test_a_container_that_exits_zero_without_the_archives_does_not_write_the_records(
    tmp_path: Path,
) -> None:
    """The records follow a successful container that produced the archives, not just its status.

    Expected: with the real in_container.sh and a docker that exits 0 and builds nothing, the build
    exits non-zero and release-records/ does not exist.
    Source: the build script's header: only after the container succeeded are dist/ copied out and
    the records written.
    """
    repo = project(tmp_path, host_runner=False, stub_build=True)
    release_edits(repo)
    environment, _ = _with_fake_docker(tmp_path, 0)
    status, _, err = build(repo, environment)
    assert status != 0
    assert "the build container left no dist/" in err
    assert not (repo / "release-records").exists()


def test_a_missing_scanner_is_refused_before_the_container_starts(tmp_path: Path) -> None:
    """The content gate needs the pinned scanner, so the build says so before it spends a build.

    Expected: with no scanner binary at the repository root, the build exits 1, names the scanner,
    and the container runner is not called.
    Source: the build script's usage of the scanner: the pinned gitleaks binary that
    install_gitleaks.sh places at the repository root is mounted into the container.
    """
    repo = project(tmp_path, stub_build=True, scanner=False)
    release_edits(repo)
    status, out, err = build(repo)
    assert status == 1
    assert "the scanner" in err
    assert reported(out) == []


# -- the working-tree rule ----------------------------------------------------------------


def test_the_release_files_stay_unstaged_so_the_git_plugin_commits_them(tmp_path: Path) -> None:
    """A staged file would be skipped by the release commit, so the release would lack it.

    Expected: after a successful build, the repository's index equals HEAD, and `git status` still
    shows the three release files as modified and unstaged.
    Source: the git plugin's documented behaviour: it commits the files that `git ls-files -m -o`
    lists, those that differ from the index, so a file already staged is not committed.
    """
    repo = project(tmp_path, stub_build=True)
    release_edits(repo)
    status, _, _ = build(repo)
    assert status == 0
    assert git(repo, "diff", "--cached", "--name-only") == ""
    assert git(repo, "ls-files", "-m").splitlines() == ASSETS


@pytest.mark.parametrize(
    "kind",
    [
        "untracked file",
        "modified file",
        "staged other file",
        "staged release file",
        "new file in a directory",
    ],
)
def test_a_change_beyond_the_unstaged_release_files_is_refused_before_anything_is_built(
    tmp_path: Path, kind: str
) -> None:
    """The release commit holds three unstaged files; any other difference would be built but not
    committed.

    Expected: with an untracked file, a modified tracked file other than the three, a staged change
    to another file, a staged release file or a new file in a new directory, the build exits 1,
    names the offending path, and neither the container nor the build step is called.
    Source: the build script's header: the working tree must show unstaged changes only to the three
    release files, and no untracked file .gitignore does not cover.
    """
    repo = project(tmp_path, stub_build=True)
    offender = {
        "untracked file": "stray.txt",
        "modified file": ".gitignore",
        "staged other file": "README.md",
        "staged release file": "CHANGELOG.md",
        "new file in a directory": "docs/new/page.md",
    }[kind]
    release_edits(repo)
    if kind == "modified file":
        write(repo / offender, (repo / offender).read_text(encoding="utf-8") + "\n# edited\n")
    elif kind == "staged other file":
        write(repo / offender, "staged\n")
        git(repo, "add", offender)
    elif kind == "staged release file":
        git(repo, "add", offender)
    else:
        write(repo / offender, "x\n")
    status, out, err = build(repo)
    assert status == 1
    assert offender in err
    assert reported(out) == []


def test_a_version_that_is_not_a_plain_semantic_version_is_refused(tmp_path: Path) -> None:
    """The build is for one MAJOR.MINOR.PATCH version.

    Expected: running the build with 0.1 exits 1 and starts nothing.
    Source: the build script's usage: build.sh <version>, a bare MAJOR.MINOR.PATCH.
    """
    repo = project(tmp_path, stub_build=True)
    status, out, _ = build(repo, version="0.1")
    assert status == 1
    assert reported(out) == []


@pytest.mark.parametrize(
    ("requires", "requirements", "message"),
    [
        ('["setuptools>=68", "wheel"]', None, "must be exactly one 'setuptools==X.Y.Z' pin"),
        (None, "twine==7.0.0\n", "has no exact 'build==X.Y.Z' pin"),
        (None, "setuptools==1.0.0\nbuild==1.6.1\n", "pins setuptools '1.0.0' but [build-system]"),
    ],
)
def test_a_build_without_the_exact_pins_is_refused_before_any_environment_exists(
    tmp_path: Path, requires: str | None, requirements: str | None, message: str
) -> None:
    """The recipe needs one exact setuptools and one exact build frontend.

    Expected: with a build system that asks for a setuptools range and the wheel package, with a
    requirements file that has no exact build pin, or with one whose setuptools version differs from
    the build system's pin, the build exits 1, says what is wrong, runs no gate, and leaves no
    archive and no record.
    Source: the recipe in scripts/release/build_dist.sh: the setuptools pin is read from
    pyproject.toml and the build pin from build-requirements.txt, each must be exact, and the file's
    setuptools version must equal the declared pin.
    """
    repo = project(tmp_path, requires=requires, build_requirements=requirements)
    release_edits(repo)
    status, out, err = build(repo)
    assert status == 1
    assert message in err
    assert _gates_run(out) == []
    assert not (repo / "dist").exists()
    assert not (repo / "release-records").exists()
