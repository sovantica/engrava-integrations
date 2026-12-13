"""The checks the publish job runs on the downloaded artefact before it uploads anything."""

from __future__ import annotations

import ast
import os
import sys
from typing import TYPE_CHECKING

import pytest

from tests.release._support import (
    as_json,
    build_sdist,
    build_wheel,
    fake_server,
    manifest_for,
    run_script,
    script,
    sha256_of,
    write,
)

if TYPE_CHECKING:
    from pathlib import Path

WHEEL = "engrava_integrations-0.1.0-py3-none-any.whl"
SDIST = "engrava_integrations-0.1.0.tar.gz"
TREE = "a" * 40
OTHER_TREE = "b" * 40
COMMIT = "c" * 40
TAG_OBJECT = "d" * 40


def _artefact(tmp_path: Path) -> Path:
    """A downloaded artefact: dist/ with both archives and release-records/ with the manifest."""
    artefact = tmp_path / "artefact"
    build_wheel(
        artefact / "dist", "engrava-integrations", "0.1.0", {"engrava_integrations/__init__.py": ""}
    )
    build_sdist(artefact / "dist", "engrava-integrations", "0.1.0", {"README.md": "demo\n"})
    write(artefact / "release-records" / "SHA256SUMS", manifest_for(artefact))
    write(artefact / "release-records" / "release-tree.txt", f"{TREE}\n")
    return artefact


# -- the manifest --------------------------------------------------------------------------


def _verify(artefact: Path) -> tuple[int, str]:
    result = run_script("verify_manifest.py", artefact)
    return result.returncode, result.stderr


def test_an_artefact_that_matches_its_manifest_passes(tmp_path: Path) -> None:
    """The bytes downloaded are the bytes the build recorded.

    Expected: an artefact whose dist/ holds exactly the two files its manifest lists, with their
    digests, passes with exit 0.
    Source: the check's contract in scripts/release/verify_manifest.py: exit 0 when the files and
    the manifest agree exactly.
    """
    assert _verify(_artefact(tmp_path)) == (0, "")


def test_a_byte_changed_after_the_manifest_is_refused(tmp_path: Path) -> None:
    """An archive altered after the build no longer matches what was gated.

    Expected: after one byte of the wheel is changed, the check exits 1 and the error output says
    that the wheel differs from the manifest.
    Source: the check's contract in scripts/release/verify_manifest.py: exit 1 when a listed
    file's digest differs.
    """
    artefact = _artefact(tmp_path)
    wheel = artefact / "dist" / WHEEL
    wheel.write_bytes(wheel.read_bytes() + b"x")
    status, err = _verify(artefact)
    assert status == 1
    assert f"{WHEEL} differs from the manifest" in err


def test_a_file_the_manifest_does_not_list_is_refused(tmp_path: Path) -> None:
    """A file added to dist/ after the build would be uploaded unchecked.

    Expected: with an extra file in dist/, the check exits 1 and the error output names it.
    Source: the check's contract in scripts/release/verify_manifest.py: exit 1 when dist/ holds a
    file the manifest does not list.
    """
    artefact = _artefact(tmp_path)
    write(artefact / "dist" / "extra.whl", "x")
    status, err = _verify(artefact)
    assert status == 1
    assert "extra.whl, which the manifest does not list" in err


def test_a_listed_file_that_is_missing_is_refused(tmp_path: Path) -> None:
    """An archive that is gone cannot be uploaded as recorded.

    Expected: with the sdist removed from dist/, the check exits 1 and the error output says it is
    listed but missing.
    Source: the check's contract in scripts/release/verify_manifest.py: exit 1 when a listed file
    is missing.
    """
    artefact = _artefact(tmp_path)
    (artefact / "dist" / SDIST).unlink()
    status, err = _verify(artefact)
    assert status == 1
    assert f"{SDIST} is listed in the manifest but missing" in err


@pytest.mark.parametrize(
    "manifest",
    ["not a manifest line\n", f"{'0' * 64} dist/{WHEEL}\n"],
)
def test_a_malformed_manifest_is_refused(tmp_path: Path, manifest: str) -> None:
    """A manifest in another format verifies nothing.

    Expected: with a line that is not '<sha256>  dist/<name>', or a line with one space instead of
    two, the check exits 1 with a refusal message of its own, not a traceback.
    Source: the check's contract in scripts/release/verify_manifest.py: exit 1 when the manifest is
    malformed.
    """
    artefact = _artefact(tmp_path)
    write(artefact / "release-records" / "SHA256SUMS", manifest)
    status, err = _verify(artefact)
    assert status == 1
    assert err.startswith("verify manifest: ")


def test_an_artefact_with_no_files_and_an_empty_manifest_is_refused(tmp_path: Path) -> None:
    """Nothing to verify is not a pass: the empty manifest of an empty dist/ must still fail.

    Expected: with an empty dist/ and an empty manifest, the check exits 1 and the error output says
    the manifest lists no file.
    Source: the check's contract in scripts/release/verify_manifest.py: exit 1 when the manifest is
    empty.
    """
    artefact = tmp_path / "artefact"
    (artefact / "dist").mkdir(parents=True)
    write(artefact / "release-records" / "SHA256SUMS", "")
    status, err = _verify(artefact)
    assert status == 1
    assert "lists no file" in err


def test_a_manifest_that_lists_a_file_twice_is_refused(tmp_path: Path) -> None:
    """A repeated name would let the second line hide a difference in the first.

    Expected: with the correct manifest followed by a second copy of its first line, the check exits
    1 and the error output says the file is listed twice.
    Source: the check's contract in scripts/release/verify_manifest.py: exit 1 when the manifest is
    malformed, a name listed twice included.
    """
    artefact = _artefact(tmp_path)
    manifest = manifest_for(artefact)
    write(
        artefact / "release-records" / "SHA256SUMS",
        manifest + manifest.splitlines(keepends=True)[0],
    )
    status, err = _verify(artefact)
    assert status == 1
    assert "lists engrava_integrations-0.1.0-py3-none-any.whl twice" in err


# -- the tag's tree ------------------------------------------------------------------------


def _api_routes(*, ref_type: str = "commit", tree: str = TREE) -> dict[str, tuple[int, bytes]]:
    repo = "repos/sovantica/engrava-integrations/git"
    routes = {
        f"/{repo}/commits/{COMMIT}": (200, as_json({"tree": {"sha": tree}})),
        f"/{repo}/tags/{TAG_OBJECT}": (200, as_json({"object": {"type": "commit", "sha": COMMIT}})),
    }
    reference = {"type": ref_type, "sha": COMMIT if ref_type == "commit" else TAG_OBJECT}
    routes[f"/{repo}/ref/tags/v0.1.0"] = (200, as_json({"object": reference}))
    return routes


def _tag_tree(artefact: Path, routes: dict[str, tuple[int, bytes]]) -> tuple[int, str]:
    env = {**os.environ}
    env.pop("GITHUB_TOKEN", None)
    with fake_server(routes) as base:
        result = run_script(
            "check_tag_tree.py",
            "--repository", "sovantica/engrava-integrations",
            "--version", "0.1.0",
            "--recorded", artefact / "release-records" / "release-tree.txt",
            "--api-url", base,
            env=env,
        )  # fmt: skip
    return result.returncode, result.stderr


@pytest.mark.parametrize("ref_type", ["commit", "tag"])
def test_a_tag_whose_tree_is_the_recorded_tree_passes(tmp_path: Path, ref_type: str) -> None:
    """The release commit's tree is the tree the archives were built from.

    Expected: when the API answers that tag v0.1.0 names a commit, directly or through an
    annotated tag object, whose tree equals the recorded tree, the check exits 0.
    Source: the check's contract in scripts/release/check_tag_tree.py: exit 0 when the tag's tree
    equals the recorded tree.
    """
    assert _tag_tree(_artefact(tmp_path), _api_routes(ref_type=ref_type)) == (0, "")


def test_a_tag_with_another_tree_is_refused(tmp_path: Path) -> None:
    """A tag that names a different tree than the one built is not the release that was gated.

    Expected: when the API answers a tree that differs from the recorded one, the check exits 1
    and the error output names both trees.
    Source: the check's contract in scripts/release/check_tag_tree.py: exit 1 on a difference
    between the tag's tree and the recorded tree.
    """
    status, err = _tag_tree(_artefact(tmp_path), _api_routes(tree=OTHER_TREE))
    assert status == 1
    assert OTHER_TREE in err
    assert TREE in err


def test_a_tag_the_api_does_not_know_is_refused(tmp_path: Path) -> None:
    """No tag, no release to publish.

    Expected: when the API answers 404 for tag v0.1.0, the check exits 1.
    Source: the check's contract in scripts/release/check_tag_tree.py: exit 1 on an API failure.
    """
    status, err = _tag_tree(_artefact(tmp_path), {})
    assert status == 1
    assert err.startswith("tag tree check: ")


def test_a_tag_that_names_no_commit_or_a_commit_without_a_tree_is_refused(tmp_path: Path) -> None:
    """The chain from tag to tree must reach a commit and a tree.

    Expected: when the API answers that tag v0.1.0 names a tree, or names a commit the API describes
    without a tree, the check exits 1 with a refusal message naming what is wrong.
    Source: the check's contract in scripts/release/check_tag_tree.py: tag to commit to tree, exit 1
    on anything else.
    """
    repo = "repos/sovantica/engrava-integrations/git"
    names_a_tree = {
        f"/{repo}/ref/tags/v0.1.0": (200, as_json({"object": {"type": "tree", "sha": COMMIT}}))
    }
    no_tree = {
        f"/{repo}/ref/tags/v0.1.0": (200, as_json({"object": {"type": "commit", "sha": COMMIT}})),
        f"/{repo}/commits/{COMMIT}": (200, as_json({})),
    }
    artefact = _artefact(tmp_path)
    tree_status, tree_err = _tag_tree(artefact, names_a_tree)
    commit_status, commit_err = _tag_tree(artefact, no_tree)
    assert (tree_status, commit_status) == (1, 1)
    assert "names a tree, not a commit" in tree_err
    assert "the commit has no tree" in commit_err


@pytest.mark.parametrize("recorded", ["", "not a sha\n", "ABCDEF\n"])
def test_an_unreadable_recorded_tree_is_refused(tmp_path: Path, recorded: str) -> None:
    """A record that holds no tree sha cannot be compared with anything.

    Expected: with a recorded tree file that is empty or does not hold a 40-character lowercase
    hexadecimal sha, the check exits 1.
    Source: the check's contract in scripts/release/check_tag_tree.py: exit 1 on an unreadable
    record.
    """
    artefact = _artefact(tmp_path)
    write(artefact / "release-records" / "release-tree.txt", recorded)
    status, err = _tag_tree(artefact, _api_routes())
    assert status == 1
    assert "does not hold a tree sha" in err


# -- reconciliation with the index ---------------------------------------------------------


def _reconcile(
    tmp_path: Path, artefact: Path, listed: dict[str, str] | None
) -> tuple[int, str, dict[str, str], str]:
    """Run the reconciliation against a fake index that lists ``listed`` (``None``: unknown).

    The staged files are returned as name to the sha256 of the bytes staged.
    """
    manifest = artefact / "release-records" / "SHA256SUMS"
    out = tmp_path / "upload"
    output = tmp_path / "github-output"
    route = "/engrava-integrations/0.1.0/json"
    routes = (
        {}
        if listed is None
        else {
            route: (
                200,
                as_json(
                    {"urls": [{"filename": n, "digests": {"sha256": d}} for n, d in listed.items()]}
                ),
            )
        }
    )
    with fake_server(routes) as base:
        result = run_script(
            "reconcile_pypi.py",
            "--version", "0.1.0",
            "--dist", artefact / "dist",
            "--manifest", manifest,
            "--out", out,
            "--index-url", base,
            env={**os.environ, "GITHUB_OUTPUT": str(output)},
        )  # fmt: skip
    staged = {path.name: sha256_of(path) for path in sorted(out.iterdir())} if out.is_dir() else {}
    published = output.read_text(encoding="utf-8") if output.exists() else ""
    return result.returncode, published, staged, result.stderr


def _digests(artefact: Path) -> dict[str, str]:
    lines = (artefact / "release-records" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    return {line.split("  dist/")[1]: line.split("  ")[0] for line in lines}


def test_with_nothing_listed_both_archives_are_staged_for_upload(tmp_path: Path) -> None:
    """The first publish of a version uploads both archives.

    Expected: when the index answers 404 for the version, the reconciliation exits 0, stages the
    wheel and the sdist with the digests the manifest lists, and reports upload=true.
    Source: the script's contract in scripts/release/reconcile_pypi.py: a 404 means nothing is
    listed, and the files the index does not list are staged, byte for byte, for upload.
    """
    artefact = _artefact(tmp_path)
    status, output, staged, _ = _reconcile(tmp_path, artefact, None)
    assert (status, output) == (0, "upload=true\n")
    assert staged == _digests(artefact)


def test_one_listed_file_with_a_matching_digest_leaves_only_the_other(tmp_path: Path) -> None:
    """A publish that stopped half way is completed with the missing archive only.

    Expected: when the index lists the wheel with the manifest's digest, the reconciliation exits
    0, stages only the sdist, with the digest the manifest lists, and reports upload=true.
    Source: the script's contract in scripts/release/reconcile_pypi.py: only the files the index
    does not list are staged, byte for byte, when every listed file matches the manifest.
    """
    artefact = _artefact(tmp_path)
    digests = _digests(artefact)
    status, output, staged, _ = _reconcile(tmp_path, artefact, {WHEEL: digests[WHEEL]})
    assert (status, output) == (0, "upload=true\n")
    assert staged == {SDIST: digests[SDIST]}


def test_both_files_listed_with_matching_digests_leave_nothing_to_upload(tmp_path: Path) -> None:
    """A re-run after a complete publish uploads nothing and succeeds.

    Expected: when the index lists both archives with the manifest's digests, the reconciliation
    exits 0, stages nothing and reports upload=false.
    Source: the script's contract in scripts/release/reconcile_pypi.py: upload=false when the
    index already holds every archive of the manifest.
    """
    artefact = _artefact(tmp_path)
    status, output, staged, _ = _reconcile(tmp_path, artefact, _digests(artefact))
    assert (status, output, staged) == (0, "upload=false\n", {})


def test_a_manifest_file_missing_from_dist_cannot_be_staged(tmp_path: Path) -> None:
    """An archive the manifest records but the download lacks cannot be uploaded.

    Expected: when the sdist is missing from the downloaded dist/ and the index lists nothing, the
    reconciliation exits 1, does not stage the missing sdist, and writes no upload output, so
    nothing is uploaded.
    Source: the script's contract in scripts/release/reconcile_pypi.py: the files the index does not
    list are staged from dist/, and a failure to stage them is a refusal.
    """
    artefact = _artefact(tmp_path)
    (artefact / "dist" / SDIST).unlink()
    status, output, staged, err = _reconcile(tmp_path, artefact, None)
    assert (status, output) == (1, "")
    assert SDIST not in staged
    assert "reconcile: cannot stage the files to upload" in err


def test_a_listed_file_with_another_digest_is_refused_and_stages_nothing(tmp_path: Path) -> None:
    """A file on the index that differs from the manifest cannot be completed or replaced.

    Expected: when the index lists the wheel with a digest that differs from the manifest's, the
    reconciliation exits 1, stages nothing and writes no upload output.
    Source: the script's contract in scripts/release/reconcile_pypi.py: it fails, uploading
    nothing, when the index lists a file whose sha256 differs from the manifest's.
    """
    artefact = _artefact(tmp_path)
    status, output, staged, _ = _reconcile(tmp_path, artefact, {WHEEL: "0" * 64})
    assert (status, output, staged) == (1, "", {})


def test_a_listed_file_the_manifest_does_not_hold_is_refused_and_stages_nothing(
    tmp_path: Path,
) -> None:
    """A file on the index that this build never produced is not something to complete.

    Expected: when the index lists a file named for another platform alongside the wheel, the
    reconciliation exits 1, stages nothing and writes no upload output.
    Source: the script's contract in scripts/release/reconcile_pypi.py: it fails, uploading
    nothing, when the index lists a file the manifest does not hold.
    """
    artefact = _artefact(tmp_path)
    listed = {
        WHEEL: _digests(artefact)[WHEEL],
        "engrava_integrations-0.1.0-py3-none-win_amd64.whl": "1" * 64,
    }
    status, output, staged, _ = _reconcile(tmp_path, artefact, listed)
    assert (status, output, staged) == (1, "", {})


# -- what the publish job runs on its runner ------------------------------------------------


@pytest.mark.parametrize("name", ["verify_manifest.py", "check_tag_tree.py", "reconcile_pypi.py"])
def test_the_scripts_the_publish_job_runs_on_its_runner_import_only_the_standard_library(
    name: str,
) -> None:
    """The publish job installs nothing, so what it runs can use nothing but the interpreter's own.

    Expected: every module that `import` or `from ... import` names at the top level of the script
    is in sys.stdlib_module_names.
    Source: the container boundary of the release mechanism: the publish job installs nothing on
    its runner, so these three scripts must run on the standard library alone.
    """
    tree = ast.parse(script(name).read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
    }
    assert sorted(imported - set(sys.stdlib_module_names)) == []
