"""No tracked file but the changelog names the repository that owns the harness seam.

That repository is private, so a reader who meets its name has nothing to open, and the name
would be announced before its own release. The name is built from parts here, so this file does
not hold it.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from tests.release._support import commit_all, git, init_repo, tree, write

if TYPE_CHECKING:
    from pathlib import Path

#: Built from parts: the literal appears in no tracked file, this one included.
FAMILY, HARNESS = "engrava", "plug" + "ins"
NEEDLE = f"{FAMILY}-{HARNESS}"
#: The changelog is generated from commit messages already on the public branches, which are not
#: rewritten, so it is the one file allowed to carry the name.
EXEMPT = "CHANGELOG.md"


def files_naming(root: Path, needle: str = NEEDLE) -> list[str]:
    """Return the paths of the tracked files under ``root`` that contain ``needle``.

    Only paths are returned, never the matching text, so a failure cannot repeat the name.
    """
    listed = subprocess.run(
        ["git", "ls-files", "-z"],  # noqa: S607
        cwd=root,
        capture_output=True,
        check=True,
    ).stdout
    wanted = needle.lower().encode()
    hits = []
    for name in sorted(listed.decode("utf-8").split("\0")):
        path = root / name
        if not name or name == EXEMPT or not path.is_file():
            continue
        if wanted in path.read_bytes().lower() or wanted in name.lower().encode():
            hits.append(name)
    return hits


def test_no_tracked_file_but_the_changelog_names_the_private_repository() -> None:
    """The seam wording, the contributor text and the scripts do not name the private repository.

    Expected: no tracked file other than CHANGELOG.md, by content or by path, holds the name.
    Source: the public surface must not name a repository its readers cannot open.
    """
    assert files_naming(tree()) == []


def test_the_scan_finds_the_name_in_content_and_in_a_path_and_exempts_the_changelog(
    tmp_path: Path,
) -> None:
    """The counter-state: the same scan, run on a temporary repository with the name planted.

    Expected: the planted files are reported by path, in any case; the planted changelog is not,
    though it is tracked; the clean file is not. The scan returns paths only.
    Source: the scan above would also pass if it could not find anything.
    """
    repo = init_repo(tmp_path / "copy")
    write(repo / "clean.md", "nothing to see\n")
    write(repo / "README.md", f"Bundles live in {NEEDLE.upper()}.\n")
    write(repo / "docs" / "nested.txt", f"see {NEEDLE}\n")
    write(repo / f"{NEEDLE}.txt", "an innocent body\n")
    write(repo / EXEMPT, f"- mentions {NEEDLE}\n")
    commit_all(repo, "chore: seed")
    hits = files_naming(repo)
    assert git(repo, "ls-files", EXEMPT) == EXEMPT
    assert hits == ["README.md", "docs/nested.txt", f"{NEEDLE}.txt"]
