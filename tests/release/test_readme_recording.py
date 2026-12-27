"""The README's recording: the linked file is in the tree, and the tag in its URL is the release's.

The README is shown on PyPI, so the recording is linked by an absolute URL that names the tag of
the release; the URL answers once that tag exists, but the file it names must be in this tree.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from tests.release._support import tree

if TYPE_CHECKING:
    from pathlib import Path

#: The size limit of a recording kept in the tree, in bytes.
MAX_BYTES = 200 * 1024

_RAW = re.compile(
    r"!\[(?P<alt>[^\]]*)\]\(https://raw\.githubusercontent\.com/sovantica/engrava-integrations/"
    r"(?P<tag>[^/\s)]+)/(?P<path>[^\s)]+\.gif)\)"
)


def recording_problems(readme: str, root: Path, version: str) -> list[str]:
    """Return what is wrong with the recordings the README links, none if it links none."""
    problems = []
    for match in _RAW.finditer(readme):
        path = root / match.group("path")
        if match.group("tag") != f"v{version}":
            problems.append(f"the URL names tag {match.group('tag')!r}, not 'v{version}'")
        if not path.is_file():
            problems.append(f"{match.group('path')} is not in the tree")
        elif path.stat().st_size > MAX_BYTES:
            problems.append(f"{match.group('path')} is larger than {MAX_BYTES} bytes")
        if not match.group("alt").strip():
            problems.append("the recording has no alt text")
    return problems


def _version() -> str:
    data = json.loads((tree() / "release-target.json").read_text(encoding="utf-8"))
    return str(data["version"])


def test_the_linked_recording_is_in_the_tree_under_the_tag_of_this_release() -> None:
    """Expected: each recording the README links names a file the tree holds, within the size
    limit, with alt text, in a URL whose tag is ``v`` plus the version in release-target.json.
    Source: PyPI shows the README at release; the URL is absolute, so the file and the tag are
    what keep it from being a dead picture.
    """
    readme = (tree() / "README.md").read_text(encoding="utf-8")
    assert _RAW.search(readme), "the README links no recording"
    assert recording_problems(readme, tree(), _version()) == []


def test_a_wrong_tag_a_missing_file_a_large_file_and_missing_alt_text_are_reported(
    tmp_path: Path,
) -> None:
    """Counter-states: each defect, planted in a temporary tree, is reported."""
    base = "https://raw.githubusercontent.com/sovantica/engrava-integrations"
    (tmp_path / "docs" / "assets").mkdir(parents=True)
    (tmp_path / "docs" / "assets" / "ok.gif").write_bytes(b"x")
    (tmp_path / "docs" / "assets" / "big.gif").write_bytes(b"x" * (MAX_BYTES + 1))

    def link(tag: str, name: str, alt: str = "a recording") -> str:
        return f"![{alt}]({base}/{tag}/docs/assets/{name})"

    assert recording_problems(link("v1.2.3", "ok.gif"), tmp_path, "1.2.3") == []
    assert recording_problems("no picture here", tmp_path, "1.2.3") == []
    assert recording_problems(link("v1.2.2", "ok.gif"), tmp_path, "1.2.3")
    assert recording_problems(link("v1.2.3", "gone.gif"), tmp_path, "1.2.3")
    assert recording_problems(link("v1.2.3", "big.gif"), tmp_path, "1.2.3")
    assert recording_problems(link("v1.2.3", "ok.gif", alt=" "), tmp_path, "1.2.3")
