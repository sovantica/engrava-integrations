"""The frozen replay and upgrade fixture sets of the version the release declares.

Each released version freezes its own replay fixtures (``tests/replay/fixtures/<version>/``)
and upgrade fixtures (``tests/upgrade/fixtures/<version>/``). The replay and upgrade tests
look for the version in ``pyproject.toml``, which only the release job changes, so a release
pull request used to pass until the release commit itself went red. This test reads the
version a release pull request declares in ``release-target.json`` and asks for its sets
before the release exists. It imports no adapter and needs no framework extra.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from tests.release._support import tree, write

if TYPE_CHECKING:
    from pathlib import Path

KINDS = ("replay", "upgrade")


def _version_key(name: str) -> tuple[int, ...]:
    return tuple(int(part) for part in name.split("."))


def _fixture_dir(root: Path, kind: str) -> Path:
    return root / "tests" / kind / "fixtures"


def _file_names(directory: Path) -> set[str]:
    return {p.name for p in directory.iterdir() if p.is_file() and p.name != "__init__.py"}


def missing_files(root: Path, kind: str, version: str) -> list[str]:
    """Return what the ``version`` set of ``kind`` lacks, as a list of readable problems.

    A set is complete when it holds every file name the newest earlier set holds; with no
    earlier set it must hold at least one file.
    """
    base = _fixture_dir(root, kind)
    earlier = sorted(
        (p.name for p in base.iterdir() if p.is_dir() and p.name[:1].isdigit()),
        key=_version_key,
    )
    earlier = [name for name in earlier if _version_key(name) < _version_key(version)]
    target = base / version
    if not target.is_dir():
        return [f"{kind}: no fixture directory {version}"]
    present = _file_names(target)
    if not earlier:
        return [] if present else [f"{kind}: fixture directory {version} is empty"]
    reference = earlier[-1]
    return [
        f"{kind}: {version} lacks {name}, which {reference} has"
        for name in sorted(_file_names(base / reference) - present)
    ]


def _declared_target(root: Path) -> str:
    return str(json.loads((root / "release-target.json").read_text(encoding="utf-8"))["version"])


@pytest.mark.parametrize("kind", KINDS)
def test_the_declared_release_target_has_complete_fixture_sets(kind: str) -> None:
    """The version in release-target.json has its frozen set, for all three adapters.

    Expected: tests/<kind>/fixtures/<version>/ exists for the declared version and holds every
    file the newest earlier set holds (the OpenAI Agents, Google ADK and LangGraph files alike).
    Source: each released version freezes its own fixtures, and the replay and upgrade tests
    require them for the version in pyproject.toml, which only the release job changes.
    """
    root = tree()
    assert missing_files(root, kind, _declared_target(root)) == []


def _tree_with_sets(tmp_path: Path, versions: dict[str, tuple[str, ...]]) -> Path:
    for kind in KINDS:
        for version, names in versions.items():
            for name in names:
                write(tmp_path / "tests" / kind / "fixtures" / version / name, "")
    return tmp_path


def test_a_target_version_without_a_set_is_reported(tmp_path: Path) -> None:
    """A target whose fixtures were never made is named for both kinds.

    Expected: with a 0.1.0 set and no 0.2.0 set, asking for 0.2.0 reports the missing directory
    for the replay and the upgrade fixtures.
    Source: the check's contract in this module: a missing directory is a missing set.
    """
    root = _tree_with_sets(tmp_path, {"0.1.0": ("a.json", "b.json")})
    assert [problem for kind in KINDS for problem in missing_files(root, kind, "0.2.0")] == [
        "replay: no fixture directory 0.2.0",
        "upgrade: no fixture directory 0.2.0",
    ]


def test_a_set_missing_a_file_of_the_newest_earlier_set_is_reported(tmp_path: Path) -> None:
    """A partial set is incomplete, and the comparison is with the newest earlier set.

    Expected: with 0.1.0 holding a.json and b.json, 0.1.1 holding the same, and 0.2.0 holding
    only a.json, 0.2.0 lacks b.json, which 0.1.1 has, and 0.1.1 is complete.
    Source: the check's contract in this module: complete means the same file names as the
    newest earlier set.
    """
    root = _tree_with_sets(
        tmp_path,
        {"0.1.0": ("a.json", "b.json"), "0.1.1": ("a.json", "b.json"), "0.2.0": ("a.json",)},
    )
    assert missing_files(root, "replay", "0.1.1") == []
    assert missing_files(root, "upgrade", "0.2.0") == [
        "upgrade: 0.2.0 lacks b.json, which 0.1.1 has"
    ]


def test_the_newest_earlier_set_is_chosen_by_version_not_by_name(tmp_path: Path) -> None:
    """Versions compare as numbers, so 0.10.0 is later than 0.9.0.

    Expected: with 0.9.0 holding a.json and 0.10.0 holding a.json and b.json, a 0.11.0 set
    holding a.json lacks b.json.
    Source: the check's contract in this module: the reference is the newest earlier version.
    """
    root = _tree_with_sets(tmp_path, {"0.9.0": ("a.json",), "0.10.0": ("a.json", "b.json")})
    write(root / "tests" / "replay" / "fixtures" / "0.11.0" / "a.json", "")
    assert missing_files(root, "replay", "0.11.0") == [
        "replay: 0.11.0 lacks b.json, which 0.10.0 has"
    ]
