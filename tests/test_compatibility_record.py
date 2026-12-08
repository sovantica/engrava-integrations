"""The README's compatibility record, checked against pyproject.toml, the index, the tags and the
install.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from tests.release._support import (
    as_json,
    call_script,
    commit_all,
    fake_server,
    git,
    init_repo,
    tree,
    write,
)

if TYPE_CHECKING:
    from pathlib import Path

PYPROJECT = """\
[project]
name = "demo"
version = "0.1.0"
dependencies = [
    "engrava>=0.7.2,<0.8",
]

[project.optional-dependencies]
openai-agents = ["openai-agents>=0.22.0,<0.24"]
google-adk = ["google-adk>=2.0.0,<3"]
langgraph = ["langgraph-checkpoint>=2.1.0,<5"]
dev = ["pytest>=8"]
"""

HEADER = (
    "| Axis | Declared range | Floor exercised | Highest exercised | State |\n"
    "|---|---|---|---|---|\n"
)
ROWS = [
    "| engrava | >=0.7.2,<0.8 | 0.7.2 | 0.7.2 | tested |",
    "| openai-agents (`[openai-agents]`) | >=0.22.0,<0.24 | 0.22.0 | 0.23.1 | tested |",
    "| google-adk (`[google-adk]`) | >=2.0.0,<3 | 2.0.0 | 2.13.0 | tested |",
    "| langgraph-checkpoint (`[langgraph]`) | >=2.1.0,<5 | 2.1.0 | 4.3.1 | tested |",
]
ITEMS = [
    "- Python: 3.11, 3.12, 3.13",
    "- Format identifiers: OpenAI Agents session mapping 1",
    "- Deprecated extras: none",
    "- Notes: none",
]


def release_text(
    version: str = "0.1.0", rows: list[str] | None = None, items: list[str] | None = None
) -> str:
    """One ``### <version>`` subsection in the exact shape."""
    body = "\n".join(ROWS if rows is None else rows)
    return (
        f"### {version}\n\n{HEADER}{body}\n\n" + "\n".join(ITEMS if items is None else items) + "\n"
    )


def readme(*releases: str, intro: str = "What was exercised.\n") -> str:
    """A README whose Compatibility section holds ``releases``."""
    return (
        f"# Demo\n\n## Compatibility\n\n{intro}\n"
        + "\n".join(releases)
        + "\n## Contributing\n\nText.\n"
    )


def workspace(tmp_path: Path, text: str | None = None, *, target: str = "0.1.0") -> Path:
    """A tree holding a README, pyproject.toml and release-target.json."""
    write(tmp_path / "README.md", readme(release_text()) if text is None else text)
    write(tmp_path / "pyproject.toml", PYPROJECT)
    write(tmp_path / "release-target.json", f'{{\n  "version": "{target}"\n}}\n')
    return tmp_path


def check(root: Path, *arguments: str, env: dict[str, str] | None = None) -> tuple[int, str, str]:
    """Run the record check on ``root``."""
    command: list[str | Path] = ["--root", root, *arguments]
    return call_script("check_compatibility_record.py", command, env=env)


# -- the repository's own record -----------------------------------------------------------


def test_the_repositorys_own_readme_passes_the_offline_checks() -> None:
    """The record in this repository's README is well formed and agrees with pyproject.toml.

    Expected: running the offline mode on this checkout exits 0.
    Source: the README's Compatibility section, whose ranges pyproject.toml is authoritative for,
    and the contract in scripts/release/check_compatibility_record.py: the offline checks always
    run.
    """
    status, _, err = check(tree())
    assert (status, err) == (0, "")


def test_the_introduction_tells_the_reader_what_the_table_is(tmp_path: Path) -> None:
    """The sentence above the subsections says what the record means.

    Expected: the Compatibility section's introduction in this repository's README mentions that
    the table records what was exercised at release time, that a later version in a range is
    unverified, that pyproject.toml is authoritative, and the three states.
    Source: the README's own Compatibility introduction, which has to say these four things for the
    table to be read correctly.
    """
    readme_text = (tree() / "README.md").read_text(encoding="utf-8")
    introduction = readme_text.split("## Compatibility", 1)[1].split("### ", 1)[0]
    flattened = " ".join(introduction.split())
    assert "what was exercised when a version was released" in flattened
    assert "unverified until a release exercises it" in flattened
    assert "`pyproject.toml` is authoritative" in flattened
    assert "`tested`, `unverified` or `broken`" in flattened


# -- the offline mode ----------------------------------------------------------------------


def test_a_well_formed_record_for_the_target_passes(tmp_path: Path) -> None:
    """A subsection in the exact shape whose rows agree with pyproject.toml passes.

    Expected: with a 0.1.0 subsection whose four rows carry both endpoints, the ranges
    pyproject.toml declares and the floor as each range's lower bound, and 0.1.0 as the target,
    the check exits 0.
    Source: the contract in scripts/release/check_compatibility_record.py: the offline checks pass
    when every rule holds.
    """
    status, out, err = check(workspace(tmp_path))
    assert (status, err) == (0, "")
    assert out == "compatibility record: ok (1 release(s) read; target 0.1.0)\n"


MALFORMED = {
    "no section": lambda text: text.replace("## Compatibility", "## Compat"),
    "heading is not a version": lambda text: text.replace("### 0.1.0", "### v0.1.0"),
    "table header altered": lambda text: text.replace("| Axis |", "| Dependency |"),
    "separator altered": lambda text: text.replace("|---|---|---|---|---|", "|---|---|---|---|"),
    "row with four cells": lambda text: text.replace(
        "| 0.7.2 | 0.7.2 | tested |", "| 0.7.2 | tested |"
    ),
    "state outside the vocabulary": lambda text: text.replace(
        "| 4.3.1 | tested |", "| 4.3.1 | works |"
    ),
    "unreadable range": lambda text: text.replace(">=2.0.0,<3", ">=two,<3"),
    "unreadable version": lambda text: text.replace("| 2.13.0 |", "| latest |"),
    "malformed axis cell": lambda text: text.replace("| engrava |", "| Engrava Core |"),
    "list item missing": lambda text: text.replace("- Deprecated extras: none\n", ""),
    "list items out of order": lambda text: text.replace(
        "- Python: 3.11, 3.12, 3.13\n- Format identifiers: OpenAI Agents session mapping 1\n",
        "- Format identifiers: OpenAI Agents session mapping 1\n- Python: 3.11, 3.12, 3.13\n",
    ),
    "no blank line before the list": lambda text: text.replace(
        "| tested |\n\n- Python", "| tested |\n- Python"
    ),
    "two rows for one distribution": lambda text: text.replace(
        "| google-adk (`[google-adk]`) |",
        "| engrava | >=0.7.2,<0.8 | 0.7.2 | 0.7.2 | tested |\n| google-adk (`[google-adk]`) |",
    ),
}


@pytest.mark.parametrize("name", list(MALFORMED))
def test_a_subsection_that_is_not_in_the_exact_shape_is_refused(tmp_path: Path, name: str) -> None:
    """Every deviation from the shape is a refusal, so the record stays machine-readable.

    Expected: for each of a README with no Compatibility section, a heading that is not a version,
    an altered table header or separator, a row with four cells, a state outside the vocabulary,
    an unreadable range or version, a malformed axis cell, a missing or reordered list item, a
    list with no blank line before it and two rows for one distribution, the check exits 1.
    Source: the contract in scripts/release/check_compatibility_record.py: every subsection has
    exactly the documented shape.
    """
    status, _, _ = check(workspace(tmp_path, MALFORMED[name](readme(release_text()))))
    assert status == 1


def test_subsections_out_of_order_or_repeated_are_refused(tmp_path: Path) -> None:
    """The subsections are unique and newest first.

    Expected: a README listing 0.1.0 above 0.2.0, or 0.1.0 twice, makes the check exit 1.
    Source: the contract in scripts/release/check_compatibility_record.py: one subsection per
    release, newest first.
    """
    older_first = check(
        workspace(tmp_path / "a", readme(release_text("0.1.0"), release_text("0.2.0")))
    )
    repeated = check(
        workspace(tmp_path / "b", readme(release_text("0.1.0"), release_text("0.1.0")))
    )
    assert (older_first[0], repeated[0]) == (1, 1)


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        (
            ("| 0.7.2 | 0.7.2 | tested |", "|  | 0.7.2 | tested |"),
            "engrava: lacks the floor endpoint",
        ),
        (
            ("| 0.7.2 | 0.7.2 | tested |", "| 0.7.2 |  | tested |"),
            "engrava: lacks the highest endpoint",
        ),
    ],
)
def test_an_axis_missing_an_endpoint_is_refused(
    tmp_path: Path, replacement: tuple[str, str], message: str
) -> None:
    """A row without both endpoints records nothing about one end of its range.

    Expected: with the target's engrava row lacking its floor, or lacking its highest endpoint, the
    check exits 1 and the error output names the axis and the missing endpoint.
    Source: the contract in scripts/release/check_compatibility_record.py: for the target's
    subsection, each axis has both endpoints.
    """
    text = readme(release_text()).replace(*replacement)
    status, _, err = check(workspace(tmp_path, text))
    assert status == 1
    assert message in err


def test_a_declared_range_that_differs_from_pyproject_is_refused(tmp_path: Path) -> None:
    """pyproject.toml is authoritative for every declared range.

    Expected: with the openai-agents row declaring >=0.22.0,<0.25 while pyproject.toml declares
    >=0.22.0,<0.24, the check exits 1 and the error output names the axis and both ranges.
    Source: the contract in scripts/release/check_compatibility_record.py: the declared range of
    each axis equals the one pyproject.toml declares.
    """
    text = readme(release_text()).replace(">=0.22.0,<0.24", ">=0.22.0,<0.25")
    status, _, err = check(workspace(tmp_path, text))
    assert status == 1
    assert (
        "0.1.0 openai-agents: declared range '>=0.22.0,<0.25' "
        "differs from pyproject.toml's '<0.24,>=0.22.0'" in err
    )


def test_a_row_naming_another_extra_than_pyproject_is_refused(tmp_path: Path) -> None:
    """The extra a row names is the one pyproject.toml puts the dependency under.

    Expected: with the google-adk row naming the extra [adk] while pyproject.toml declares
    google-adk under [google-adk], the check exits 1 and the error output names both extras.
    Source: the contract in scripts/release/check_compatibility_record.py: each row matches the
    axis pyproject.toml declares, including its extra.
    """
    text = readme(release_text()).replace("`[google-adk]`", "`[adk]`")
    status, _, err = check(workspace(tmp_path, text))
    assert status == 1
    assert (
        "0.1.0 google-adk: the row names extra 'adk', pyproject.toml declares 'google-adk'" in err
    )


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        (
            ("| 0.7.2 | 0.7.2 | tested |", "| 0.7.2 | 0.8.0 | tested |"),
            "engrava: the highest endpoint 0.8.0 is outside",
        ),
        (
            ("| 0.7.2 | 0.7.2 | tested |", "| 0.7.1 | 0.7.2 | tested |"),
            "engrava: the floor endpoint 0.7.1 is outside",
        ),
        (
            ("| 2.13.0 | tested |", "| 3.0.0 | tested |"),
            "google-adk: the highest endpoint 3.0.0 is outside",
        ),
    ],
)
def test_an_endpoint_outside_its_range_is_refused(
    tmp_path: Path, replacement: tuple[str, str], message: str
) -> None:
    """An endpoint the range does not admit was not exercised under that range.

    Expected: with an endpoint above the range's ceiling or below its floor, the check exits 1 and
    the error output names the axis, the endpoint and the range.
    Source: the contract in scripts/release/check_compatibility_record.py: both endpoints lie
    inside the declared range.
    """
    text = readme(release_text()).replace(*replacement)
    status, _, err = check(workspace(tmp_path, text))
    assert status == 1
    assert message in err


def test_a_floor_that_is_not_the_lower_bound_is_refused(tmp_path: Path) -> None:
    """The floor row records the bottom of the range, not a version above it.

    Expected: with the openai-agents floor 0.22.1, inside the range but not its lower bound 0.22.0,
    the check exits 1 and the error output names the lower bound.
    Source: the contract in scripts/release/check_compatibility_record.py: the floor is the range's
    lower bound.
    """
    text = readme(release_text()).replace("| 0.22.0 | 0.23.1 |", "| 0.22.1 | 0.23.1 |")
    status, _, err = check(workspace(tmp_path, text))
    assert status == 1
    assert "0.1.0 openai-agents: the floor 0.22.1 is not the range's lower bound 0.22.0" in err


def test_a_declared_axis_without_a_row_and_a_row_without_an_axis_are_refused(
    tmp_path: Path,
) -> None:
    """The table covers exactly the axes pyproject.toml declares.

    Expected: with the langgraph row removed, the check exits 1 naming the declared axis; with a
    row added for a distribution pyproject.toml does not declare, it exits 1 naming that row.
    Source: the contract in scripts/release/check_compatibility_record.py: every axis
    pyproject.toml declares has a row, and every row names a declared axis.
    """
    without = readme(release_text(rows=ROWS[:3]))
    extra = readme(
        release_text(
            rows=[*ROWS, "| llama-index (`[llama-index]`) | >=1,<2 | 1.0.0 | 1.0.0 | tested |"]
        )
    )
    _, _, missing_err = check(workspace(tmp_path / "a", without))
    _, _, extra_err = check(workspace(tmp_path / "b", extra))
    assert "0.1.0: no row for the declared axis langgraph-checkpoint" in missing_err
    assert "0.1.0 llama-index: pyproject.toml declares no such axis" in extra_err


def test_rows_of_a_release_other_than_the_target_are_not_checked_against_it(tmp_path: Path) -> None:
    """Only the subsection for the version in release-target.json is held to the row rules.

    Expected: with release-target.json declaring 0.2.0, a README that holds only a 0.1.0
    subsection whose engrava row lacks both endpoints passes with exit 0.
    Source: the contract in scripts/release/check_compatibility_record.py: the row rules apply
    when a subsection exists for the version in release-target.json.
    """
    text = readme(release_text()).replace("| 0.7.2 | 0.7.2 | tested |", "|  |  | tested |")
    status, _, err = check(workspace(tmp_path, text, target="0.2.0"))
    assert (status, err) == (0, "")


# -- --release -----------------------------------------------------------------------------


def test_release_requires_the_subsection_for_that_version(tmp_path: Path) -> None:
    """A release whose row was never written cannot pass.

    Expected: with --release 0.2.0 and no 0.2.0 subsection, the check exits 1 and says so; with
    --release 0.1.0 and a 0.1.0 subsection it exits 0.
    Source: the contract in scripts/release/check_compatibility_record.py: --release VERSION
    requires the subsection for VERSION.
    """
    root = workspace(tmp_path)
    missing = check(root, "--release", "0.2.0")
    present = check(root, "--release", "0.1.0")
    assert missing[0] == 1
    assert "the README holds no '### 0.2.0' subsection" in missing[2]
    assert present[0] == 0


# -- --online ------------------------------------------------------------------------------


def _index(
    openai_highest: str = "0.23.1",
    *,
    extra_releases: dict[str, dict[str, list[dict[str, bool]]]] | None = None,
) -> dict[str, tuple[int, bytes]]:
    """Index answers for the four axes; ``extra_releases`` adds versions to a distribution."""
    live = [{"yanked": False}]
    releases = {
        "engrava": {"0.7.1": live, "0.7.2": live, "0.8.0": live},
        "openai-agents": {"0.22.0": live, "0.23.1": live, "0.24.0": live},
        "google-adk": {"2.0.0": live, "2.13.0": live, "3.0.0": live},
        "langgraph-checkpoint": {"2.0.0": live, "2.1.0": live, "4.3.1": live, "5.0.0": live},
    }
    releases["openai-agents"].pop("0.23.1")
    releases["openai-agents"][openai_highest] = live
    for dist, more in (extra_releases or {}).items():
        releases[dist].update(more)
    return {
        f"/{dist}/json": (200, as_json({"releases": versions}))
        for dist, versions in releases.items()
    }


def _online(root: Path, routes: dict[str, tuple[int, bytes]]) -> tuple[int, str]:
    with fake_server(routes) as base:
        status, _, err = check(root, "--online", "--index-url", base)
    return status, err


def test_online_passes_when_each_highest_is_the_highest_the_index_lists_in_range(
    tmp_path: Path,
) -> None:
    """The recorded highest endpoints are the newest versions the ranges admit.

    Expected: when the index lists, for each axis, the recorded highest as the newest final version
    inside the range (with newer versions only outside the range), --online exits 0.
    Source: the contract in scripts/release/check_compatibility_record.py: --online compares each
    axis's highest endpoint with the highest final, non-yanked version the index lists inside the
    declared range.
    """
    assert _online(workspace(tmp_path), _index()) == (0, "")


def test_online_refuses_a_recorded_highest_below_the_index(tmp_path: Path) -> None:
    """A newer in-range version published since the row was written stops the release.

    Expected: when the index lists openai-agents 0.23.2 inside the range while the row records
    0.23.1, --online exits 1 and the error output names the axis and both versions.
    Source: the contract in scripts/release/check_compatibility_record.py: --online fails when the
    index's highest in range differs from the row's highest endpoint.
    """
    live = [{"yanked": False}]
    status, err = _online(
        workspace(tmp_path), _index(extra_releases={"openai-agents": {"0.23.2": live}})
    )
    assert status == 1
    assert (
        "0.1.0 openai-agents: the index's highest in '>=0.22.0,<0.24' is 0.23.2, "
        "the record says 0.23.1" in err
    )


def test_online_ignores_yanked_and_prerelease_versions(tmp_path: Path) -> None:
    """Only a final, non-yanked version counts, as an installer's resolver counts it.

    Expected: when the index also lists openai-agents 0.23.2 with every file yanked and 0.23.3rc1
    as a prerelease, both inside the range, --online exits 0 with the row recording 0.23.1.
    Source: the contract in scripts/release/check_compatibility_record.py: --online counts only
    final, non-yanked versions.
    """
    extra = {"openai-agents": {"0.23.2": [{"yanked": True}], "0.23.3rc1": [{"yanked": False}]}}
    assert _online(workspace(tmp_path), _index(extra_releases=extra)) == (0, "")


def test_online_refuses_when_the_index_cannot_be_read(tmp_path: Path) -> None:
    """An index that does not answer cannot confirm the row.

    Expected: when the index answers 404 for every distribution, --online exits 1 and the error
    output says the index document cannot be read.
    Source: the contract in scripts/release/check_compatibility_record.py: --online exits 1 when
    the index cannot be read.
    """
    status, err = _online(workspace(tmp_path), {})
    assert status == 1
    assert "cannot read" in err


# -- --frozen ------------------------------------------------------------------------------


def _tagged(tmp_path: Path, *, tag: str = "v0.1.0", text: str | None = None) -> Path:
    """A repository whose first commit holds the record and carries ``tag``."""
    root = init_repo(tmp_path / "repo")
    workspace(root, text)
    commit_all(root, "chore: release")
    git(root, "tag", tag)
    return root


def _frozen(root: Path) -> tuple[int, str]:
    status, _, err = check(root, "--frozen")
    return status, err


def test_frozen_passes_for_an_unchanged_tagged_release_and_ignores_the_anchor(
    tmp_path: Path,
) -> None:
    """A tagged row that still equals its tag is accepted, and the zero anchor names no row.

    Expected: with tag v0.1.0 on a commit whose README holds the current 0.1.0 subsection, and a
    v0.0.0 anchor tag on the same commit, --frozen exits 0.
    Source: the contract in scripts/release/check_compatibility_record.py: every local tag other
    than the anchor v0.0.0 must hold its subsection unchanged outside State and Notes.
    """
    root = _tagged(tmp_path)
    git(root, "tag", "v0.0.0")
    assert _frozen(root) == (0, "")


def test_frozen_exempts_a_subsection_with_no_tag(tmp_path: Path) -> None:
    """A row for a version not yet released is pending and may change freely.

    Expected: with tag v0.1.0 and a later, untagged 0.2.0 subsection added to the README, --frozen
    exits 0.
    Source: the contract in scripts/release/check_compatibility_record.py: a subsection with no tag
    is pending and exempt.
    """
    root = _tagged(tmp_path)
    write(root / "README.md", readme(release_text("0.2.0"), release_text("0.1.0")))
    commit_all(root, "docs: pending row")
    assert _frozen(root) == (0, "")


def test_frozen_refuses_a_changed_endpoint_of_a_tagged_row(tmp_path: Path) -> None:
    """Once released, what a row records does not change.

    Expected: when a commit after tag v0.1.0 changes the engrava highest endpoint in the 0.1.0
    subsection, --frozen exits 1 and the error output says the subsection differs from the tagged
    one.
    Source: the contract in scripts/release/check_compatibility_record.py: every column but State
    of a tagged subsection equals the tagged one.
    """
    root = _tagged(tmp_path)
    changed = readme(release_text()).replace(
        "| 0.7.2 | 0.7.2 | tested |", "| 0.7.2 | 0.7.3 | tested |"
    )
    write(root / "README.md", changed)
    commit_all(root, "docs: rewrite a released row")
    status, err = _frozen(root)
    assert status == 1
    assert (
        "v0.1.0: the current '### 0.1.0' differs from the tagged one outside State and Notes" in err
    )


FROZEN_MESSAGE = (
    "v0.1.0: the current '### 0.1.0' differs from the tagged one outside State and Notes"
)
AXES = ["engrava", "openai-agents", "google-adk", "langgraph-checkpoint"]
COLUMNS = {"declared range": 1, "floor": 2, "highest endpoint": 3}


def _with_changed_cell(row: int, column: int) -> list[str]:
    """The rows with one cell of one axis row changed."""
    cells = [cell.strip() for cell in ROWS[row].strip("|").split("|")]
    cells[column] += ",!=9.9.9" if column == 1 else "0"
    rows = list(ROWS)
    rows[row] = "| " + " | ".join(cells) + " |"
    return rows


@pytest.mark.parametrize("axis", range(len(AXES)), ids=AXES)
@pytest.mark.parametrize("column", COLUMNS, ids=list(COLUMNS))
def test_frozen_refuses_a_changed_range_floor_or_highest_on_every_axis(
    tmp_path: Path, axis: int, column: str
) -> None:
    """Each recorded column of each axis is frozen once released, not only one row's endpoint.

    Expected: when a commit after tag v0.1.0 changes the declared range, the floor or the highest
    endpoint of the engrava, openai-agents, google-adk or langgraph-checkpoint row, --frozen exits
    1 and the error output carries the frozen comparison's own message that the current subsection
    differs from the tagged one outside State and Notes.
    Source: the contract in scripts/release/check_compatibility_record.py: every column but State
    of every row of a tagged subsection equals the tagged one.
    """
    root = _tagged(tmp_path)
    changed = readme(release_text(rows=_with_changed_cell(axis, COLUMNS[column])))
    write(root / "README.md", changed)
    commit_all(root, "docs: rewrite a released row")
    status, err = _frozen(root)
    assert status == 1
    assert FROZEN_MESSAGE in err


@pytest.mark.parametrize(
    ("index", "replacement"),
    [
        (0, "- Python: 3.11, 3.12"),
        (1, "- Format identifiers: OpenAI Agents session mapping 2"),
        (2, "- Deprecated extras: openai-agents"),
    ],
    ids=["Python", "Format identifiers", "Deprecated extras"],
)
def test_frozen_refuses_an_edited_python_format_or_deprecation_item(
    tmp_path: Path, index: int, replacement: str
) -> None:
    """The list items other than Notes are frozen with the table.

    Expected: when a commit after tag v0.1.0 edits the Python, Format identifiers or Deprecated
    extras item of the 0.1.0 subsection, --frozen exits 1 and the error output carries the frozen
    comparison's own message.
    Source: the contract in scripts/release/check_compatibility_record.py: every list item but
    Notes of a tagged subsection equals the tagged one.
    """
    root = _tagged(tmp_path)
    items = list(ITEMS)
    items[index] = replacement
    write(root / "README.md", readme(release_text(items=items)))
    commit_all(root, "docs: rewrite a released item")
    status, err = _frozen(root)
    assert status == 1
    assert FROZEN_MESSAGE in err


def test_frozen_refuses_a_change_to_an_older_release_after_the_target_moved_on(
    tmp_path: Path,
) -> None:
    """The newest release's row is not the only frozen one.

    Expected: with tags v0.1.0 and v0.2.0, the target at 0.2.0 and a later commit that changes the
    0.1.0 subsection's highest endpoint, --frozen exits 1, names v0.1.0 with the frozen
    comparison's own message, and does not name v0.2.0.
    Source: the contract in scripts/release/check_compatibility_record.py: --frozen checks every
    local tag other than the anchor, not only the target's.
    """
    root = _tagged(tmp_path)
    workspace(root, readme(release_text("0.2.0"), release_text("0.1.0")), target="0.2.0")
    commit_all(root, "chore: release")
    git(root, "tag", "v0.2.0")
    older = release_text(rows=_with_changed_cell(0, COLUMNS["highest endpoint"]))
    write(root / "README.md", readme(release_text("0.2.0"), older))
    commit_all(root, "docs: rewrite an older released row")
    status, err = _frozen(root)
    assert status == 1
    assert FROZEN_MESSAGE in err
    assert "v0.2.0:" not in err


def test_frozen_refuses_a_deleted_tagged_subsection(tmp_path: Path) -> None:
    """A released row cannot be removed from the record.

    Expected: when a commit after tag v0.1.0 deletes the 0.1.0 subsection, --frozen exits 1 and the
    error output says the current README no longer holds it.
    Source: the contract in scripts/release/check_compatibility_record.py: the current README must
    still hold the tagged subsection.
    """
    root = _tagged(tmp_path)
    write(root / "README.md", readme())
    commit_all(root, "docs: drop a released row")
    status, err = _frozen(root)
    assert status == 1
    assert "v0.1.0: the current README no longer holds '### 0.1.0'" in err


def test_frozen_refuses_a_renamed_tagged_subsection(tmp_path: Path) -> None:
    """Renaming a released row's heading is a deletion in another form.

    Expected: when a commit after tag v0.1.0 renames the 0.1.0 subsection to 0.1.1, --frozen exits 1
    and the error output says the current README no longer holds the 0.1.0 subsection.
    Source: the contract in scripts/release/check_compatibility_record.py: the current README must
    still hold the tagged subsection.
    """
    root = _tagged(tmp_path)
    write(root / "README.md", readme(release_text("0.1.1")))
    commit_all(root, "docs: rename a released row")
    status, err = _frozen(root)
    assert status == 1
    assert "v0.1.0: the current README no longer holds '### 0.1.0'" in err


def test_frozen_allows_an_edited_notes_item_and_an_edited_state(tmp_path: Path) -> None:
    """Annotations and a later finding may change a released row; what it records may not.

    Expected: when a commit after tag v0.1.0 changes only the Notes item and one row's State, to
    broken, --frozen exits 0.
    Source: the contract in scripts/release/check_compatibility_record.py: only State and the Notes
    item of a tagged subsection may change.
    """
    root = _tagged(tmp_path)
    edited = (
        readme(release_text())
        .replace("| 4.3.1 | tested |", "| 4.3.1 | broken |")
        .replace("- Notes: none", "- Notes: the langgraph extra broke on a later upstream release")
    )
    write(root / "README.md", edited)
    commit_all(root, "docs: record a finding")
    assert _frozen(root) == (0, "")


def test_frozen_refuses_a_tag_whose_readme_holds_no_such_subsection(tmp_path: Path) -> None:
    """A version tag is a release, and a release has its row at the tag.

    Expected: with tag v0.2.0 on a commit whose README holds only a 0.1.0 subsection, --frozen exits
    1 and the error output says the README at the tag holds no 0.2.0 subsection.
    Source: the contract in scripts/release/check_compatibility_record.py: the README at each local
    tag other than the anchor must hold the subsection for that version.
    """
    root = _tagged(tmp_path, tag="v0.2.0")
    status, err = _frozen(root)
    assert status == 1
    assert "v0.2.0: the README at the tag holds no '### 0.2.0' subsection" in err


# -- --installed ---------------------------------------------------------------------------


def _installed(tmp_path: Path, versions: dict[str, str]) -> dict[str, str]:
    """An environment whose PYTHONPATH holds fake distributions at ``versions``."""
    site = tmp_path / "site"
    for dist, version in versions.items():
        info = site / f"{dist.replace('-', '_')}-{version}.dist-info"
        write(info / "METADATA", f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
    return {**os.environ, "PYTHONPATH": str(site)}


@pytest.mark.parametrize(
    ("which", "versions"),
    [
        ("floor", {"engrava": "0.7.2", "openai-agents": "0.22.0"}),
        ("highest", {"engrava": "0.7.2", "openai-agents": "0.23.1"}),
    ],
)
def test_installed_passes_when_the_installed_versions_are_the_row_endpoints(
    tmp_path: Path, which: str, versions: dict[str, str]
) -> None:
    """The versions a job installed are the endpoints the record names.

    Expected: with the row's floor versions installed, or its highest versions, --installed floor
    or --installed highest for those two axes exits 0.
    Source: the contract in scripts/release/check_compatibility_record.py: --installed checks that
    each named axis's installed distribution has exactly the row's floor, or its highest endpoint.
    """
    root = workspace(tmp_path / "root")
    env = _installed(tmp_path, versions)
    assert check(root, "--installed", which, "--axes", "engrava", "openai-agents", env=env)[
        ::2
    ] == (0, "")


@pytest.mark.parametrize(
    ("which", "versions", "message"),
    [
        (
            "floor",
            {"engrava": "0.7.2", "openai-agents": "0.22.1"},
            "installed 0.22.1, the row's floor is 0.22.0",
        ),
        (
            "highest",
            {"engrava": "0.7.2", "openai-agents": "0.23.0"},
            "installed 0.23.0, the row's highest is 0.23.1",
        ),
    ],
)
def test_installed_refuses_a_version_other_than_the_row_endpoint(
    tmp_path: Path, which: str, versions: dict[str, str], message: str
) -> None:
    """A job that tested another version than the record names does not back the record.

    Expected: with openai-agents installed at a version other than the row's floor, or other than
    its highest, --installed exits 1 and the error output names both versions.
    Source: the contract in scripts/release/check_compatibility_record.py: --installed fails
    unless the installed version equals the row's endpoint.
    """
    root = workspace(tmp_path / "root")
    status, _, err = check(
        root,
        "--installed",
        which,
        "--axes",
        "engrava",
        "openai-agents",
        env=_installed(tmp_path, versions),
    )
    assert status == 1
    assert message in err


def test_installed_refuses_an_axis_that_is_not_installed_or_not_in_the_row(tmp_path: Path) -> None:
    """A named axis must be installed and must have a row.

    Expected: with a row naming a distribution that is not installed, --installed floor exits 1
    saying so; naming an axis the row does not have exits 1 saying the row has none.
    Source: the contract in scripts/release/check_compatibility_record.py: --installed checks each
    named axis against its row and its installed distribution.
    """
    absent = readme(release_text()).replace(
        "| openai-agents (`[openai-agents]`) |", "| no-such-distribution (`[openai-agents]`) |"
    )
    root = workspace(tmp_path / "root", absent)
    write(root / "pyproject.toml", PYPROJECT.replace('"openai-agents>=', '"no-such-distribution>='))
    env = _installed(tmp_path, {"engrava": "0.7.2"})
    not_installed = check(root, "--installed", "floor", "--axes", "no-such-distribution", env=env)
    not_in_row = check(root, "--installed", "floor", "--axes", "llama-index", env=env)
    assert (not_installed[0], not_in_row[0]) == (1, 1)
    assert "no-such-distribution is not installed" in not_installed[2]
    assert "0.1.0: no row for llama-index" in not_in_row[2]


def test_installed_and_axes_must_be_given_together(tmp_path: Path) -> None:
    """Either option alone names nothing to check.

    Expected: --installed floor without --axes, and --axes without --installed, each exit 2 with
    a usage error.
    Source: the contract in scripts/release/check_compatibility_record.py: --installed and --axes go
    together.
    """
    root = workspace(tmp_path)
    assert (check(root, "--installed", "floor")[0], check(root, "--axes", "engrava")[0]) == (2, 2)
