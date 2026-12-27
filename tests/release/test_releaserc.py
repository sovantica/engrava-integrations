"""The semantic-release configuration: the analyzer's rules, the notes, the prepare commands and the
release commit.
"""

from __future__ import annotations

import json
from typing import Any, cast

from tests.release._support import tree

CHANGELOG_TITLE = (
    "# Changelog\n\nAll notable changes to this project are documented here. "
    "Entries are generated from commit messages\nat each release."
)


def _config() -> dict[str, Any]:
    document = json.loads((tree() / ".releaserc.json").read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return cast("dict[str, Any]", document)


def _plugin(name: str, position: int = 0) -> dict[str, Any]:
    """Return the options of the ``position``-th plugin entry called ``name``."""
    entries = [
        entry for entry in _config()["plugins"] if isinstance(entry, list) and entry[0] == name
    ]
    return cast("dict[str, Any]", entries[position][1])


def test_the_analyzer_maps_types_to_releases_in_the_documented_order() -> None:
    """The order of the rules decides what a revert and a breaking revert compute.

    Expected: the commit analyzer uses the conventionalcommits preset with exactly these rules, in
    this order: feat minor; fix and perf patch; docs, style, refactor, test, build, ci and chore no
    release; a revert the parser recognises, then a revert-typed commit, no release; a breaking
    commit minor, last.
    Source: the semantic-release commit analyzer's documented behaviour: every rule a commit
    matches is applied in the order written, and the highest-ranked result wins, so a no-release
    rule written after the breaking rule would erase a breaking revert's minor.
    """
    options = _plugin("@semantic-release/commit-analyzer")
    assert options == {
        "preset": "conventionalcommits",
        "releaseRules": [
            {"type": "feat", "release": "minor"},
            {"type": "fix", "release": "patch"},
            {"type": "perf", "release": "patch"},
            {"type": "docs", "release": False},
            {"type": "style", "release": False},
            {"type": "refactor", "release": False},
            {"type": "test", "release": False},
            {"type": "build", "release": False},
            {"type": "ci", "release": False},
            {"type": "chore", "release": False},
            {"revert": True, "release": False},
            {"type": "revert", "release": False},
            {"breaking": True, "release": "minor"},
        ],
    }


def test_the_release_branch_is_dev() -> None:
    """Only a run on dev can release.

    Expected: the configured branches are exactly ["dev"].
    Source: the release workflow's trigger and the branching rules: semantic-release fires on dev.
    """
    assert _config()["branches"] == ["dev"]


def test_the_notes_use_the_documented_sections_and_list_reverts() -> None:
    """The release notes group commits by the documented sections, and a revert has its own.

    Expected: the notes generator uses the conventionalcommits preset with these types: feat Added,
    fix Fixed, perf Changed, revert Reverted, and docs, refactor, test, build, ci and chore hidden
    under their sections.
    Source: the conventionalcommits preset's documented behaviour: a commit type its configuration
    does not list is left out of the notes, so a surviving revert appears only through its own
    entry.
    """
    options = _plugin("@semantic-release/release-notes-generator")
    assert options == {
        "preset": "conventionalcommits",
        "presetConfig": {
            "types": [
                {"type": "feat", "section": "Added"},
                {"type": "fix", "section": "Fixed"},
                {"type": "perf", "section": "Changed"},
                {"type": "revert", "section": "Reverted"},
                {"type": "docs", "section": "Documentation", "hidden": True},
                {"type": "refactor", "section": "Changed", "hidden": True},
                {"type": "test", "section": "Tests", "hidden": True},
                {"type": "build", "section": "Build", "hidden": True},
                {"type": "ci", "section": "CI", "hidden": True},
                {"type": "chore", "section": "Chore", "hidden": True},
            ]
        },
    }


def test_the_plugins_run_in_the_documented_order_with_the_github_plugin_last() -> None:
    """The preparation runs the target check, the changelog, the version write, the record, the
    build and the archive scan, then commits.

    Expected: the plugin entries, in order, are the commit analyzer, the notes generator, exec,
    changelog, four more exec entries (version write, record, build, archive scan), git and, last,
    github.
    Source: semantic-release's documented lifecycle: the plugins of a step run in the order listed
    and the step stops at the first failure, so this order is the order of the gates.
    """
    names = [entry[0] if isinstance(entry, list) else entry for entry in _config()["plugins"]]
    assert names == [
        "@semantic-release/commit-analyzer",
        "@semantic-release/release-notes-generator",
        "@semantic-release/exec",
        "@semantic-release/changelog",
        "@semantic-release/exec",
        "@semantic-release/exec",
        "@semantic-release/exec",
        "@semantic-release/exec",
        "@semantic-release/git",
        "@semantic-release/github",
    ]


def test_the_github_plugin_is_configured_not_to_open_failure_issues() -> None:
    """The pinned plugin's failure notification cannot work, so it is switched off.

    Expected: the last plugin entry is the github plugin with exactly the option
    failCommentCondition set to false, and no other option.
    Source: @semantic-release/github 11.0.6's failure path calls its issue search with shifted
    arguments, so it cannot open a failure issue; failCommentCondition false skips it, and a failed
    run is reported by Actions instead.
    """
    assert _config()["plugins"][-1] == ["@semantic-release/github", {"failCommentCondition": False}]


def test_each_prepare_command_is_exactly_the_documented_one_with_nothing_appended() -> None:
    """A gate command with a suffix such as `|| true` would let a refusal pass.

    Expected: the five exec plugins' prepareCmd values are exactly the target check, the version
    write, the record check with --release, --online and --frozen, the build script run under the
    publish gate's --run wrapper, and the publish gate's scan of the wheel, the sdist and the
    changelog, each with the computed version as its argument and nothing appended.
    Source: the exec plugin's documented behaviour: a prepareCmd's exit status fails the step, so
    the command string is the gate.
    """
    commands = [
        entry[1]["prepareCmd"]
        for entry in _config()["plugins"]
        if isinstance(entry, list) and entry[0] == "@semantic-release/exec"
    ]
    assert commands == [
        "python scripts/release/check_target.py ${nextRelease.version}",
        "python scripts/release/write_version.py ${nextRelease.version}",
        (
            "python scripts/release/check_compatibility_record.py "
            "--release ${nextRelease.version} --online --frozen"
        ),
        (
            "python scripts/check_publish_denylist.py --run -- "
            "bash scripts/release/build.sh ${nextRelease.version}"
        ),
        (
            "python scripts/check_publish_denylist.py "
            "--wheel dist/engrava_integrations-${nextRelease.version}-py3-none-any.whl "
            "--sdist dist/engrava_integrations-${nextRelease.version}.tar.gz "
            "--changelog CHANGELOG.md"
        ),
    ]


def test_the_changelog_plugin_writes_the_documented_title() -> None:
    """The title the plugin writes is the one the repository's CHANGELOG.md carries before a
    release.

    Expected: the changelog plugin writes CHANGELOG.md with exactly the documented two-sentence
    title.
    Source: the changelog plugin's documented behaviour: it writes its changelogTitle above the
    generated notes and strips an existing copy of it from the file first.
    """
    assert _plugin("@semantic-release/changelog") == {
        "changelogFile": "CHANGELOG.md",
        "changelogTitle": CHANGELOG_TITLE,
    }


def test_the_release_commit_holds_the_three_files_and_its_message_is_a_bare_version() -> None:
    """The release commit changes the three files the build records its tree from, and passes the
    commit-message lint.

    Expected: the git plugin commits exactly CHANGELOG.md, pyproject.toml and
    src/engrava_integrations/__init__.py with the message `chore(release): <version>` followed by a
    blank line and the notes, and the message has no [skip ci] marker.
    Source: the release workflow's design: the forward-merge pull request's checks must report for
    the release commit, and the build recorded the tree of exactly these three files.
    """
    options = _plugin("@semantic-release/git")
    assert options == {
        "assets": ["CHANGELOG.md", "pyproject.toml", "src/engrava_integrations/__init__.py"],
        "message": "chore(release): ${nextRelease.version}\n\n${nextRelease.notes}",
    }
    assert "[skip ci]" not in options["message"]


def test_the_release_commit_passes_by_default_ignores_and_the_release_scope_is_admitted() -> None:
    """The release commit passes through commitlint's default ignores; `release` is a scope.

    Expected: commit-scopes.json lists `release` once among its canonical scopes, and
    .commitlintrc.js does not turn the default ignores off.
    Source: commitlint's documented behaviour: its default ignores skip a `chore(<scope>):
    <version>` message, so the release commit is not linted, and the notes in its body would fail
    the body-line limit if it were. The `release` scope is for the two pull request titles of the
    release protocol, which the commitlint workflow lints: the second is not a bare version, so its
    scope must be admitted.
    """
    scopes = json.loads((tree() / "commit-scopes.json").read_text(encoding="utf-8"))
    config = (tree() / ".commitlintrc.js").read_text(encoding="utf-8")
    assert scopes["canonical"].count("release") == 1
    assert "release" not in scopes["deprecated"]
    assert "defaultIgnores" not in config


def test_contributing_names_both_release_pull_request_titles() -> None:
    """Contributors are told the two titles the commitlint workflow must pass.

    Expected: CONTRIBUTING.md's "Branches and pull requests" section names the release pull request
    title `chore(release): X.Y.Z` and the forward-merge title `chore(release): promote X.Y.Z to
    stable`.
    Source: the release protocol's pull request titles, which the contributor text carries.
    """
    section = (
        (tree() / "CONTRIBUTING.md")
        .read_text(encoding="utf-8")
        .split("## Branches and pull requests\n", 1)[1]
        .split("\n## ", 1)[0]
    )
    flattened = " ".join(section.split())
    assert "`chore(release): X.Y.Z`" in flattened
    assert "`chore(release): promote X.Y.Z to stable`" in flattened
