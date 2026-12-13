#!/usr/bin/env python3
# The only subprocess is git with fixed arguments and no shell, and the only URL opened is the
# index base this script is given, over http(s).
# ruff: noqa: S310, S603, S607
"""Check the README's compatibility record against ``pyproject.toml``, the index and the tags.

``README.md`` carries a ``## Compatibility`` section with one ``### <version>`` subsection per
release, newest first. Each holds a table with one row per axis (``engrava`` and each
framework extra) and a short list::

    ### 0.1.0

    | Axis | Declared range | Floor exercised | Highest exercised | State |
    |---|---|---|---|---|
    | engrava | >=0.7.2,<0.8 | 0.7.2 | 0.7.2 | tested |

    - Python: 3.11, 3.12, 3.13
    - Format identifiers: ...
    - Deprecated extras: none
    - Notes: none

``pyproject.toml`` is authoritative for every declared range; the record reports them.
The modes below combine, and the first always runs.

* **Offline (always).** Every subsection has exactly the shape above. When a subsection exists
  for the version in ``release-target.json``, then for each of its axes both endpoints are
  present, the declared range equals the one ``pyproject.toml`` declares for that axis, both
  endpoints lie inside the range, and the floor is the range's lower bound; and every axis
  ``pyproject.toml`` declares has a row.
* ``--release VERSION``: the subsection for ``VERSION`` must exist, and it is the row the other
  modes read (the declared target's row otherwise).
* ``--online``: for each axis, the highest final, non-yanked version the index lists inside the
  declared range equals the row's highest endpoint.
* ``--frozen``: the released rows come from the tags. For every local tag ``v<version>`` other
  than the anchor ``v0.0.0``, the README at that tag must hold a ``### <version>`` subsection,
  the current README must still hold it, and every column but ``State`` and every list item but
  ``Notes`` must equal the tagged subsection. A subsection with no tag is pending and exempt.
* ``--installed floor|highest --axes NAME...``: each named axis's installed distribution has
  exactly the row's floor, or its highest endpoint.

Exit status: 0 when every selected check passes; 1 otherwise.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import json
import re
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

from _release_target import TargetError, read_declared_target, repo_root, require_version
from packaging.requirements import Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

ANCHOR_TAG = "v0.0.0"
SECTION_HEADING = "## Compatibility"
TABLE_HEADER = "| Axis | Declared range | Floor exercised | Highest exercised | State |"
TABLE_SEPARATOR = "|---|---|---|---|---|"
STATES = ("tested", "unverified", "broken")
LIST_ITEMS = ("Python", "Format identifiers", "Deprecated extras", "Notes")
#: Extras that hold development tooling, not a framework the package integrates.
NON_AXIS_EXTRAS = frozenset({"dev", "mutation"})

_SUBSECTION = re.compile(r"### (?P<version>\d+\.\d+\.\d+)\Z")
_AXIS_LABEL = re.compile(r"(?P<dist>[a-z0-9][a-z0-9-]*)(?: \(`\[(?P<extra>[a-z0-9-]+)\]`\))?\Z")
_LIST_ITEM = re.compile(r"- (?P<name>[A-Za-z ]+): (?P<value>\S.*)\Z")


class RecordError(RuntimeError):
    """The record, or something it is compared with, cannot be read."""


@dataclasses.dataclass(frozen=True)
class Row:
    """One axis of a release's table."""

    label: str
    dist: str
    extra: str | None
    declared: str
    floor: str
    highest: str
    state: str


@dataclasses.dataclass(frozen=True)
class Release:
    """One ``### <version>`` subsection."""

    version: str
    rows: tuple[Row, ...]
    items: tuple[tuple[str, str], ...]

    def item(self, name: str) -> str:
        """Return the value of the named list item."""
        return dict(self.items)[name]

    def row_for(self, dist: str) -> Row | None:
        """Return the row for a distribution, or ``None``."""
        return next((row for row in self.rows if row.dist == canonicalize_name(dist)), None)


@dataclasses.dataclass(frozen=True)
class Axis:
    """An axis ``pyproject.toml`` declares: a dependency range, in the base or in an extra."""

    dist: str
    extra: str | None
    specifier: SpecifierSet


def _parse_row(version: str, line: str) -> Row:
    cells = [cell.strip() for cell in line.strip().removeprefix("|").removesuffix("|").split("|")]
    if len(cells) != len(STATES) + 2:
        message = f"{version}: a table row must have 5 cells: {line!r}"
        raise RecordError(message)
    label, declared, floor, highest, state = cells
    labelled = _AXIS_LABEL.match(label)
    if labelled is None:
        message = f"{version}: the axis cell {label!r} is not '<dist>' or '<dist> (`[<extra>]`)'"
        raise RecordError(message)
    if state not in STATES:
        message = f"{version}: the state {state!r} of {label!r} is not one of {STATES}"
        raise RecordError(message)
    try:
        SpecifierSet(declared)
        for endpoint in (floor, highest):
            if endpoint:
                Version(endpoint)
    except (InvalidSpecifier, InvalidVersion) as error:
        message = f"{version}: {label!r} holds an unreadable range or version: {error}"
        raise RecordError(message) from error
    return Row(
        label,
        canonicalize_name(labelled["dist"]),
        labelled["extra"],
        declared,
        floor,
        highest,
        state,
    )


def _parse_subsection(heading: str, body: list[str]) -> Release:
    version = _SUBSECTION.match(heading)
    if version is None:
        message = f"{heading!r} is not a '### <MAJOR.MINOR.PATCH>' subsection heading"
        raise RecordError(message)
    name = version["version"]
    while body and not body[-1].strip():
        body = body[:-1]
    if body[:3] != ["", TABLE_HEADER, TABLE_SEPARATOR]:
        message = (
            f"{name}: the subsection must open with a blank line, the header and the separator"
        )
        raise RecordError(message)
    rest = body[3:]
    split = next((index for index, line in enumerate(rest) if not line.startswith("|")), len(rest))
    row_lines, tail = rest[:split], rest[split:]
    if not row_lines:
        message = f"{name}: the table has no axis rows"
        raise RecordError(message)
    rows = tuple(_parse_row(name, line) for line in row_lines)
    if len({row.dist for row in rows}) != len(rows):
        message = f"{name}: two rows name the same distribution"
        raise RecordError(message)
    if not tail or tail[0] != "" or len(tail) != 1 + len(LIST_ITEMS):
        message = (
            f"{name}: a blank line and exactly the list items {LIST_ITEMS} must follow the table"
        )
        raise RecordError(message)
    items: list[tuple[str, str]] = []
    for expected, line in zip(LIST_ITEMS, tail[1:], strict=True):
        matched = _LIST_ITEM.match(line)
        if matched is None or matched["name"] != expected:
            message = f"{name}: expected the list item '- {expected}: <value>', found {line!r}"
            raise RecordError(message)
        items.append((expected, matched["value"]))
    return Release(name, rows, tuple(items))


def parse_record(readme: str) -> tuple[str, list[Release]]:
    """Return the section's introduction and its releases, newest first.

    Raises:
        RecordError: the section is missing or a subsection is not in the documented shape.

    """
    lines = readme.splitlines()
    try:
        start = lines.index(SECTION_HEADING)
    except ValueError as error:
        message = f"the README has no '{SECTION_HEADING}' section"
        raise RecordError(message) from error
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    section = lines[start + 1 : end]
    first = next((i for i, line in enumerate(section) if line.startswith("### ")), len(section))
    introduction = "\n".join(section[:first]).strip()
    starts = [i for i, line in enumerate(section) if line.startswith("### ")]
    ends = [*starts[1:], len(section)][: len(starts)]
    releases = [
        _parse_subsection(section[at], section[at + 1 : following])
        for at, following in zip(starts, ends, strict=True)
    ]
    versions = [Version(release.version) for release in releases]
    if len(set(versions)) != len(versions) or versions != sorted(versions, reverse=True):
        message = "the subsections must be unique and ordered newest first"
        raise RecordError(message)
    return introduction, releases


def declared_axes(root: Path) -> dict[str, Axis]:
    """Return the axes ``pyproject.toml`` declares, keyed by canonical distribution name."""
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    groups: list[tuple[str | None, list[str]]] = [(None, project.get("dependencies", []))]
    groups += [
        (extra, requirements)
        for extra, requirements in project.get("optional-dependencies", {}).items()
        if extra not in NON_AXIS_EXTRAS
    ]
    axes: dict[str, Axis] = {}
    for extra, requirements in groups:
        for text in requirements:
            requirement = Requirement(text)
            dist = canonicalize_name(requirement.name)
            if dist in axes:
                message = f"pyproject.toml declares {dist} more than once"
                raise RecordError(message)
            axes[dist] = Axis(dist, extra, requirement.specifier)
    return axes


def lower_bound(specifier: SpecifierSet) -> Version | None:
    """Return the single version a range's lower bound names, or ``None`` when it has none."""
    bounds = {Version(spec.version) for spec in specifier if spec.operator in (">=", "~=", "==")}
    return next(iter(bounds)) if len(bounds) == 1 else None


def check_release(release: Release, axes: dict[str, Axis]) -> list[str]:
    """Return the offline problems of one release's rows."""
    problems: list[str] = []
    for row in release.rows:
        where = f"{release.version} {row.dist}"
        axis = axes.get(row.dist)
        if axis is None:
            problems.append(f"{where}: pyproject.toml declares no such axis")
        else:
            if row.extra != axis.extra:
                problems.append(
                    f"{where}: the row names extra {row.extra!r}, "
                    f"pyproject.toml declares {axis.extra!r}"
                )
            if SpecifierSet(row.declared) != axis.specifier:
                problems.append(
                    f"{where}: declared range {row.declared!r} differs from "
                    f"pyproject.toml's {str(axis.specifier)!r}"
                )
        for name, value in (("floor", row.floor), ("highest", row.highest)):
            if not value:
                problems.append(f"{where}: lacks the {name} endpoint")
            elif not SpecifierSet(row.declared).contains(Version(value)):
                problems.append(f"{where}: the {name} endpoint {value} is outside {row.declared!r}")
        bound = lower_bound(SpecifierSet(row.declared))
        if row.floor and bound is not None and Version(row.floor) != bound:
            problems.append(
                f"{where}: the floor {row.floor} is not the range's lower bound {bound}"
            )
        if bound is None:
            problems.append(f"{where}: the range {row.declared!r} has no single lower bound")
    problems += [
        f"{release.version}: no row for the declared axis {dist}"
        for dist in axes
        if release.row_for(dist) is None
    ]
    return problems


def highest_in_range(
    releases: dict[str, list[dict[str, object]]], specifier: SpecifierSet
) -> Version | None:
    """Return the highest final, non-yanked version in ``specifier``, as the index lists them."""
    candidates: list[Version] = []
    for text, files in releases.items():
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        installable = [entry for entry in files if not entry.get("yanked")]
        if installable and not version.is_prerelease and specifier.contains(version):
            candidates.append(version)
    return max(candidates, default=None)


def _fetch_releases(index_url: str, dist: str) -> dict[str, list[dict[str, object]]]:
    url = f"{index_url.rstrip('/')}/{dist}/json"
    request = urllib.request.Request(url, headers={"User-Agent": "engrava-integrations-release"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            document = json.load(response)
        releases = document["releases"]
    except (urllib.error.URLError, OSError, ValueError, KeyError) as error:
        if isinstance(error, urllib.error.HTTPError):
            error.close()
        message = f"cannot read {url}: {error}"
        raise RecordError(message) from error
    if not isinstance(releases, dict):
        message = f"{url}: 'releases' is not an object"
        raise RecordError(message)
    return releases


def check_online(release: Release, index_url: str) -> list[str]:
    """Compare each row's highest endpoint with the highest version the index lists in range."""
    problems = []
    for row in release.rows:
        observed = highest_in_range(
            _fetch_releases(index_url, row.dist), SpecifierSet(row.declared)
        )
        if observed is None or not row.highest or observed != Version(row.highest):
            problems.append(
                f"{release.version} {row.dist}: the index's highest in {row.declared!r} is "
                f"{observed}, the record says {row.highest or 'nothing'}"
            )
    return problems


def _frozen_columns(release: Release) -> tuple[dict[str, tuple[str, str, str]], tuple[str, ...]]:
    """Everything of a release that is frozen once it is tagged: all but state and notes."""
    rows = {row.label: (row.declared, row.floor, row.highest) for row in release.rows}
    return rows, tuple(release.item(name) for name in LIST_ITEMS if name != "Notes")


def _git(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=False,
        capture_output=True,
        text=True,
    )


def check_frozen(root: Path, current: list[Release]) -> list[str]:
    """Compare each tagged release's frozen columns with the README at its tag."""
    listed = _git(root, "tag", "--list")
    if listed.returncode != 0:
        message = f"git cannot list the tags: {listed.stderr.strip()}"
        raise RecordError(message)
    problems: list[str] = []
    now = {release.version: release for release in current}
    for tag in sorted(listed.stdout.split()):
        released = re.fullmatch(r"v(\d+\.\d+\.\d+)", tag)
        if released is None or tag == ANCHOR_TAG:
            continue
        version = released[1]
        shown = _git(root, "show", f"refs/tags/{tag}:README.md")
        if shown.returncode != 0:
            problems.append(f"{tag}: the README at the tag cannot be read: {shown.stderr.strip()}")
            continue
        try:
            tagged = {release.version: release for release in parse_record(shown.stdout)[1]}
        except RecordError as error:
            problems.append(f"{tag}: the README at the tag has no readable record: {error}")
            continue
        if version not in tagged:
            problems.append(f"{tag}: the README at the tag holds no '### {version}' subsection")
        elif version not in now:
            problems.append(f"{tag}: the current README no longer holds '### {version}'")
        elif _frozen_columns(tagged[version]) != _frozen_columns(now[version]):
            problems.append(
                f"{tag}: the current '### {version}' differs from the tagged one "
                "outside State and Notes"
            )
    return problems


def check_installed(release: Release, which: str, axes: list[str]) -> list[str]:
    """Compare each named axis's installed version with the row's floor or highest."""
    problems = []
    for name in axes:
        row = release.row_for(name)
        if row is None:
            problems.append(f"{release.version}: no row for {name}")
            continue
        expected = row.floor if which == "floor" else row.highest
        try:
            installed = importlib.metadata.version(row.dist)
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"{row.dist} is not installed")
            continue
        if not expected or Version(installed) != Version(expected):
            problems.append(
                f"{release.version} {row.dist}: installed {installed}, "
                f"the row's {which} is {expected or 'missing'}"
            )
    return problems


def run_checks(arguments: argparse.Namespace, root: Path) -> tuple[list[Release], str, list[str]]:
    """Run the selected checks; return the releases read, the declared target and the problems."""
    target = read_declared_target(root)
    release_version = (
        require_version(arguments.release, what="--release") if arguments.release else None
    )
    _, releases = parse_record((root / "README.md").read_text(encoding="utf-8"))
    axes = declared_axes(root)
    by_version = {release.version: release for release in releases}
    wanted = release_version or target
    problems: list[str] = []
    for version in dict.fromkeys([target, wanted]):
        if version in by_version:
            problems += check_release(by_version[version], axes)
    needs_row = release_version is not None or arguments.online or arguments.installed
    if wanted in by_version:
        if arguments.online:
            problems += check_online(by_version[wanted], arguments.index_url)
        if arguments.installed:
            problems += check_installed(by_version[wanted], arguments.installed, arguments.axes)
    elif needs_row:
        problems.append(f"the README holds no '### {wanted}' subsection")
    if arguments.frozen:
        problems += check_frozen(root, releases)
    return releases, target, problems


def main(argv: list[str] | None = None) -> int:
    """Run the selected checks and report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument(
        "--root", type=Path, default=None, help="the tree to check (default: this checkout)"
    )
    parser.add_argument("--release", metavar="VERSION", help="the subsection that must exist")
    parser.add_argument(
        "--online", action="store_true", help="compare the highest endpoints with the index"
    )
    parser.add_argument(
        "--frozen", action="store_true", help="compare tagged releases with their tags"
    )
    parser.add_argument(
        "--installed", choices=("floor", "highest"), help="compare installed versions"
    )
    parser.add_argument(
        "--axes", nargs="+", default=[], metavar="NAME", help="the axes --installed checks"
    )
    parser.add_argument("--index-url", default="https://pypi.org/pypi", help="the index JSON base")
    arguments = parser.parse_args(argv)
    if bool(arguments.installed) != bool(arguments.axes):
        parser.error("--installed and --axes go together")
    root = arguments.root if arguments.root is not None else repo_root()
    try:
        releases, target, problems = run_checks(arguments, root)
    except (TargetError, RecordError, OSError, KeyError, ValueError) as error:
        sys.stderr.write(f"compatibility record: {error}\n")
        return 1
    for problem in problems:
        sys.stderr.write(f"compatibility record: {problem}\n")
    if problems:
        return 1
    sys.stdout.write(
        f"compatibility record: ok ({len(releases)} release(s) read; target {target})\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
