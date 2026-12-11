"""The declared engrava and openai-agents ranges, proven at both ends.

Unit tests assert the specifiers themselves (always run): the floor and the
highest admitted version are inside each range, the unpublished next minor
is outside it. The ``external`` tests prove the *other* half -- that a real
resolver, given a published version below each floor, actually refuses it
alongside this package -- which a specifier-only assertion cannot show.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from packaging.requirements import Requirement

if TYPE_CHECKING:
    from packaging.specifiers import SpecifierSet

PYPROJECT_PATH = Path(__file__).parent.parent / "pyproject.toml"
PROJECT_ROOT = PYPROJECT_PATH.parent


def _specifier(dependency_name: str) -> SpecifierSet:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    declared = [*data["project"]["dependencies"]]
    for extra_deps in data["project"]["optional-dependencies"].values():
        declared.extend(extra_deps)
    for raw in declared:
        requirement = Requirement(raw)
        if requirement.name == dependency_name:
            return requirement.specifier
    msg = f"no dependency named {dependency_name!r} is declared in pyproject.toml"
    raise AssertionError(msg)


class TestEngravaRangeSpecifier:
    def test_admits_the_floor(self) -> None:
        """Expected: the declared engrava range admits 0.7.2, its floor.

        Source: the README's statement that this package depends on engrava
        at the range ``engrava>=0.7.2,<0.9``.
        """
        assert "0.7.2" in _specifier("engrava")

    def test_admits_a_later_patch_inside_the_range(self) -> None:
        assert "0.7.9" in _specifier("engrava")

    def test_admits_the_highest_admitted_version(self) -> None:
        """Expected: the declared engrava range admits 0.8.0, the highest release it admits.

        Source: the README's compatibility record, which names 0.8.0 as the highest
        engrava version exercised for this release.
        """
        assert "0.8.0" in _specifier("engrava")

    def test_rejects_the_version_below_the_floor(self) -> None:
        """Expected: Rejects the version below the floor.

        Source: this file's own documented contract.
        """
        assert "0.6.0" not in _specifier("engrava")

    def test_rejects_the_newest_release_below_the_floor(self) -> None:
        """Expected: the declared engrava range rejects 0.7.1, the newest release below its floor.

        Source: the README's statement that this package depends on engrava
        at the range ``engrava>=0.7.2,<0.9``.
        """
        assert "0.7.1" not in _specifier("engrava")

    def test_rejects_the_unpublished_next_minor(self) -> None:
        assert "0.9.0" not in _specifier("engrava")


class TestOpenAIAgentsRangeSpecifier:
    def test_admits_the_floor(self) -> None:
        """Expected: Admits the floor.

        Source: this file's own documented contract.
        """
        assert "0.22.0" in _specifier("openai-agents")

    def test_admits_the_highest_admitted_version(self) -> None:
        """Expected: Admits the highest admitted version.

        Source: this file's own documented contract.
        """
        assert "0.23.1" in _specifier("openai-agents")

    def test_rejects_the_version_below_the_floor(self) -> None:
        """Expected: Rejects the version below the floor.

        Source: this file's own documented contract.
        """
        assert "0.21.1" not in _specifier("openai-agents")

    def test_rejects_the_unpublished_next_minor(self) -> None:
        assert "0.24.0" not in _specifier("openai-agents")


class TestGoogleAdkRangeSpecifier:
    def test_admits_the_floor(self) -> None:
        """Expected: Admits the floor.

        Source: this file's own documented contract.
        """
        assert "2.0.0" in _specifier("google-adk")

    def test_admits_the_highest_admitted_version(self) -> None:
        """Expected: Admits the highest admitted version.

        Source: this file's own documented contract.
        """
        assert "2.16.0" in _specifier("google-adk")

    def test_rejects_the_version_below_the_floor(self) -> None:
        """Expected: Rejects the version below the floor.

        Source: this file's own documented contract.
        """
        assert "1.39.1" not in _specifier("google-adk")

    def test_rejects_the_unpublished_next_major(self) -> None:
        """Expected: Rejects the unpublished next major.

        Source: this file's own documented contract.
        """
        assert "3.0.0" not in _specifier("google-adk")


class TestLangGraphCheckpointRangeSpecifier:
    def test_admits_the_floor(self) -> None:
        """Expected: Admits the floor.

        Source: this file's own documented contract.
        """
        assert "2.1.0" in _specifier("langgraph-checkpoint")

    def test_admits_the_highest_admitted_version(self) -> None:
        """Expected: Admits the highest admitted version.

        Source: this file's own documented contract.
        """
        assert "4.3.2" in _specifier("langgraph-checkpoint")

    def test_rejects_the_version_below_the_floor(self) -> None:
        """Expected: Rejects the version below the floor.

        Source: this file's own documented contract.
        """
        assert "2.0.0" not in _specifier("langgraph-checkpoint")

    def test_rejects_the_unpublished_next_major(self) -> None:
        """Expected: Rejects the unpublished next major.

        Source: this file's own documented contract.
        """
        assert "5.0.0" not in _specifier("langgraph-checkpoint")


#: Pip's own words for a real dependency conflict, not merely a nonzero
#: exit -- which a network hiccup, a missing candidate, or a build failure
#: would also produce, without saying anything about the declared range.
_CONFLICT_MARKERS = ("ResolutionImpossible", "conflicting dependencies")


def _resolver_result(*requirements: str) -> subprocess.CompletedProcess[str]:
    """Run ``pip install --dry-run`` for this project plus ``requirements``."""
    return subprocess.run(  # noqa: S603 -- fixed argv, no shell, no caller input
        [sys.executable, "-m", "pip", "install", "--dry-run", str(PROJECT_ROOT), *requirements],
        capture_output=True,
        text=True,
        check=False,
    )


def _is_dependency_conflict(result: subprocess.CompletedProcess[str]) -> bool:
    """True only if pip's own output names this a dependency conflict.

    A nonzero exit code alone does not: pip exits nonzero for a network
    error, a candidate missing from the index, or a build failure too, and
    none of those says the declared range actually did its job. Pip's
    resolver names a real conflict in its own words -- see
    ``_CONFLICT_MARKERS``, printed on stderr -- which those other failures
    do not.
    """
    output = result.stdout + result.stderr
    return result.returncode != 0 and all(marker in output for marker in _CONFLICT_MARKERS)


@pytest.mark.external
def test_resolver_rejects_engrava_below_the_floor_as_a_dependency_conflict() -> None:
    result = _resolver_result("engrava==0.6.0")
    assert _is_dependency_conflict(result), result.stdout + result.stderr


@pytest.mark.external
def test_resolver_rejects_the_newest_release_below_the_floor_as_a_dependency_conflict() -> None:
    """Expected: pip's resolver refuses engrava 0.7.1, the newest release below the floor, with
    a dependency conflict, alongside this package.

    Source: the README's statement that this package depends on engrava at the range
    ``engrava>=0.7.2,<0.9``: a published release below the floor is refused.
    """
    result = _resolver_result("engrava==0.7.1")
    assert _is_dependency_conflict(result), result.stdout + result.stderr


@pytest.mark.external
def test_resolver_admits_engrava_at_the_floor() -> None:
    """Expected: pip's resolver admits engrava 0.7.2, the floor, alongside this package.

    Source: the README's statement that this package depends on engrava at the range
    ``engrava>=0.7.2,<0.9``. Control for the two refusals above: it differs only by an
    in-range pin, and succeeds.
    """
    assert _resolver_result("engrava==0.7.2").returncode == 0


@pytest.mark.external
def test_resolver_rejects_openai_agents_below_the_floor_as_a_dependency_conflict() -> None:
    result = _resolver_result(f"{PROJECT_ROOT}[openai-agents]", "openai-agents==0.21.1")
    assert _is_dependency_conflict(result), result.stdout + result.stderr


@pytest.mark.external
def test_resolver_admits_openai_agents_at_the_highest_tested_version() -> None:
    """Control for the test above: differs only by an in-range pin, and succeeds."""
    result = _resolver_result(f"{PROJECT_ROOT}[openai-agents]", "openai-agents==0.23.1")
    assert result.returncode == 0


@pytest.mark.external
def test_resolver_rejects_google_adk_below_the_floor_as_a_dependency_conflict() -> None:
    """Expected: Resolver rejects google adk below the floor as a dependency conflict.

    Source: this file's own documented contract.
    """
    result = _resolver_result(f"{PROJECT_ROOT}[google-adk]", "google-adk==1.39.1")
    assert _is_dependency_conflict(result), result.stdout + result.stderr


@pytest.mark.external
def test_resolver_admits_google_adk_at_the_highest_tested_version() -> None:
    """Expected: Resolver admits google adk at the highest tested version.

    Source: this file's own documented contract.

    Control for the test above: differs only by an in-range pin, and succeeds.
    """
    result = _resolver_result(f"{PROJECT_ROOT}[google-adk]", "google-adk==2.16.1")
    assert result.returncode == 0


@pytest.mark.external
def test_resolver_rejects_langgraph_checkpoint_below_the_floor_as_a_dependency_conflict() -> None:
    """Expected: Resolver rejects langgraph-checkpoint below the floor as a dependency conflict.

    Source: this file's own documented contract.
    """
    result = _resolver_result(f"{PROJECT_ROOT}[langgraph]", "langgraph-checkpoint==2.0.0")
    assert _is_dependency_conflict(result), result.stdout + result.stderr


@pytest.mark.external
def test_resolver_admits_langgraph_checkpoint_at_the_floor() -> None:
    """Expected: the resolver admits langgraph-checkpoint pinned exactly at the declared floor.

    Source: this file's own documented contract -- the control for the
    test above, differing only by an in-range pin.
    """
    result = _resolver_result(f"{PROJECT_ROOT}[langgraph]", "langgraph-checkpoint==2.1.0")
    assert result.returncode == 0
