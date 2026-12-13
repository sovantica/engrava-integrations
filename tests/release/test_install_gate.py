"""The gate that installs the built wheel into fresh environments and checks what it installs."""

from __future__ import annotations

import ast
import os
from typing import TYPE_CHECKING

from tests.release._support import REPO_ROOT, build_wheel, linux_only, run_script, script

if TYPE_CHECKING:
    from pathlib import Path

EXTRAS = {
    "openai-agents": "openai_agents",
    "google-adk": "google_adk",
    "langgraph": "langgraph",
}
FRAMEWORKS = {
    "openai-agents": ("openai-agents", "0.23.1", ">=0.22.0,<0.24"),
    "google-adk": ("google-adk", "2.14.0", ">=2.0.0,<3"),
    "langgraph": ("langgraph-checkpoint", "4.3.1", ">=2.1.0,<5"),
}


def source_public_names(subpackage: str) -> list[str]:
    """Return the ``__all__`` the package source declares for a subpackage."""
    path = REPO_ROOT / "src" / "engrava_integrations" / subpackage / "__init__.py"
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and [
            target.id for target in node.targets if isinstance(target, ast.Name)
        ] == ["__all__"]:
            names: list[str] = ast.literal_eval(node.value)
            return names
    message = f"{path} declares no __all__"
    raise AssertionError(message)


def _module(names: list[str], *, exported: list[str] | None = None) -> str:
    """Source for a subpackage that defines ``names`` and exports ``exported`` (default: all)."""
    classes = "".join(f"class {name}:\n    pass\n\n\n" for name in names)
    listed = names if exported is None else exported
    return f"{classes}__all__ = {listed!r}\n"


def _wheelhouse(tmp_path: Path) -> Path:
    """Write the dependencies an install of the fake wheel resolves, as a local wheel directory."""
    index = tmp_path / "index"
    build_wheel(index, "engrava", "0.7.2", {"engrava/__init__.py": ""})
    for distribution, version, _ in FRAMEWORKS.values():
        module = distribution.replace("-", "_")
        build_wheel(index, distribution, version, {f"{module}/__init__.py": ""})
    return index


def _dist(
    tmp_path: Path,
    *,
    version: str = "0.1.0",
    base_requires: tuple[str, ...] = ("engrava>=0.7.2,<0.8",),
    drop: tuple[str, str] | None = None,
    empty_all: str | None = None,
) -> Path:
    """A dist/ holding a fake wheel, damaged as asked.

    ``drop`` is an (extra, name) pair: the class is defined nowhere and exported nowhere.
    ``empty_all`` names an extra whose subpackage defines every class but exports none.
    """
    files = {"engrava_integrations/__init__.py": f'__version__ = "{version}"\n'}
    requires = list(base_requires)
    for extra, subpackage in EXTRAS.items():
        names = source_public_names(subpackage)
        if drop is not None and drop[0] == extra:
            names = [name for name in names if name != drop[1]]
        files[f"engrava_integrations/{subpackage}/__init__.py"] = _module(
            names, exported=[] if empty_all == extra else None
        )
        distribution, _, specifier = FRAMEWORKS[extra]
        requires.append(f"{distribution}{specifier}; extra == '{extra}'")
    dist = tmp_path / "dist"
    build_wheel(
        dist, "engrava-integrations", version, files, requires=requires, extras=list(EXTRAS)
    )
    return dist


def _install_gate(
    tmp_path: Path, dist: Path, *arguments: str, version: str = "0.1.0"
) -> tuple[int, str, str]:
    env = {
        **os.environ,
        "PIP_NO_INDEX": "1",
        "PIP_FIND_LINKS": str(_wheelhouse(tmp_path)),
        "PIP_CONFIG_FILE": os.devnull,
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    }
    result = run_script("check_installs.py", dist, version, *arguments, env=env)
    return result.returncode, result.stdout, result.stderr


@linux_only
def test_a_sound_wheel_passes_in_all_four_environments(tmp_path: Path) -> None:
    """The base install and each extra install, import and report the release version.

    Expected: for a wheel whose subpackages define and export exactly the public names the source
    declares, the gate exits 0 and reports ok for base, openai-agents, google-adk and langgraph.
    Source: the gate's contract in scripts/release/check_installs.py: exit 0 when every selected
    environment passes.
    """
    status, out, _ = _install_gate(tmp_path, _dist(tmp_path))
    assert (status, out) == (
        0,
        (
            "install check: base: ok\n"
            "install check: openai-agents: ok\n"
            "install check: google-adk: ok\n"
            "install check: langgraph: ok\n"
        ),
    )


@linux_only
def test_a_framework_in_the_base_requirements_is_refused(tmp_path: Path) -> None:
    """No framework package may be a base dependency.

    Expected: for a wheel that requires openai-agents, google-adk and langgraph-checkpoint
    unconditionally, the base environment fails with exit 1 and the error output names all three
    as installed without their extra.
    Source: the gate's contract in scripts/release/check_installs.py: the base environment must
    hold no openai-agents, google-adk or langgraph* distribution.
    """
    frameworks = ("openai-agents", "google-adk", "langgraph-checkpoint")
    dist = _dist(tmp_path, base_requires=("engrava>=0.7.2,<0.8", *frameworks))
    status, _, err = _install_gate(tmp_path, dist, "--only", "base")
    assert status == 1
    assert (
        "base: a framework is installed without its extra: "
        "['google-adk', 'langgraph-checkpoint', 'openai-agents']"
    ) in err


@linux_only
def test_a_wheel_missing_a_public_class_is_refused(tmp_path: Path) -> None:
    """A damaged wheel with a class missing does not pass.

    Expected: for a wheel whose openai_agents subpackage neither defines nor exports
    SessionReentryError, one of the fixed public names, the environment for that extra fails with
    exit 1 and the error output names the name that does not import.
    Source: the gate's contract in scripts/release/check_installs.py: every name in the fixed list
    must import.
    """
    dist = _dist(tmp_path, drop=("openai-agents", "SessionReentryError"))
    status, _, err = _install_gate(tmp_path, dist, "--only", "openai-agents")
    assert status == 1
    assert "openai-agents: public names do not import: ['SessionReentryError']" in err


@linux_only
def test_a_wheel_with_an_empty_all_is_refused(tmp_path: Path) -> None:
    """A subpackage that defines its classes but exports none has lost its public surface.

    Expected: for a wheel whose langgraph subpackage defines every public class but sets __all__
    to an empty list, the environment for that extra fails with exit 1 and the error output
    reports the empty __all__.
    Source: the gate's contract in scripts/release/check_installs.py: the installed __all__ must
    equal the fixed list.
    """
    status, _, err = _install_gate(
        tmp_path, _dist(tmp_path, empty_all="langgraph"), "--only", "langgraph"
    )
    assert status == 1
    assert "langgraph: __all__ is []" in err


@linux_only
def test_a_wheel_with_the_wrong_version_is_refused(tmp_path: Path) -> None:
    """The version the package reports must be the version being released.

    Expected: for a wheel whose __version__ is 0.1.1, checked as a release of 0.1.0, the base
    environment fails with exit 1 and the error output names both versions.
    Source: the gate's contract in scripts/release/check_installs.py: __version__ must equal the
    release version in every environment.
    """
    dist = tmp_path / "dist"
    files = {"engrava_integrations/__init__.py": '__version__ = "0.1.1"\n'}
    build_wheel(dist, "engrava-integrations", "0.1.0", files, requires=["engrava>=0.7.2,<0.8"])
    status, _, err = _install_gate(tmp_path, dist, "--only", "base")
    assert status == 1
    assert "base: __version__ is '0.1.1', expected '0.1.0'" in err


@linux_only
def test_a_wheel_whose_dependencies_cannot_be_resolved_is_refused(tmp_path: Path) -> None:
    """An install that fails is a refusal, not a skipped environment.

    Expected: for a wheel that requires a distribution no index offers, the base environment fails
    with exit 1 and the error output says the wheel does not install.
    Source: the gate's contract in scripts/release/check_installs.py: each environment installs the
    wheel with its dependencies resolved from the package index.
    """
    dist = _dist(tmp_path, base_requires=("engrava>=0.7.2,<0.8", "no-such-distribution-anywhere"))
    status, _, err = _install_gate(tmp_path, dist, "--only", "base")
    assert status == 1
    assert "base: the wheel does not install" in err


@linux_only
def test_a_wheel_that_raises_on_import_is_refused(tmp_path: Path) -> None:
    """An install that succeeds but cannot be imported is a broken release.

    Expected: for a wheel whose package raises on import, the base environment fails with exit 1 and
    the error output says the installed package does not import.
    Source: the gate's contract in scripts/release/check_installs.py: `import engrava_integrations`
    must work in the base environment.
    """
    dist = tmp_path / "dist"
    files = {"engrava_integrations/__init__.py": 'raise ImportError("damaged")\n'}
    build_wheel(dist, "engrava-integrations", "0.1.0", files, requires=["engrava>=0.7.2,<0.8"])
    status, _, err = _install_gate(tmp_path, dist, "--only", "base")
    assert status == 1
    assert "base: the installed package does not import" in err


def test_a_dist_without_exactly_one_wheel_is_refused(tmp_path: Path) -> None:
    """The gate installs one wheel; with none or two it cannot say which one ships.

    Expected: a directory with two wheels, and an empty directory, each exit 1 and the error output
    says one wheel was expected.
    Source: the gate's contract in scripts/release/check_installs.py: exactly one wheel in the
    directory.
    """
    two = tmp_path / "two"
    build_wheel(two, "engrava-integrations", "0.1.0", {"engrava_integrations/__init__.py": ""})
    build_wheel(two, "engrava-integrations", "0.0.9", {"engrava_integrations/__init__.py": ""})
    none = tmp_path / "none"
    none.mkdir()
    results = [_install_gate(tmp_path, directory, "--only", "base") for directory in (two, none)]
    assert [status for status, _, _ in results] == [1, 1]
    assert all("expected one wheel" in err for _, _, err in results)


def test_a_version_that_is_not_a_plain_version_is_refused_before_anything_is_installed(
    tmp_path: Path,
) -> None:
    """The gate is for one MAJOR.MINOR.PATCH release.

    Expected: running the gate with the version 0.1 exits 1 and the error output says it is not a
    bare MAJOR.MINOR.PATCH version.
    Source: the gate's usage in scripts/release/check_installs.py: the version is a bare
    MAJOR.MINOR.PATCH.
    """
    status, _, err = _install_gate(tmp_path, _dist(tmp_path), "--only", "base", version="0.1")
    assert status == 1
    assert "is not a bare MAJOR.MINOR.PATCH version" in err


def test_the_fixed_name_lists_equal_the_source_exports() -> None:
    """The gate's fixed lists are the subpackages' own __all__, so neither moves alone.

    Expected: for each of the three adapter subpackages, the list in
    scripts/release/check_installs.py equals the __all__ declared in the package source, in order.
    Source: the gate's docstring in scripts/release/check_installs.py: the lists are the
    subpackages' __all__ at the base of the first release, and a test holds them equal to the
    source.
    """
    tree = ast.parse(script("check_installs.py").read_text(encoding="utf-8"))
    declared = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and getattr(node.target, "id", "") == "PUBLIC_NAMES"
        and node.value is not None
    )
    listed: dict[str, tuple[str, tuple[str, ...]]] = ast.literal_eval(declared)
    assert listed == {
        extra: (sub, tuple(source_public_names(sub))) for extra, sub in EXTRAS.items()
    }
