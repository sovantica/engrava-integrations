"""The real build: the recipe run against the package index and the real container.

These tests download the pinned build tools from the package index, and one starts the container
the build runs in, so they are `external`. They run in the release-tooling CI job, where the
runner has Docker and the index. The build script's order, records and refusals, with the container
and the gates replaced, are in test_build_script.py.
"""

from __future__ import annotations

import os
import re
import stat
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from tests.release._build_project import (
    GATES,
    SDIST,
    VERSION,
    WHEEL,
    build,
    extract_release_tree,
    pins,
    project,
    release_edits,
    reported,
)
from tests.release._support import git, linux_only, manifest_for, run, script, tree, write

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [linux_only, pytest.mark.external]


@pytest.fixture(scope="session")
def wheelhouse(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The four pinned build packages, downloaded once from the index by their recorded hashes."""
    directory = tmp_path_factory.mktemp("wheelhouse")
    result = run(
        [sys.executable, "-m", "pip", "download", "--disable-pip-version-check", "--quiet",
         "--require-hashes", "--only-binary=:all:", "--dest", directory,
         "-r", tree() / "scripts" / "release" / "build-requirements.txt"],
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    return directory


def _offline(wheelhouse: Path) -> dict[str, str]:
    """pip told to use the wheelhouse and nothing else."""
    return {
        "PIP_NO_INDEX": "1",
        "PIP_FIND_LINKS": str(wheelhouse),
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_CONFIG_FILE": os.devnull,
    }


# -- build_dist.sh on the host, under hostile outside configuration -----------------------------


@dataclass
class Dist:
    """The outcome of one real run of build_dist.sh under hostile outside configuration."""

    dist: Path
    tools: Path
    status: int
    stderr: str
    marker: Path


@pytest.fixture(scope="module")
def built_on_host(tmp_path_factory: pytest.TempPathFactory, wheelhouse: Path) -> Dist:
    """Run the build step once, for real, with every outside input of the recipe planted."""
    base = tmp_path_factory.mktemp("host-build")
    repo = project(base, stub_gates=False)
    release_edits(repo)
    source = base / "source"
    extract_release_tree(repo, source)
    home = base / "hostile-home"
    write(home / ".pydistutils.cfg", "[bdist_wheel]\nbuild_number = 1\n")
    extra = write(base / "extra.cfg", "[bdist_wheel]\nbuild_number = 2\n")
    marker = base / "leaked-pythonpath"
    write(
        base / "poison" / "sitecustomize.py",
        "import sys\n"
        "arguments = sys.orig_argv\n"
        "if '-m' in arguments and arguments[arguments.index('-m') + 1] == 'build':\n"
        f"    open({str(marker)!r}, 'w').write('leaked')\n",
    )
    environment = {
        **os.environ,
        **_offline(wheelhouse),
        "BUILD_PYTHON": sys.executable,
        "HOME": str(home),
        "DIST_EXTRA_CONFIG": str(extra),
        "PYTHONPATH": str(base / "poison"),
    }
    result = run(
        ["bash", script("build_dist.sh"), source, base / "dist", base / "build-tools.txt"],
        env=environment,
    )
    return Dist(base / "dist", base / "build-tools.txt", result.returncode, result.stderr, marker)


def test_the_tools_record_names_the_pinned_versions_and_the_bundled_distutils(
    built_on_host: Dist,
) -> None:
    """The record says which tools built the archives.

    Expected: build-tools.txt has four lines: the Python version, the pinned setuptools version, the
    pinned build version and the path of the bundled distutils, which ends in setuptools/_distutils.
    Source: the recipe in scripts/release/build_dist.sh: the build-tools file holds the Python,
    setuptools and build versions and the bundled distutils path.
    """
    setuptools, build_pin = pins()
    assert built_on_host.status == 0, built_on_host.stderr
    lines = built_on_host.tools.read_text(encoding="utf-8").splitlines()
    assert re.fullmatch(r"python \d+\.\d+\.\d+", lines[0])
    assert lines[1:3] == [f"setuptools {setuptools}", f"build {build_pin}"]
    assert lines[3].startswith("distutils ")
    assert lines[3].endswith("/setuptools/_distutils")
    assert len(lines) == 4


def test_the_wheel_names_the_pinned_setuptools_and_no_outside_configuration_reaches_the_build(
    built_on_host: Dist,
) -> None:
    """A planted user config, extra config file and PYTHONPATH change nothing about the build.

    Expected: with a ~/.pydistutils.cfg and a DIST_EXTRA_CONFIG file that each set a wheel build
    number, and a PYTHONPATH that would record any `python -m build` it reaches, the wheel is named
    without a build tag, its WHEEL file reads `Generator: setuptools (<pin>)` and has no Build
    field, and nothing was recorded.
    Source: the recipe in scripts/release/build_dist.sh: the build runs under an environment built
    with `env -i` from an allowlist, so nothing from the invoking shell reaches it.
    """
    setuptools, _ = pins()
    assert built_on_host.status == 0, built_on_host.stderr
    wheels = sorted(built_on_host.dist.glob("*.whl"))
    assert [wheel.name for wheel in wheels] == [WHEEL]
    with zipfile.ZipFile(wheels[0]) as wheel:
        wheel_file = wheel.read(f"engrava_integrations-{VERSION}.dist-info/WHEEL").decode()
    assert wheel_file == (
        f"Wheel-Version: 1.0\nGenerator: setuptools ({setuptools})\n"
        "Root-Is-Purelib: true\nTag: py3-none-any\n\n"
    )
    assert not built_on_host.marker.exists()


def _wrapped_python(tmp_path: Path, after_install: str) -> Path:
    """A python that runs this interpreter and, after the pip install, runs ``after_install``."""
    wrapper = write(
        tmp_path / "wrapped-python",
        f"""#!/usr/bin/env bash
{sys.executable} "$@"
status=$?
if [ "$status" -eq 0 ] && [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
{after_install}
fi
exit $status
""",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    return wrapper


def _build_dist_with(
    tmp_path: Path,
    wheelhouse: Path,
    python: Path,
    build_requirements: str | None = None,
    *,
    version: str = "0.1.0",
) -> tuple[int, str, Path]:
    repo = project(tmp_path, stub_gates=False, build_requirements=build_requirements)
    release_edits(repo)
    source = tmp_path / "source"
    extract_release_tree(repo, source)
    if version != "0.1.0":
        pyproject = source / "pyproject.toml"
        pyproject.write_text(
            pyproject.read_text(encoding="utf-8").replace(
                'version = "0.1.0"', f'version = "{version}"'
            ),
            encoding="utf-8",
        )
    result = run(
        ["bash", script("build_dist.sh"), source, tmp_path / "dist", tmp_path / "build-tools.txt"],
        env={**os.environ, **_offline(wheelhouse), "BUILD_PYTHON": str(python)},
    )
    return result.returncode, result.stderr, tmp_path / "dist"


def test_a_distutils_cfg_beside_the_bundled_distutils_is_refused_before_the_build(
    tmp_path: Path, wheelhouse: Path
) -> None:
    """Setuptools reads that file even inside an isolated build, so its presence fails the step.

    Expected: when a distutils.cfg that sets a wheel build number appears beside the build
    environment's bundled distutils, the build step exits 1, says the file exists, and leaves no
    archive.
    Source: the recipe in scripts/release/build_dist.sh: before building, assert that no
    distutils.cfg lies beside the bundled distutils in the environment. The file lies inside the
    container's build environment in a release, which a test cannot plant in the pinned image, so
    this runs the build step on the host.
    """
    python = _wrapped_python(
        tmp_path,
        """  code='import os, setuptools._distutils as d; print(os.path.dirname(d.__file__))'
  directory="$("$4" -c "$code")"
  printf '[bdist_wheel]\\nbuild_number = 1\\n' > "$directory/distutils.cfg"
""",
    )
    status, err, dist = _build_dist_with(tmp_path, wheelhouse, python)
    assert status == 1
    assert "distutils.cfg exists" in err
    assert not any(dist.glob("*")) if dist.exists() else True


def test_a_package_beyond_the_pins_in_the_build_environment_is_refused(
    tmp_path: Path, wheelhouse: Path
) -> None:
    """The build environment holds the two pins and the frontend's dependencies, nothing else.

    Expected: when another distribution appears in the build environment after the pins are
    installed, the build step exits 1, names what the environment holds, and leaves no archive.
    Source: the recipe in scripts/release/build_dist.sh: a fresh environment holding exactly the
    pinned setuptools and the pinned build frontend, and nothing else.
    """
    python = _wrapped_python(
        tmp_path,
        """  code='import sysconfig; print(sysconfig.get_paths()["purelib"])'
  directory="$("$4" -c "$code")"
  mkdir "$directory/stowaway-1.0.dist-info"
  metadata="$directory/stowaway-1.0.dist-info/METADATA"
  printf 'Metadata-Version: 2.1\\nName: stowaway\\nVersion: 1.0\\n' > "$metadata"
""",
    )
    status, err, dist = _build_dist_with(tmp_path, wheelhouse, python)
    assert status == 1
    assert (
        "the build environment holds [build packaging pyproject-hooks setuptools stowaway]" in err
    )
    assert not any(dist.glob("*")) if dist.exists() else True


# -- build.sh through the real container ------------------------------------------------------


@dataclass
class Container:
    """The outcome of one real run of build.sh, through the real container."""

    repo: Path
    status: int
    stdout: str
    stderr: str


@pytest.fixture(scope="module")
def built_in_container(tmp_path_factory: pytest.TempPathFactory) -> Container:
    """Run build.sh once, through the real container, with hostile outside configuration planted.

    The committed project carries version 0.0.9 and the release edits write 0.1.0 over it, so the
    archives differ from a build of HEAD in every member that holds the version. The gates are
    stubs that report their calls; the build is the real one.
    """
    base = tmp_path_factory.mktemp("container-build")
    repo = project(base, host_runner=False)
    release_edits(repo)
    home = base / "hostile-home"
    write(home / ".pydistutils.cfg", "[bdist_wheel]\nbuild_number = 1\n")
    extra = write(base / "extra.cfg", "[bdist_wheel]\nbuild_number = 2\n")
    environment = {"HOME": str(home), "DIST_EXTRA_CONFIG": str(extra), "PYTHONPATH": str(base)}
    status, stdout, stderr = build(repo, environment)
    return Container(repo, status, stdout, stderr)


def test_the_real_container_builds_the_archives_from_the_release_tree_not_from_head(
    built_in_container: Container,
) -> None:
    """The members the archives ship equal the release tree's, which differs from HEAD's.

    Expected: the build exits 0; the wheel and the sdist are named for 0.1.0; the wheel's
    `__init__.py` and the sdist's `__init__.py` and `pyproject.toml` equal the release tree's files,
    and none equals HEAD's, whose version is 0.0.9.
    Source: the build script's header: `git archive T` is what is built, where T holds the release
    files as the working tree has them; a build of HEAD would ship an earlier version.
    """
    repo = built_in_container.repo
    assert built_in_container.status == 0, built_in_container.stderr
    tree_id = (repo / "release-records" / "release-tree.txt").read_text(encoding="utf-8").strip()
    assert sorted(entry.name for entry in (repo / "dist").iterdir()) == [WHEEL, SDIST]
    init = "src/engrava_integrations/__init__.py"
    with zipfile.ZipFile(repo / "dist" / WHEEL) as wheel:
        wheel_init = wheel.read("engrava_integrations/__init__.py").decode()
    members: dict[str, str] = {}
    with tarfile.open(repo / "dist" / SDIST) as sdist:
        for name in (init, "pyproject.toml"):
            handle = sdist.extractfile(f"engrava_integrations-{VERSION}/{name}")
            assert handle is not None
            members[name] = handle.read().decode()
    assert wheel_init == git(repo, "cat-file", "-p", f"{tree_id}:{init}") + "\n"
    assert members == {
        name: git(repo, "cat-file", "-p", f"{tree_id}:{name}") + "\n"
        for name in (init, "pyproject.toml")
    }
    assert wheel_init != git(repo, "cat-file", "-p", f"HEAD:{init}") + "\n"
    assert members["pyproject.toml"] != git(repo, "cat-file", "-p", "HEAD:pyproject.toml") + "\n"


def test_the_real_container_runs_the_gates_in_order_and_writes_the_records_on_the_host(
    built_in_container: Container,
) -> None:
    """The gates run inside their container after the build, and the host writes what follows.

    Expected: the stub gates reported their calls in the order cardinality, metadata, content,
    installs, from inside the container; release-records/ holds the tree, the tool versions the
    container's build recorded, and the digests of dist/; no hostile host setting changed the wheel,
    which is named without a build tag.
    Source: the build script's header: the build and the gates run in two containers, and the
    records are written on the host only after both exit 0.
    """
    repo = built_in_container.repo
    setuptools, build_pin = pins()
    assert built_in_container.status == 0, built_in_container.stderr
    assert [
        line.split()[1] for line in reported(built_in_container.stdout) if " check_" in line
    ] == GATES
    tools = (repo / "release-records" / "build-tools.txt").read_text(encoding="utf-8").splitlines()
    assert re.fullmatch(r"python 3\.12\.\d+", tools[0])
    assert tools[1:3] == [f"setuptools {setuptools}", f"build {build_pin}"]
    assert (repo / "release-records" / "SHA256SUMS").read_text(encoding="utf-8") == manifest_for(
        repo
    )
    assert [wheel.name for wheel in (repo / "dist").glob("*.whl")] == [WHEEL]


def test_a_gate_in_the_real_gates_container_cannot_write_into_dist(
    tmp_path: Path,
) -> None:
    """The gates container mounts dist/ read-only, so index code it loads cannot change archives.

    Expected: with the install gate's stub trying to append a byte to the wheel from inside the
    real gates container, the attempt reports a read-only file system, the build still exits 0,
    and the records list the digests of the archives as the build container left them.
    Source: the build script's header: the gates run in a container that mounts dist/ read-only and
    writes nothing the host reads back but its exit status.
    """
    repo = project(tmp_path, host_runner=False, tamper="change")
    release_edits(repo)
    status, stdout, stderr = build(repo)
    assert status == 0, stderr
    assert "WRITE-ATTEMPT refused: Read-only file system" in stdout
    assert (repo / "release-records" / "SHA256SUMS").read_text(encoding="utf-8") == manifest_for(
        repo
    )


def test_real_pip_refuses_a_build_package_whose_hash_is_wrong(
    tmp_path: Path, wheelhouse: Path
) -> None:
    """The build environment is installed by hash, so a changed file on the index fails the install.

    Expected: with the setuptools hash in build-requirements.txt changed in one digit, and a
    wheelhouse that holds the real wheel, the build step exits non-zero, pip says the packages
    DO NOT MATCH THE HASHES, the step stops there, and no archive is built.
    Source: the recipe in scripts/release/build_dist.sh: the build environment is installed from
    build-requirements.txt by version and sha256, with wheels only.
    """
    requirements = (tree() / "scripts" / "release" / "build-requirements.txt").read_text(
        encoding="utf-8"
    )
    digest = re.search(r"setuptools==\S+ \\\n\s+--hash=sha256:([0-9a-f]{64})", requirements)
    assert digest is not None
    changed = requirements.replace(digest[1], ("0" if digest[1][0] != "0" else "1") + digest[1][1:])
    python = _wrapped_python(tmp_path, "  :")
    status, err, dist = _build_dist_with(tmp_path, wheelhouse, python, changed)
    assert status != 0
    assert "DO NOT MATCH THE HASHES" in err
    assert "the build environment holds" not in err  # the step stopped at the install
    assert not any(dist.glob("*")) if dist.exists() else True


def test_a_build_that_fails_ends_the_build_step_with_no_archive_and_no_record(
    tmp_path: Path, wheelhouse: Path
) -> None:
    """The build's own failure is the step's failure.

    Expected: with a project whose version is not a version, so that `python -m build` fails, the
    build step exits non-zero, leaves no archive, and does not write build-tools.txt.
    Source: the recipe in scripts/release/build_dist.sh: the build runs under `set -e`, and the
    tool record is written only after it succeeded.
    """
    python = _wrapped_python(tmp_path, "  :")
    status, _, dist = _build_dist_with(tmp_path, wheelhouse, python, version="not a version")
    assert status != 0
    assert not any(dist.glob("*")) if dist.exists() else True
    assert not (tmp_path / "build-tools.txt").exists()
