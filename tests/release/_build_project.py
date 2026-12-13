"""A small project, committed the way semantic-release leaves a repository before the release build,
and the helpers the build script's tests share.
"""

from __future__ import annotations

import json
import os
import re
import signal
import stat
import subprocess
import sys
import tomllib
from typing import TYPE_CHECKING

import pytest

from tests.release._support import (
    commit_all,
    copy_scripts,
    init_repo,
    install_host_runner,
    run,
    tree,
    write,
)

if TYPE_CHECKING:
    from pathlib import Path

#: The gate scripts build.sh's container runs, in order. The metadata gate is run through
#: container_twine_check.sh, which creates the environment holding twine and then runs
#: check_dist_metadata.py.
GATES = [
    "check_dist_cardinality.py",
    "check_dist_metadata.py",
    "check_dist_content.py",
    "check_installs.py",
]
#: The script a stub replaces for each gate.
GATE_SCRIPTS = {
    "check_dist_cardinality.py": "check_dist_cardinality.py",
    "check_dist_metadata.py": "container_twine_check.sh",
    "check_dist_content.py": "check_dist_content.py",
    "check_installs.py": "check_installs.py",
}
ASSETS = ["CHANGELOG.md", "pyproject.toml", "src/engrava_integrations/__init__.py"]
VERSION = "0.1.0"
#: The version the committed project carries; the release edits write VERSION over it.
HEAD_VERSION = "0.0.9"
WHEEL = f"engrava_integrations-{VERSION}-py3-none-any.whl"
SDIST = f"engrava_integrations-{VERSION}.tar.gz"


def pins() -> tuple[str, str]:
    """The setuptools pin in pyproject.toml and the build pin in build-requirements.txt."""
    system = tomllib.loads((tree() / "pyproject.toml").read_text(encoding="utf-8"))["build-system"]
    setuptools = system["requires"][0].partition("==")[2]
    requirements = (tree() / "scripts" / "release" / "build-requirements.txt").read_text(
        encoding="utf-8"
    )
    build = re.search(r"^build==(\S+)", requirements, flags=re.MULTILINE)
    assert build is not None
    return setuptools, build[1]


def _pyproject(version: str, requires: str) -> str:
    return (
        f"[build-system]\nrequires = {requires}\n"
        'build-backend = "setuptools.build_meta"\n\n'
        f'[project]\nname = "engrava-integrations"\nversion = "{version}"\n\n'
        '[tool.setuptools.packages.find]\nwhere = ["src"]\n'
    )


#: What a stub gate does to dist/ when it tampers: the line it reports tells whether it could.
TAMPERING = {
    "change": 'open(wheel, "ab").write(b"x")',
    "add": 'open("dist/extra.txt", "w").write("x")',
    "remove": 'os.unlink(glob.glob("dist/*.tar.gz")[0])',
}


def _tampering_gate(kind: str) -> str:
    """A stub of the install gate that tries to change dist/ and reports whether it could."""
    return (
        "import glob, os, sys\n"
        'wheel = glob.glob("dist/*.whl")[0]\n'
        "try:\n"
        f"    {TAMPERING[kind]}\n"
        "except OSError as error:\n"
        '    print("WRITE-ATTEMPT refused: " + str(error.strerror))\n'
        "else:\n"
        '    print("WRITE-ATTEMPT succeeded")\n'
        "print('GATE check_installs.py ' + ' '.join(sys.argv[1:]))\n"
    )


def _stub_gates(repo: Path, *, refuse: str | None, tamper: str | None) -> None:
    """Replace each gate with a stub that reports its call on standard output.

    The line is ``GATE <gate> <arguments>``; the stub for ``refuse`` exits 23, the others exit 0.
    Standard output is where a container's output arrives too, so the same stubs observe the build
    whether it runs on the host or in the real containers. With ``tamper`` the install gate's stub
    first tries to change dist/ (see :data:`TAMPERING`) and reports whether it could.
    """
    for gate, replaced in GATE_SCRIPTS.items():
        code = 23 if gate == refuse else 0
        path = repo / "scripts" / "release" / replaced
        if replaced.endswith(".sh"):
            write(path, f'echo "GATE {gate} $2"\nexit {code}\n')
        else:
            body = (
                _tampering_gate(tamper)
                if tamper is not None and gate == "check_installs.py"
                else f"import sys\nprint('GATE {gate} ' + ' '.join(sys.argv[1:]))\n"
            )
            write(path, f"{body}sys.exit({code})\n")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)


#: What the stub build step leaves in or beside dist/ and build-tools.txt when it misbehaves.
BUILD_LEFTOVERS = (
    "environ_link",
    "dist_link",
    "fifth_line",
    "wrong_setuptools",
    "wrong_build",
    "no_tools",
    "dir_as_tools",
    "fifo_as_tools",
    "nul_suffix",
)


def _tools_record(leave: str | None) -> str:
    """The shell that writes build-tools.txt (argument 3) the way build_dist.sh does, or badly."""
    setuptools, build = pins()
    lines = f"python 3.12.0\\nsetuptools {setuptools}\\nbuild {build}\\n"
    fourth = "distutils /usr/lib/python3.12/distutils"
    variants = {
        "environ_link": 'ln -s /proc/self/environ "$3"',
        "fifth_line": f'printf "{lines}{fourth}\\n" > "$3"\necho "a fifth line" >> "$3"',
        "wrong_setuptools": f'printf "{lines.replace(setuptools, "1.0.0")}{fourth}\\n" > "$3"',
        "wrong_build": f'printf "{lines.replace(build, "9.9.9")}{fourth}\\n" > "$3"',
        "no_tools": ":",
        "dir_as_tools": 'mkdir "$3"',
        "fifo_as_tools": 'mkfifo "$3"',
        "nul_suffix": f'printf "{lines}{fourth}\\0ARBITRARY BYTES\\n" > "$3"',
    }
    return variants.get(leave or "", f'printf "{lines}{fourth}\\n" > "$3"')


def _stub_dist_build(repo: Path, *, refuse: bool, leave_link: bool, leave: str | None) -> None:
    """Replace the build step with one that reports what it was given and drops two archives.

    With ``leave_link`` it also leaves a symbolic link in dist/, which the host must refuse.
    ``leave`` names one of :data:`BUILD_LEFTOVERS`: build-tools.txt left linked to
    /proc/self/environ, dist/ left as a link to a directory holding the archives, build-tools.txt
    with a fifth line, or with another setuptools version.
    """
    code = 23 if refuse else 0
    link = '\nln -s /etc/hostname "$2/link"' if leave_link else ""
    if leave == "dist_link":
        archives = (
            'mkdir -p "$2.real"\n'
            f'printf wheel > "$2.real/{WHEEL}"\nprintf sdist > "$2.real/{SDIST}"\n'
            'ln -s "$2.real" "$2"\n'
        )
    else:
        archives = (
            f'mkdir -p "$2"\nprintf wheel > "$2/{WHEEL}"\nprintf sdist > "$2/{SDIST}"{link}\n'
        )
    stub = write(
        repo / "scripts" / "release" / "build_dist.sh",
        'files="$(cd "$1" && find . -type f | sed "s|^\\./||" | LC_ALL=C sort | tr "\\n" " ")"\n'
        'echo "GATE build_dist.sh changelog=$(sha1sum "$1/CHANGELOG.md" | cut -c1-12)'
        ' files=$files"\n'
        f'if [ "{code}" != 0 ]; then exit {code}; fi\n'
        f"{archives}{_tools_record(leave)}\n",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)


def project(
    tmp_path: Path,
    *,
    stub_gates: bool = True,
    refuse: str | None = None,
    stub_build: bool = False,
    host_runner: bool = True,
    refuse_gates_container: bool = False,
    tamper: str | None = None,
    leave_link: bool = False,
    leave: str | None = None,
    scanner: bool = True,
    requires: str | None = None,
    build_requirements: str | None = None,
) -> Path:
    """A small committed project with the release scripts, as semantic-release leaves it.

    With ``stub_gates`` each gate is replaced by a stub that reports its call (exit 23 for
    ``refuse``), and with ``stub_build`` the build step is replaced by a stand-in; the stubs are
    committed, so the working tree is clean apart from what a test changes afterwards. With
    ``host_runner`` the container runner is replaced by one that runs the command on the host
    (``refuse_gates_container`` makes it refuse the gates container), ``tamper`` makes the install
    gate's stub try to change dist/, ``leave_link`` makes the build step leave a link in dist/ and
    ``leave`` (see :data:`BUILD_LEFTOVERS`) makes it leave a bad output. ``scanner`` puts a
    placeholder where the pinned scanner is installed. ``requires`` replaces the build system's
    requirements array and ``build_requirements`` the build environment's requirements file.
    The committed version is HEAD_VERSION; the release edits (see :func:`release_edits`) write
    VERSION over it.
    """
    setuptools, _ = pins()
    repo = init_repo(tmp_path / "repo")
    copy_scripts(repo)
    if build_requirements is not None:
        write(repo / "scripts" / "release" / "build-requirements.txt", build_requirements)
    if stub_gates:
        _stub_gates(repo, refuse=refuse, tamper=tamper)
    if stub_build:
        _stub_dist_build(repo, refuse=refuse == "build_dist.sh", leave_link=leave_link, leave=leave)
    if host_runner:
        install_host_runner(repo, refuse_gates=refuse_gates_container)
    requires_array = requires if requires is not None else json.dumps([f"setuptools=={setuptools}"])
    write(repo / "pyproject.toml", _pyproject(HEAD_VERSION, requires_array))
    write(
        repo / "src" / "engrava_integrations" / "__init__.py",
        f'"""A small package."""\n\n__version__ = "{HEAD_VERSION}"\n',
    )
    write(repo / "CHANGELOG.md", "# Changelog\n")
    write(repo / ".gitignore", (tree() / ".gitignore").read_text(encoding="utf-8"))
    commit_all(repo, "chore: project")
    if scanner:
        placeholder = write(repo / "gitleaks", "#!/bin/sh\nexit 0\n")
        placeholder.chmod(0o755)
    return repo


def release_edits(repo: Path) -> None:
    """What the changelog plugin and the version write leave in the working tree."""
    write(repo / "CHANGELOG.md", "# Changelog\n\n## 0.1.0\n\n- the first release\n")
    pyproject = repo / "pyproject.toml"
    write(pyproject, pyproject.read_text(encoding="utf-8").replace(HEAD_VERSION, VERSION))
    write(
        repo / "src" / "engrava_integrations" / "__init__.py",
        f'"""A small package."""\n\n__version__ = "{VERSION}"\n',
    )


def extract_release_tree(repo: Path, destination: Path) -> str:
    """Extract the tree the release would commit, as build.sh does; return the tree's id.

    The tree is HEAD's with the working tree's three release files, taken in a private index so
    the repository's own index stays as it is.
    """
    index = repo.parent / "private-index"
    environment = {**os.environ, "GIT_INDEX_FILE": str(index)}
    for command in (["read-tree", "HEAD"], ["add", "--", *ASSETS]):
        assert run(["git", "-C", repo, *command], env=environment).returncode == 0
    written = run(["git", "-C", repo, "write-tree"], env=environment)
    tree_id = written.stdout.strip()
    destination.mkdir(parents=True)
    archive = run(
        ["git", "-C", repo, "archive", "--format=tar", "-o", repo.parent / "tree.tar", tree_id]
    )
    assert archive.returncode == 0, archive.stderr
    assert run(["tar", "-x", "-C", destination, "-f", repo.parent / "tree.tar"]).returncode == 0
    return tree_id


def build(
    repo: Path,
    env: dict[str, str] | None = None,
    version: str = VERSION,
    *,
    timeout: float | None = None,
) -> tuple[int, str, str]:
    """Run the repository's build.sh; return its exit status, standard output and standard error.

    With ``timeout`` the build runs in its own process group, which is killed when the time is up,
    so a build that blocks (on a FIFO, say) fails the test instead of hanging it, and leaves no
    process behind.
    """
    environment = {**os.environ, "BUILD_PYTHON": sys.executable, **(env or {})}
    command = ["bash", str(repo / "scripts" / "release" / "build.sh"), version]
    if timeout is None:
        result = run(command, cwd=repo, env=environment)
        return result.returncode, result.stdout, result.stderr
    process = subprocess.Popen(  # noqa: S603 -- the command is built from fixed parts
        command,
        cwd=repo,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        pytest.fail(
            f"build.sh was still running after {timeout} s: it blocked on what it was reading"
        )
    return process.returncode, stdout, stderr


def reported(output: str) -> list[str]:
    """The lines a stub gate or the runner reported, in order."""
    return [line for line in output.splitlines() if line.startswith(("GATE ", "RAN "))]
