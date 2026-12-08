# The /tmp paths are the container's own temporary directory and mount-refusal inputs, and the token
# is a synthetic probe value; none is a host temporary file or a real credential.
# ruff: noqa: S108, S105
"""The container the release build and the publish check run their index-resolved code in: the flags
it is started with, and what a command inside it can and cannot see.
"""

from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING

import pytest

from tests.release._support import fake_docker, linux_only, run, script, write

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = linux_only

#: The image the scripts name: python:3.12-slim, resolved with `docker pull` and `docker inspect`
#: on 2026-11-03.
IMAGE = "python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30"
#: The only environment the container gets besides the image's own.
ENVIRONMENT_ALLOWLIST = [
    "HOME=/tmp/home",
    "LANG=C.UTF-8",
    "PIP_DISABLE_PIP_VERSION_CHECK=1",
    "PIP_NO_CACHE_DIR=1",
    "PIP_NO_INPUT=1",
]
#: Options that would give the container a host namespace, more privilege or the caller's
#: environment, or reach the host's network or devices.
FORBIDDEN_OPTIONS = (
    "--pid",
    "--net",
    "--userns",
    "--uts",
    "--privileged",
    "--env-file",
    "--cap-add",
    "--device",
    "--volumes-from",
    "--publish",
    "-p",
)


def _start(
    tmp_path: Path,
    arguments: list[str],
    *,
    status: int = 0,
    caller_env: dict[str, str] | None = None,
) -> tuple[int, str, list[list[str]]]:
    """Run in_container.sh with a fake docker first on PATH; return its status, stderr and calls."""
    log = tmp_path / "docker.log"
    log.touch()
    shims = tmp_path / "shims"
    fake_docker(shims, log, status=status)
    environment = {
        **os.environ,
        "PATH": f"{shims}{os.pathsep}{os.environ['PATH']}",
        **(caller_env or {}),
    }
    result = run(["bash", script("in_container.sh"), *arguments], env=environment)
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    return result.returncode, result.stderr, calls


def _call(tmp_path: Path) -> tuple[list[str], Path, Path]:
    """Start a container with a read-only and a read-write mount; return its docker arguments."""
    source = tmp_path / "source"
    out = tmp_path / "out"
    source.mkdir()
    out.mkdir()
    status, err, calls = _start(
        tmp_path,
        ["--ro", str(source), "--rw", str(out), "--", "bash", "inner.sh", "0.1.0"],
        caller_env={"GITHUB_TOKEN": "synthetic-token", "GH_TOKEN": "synthetic-token"},
    )
    assert status == 0, err
    assert len(calls) == 1
    return calls[0], source, out


def test_the_container_is_started_with_exactly_the_documented_invocation(tmp_path: Path) -> None:
    """One docker run, of the pinned image, with the isolation flags and nothing else.

    Expected: the arguments of the one docker call are, whole and in order: run --rm, the default
    bridge network and a private IPC namespace, every capability dropped and no new privileges, the
    invoking user, a temporary /tmp, the five allowlisted environment variables, the read-only mount
    of the source and the read-write mount of the output at their own paths, the image by digest
    and the command.
    Source: the container boundary of scripts/release/in_container.sh: the only place that names
    the image and the flags, so that code from the package index never runs in the release run's
    process tree.
    """
    arguments, source, out = _call(tmp_path)
    assert arguments == [
        "run",
        "--rm",
        "--network", "bridge",
        "--ipc", "private",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=8g",
        "--workdir", "/tmp",
        *[part for entry in ENVIRONMENT_ALLOWLIST for part in ("--env", entry)],
        "--mount", f"type=bind,source={source},target={source},readonly",
        "--mount", f"type=bind,source={out},target={out}",
        IMAGE,
        "bash", "inner.sh", "0.1.0",
    ]  # fmt: skip


def test_the_image_is_pinned_by_digest(tmp_path: Path) -> None:
    """A tag can move; a digest cannot.

    Expected: the image argument names python:3.12-slim and ends in @sha256: and 64 hexadecimal
    digits.
    Source: the container boundary of scripts/release/in_container.sh: the image is pinned by
    digest, resolved at implementation.
    """
    arguments, _, _ = _call(tmp_path)
    images = [argument for argument in arguments if argument.startswith("python:")]
    assert len(images) == 1
    assert re.fullmatch(r"python:3\.12-slim@sha256:[0-9a-f]{64}", images[0])


def test_the_container_shares_no_host_namespace_and_takes_no_extra_privilege(
    tmp_path: Path,
) -> None:
    """No host PID, IPC, network or user namespace, and no option that widens the container.

    Expected: none of --pid, --net, --userns, --uts, --privileged, --cap-add, --device,
    --volumes-from, --env-file or a published port is among the arguments, and no argument is the
    value host; the network is the default bridge, the IPC namespace is private, every capability is
    dropped, and no new privilege may be gained.
    Source: the container boundary of scripts/release/in_container.sh: no host PID, IPC or network
    namespace, --cap-drop ALL, --security-opt no-new-privileges.
    """
    arguments, _, _ = _call(tmp_path)
    assert [flag for flag in FORBIDDEN_OPTIONS if flag in arguments] == []
    assert [
        argument for argument in arguments if argument == "host" or argument.endswith("=host")
    ] == []
    assert arguments[arguments.index("--network") + 1] == "bridge"
    assert arguments[arguments.index("--ipc") + 1] == "private"
    assert arguments[arguments.index("--cap-drop") + 1] == "ALL"
    assert arguments[arguments.index("--security-opt") + 1] == "no-new-privileges"


def test_the_container_gets_an_explicit_environment_that_names_no_credential(
    tmp_path: Path,
) -> None:
    """The caller's credentials are not forwarded, by name or by file.

    Expected: with GITHUB_TOKEN and GH_TOKEN set in the caller's environment, every --env argument
    is a NAME=VALUE pair of the allowlist, none names a token, secret, key or password, and
    there is no --env-file; a bare `--env NAME`, which would forward the caller's value, is absent.
    Source: the container boundary of scripts/release/in_container.sh: no environment beyond an
    explicit allowlist that names no credential, and no --env-file.
    """
    arguments, _, _ = _call(tmp_path)
    environment = [
        arguments[index + 1] for index, value in enumerate(arguments) if value in ("--env", "-e")
    ]
    assert environment == ENVIRONMENT_ALLOWLIST
    assert all("=" in entry for entry in environment)
    assert [
        entry
        for entry in environment
        if re.search(r"TOKEN|SECRET|KEY|PASSWORD", entry, re.IGNORECASE)
    ] == []
    assert "--env-file" not in arguments


def test_only_the_mount_named_read_write_is_writable(tmp_path: Path) -> None:
    """The extracted source and the scanner are read-only; the output directory is the one way out.

    Expected: with one --ro and one --rw path, the --ro path is a bind mount marked readonly, the
    --rw path is a bind mount without it, and there is no other mount.
    Source: the container boundary of scripts/release/in_container.sh: the extracted source and the
    scanner binary mounted read-only, and one output directory mounted for dist/ and
    build-tools.txt.
    """
    arguments, source, out = _call(tmp_path)
    mounts = [arguments[index + 1] for index, value in enumerate(arguments) if value == "--mount"]
    assert mounts == [
        f"type=bind,source={source},target={source},readonly",
        f"type=bind,source={out},target={out}",
    ]
    assert [value for value in arguments if value.startswith(("-v", "--volume"))] == []


def test_the_command_exit_status_is_the_container_exit_status(tmp_path: Path) -> None:
    """A refusal inside the container ends the caller with the same status.

    Expected: with docker exiting 23, in_container.sh exits 23.
    Source: the container boundary of scripts/release/in_container.sh: the exit status is the
    command's, so a gate that refuses inside the container stops the build.
    """
    status, _, calls = _start(tmp_path, ["--", "true"], status=23)
    assert status == 23
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--ro", "relative/path", "--", "true"], "is not an absolute path"),
        (["--rw", "/no/such/path/anywhere", "--", "true"], "does not exist"),
        (["--ro", "/tmp,x", "--", "true"], "comma"),
        (["--ro", "/tmp"], "no command after --"),
        (["--ro"], "needs a path"),
        (["--env", "A=B", "--", "true"], "unknown option '--env'"),
        (["--"], "no command after --"),
    ],
    ids=[
        "relative",
        "missing",
        "comma",
        "no command",
        "no path",
        "an env option",
        "bare separator",
    ],
)
def test_a_malformed_call_is_refused_before_docker_is_started(
    tmp_path: Path, arguments: list[str], message: str
) -> None:
    """The runner takes mounts and a command and nothing else, so no option widens the container.

    Expected: a relative mount path, a missing one, one with a comma, a call with no command, an
    option without its path and an unknown option such as --env each exit 1 with the reason named,
    and docker is not called.
    Source: the usage of scripts/release/in_container.sh: [--ro PATH]... [--rw PATH]... -- COMMAND.
    """
    status, err, calls = _start(tmp_path, arguments)
    assert status == 1
    assert message in err
    assert calls == []


# -- the real container ----------------------------------------------------------------------


@pytest.mark.external
def test_a_credential_in_the_callers_environment_or_ancestors_is_invisible_in_the_container(
    tmp_path: Path,
) -> None:
    """The token cannot be read from inside, from the environment or from any process.

    Expected: with a synthetic token in the environment of the caller and of a parent process, a
    command run through in_container.sh finds it in no `/proc/*/environ` it can read, in none of its
    own environment variables and in no file of the mounted directories; the same search run
    outside the container finds it in the parent's environment.
    Source: the container boundary of scripts/release/in_container.sh: the process table and the
    environment inside are the container's own, so an ancestor's /proc/<pid>/environ is out of
    reach.
    """
    token = "ghs_syntheticTokenForTheProbe0123456789"
    mounted = tmp_path / "mounted"
    write(mounted / "note.txt", "nothing here\n")
    probe = write(
        tmp_path / "probe.py",
        "import glob, os, sys\n"
        "token = sys.argv[1].encode()\n"
        "hits = []\n"
        "for path in glob.glob('/proc/[0-9]*/environ'):\n"
        "    try:\n"
        "        if token in open(path, 'rb').read():\n"
        "            hits.append(path)\n"
        "    except OSError:\n"
        "        pass\n"
        "hits += ['env:' + k for k, v in os.environ.items() if token.decode() in v]\n"
        "for directory in sys.argv[2:]:\n"
        "    for folder, _, names in os.walk(directory):\n"
        "        for name in names:\n"
        "            if token in open(os.path.join(folder, name), 'rb').read():\n"
        "                hits.append(os.path.join(folder, name))\n"
        "print(len(glob.glob('/proc/[0-9]*/environ')), 'processes;', hits)\n",
    )
    environment = {**os.environ, "GITHUB_TOKEN": token}
    inside = run(
        ["bash", script("in_container.sh"), "--ro", str(tmp_path), "--",
         "python3", str(probe), token, str(tmp_path)],
        env=environment,
    )  # fmt: skip
    assert inside.returncode == 0, inside.stderr
    assert inside.stdout.strip().endswith("[]"), inside.stdout
    parent = run(["bash", "-c", f"python3 {probe} {token} {mounted}"], env=environment)
    assert "environ" in parent.stdout or "env:" in parent.stdout, parent.stdout
