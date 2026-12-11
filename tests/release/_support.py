"""Helpers shared by the release-mechanism tests.

The tests run the release scripts as subprocesses, the way the workflow and the release
tooling do, against the tree named by :func:`tree`. That is this checkout; a test run can
point it at a copy to prove a test notices when a script changes.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import http.server
import importlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import traceback
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The tree the scripts, workflows and release files are read from.
TREE: Path = REPO_ROOT

linux_only = pytest.mark.skipif(
    sys.platform != "linux",
    reason="the release scripts run on the Linux release runner only",
)


def tree() -> Path:
    """Return the tree under test."""
    return TREE


def script(name: str, root: Path | None = None) -> Path:
    """Return the path of a release script in ``root``, which defaults to the tree under test."""
    return (root if root is not None else tree()) / "scripts" / "release" / name


def run(
    command: Sequence[str | Path],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command to completion and return its result without raising on failure.

    Output is decoded as UTF-8 text on every platform, whatever the locale, and leniently: a
    byte that is not UTF-8 becomes U+FFFD rather than raising, so a failing command shows its own
    message instead of a decoding error.
    """
    return subprocess.run(  # noqa: S603 -- the tests build every command from fixed parts
        [str(part) for part in command],
        cwd=cwd,
        env=None if env is None else dict(env),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )


def run_script(
    name: str,
    *arguments: str | Path,
    root: Path | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a release script of ``root`` (default: the tree under test) with the test interpreter.

    A script finds the repository it acts on from its own location, so a test that builds a
    workspace runs the workspace's copy of the script.
    """
    return run([sys.executable, script(name, root), *arguments], cwd=cwd, env=env)


_LOADED: dict[Path, Any] = {}


def _load_script(path: Path) -> Any:  # noqa: ANN401 -- a module loaded from a path has no static type
    """Load a release script as a module once per path; its sibling import is found beside it."""
    module = _LOADED.get(path)
    if module is None:
        spec = importlib.util.spec_from_file_location(f"_release_script_{len(_LOADED)}", path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclasses look their module up by name
        sys.path.insert(0, str(path.parent))
        sys.modules.pop("_release_target", None)
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.remove(str(path.parent))
            sys.modules.pop("_release_target", None)
        _LOADED[path] = module
    return module


def call_script(
    name: str, arguments: Sequence[str | Path], *, env: Mapping[str, str] | None = None
) -> tuple[int, str, str]:
    """Run a release script's ``main`` in this process; return its exit status, stdout and stderr.

    This is what running the script would report: ``SystemExit`` gives the status, and an exception
    that escapes ``main`` prints its traceback to standard error with status 1. A ``PYTHONPATH`` in
    ``env`` is put in front of ``sys.path`` for the call, which is how the script finds the
    distributions a test installs.
    """
    module = _load_script(script(name))
    out, err = io.StringIO(), io.StringIO()
    extra = [entry for entry in (env or {}).get("PYTHONPATH", "").split(os.pathsep) if entry]
    saved = list(sys.path)
    sys.path[:0] = extra
    importlib.invalidate_caches()
    status = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                status = module.main([str(argument) for argument in arguments])
            except SystemExit as stop:
                status = stop.code if isinstance(stop.code, int) else 1
            except Exception:  # noqa: BLE001 -- an uncaught exception ends a script with status 1
                traceback.print_exc()
                status = 1
    finally:
        sys.path[:] = saved
        importlib.invalidate_caches()
    return status, out.getvalue(), err.getvalue()


def git(repo: Path, *arguments: str) -> str:
    """Run git in ``repo`` and return its standard output; a failure fails the test."""
    result = run(["git", "-C", repo, *arguments])
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def init_repo(path: Path) -> Path:
    """Create an empty repository with a committer identity and a ``main`` branch."""
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "user.name", "Test")
    git(path, "config", "user.email", "test@example.invalid")
    git(path, "config", "commit.gpgsign", "false")
    git(path, "config", "tag.gpgsign", "false")
    return path


def commit_all(repo: Path, message: str) -> str:
    """Stage everything, commit it and return the new commit's sha."""
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def copy_scripts(destination: Path) -> None:
    """Copy the release scripts of the tree under test into ``destination/scripts``."""
    shutil.copytree(
        tree() / "scripts",
        destination / "scripts",
        ignore=shutil.ignore_patterns("__pycache__"),
    )


def write(path: Path, text: str) -> Path:
    """Write a text file, creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# -- archives ------------------------------------------------------------------------------


def _record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(data)}"


def build_wheel(
    directory: Path,
    name: str,
    version: str,
    files: Mapping[str, str],
    *,
    requires: Sequence[str] = (),
    extras: Sequence[str] = (),
    metadata: str | None = None,
) -> Path:
    """Write a minimal valid pure-Python wheel and return its path.

    ``metadata`` replaces the generated ``METADATA`` text, for wheels meant to be malformed.
    """
    module = name.replace("-", "_")
    info = f"{module}-{version}.dist-info"
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {name}",
        f"Version: {version}",
        "Summary: a test wheel",
    ]
    lines += [f"Provides-Extra: {extra}" for extra in extras]
    lines += [f"Requires-Dist: {requirement}" for requirement in requires]
    contents = {path: text.encode() for path, text in files.items()}
    contents[f"{info}/METADATA"] = (
        metadata if metadata is not None else "\n".join(lines) + "\n"
    ).encode()
    contents[f"{info}/WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    record = [_record_line(path, data) for path, data in contents.items()]
    record.append(f"{info}/RECORD,,")
    contents[f"{info}/RECORD"] = ("\n".join(record) + "\n").encode()
    directory.mkdir(parents=True, exist_ok=True)
    wheel = directory / f"{module}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path, data in contents.items():
            archive.writestr(path, data)
    return wheel


def build_sdist(
    directory: Path,
    name: str,
    version: str,
    files: Mapping[str, str],
    *,
    pkg_info: str | None = None,
) -> Path:
    """Write a minimal sdist and return its path."""
    module = name.replace("-", "_")
    root = f"{module}-{version}"
    info = (
        pkg_info
        if pkg_info is not None
        else (f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\nSummary: a test sdist\n")
    )
    members = {f"{root}/PKG-INFO": info, **{f"{root}/{path}": text for path, text in files.items()}}
    directory.mkdir(parents=True, exist_ok=True)
    sdist = directory / f"{root}.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        for path, text in members.items():
            data = text.encode()
            member = tarfile.TarInfo(path)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return sdist


def sha256_of(path: Path) -> str:
    """Return the sha256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_for(artefact: Path) -> str:
    """Return the ``SHA256SUMS`` text for the files in ``artefact/dist``."""
    return "".join(
        f"{sha256_of(path)}  dist/{path.name}\n" for path in sorted((artefact / "dist").iterdir())
    )


# -- the container runner ------------------------------------------------------------------

#: A stand-in for scripts/release/in_container.sh that runs the command on the host: it reports its
#: own call on standard output, skips the mount options, and replaces itself with the command. It
#: lets a test run the build's real scripts and its stubbed gates without Docker.
HOST_RUNNER = """#!/usr/bin/env bash
echo "RAN in_container.sh $*"
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done
shift
exec "$@"
"""


#: The same runner, refusing the gates container: it reports the call and exits 23 instead of
#: running container_gates.sh.
REFUSING_GATES_RUNNER = HOST_RUNNER.replace(
    'echo "RAN in_container.sh $*"\n',
    'echo "RAN in_container.sh $*"\ncase "$*" in *container_gates.sh*) exit 23 ;; esac\n',
)


def install_host_runner(repo: Path, *, refuse_gates: bool = False) -> None:
    """Replace the repository's in_container.sh with the host runner."""
    runner = repo / "scripts" / "release" / "in_container.sh"
    runner.write_text(REFUSING_GATES_RUNNER if refuse_gates else HOST_RUNNER, encoding="utf-8")
    runner.chmod(0o755)


def fake_docker(directory: Path, log: Path, *, status: int = 0) -> Path:
    """Write an executable ``docker`` into ``directory`` that records its arguments and exits.

    The arguments are appended to ``log`` as one JSON list per call; the exit status is ``status``.
    Put ``directory`` first on ``PATH`` and in_container.sh starts it instead of the engine.
    """
    directory.mkdir(parents=True, exist_ok=True)
    shim = directory / "docker"
    shim.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"open({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"sys.exit({status})\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    return shim


# -- a local HTTP server -------------------------------------------------------------------


@contextlib.contextmanager
def fake_server(routes: Mapping[str, tuple[int, bytes]]) -> Iterator[str]:
    """Serve ``routes`` (path to status and body) on localhost and yield the base URL.

    A path with no route answers 404.
    """

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, body = routes.get(self.path.split("?", 1)[0], (404, b"{}"))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ANN401 -- http.server's signature
            """Keep the test output quiet."""

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def as_json(document: object) -> bytes:
    """Encode a JSON document."""
    return json.dumps(document).encode()


# -- workflows -----------------------------------------------------------------------------


def load_workflow(name: str) -> dict[str, Any]:
    """Parse a workflow of the tree under test."""
    text = (tree() / ".github" / "workflows" / name).read_text(encoding="utf-8")
    document = yaml.safe_load(text)
    assert isinstance(document, dict)
    return document


def triggers(workflow: Mapping[str, Any]) -> dict[str, Any]:
    """Return a workflow's ``on`` block; YAML 1.1 reads the bare key ``on`` as ``True``."""
    keyed: dict[Any, Any] = dict(workflow)
    block = keyed["on"] if "on" in keyed else keyed[True]
    assert isinstance(block, dict)
    return block


# -- running a workflow step's shell block ------------------------------------------------

#: How the runner executes a step declared ``shell: bash``: the block is saved to a file, {0}.
BASH_TEMPLATE = ("bash", "--noprofile", "--norc", "-eo", "pipefail")

_COMMAND = re.compile(r"^[ \t]*(?:python|bash)[ \t]+(?P<path>[\w./-]+\.(?:py|sh))\b", re.MULTILINE)


def invoked_scripts(block: str) -> list[str]:
    """Return the paths of the scripts a shell block runs as commands, in order."""
    return [match["path"] for match in _COMMAND.finditer(block)]


def stub_scripts(root: Path, paths: Sequence[str], refuse: str | None, log: Path) -> None:
    """Replace each script of ``paths`` under ``root`` with a stub that logs its call.

    The stub for ``refuse`` exits 23; every other stub exits 0.
    """
    for path in paths:
        code = 0 if path != refuse else 23
        if path.endswith(".sh"):
            body = f'echo {path} "$*" >> {str(log)!r}\nexit {code}\n'
        else:
            body = (
                "import sys\n"
                f"open({str(log)!r}, 'a').write({path!r} + ' ' + ' '.join(sys.argv[1:]) + '\\n')\n"
                f"sys.exit({code})\n"
            )
        stub = root / path
        write(stub, body)
        stub.chmod(0o755)


def shell_environment(root: Path, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """An environment with ``python`` on PATH, as the runner has, and the variables a step reads."""
    bin_dir = root.parent / "shim-bin"
    bin_dir.mkdir(exist_ok=True)
    shim = bin_dir / "python"
    if not shim.exists():
        shim.symlink_to(sys.executable)
    return {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "RUNNER_TEMP": str(root.parent),
        "GITHUB_REPOSITORY": "sovantica/engrava-integrations",
        "VERSION": "0.1.0",
        **(extra or {}),
    }


def run_block(
    block: str, root: Path, env: Mapping[str, str], template: Sequence[str] = BASH_TEMPLATE
) -> subprocess.CompletedProcess[str]:
    """Run a step's shell block the way the runner does: saved to a file, run by ``template``."""
    saved = write(root.parent / "step.sh", block)
    return run([*template, saved], cwd=root, env=env)
