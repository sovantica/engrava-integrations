"""The metadata gate's wrapper, run as committed: the environment it creates, the checker it runs in
it, and the refusal it passes on.

build.sh's tests replace this wrapper with a stub, and the metadata gate's own tests call the
checker directly, so neither covers the handoff between them. These tests run the committed
scripts/release/container_twine_check.sh itself.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from typing import TYPE_CHECKING

import pytest

from tests.release._support import build_sdist, build_wheel, linux_only, run, script, write

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = linux_only

#: An interpreter that only pretends to create an environment and to install into it: `-m venv DIR`
#: makes DIR/bin/python a launcher that logs its use and runs the real interpreter, `-m pip ...` is
#: logged and does nothing, and anything else runs the real interpreter.
STAND_IN = f"""#!/usr/bin/env bash
case "$1 $2" in
  "-m venv")
    directory="${{@: -1}}"
    mkdir -p "$directory/bin"
    {{
      echo '#!/usr/bin/env bash'
      echo 'echo "venv-python $*" >> "$WRAPPER_LOG"'
      echo 'exec {sys.executable} "$@"'
    }} > "$directory/bin/python"
    chmod +x "$directory/bin/python"
    echo "venv $directory" >> "$WRAPPER_LOG"
    ;;
  "-m pip")
    echo "pip $*" >> "$WRAPPER_LOG"
    exit "${{PIP_STATUS:-0}}"
    ;;
  *)
    exec {sys.executable} "$@"
    ;;
esac
"""

#: A checker that records what it was given and refuses.
REFUSING_CHECKER = """import json, os, sys
open(os.environ["WRAPPER_LOG"], "a").write("checker " + json.dumps(sys.argv[1:]) + "\\n")
sys.exit(23)
"""

#: The same checker, accepting.
ACCEPTING_CHECKER = REFUSING_CHECKER.replace("sys.exit(23)", "sys.exit(0)")


def _scripts_directory(
    tmp_path: Path, *, requirements: str, checker: str = REFUSING_CHECKER
) -> Path:
    """A scripts directory: the committed wrapper, a requirements file and a refusing checker."""
    directory = tmp_path / "scripts-release"
    directory.mkdir()
    shutil.copy2(script("container_twine_check.sh"), directory / "container_twine_check.sh")
    write(directory / "requirements.txt", requirements)
    write(directory / "check_dist_metadata.py", checker)
    return directory


def _wrapper(scripts: Path, dist: Path | str, environment: dict[str, str]) -> tuple[int, str]:
    result = run(
        ["bash", scripts / "container_twine_check.sh", scripts, dist],
        env={**os.environ, **environment},
    )
    return result.returncode, result.stderr


def test_the_wrapper_runs_the_checker_in_its_own_environment_and_passes_its_refusal_on(
    tmp_path: Path,
) -> None:
    """The wrapper installs the pinned twine into a fresh environment and runs the checker there.

    Expected: with a stand-in interpreter and a checker that exits 23, the wrapper exits 23; it
    created one environment, installed `twine==7.0.0` into it, and ran the checker with that
    environment's interpreter, in that order, on the dist directory it was given and on nothing
    else.
    Source: the contract in scripts/release/container_twine_check.sh: create a fresh environment
    holding the pinned twine, then run check_dist_metadata.py with it over the directory given.
    """
    stand_in = write(tmp_path / "interpreter", STAND_IN)
    stand_in.chmod(0o755)
    scripts = _scripts_directory(tmp_path, requirements="twine==7.0.0\n")
    log = tmp_path / "wrapper.log"
    log.touch()
    status, _ = _wrapper(scripts, "dist", {"BUILD_PYTHON": str(stand_in), "WRAPPER_LOG": str(log)})
    entries = log.read_text(encoding="utf-8").splitlines()
    assert status == 23
    assert [entry.split()[0] for entry in entries] == ["venv", "pip", "venv-python", "checker"]
    assert entries[1].endswith("twine==7.0.0")
    assert entries[2].endswith("check_dist_metadata.py dist")
    assert json.loads(entries[3].removeprefix("checker ")) == ["dist"]


def test_the_wrapper_refuses_when_the_install_of_twine_fails(tmp_path: Path) -> None:
    """A checker that runs without the pinned twine has not checked with it.

    Expected: with the stand-in's pip failing with 3 and a checker that would accept, the wrapper
    exits 3 and the checker was never run.
    Source: the contract in scripts/release/container_twine_check.sh: the environment holds the
    pinned twine before the checker runs, and a failed install ends the wrapper.
    """
    stand_in = write(tmp_path / "interpreter", STAND_IN)
    stand_in.chmod(0o755)
    scripts = _scripts_directory(tmp_path, requirements="twine==7.0.0\n", checker=ACCEPTING_CHECKER)
    log = tmp_path / "wrapper.log"
    log.touch()
    environment = {"BUILD_PYTHON": str(stand_in), "WRAPPER_LOG": str(log), "PIP_STATUS": "3"}
    status, _ = _wrapper(scripts, "dist", environment)
    entries = log.read_text(encoding="utf-8").splitlines()
    assert status == 3
    assert [entry.split()[0] for entry in entries] == ["venv", "pip"]


def test_the_wrapper_refuses_without_an_exact_twine_pin(tmp_path: Path) -> None:
    """Without a pin there is nothing to install, so nothing is checked.

    Expected: with a requirements file that has no `twine==X.Y.Z` line, the wrapper exits 1 and says
    so, before creating an environment or running the checker.
    Source: the contract in scripts/release/container_twine_check.sh: the pin is read from
    requirements.txt and must be exact.
    """
    stand_in = write(tmp_path / "interpreter", STAND_IN)
    stand_in.chmod(0o755)
    scripts = _scripts_directory(tmp_path, requirements="build==1.6.1\n")
    log = tmp_path / "wrapper.log"
    log.touch()
    status, err = _wrapper(
        scripts, "dist", {"BUILD_PYTHON": str(stand_in), "WRAPPER_LOG": str(log)}
    )
    assert status == 1
    assert "has no exact 'twine==X.Y.Z' pin" in err
    assert log.read_text(encoding="utf-8") == ""


@pytest.mark.external
def test_the_wrapper_with_the_real_pinned_twine_refuses_an_archive_twine_rejects(
    tmp_path: Path,
) -> None:
    """The real twine, installed by the wrapper, rejects metadata it cannot render.

    Expected: with the repository's own scripts directory, the interpreter running this test, and a
    wheel whose METADATA lacks a version, the wrapper exits 1 and says the metadata check exited
    non-zero; with well-formed archives it exits 0.
    Source: the contract in scripts/release/container_twine_check.sh and
    scripts/release/check_dist_metadata.py: the pinned twine checks every archive, and a refusal is
    the wrapper's exit status.
    """
    scripts = script("container_twine_check.sh").parent
    environment = {"BUILD_PYTHON": sys.executable}
    good = tmp_path / "good"
    build_wheel(good, "engrava-integrations", "0.1.0", {"engrava_integrations/__init__.py": ""})
    build_sdist(good, "engrava-integrations", "0.1.0", {"README.md": "demo\n"})
    bad = tmp_path / "bad"
    build_wheel(
        bad,
        "engrava-integrations",
        "0.1.0",
        {"engrava_integrations/__init__.py": ""},
        metadata="Metadata-Version: 2.1\nName: engrava-integrations\n",
    )
    build_sdist(bad, "engrava-integrations", "0.1.0", {"README.md": "demo\n"})
    refused, err = _wrapper(scripts, bad, environment)
    accepted, accepted_err = _wrapper(scripts, good, environment)
    assert refused == 1
    assert "twine check exited" in err
    assert accepted == 0, accepted_err
