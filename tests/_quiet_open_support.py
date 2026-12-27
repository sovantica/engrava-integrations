"""Run a store open in a separate Python process, as a user's first run meets it."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

#: The ``src`` directory of the tree this test file belongs to: the child imports the package
#: from here, never from whatever an editable install points at.
SRC = Path(__file__).resolve().parents[1] / "src"

_PROGRAM = textwrap.dedent(
    """
    import engrava_integrations
    print(engrava_integrations.__file__)
    {body}
    """
)


def child_env() -> dict[str, str]:
    """Return the environment of a child that imports the tree under test with default settings.

    ``PYTHONPATH`` is this tree's ``src``; the variables that change warning or logging behaviour
    are removed, so what the child prints is what a user sees.
    """
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONWARNINGS", "PYTHONDEVMODE", "PYTHONPATH", "PYTHONVERBOSE"}
    }
    env["PYTHONPATH"] = str(SRC)
    return env


def run_quiet_open(tmp_path: Path, body: str) -> subprocess.CompletedProcess[str]:
    """Run ``body`` in a fresh interpreter with default logging and warnings, in ``tmp_path``.

    ``body`` opens a store from ``engrava.yaml`` (no embedding provider) and closes it. The
    child starts with no ``-W`` option and none of the environment variables that change
    warning or logging behaviour, so what it prints is what a user sees on a first run.
    """
    (tmp_path / "engrava.yaml").write_text(
        "database:\n  path: ./memory.db\n",
        encoding="utf-8",
    )
    env = child_env()
    return subprocess.run(  # noqa: S603 - fixed interpreter, fixed program text
        [sys.executable, "-c", _PROGRAM.format(body=textwrap.dedent(body))],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def assert_quiet(result: subprocess.CompletedProcess[str]) -> None:
    """Fail unless the child imported this tree, exited 0 and wrote nothing to standard error."""
    assert result.returncode == 0, result.stderr
    imported_from = result.stdout.splitlines()[0]
    assert Path(imported_from).resolve().is_relative_to(SRC), imported_from
    assert result.stderr == "", result.stderr
