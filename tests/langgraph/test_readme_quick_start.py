"""The README's quick start runs as written and prints what the README says it prints."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests._quiet_open_support import SRC, child_env

pytestmark = pytest.mark.integration

README = Path(__file__).resolve().parents[2] / "README.md"

_FENCE = re.compile(r"^```(?P<lang>\w*)\n(?P<body>.*?)^```$", re.DOTALL | re.MULTILINE)


def _block_after(readme: str, marker: str, lang: str) -> str:
    """Return the body of the first ``lang`` fenced block that follows ``marker``."""
    start = readme.index(marker)
    for match in _FENCE.finditer(readme, start):
        if match.group("lang") == lang:
            return match.group("body")
    msg = f"no {lang} block after {marker!r}"
    raise AssertionError(msg)


def quick_start_problems(readme: str, workdir: Path) -> list[str]:
    """Run the quick start's two files in ``workdir`` and return what differs from the README.

    The files are the blocks the README introduces with "Save this as ``engrava.yaml``" and
    "Save this as ``demo.py``"; the expected output is the ``text`` block that follows the code.
    The child process has default logging and warnings, and must leave standard error empty.
    """
    config = _block_after(readme, "Save this as `engrava.yaml`", "yaml")
    demo = _block_after(readme, "Save this as `demo.py`", "python")
    expected = _block_after(readme[readme.index("Save this as `demo.py`") :], "```python", "text")
    (workdir / "engrava.yaml").write_text(config, encoding="utf-8")
    (workdir / "demo.py").write_text(demo, encoding="utf-8")
    env = child_env()
    where = subprocess.run(
        [sys.executable, "-c", "import engrava_integrations; print(engrava_integrations.__file__)"],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if not Path(where.stdout.strip()).resolve().is_relative_to(SRC):
        return [f"the child imported {where.stdout.strip()!r}, not the tree under test"]
    run = subprocess.run(
        [sys.executable, "demo.py"],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    problems = []
    if run.returncode != 0:
        problems.append(f"demo.py exited with {run.returncode}")
    if run.stdout != expected:
        problems.append(f"standard output {run.stdout!r} differs from the README's {expected!r}")
    if run.stderr != "":
        problems.append(f"standard error is not empty: {run.stderr!r}")
    return problems


def test_the_readme_quick_start_prints_its_output_and_nothing_on_standard_error(
    tmp_path: Path,
) -> None:
    """Expected: the quick start's ``engrava.yaml`` and ``demo.py``, taken from the README and run
    in an empty directory with default logging and warnings, print exactly the README's output
    block and write nothing to standard error.

    Source: the README promises a quick start whose terminal output is clean.
    """
    assert quick_start_problems(README.read_text(encoding="utf-8"), tmp_path) == []


def test_an_altered_output_line_or_a_line_on_standard_error_is_reported(tmp_path: Path) -> None:
    """Counter-states: the same run, on a README whose output line is altered, and on one whose
    demo also writes to standard error; each is reported and the unaltered README is not.
    """
    readme = README.read_text(encoding="utf-8")
    altered = readme.replace(
        "Releases ship on Tuesdays.\nMaria", "Releases ship on Mondays.\nMaria", 1
    )
    assert altered != readme
    (tmp_path / "altered").mkdir()
    assert quick_start_problems(altered, tmp_path / "altered")

    noisy = readme.replace(
        "from engrava_integrations.langgraph import EngravaStore\n",
        "import sys\n\nfrom engrava_integrations.langgraph import EngravaStore\n\n"
        "print('x', file=sys.stderr)\n",
        1,
    )
    assert noisy != readme
    (tmp_path / "noisy").mkdir()
    problems = quick_start_problems(noisy, tmp_path / "noisy")
    assert any("standard error is not empty" in p for p in problems), problems
