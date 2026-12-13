"""The package imports, and its version, Python and licence declarations stay in step."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

import engrava_integrations

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
CI_WORKFLOW = PYPROJECT.parent / ".github" / "workflows" / "ci.yml"
LICENCE = PYPROJECT.parent / "LICENSE"

#: The MIT licence's permission notice, condition and disclaimer, word for word as the SPDX licence
#: list gives them; they follow its heading and copyright line.
MIT_NOTICE = """\
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


def test_version_matches_pyproject() -> None:
    """`__version__` and the packaging metadata must not drift apart.

    Two files declare the version. This test does not reduce that to one; it
    makes the pair loud when a release bumps one and forgets the other.
    """
    declared = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["version"]
    assert engrava_integrations.__version__ == declared


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", engrava_integrations.__version__)


@pytest.mark.integration
def test_the_licence_is_an_spdx_expression_with_the_licence_file_listed() -> None:
    """The licence is declared in the form the build backend keeps supporting.

    The pinned setuptools deprecates a `license` table and licence classifiers, and a published
    version's metadata cannot change. So the licence is the SPDX expression `MIT`, the file is
    listed in `license-files`, no classifier names a licence, and the file holds the MIT text.

    Expected: `project.license` is the string `MIT`, `project.license-files` is `["LICENSE"]`,
    no classifier starts with `License ::`, and LICENSE is the line `MIT License`, a blank line,
    `Copyright (c) <year or years> Sovantica`, and then the MIT notice word for word, its line
    breaks aside.
    Source: PEP 639, which setuptools implements from 77.0: the expression becomes the
    `License-Expression` field and each listed file a `License-File` field.
    """
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert [entry for entry in project["classifiers"] if entry.startswith("License ::")] == []
    lines = LICENCE.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 3, lines
    heading, blank, copyright_line, *notice = lines
    assert [heading, blank] == ["MIT License", ""]
    assert re.fullmatch(r"Copyright \(c\) \d{4}(?:-\d{4})? Sovantica", copyright_line)
    assert " ".join(" ".join(notice).split()) == " ".join(MIT_NOTICE.split())


def test_classifiers_name_exactly_the_pythons_every_ci_matrix_runs() -> None:
    """The published Python classifiers and the CI test matrices name the same versions.

    A published version's classifiers cannot change. A Python the matrices run and
    the classifiers omit stays undeclared for that release; one the classifiers name
    and the matrices drop is a promise nothing checks. The workflow is parsed as YAML,
    and each matrix job's axis is the one its `setup-python` step reads, so neither a
    list's style nor an axis's name can hide a matrix. A job outside a matrix pins one
    Python on purpose and is not compared.

    Expected: every matrix job has exactly one `actions/setup-python` step, its owner and
    name in any case, unconditional, whose `python-version` is exactly
    `${{ matrix.<axis> }}`; the axis is a list of strings naming exactly the
    `Programming Language :: Python :: X.Y` classifiers; no `include` or `exclude` entry
    names the axis; and at least one such job exists.
    Source: the package metadata in pyproject.toml and the CI workflow's test matrices.
    """
    classifiers = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["classifiers"]
    declared = {
        match.group(1)
        for classifier in classifiers
        if (match := re.fullmatch(r"Programming Language :: Python :: (\d+\.\d+)", classifier))
    }
    jobs = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    tested = []
    adjustments = []
    for job in jobs.values():
        if "matrix" not in job.get("strategy", {}):
            continue
        matrix = job["strategy"]["matrix"]
        setups = [
            step
            for step in job["steps"]
            if step.get("uses", "").partition("@")[0].casefold() == "actions/setup-python"
        ]
        assert len(setups) == 1
        assert "if" not in setups[0]
        reference = re.fullmatch(
            r"\$\{\{ matrix\.([\w-]+) \}\}", setups[0]["with"]["python-version"]
        )
        assert reference is not None
        axis = reference.group(1)
        versions = matrix[axis]
        assert isinstance(versions, list)
        assert all(isinstance(version, str) for version in versions)
        tested.append(set(versions))
        adjustments += [
            entry
            for key in ("include", "exclude")
            for entry in matrix.get(key, [])
            if axis in entry
        ]
    assert adjustments == []
    assert tested
    assert tested == [declared] * len(tested)
