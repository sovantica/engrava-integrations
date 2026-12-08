"""The content gate with the real, pinned scanner: what the built-in rules find, and that nothing
from the caller's directory or environment can hide a finding.

The scanner is downloaded by the repository's own installer, which checks it against its pinned
checksum, so these tests are `external`; they run in the release-tooling CI job. The gate's
invocation, with a stand-in scanner, is in test_dist_gates.py.
"""

from __future__ import annotations

import os
import subprocess
import zipfile
from typing import TYPE_CHECKING

import pytest

from tests.release._support import (
    build_sdist,
    build_wheel,
    linux_only,
    run,
    run_script,
    script,
    write,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [linux_only, pytest.mark.external]

#: A synthetic GitHub personal access token that the scanner's built-in rule recognises. It is built
#: from two parts so that the repository's own secret scan does not read it in this file.
SEED = "ghp_" + "JrrXtHJhnR9hpproRBa8nYW7NCFYuuJDlSSx"
WHEEL = "engrava_integrations-0.1.0-py3-none-any.whl"
SEEDED_MEMBER = "engrava_integrations/__init__.py"


@pytest.fixture(scope="session")
def scanner(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The pinned scanner, installed by the repository's installer into a directory of its own."""
    directory = tmp_path_factory.mktemp("scanner")
    result = run(["bash", script("install_gitleaks.sh"), directory])
    assert result.returncode == 0, result.stderr
    return directory / "gitleaks"


def _dist(directory: Path, *, seeded: bool) -> Path:
    """A dist/ whose wheel holds the seeded token in its first line when ``seeded``."""
    body = f'TOKEN = "{SEED}"\n' if seeded else "VALUE = 1\n"
    build_wheel(directory, "engrava-integrations", "0.1.0", {SEEDED_MEMBER: body})
    build_sdist(directory, "engrava-integrations", "0.1.0", {"README.md": "demo\n"})
    return directory


def _gate(
    dist: Path, scanner: Path, *, cwd: Path | None = None, env: dict[str, str] | None = None
) -> tuple[int, str]:
    result = run_script(
        "check_dist_content.py",
        dist,
        "--scanner",
        scanner,
        cwd=cwd,
        env={**os.environ, **(env or {})},
    )
    return result.returncode, result.stderr


def test_a_clean_dist_passes_the_real_scanner(tmp_path: Path, scanner: Path) -> None:
    """The built-in rules find nothing in an ordinary package.

    Expected: with no secret in either archive, the gate exits 0.
    Source: the gate's contract in scripts/release/check_dist_content.py: exit 0 when the scanner
    reports nothing in either archive.
    """
    status, err = _gate(_dist(tmp_path / "dist", seeded=False), scanner)
    assert status == 0, err


def test_the_real_scanner_refuses_a_seeded_secret_in_the_wheel(
    tmp_path: Path, scanner: Path
) -> None:
    """A token in a shipped member is found by the built-in rules.

    Expected: with a GitHub token in the wheel's `__init__.py`, the gate exits 1 and says the
    scanner exited 1.
    Source: the gate's contract in scripts/release/check_dist_content.py: exit 1 when the scanner
    reports a finding in either archive.
    """
    status, err = _gate(_dist(tmp_path / "dist", seeded=True), scanner)
    assert status == 1
    assert "the scanner exited 1" in err


def test_the_hostile_inputs_do_hide_the_secret_from_a_scanner_run_the_ordinary_way(
    tmp_path: Path, scanner: Path
) -> None:
    """The ignore file and the configuration variable are potent: this is what the gate defends.

    Expected: with the wheel unpacked, the same seeded token is reported when the scanner is run in
    the unpacked directory; it is not reported when a `.gitleaksignore` naming its fingerprint lies
    in the working directory, and not when GITLEAKS_CONFIG names a configuration that allows
    everything.
    Source: gitleaks' documented behaviour: a `.gitleaksignore` in the working directory suppresses
    the findings it fingerprints, and GITLEAKS_CONFIG replaces the rules.
    """
    dist = _dist(tmp_path / "dist", seeded=True)
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(dist / WHEEL) as wheel:
        wheel.extractall(unpacked / WHEEL)
    command = [str(scanner), "dir", ".", "--redact", "--no-banner", "--exit-code", "1"]

    def scan(env: dict[str, str] | None = None) -> int:
        return subprocess.run(  # noqa: S603 -- the pinned scanner with fixed arguments
            command,
            cwd=unpacked,
            env={**os.environ, **(env or {})},
            check=False,
            capture_output=True,
        ).returncode

    assert scan() == 1
    write(unpacked / ".gitleaksignore", f"{WHEEL}/{SEEDED_MEMBER}:github-pat:1\n")
    assert scan() == 0
    (unpacked / ".gitleaksignore").unlink()
    allow_everything = write(tmp_path / "allow.toml", "[allowlist]\nregexes = ['.*']\n")
    assert scan({"GITLEAKS_CONFIG": str(allow_everything)}) == 0


def test_a_hostile_ignore_file_and_configuration_variable_do_not_hide_the_secret(
    tmp_path: Path, scanner: Path
) -> None:
    """Nothing in the caller's directory or environment changes what the gate reports.

    Expected: with a `.gitleaksignore` that fingerprints the seeded token and a `.gitleaks.toml` in
    the caller's working directory, and a GITLEAKS_CONFIG naming a configuration that allows
    everything, the gate started from that directory still exits 1 on the seeded wheel.
    Source: the gate's contract in scripts/release/check_dist_content.py: built-in rules only, so no
    ignore file, configuration file or GITLEAKS_* variable of the caller changes the result.
    """
    dist = _dist(tmp_path / "dist", seeded=True)
    callers = tmp_path / "callers-directory"
    write(callers / ".gitleaksignore", f"{WHEEL}/{SEEDED_MEMBER}:github-pat:1\n")
    write(callers / ".gitleaks.toml", "[allowlist]\nregexes = ['.*']\n")
    allow_everything = write(tmp_path / "allow.toml", "[allowlist]\nregexes = ['.*']\n")
    status, err = _gate(dist, scanner, cwd=callers, env={"GITLEAKS_CONFIG": str(allow_everything)})
    assert status == 1
    assert "the scanner exited 1" in err


def test_an_inline_allow_marker_does_not_hide_the_secret(tmp_path: Path, scanner: Path) -> None:
    """A `gitleaks:allow` comment on the seeded line is a suppression the gate must not honour.

    Expected: with the marker on the line of the seeded token, a scanner run the ordinary way
    reports nothing, and the gate still exits 1 and says the scanner exited 1.
    Source: the gate's contract in scripts/release/check_dist_content.py: --ignore-gitleaks-allow is
    set, so an inline marker in a shipped file does not hide a finding.
    """
    dist = tmp_path / "dist"
    marked = f'TOKEN = "{SEED}"  # gitleaks:allow\n'
    build_wheel(dist, "engrava-integrations", "0.1.0", {SEEDED_MEMBER: marked})
    build_sdist(dist, "engrava-integrations", "0.1.0", {"README.md": "demo\n"})
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(dist / WHEEL) as wheel:
        wheel.extractall(unpacked / WHEEL)
    ordinary = subprocess.run(  # noqa: S603 -- the pinned scanner with fixed arguments
        [str(scanner), "dir", ".", "--redact", "--no-banner", "--exit-code", "1"],
        cwd=unpacked,
        check=False,
        capture_output=True,
    )
    assert ordinary.returncode == 0
    status, err = _gate(dist, scanner)
    assert status == 1
    assert "the scanner exited 1" in err
