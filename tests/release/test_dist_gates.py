"""The gates on a built dist/: its contents, its metadata and a secret scan of its archives."""

from __future__ import annotations

import json
import os
import stat
import sys
from typing import TYPE_CHECKING, Any, cast

import pytest

from tests.release._support import (
    build_sdist,
    build_wheel,
    linux_only,
    run_script,
    write,
)

if TYPE_CHECKING:
    from pathlib import Path

SEED = "SEEDED-SECRET-VALUE"


def _good_dist(directory: Path, version: str = "0.1.0") -> Path:
    """A dist/ with the one wheel and the one sdist a release of ``version`` produces."""
    build_wheel(
        directory, "engrava-integrations", version, {"engrava_integrations/__init__.py": ""}
    )
    build_sdist(directory, "engrava-integrations", version, {"README.md": "demo\n"})
    return directory


def _cardinality(directory: Path, version: str = "0.1.0") -> tuple[int, str]:
    result = run_script("check_dist_cardinality.py", directory, version)
    return result.returncode, result.stderr


def test_a_dist_with_exactly_the_wheel_and_the_sdist_passes(tmp_path: Path) -> None:
    """The directory a release produces is accepted.

    Expected: a directory holding only engrava_integrations-0.1.0-py3-none-any.whl and
    engrava_integrations-0.1.0.tar.gz passes for version 0.1.0 with exit 0.
    Source: the gate's contract in scripts/release/check_dist_cardinality.py: exit 0 when the
    directory holds exactly the wheel and the sdist for the version.
    """
    assert _cardinality(_good_dist(tmp_path / "dist")) == (0, "")


def test_an_extra_file_in_dist_is_refused(tmp_path: Path) -> None:
    """A stray file would be picked up by every later step that acts on the whole directory.

    Expected: a directory holding the wheel, the sdist and a file named notes.txt fails with
    exit 1, and the error output names notes.txt.
    Source: the gate's contract in scripts/release/check_dist_cardinality.py: exit 1 unless the
    directory holds exactly the two archives and nothing else.
    """
    dist = _good_dist(tmp_path / "dist")
    write(dist / "notes.txt", "stray\n")
    status, err = _cardinality(dist)
    assert status == 1
    assert "notes.txt" in err


def test_a_misnamed_archive_is_refused(tmp_path: Path) -> None:
    """Archives built for another version are not the release.

    Expected: a directory holding the 0.1.0 wheel and sdist fails for version 0.1.1 with exit 1,
    and the error output names the 0.1.1 files it expected.
    Source: the gate's contract in scripts/release/check_dist_cardinality.py: both archives must
    be named for the release version.
    """
    status, err = _cardinality(_good_dist(tmp_path / "dist", "0.1.0"), "0.1.1")
    assert status == 1
    assert "engrava_integrations-0.1.1.tar.gz" in err


@pytest.mark.parametrize("missing", ["wheel", "sdist"])
def test_a_dist_missing_one_archive_is_refused(tmp_path: Path, missing: str) -> None:
    """A release is the pair; one archive alone cannot be completed later by a rebuild.

    Expected: a directory with the wheel removed, or with the sdist removed, fails with exit 1.
    Source: the gate's contract in scripts/release/check_dist_cardinality.py: exit 1 unless the
    directory holds both archives.
    """
    dist = _good_dist(tmp_path / "dist")
    for entry in dist.iterdir():
        if entry.name.endswith(".whl" if missing == "wheel" else ".tar.gz"):
            entry.unlink()
    status, _ = _cardinality(dist)
    assert status == 1


def test_a_second_wheel_is_refused(tmp_path: Path) -> None:
    """Two wheels leave the later steps to guess which one ships.

    Expected: a directory holding the wheel, the sdist and a second wheel for another version
    fails with exit 1.
    Source: the gate's contract in scripts/release/check_dist_cardinality.py: exit 1 unless the
    directory holds exactly one wheel and one sdist.
    """
    dist = _good_dist(tmp_path / "dist")
    build_wheel(dist, "engrava-integrations", "0.0.9", {"engrava_integrations/__init__.py": ""})
    status, _ = _cardinality(dist)
    assert status == 1


def test_a_subdirectory_in_dist_is_refused(tmp_path: Path) -> None:
    """A directory inside dist/ is an entry the gate does not allow.

    Expected: a directory holding the wheel, the sdist and a subdirectory named extra fails with
    exit 1.
    Source: the gate's contract in scripts/release/check_dist_cardinality.py: exit 1 unless the
    directory holds exactly the two archives and nothing else.
    """
    dist = _good_dist(tmp_path / "dist")
    (dist / "extra").mkdir()
    status, _ = _cardinality(dist)
    assert status == 1


def test_a_missing_dist_directory_is_refused(tmp_path: Path) -> None:
    """A build that produced no dist/ at all is a refusal, not an empty pass.

    Expected: a path that is not a directory fails with exit 1.
    Source: the gate's contract in scripts/release/check_dist_cardinality.py: exit 1 when the
    argument is not a directory.
    """
    status, err = _cardinality(tmp_path / "no-such-dist")
    assert status == 1
    assert err.startswith("dist cardinality: ")
    assert "is not a directory" in err


def test_a_directory_named_like_an_archive_is_refused(tmp_path: Path) -> None:
    """The right names are not enough; each must be a regular file.

    Expected: a directory holding a real wheel and, in place of the sdist, a directory with the
    sdist's name fails with exit 1 and the error output says it is not a regular file.
    Source: the gate's contract in scripts/release/check_dist_cardinality.py: the two entries must
    be regular files.
    """
    dist = tmp_path / "dist"
    build_wheel(dist, "engrava-integrations", "0.1.0", {"engrava_integrations/__init__.py": ""})
    (dist / "engrava_integrations-0.1.0.tar.gz").mkdir()
    status, err = _cardinality(dist)
    assert status == 1
    assert "not regular files" in err


# -- metadata ------------------------------------------------------------------------------


def _metadata(directory: Path) -> tuple[int, str]:
    result = run_script("check_dist_metadata.py", directory)
    return result.returncode, result.stderr


def test_twine_check_passes_on_well_formed_archives(tmp_path: Path) -> None:
    """Archives with valid metadata pass the metadata gate.

    Expected: a directory holding a wheel and an sdist with valid metadata exits 0.
    Source: twine's documented behaviour: `twine check` exits 0 when every archive's metadata
    and long description are valid.
    """
    assert _metadata(_good_dist(tmp_path / "dist"))[0] == 0


def test_a_wheel_with_malformed_metadata_is_refused(tmp_path: Path) -> None:
    """A wheel the index would reject is refused before anything is tagged.

    Expected: a directory holding a wheel whose METADATA has no Name or Version, and a valid
    sdist, exits 1.
    Source: twine's documented behaviour: `twine check` exits 1 when an archive's metadata is
    invalid.
    """
    dist = tmp_path / "dist"
    build_wheel(dist, "engrava-integrations", "0.1.0", {}, metadata="Metadata-Version: 2.1\n")
    build_sdist(dist, "engrava-integrations", "0.1.0", {})
    status, err = _metadata(dist)
    assert status == 1
    assert "twine check exited" in err


def test_an_empty_dist_directory_is_refused(tmp_path: Path) -> None:
    """A directory with nothing in it must not pass for lack of anything to check.

    Expected: an empty directory exits 1.
    Source: the gate's contract in scripts/release/check_dist_metadata.py: exit 1 when the
    directory holds no file.
    """
    dist = tmp_path / "dist"
    dist.mkdir()
    status, err = _metadata(dist)
    assert status == 1
    assert "holds no file to check" in err


def test_a_missing_directory_is_refused_by_the_metadata_gate(tmp_path: Path) -> None:
    """A build that produced no dist/ has nothing to check.

    Expected: a path that is not a directory exits 1 and the error output says so.
    Source: the gate's contract in scripts/release/check_dist_metadata.py: exit 1 when the argument
    is not a directory.
    """
    status, err = _metadata(tmp_path / "no-such-dist")
    assert status == 1
    assert "is not a directory" in err


# -- content scan --------------------------------------------------------------------------

#: A stand-in for the scanner: it records how it was called, where it ran, what environment it got
#: and what it was handed, and exits 1 when any file under its working directory contains the
#: seeded value. The real scanner is run in test_content_scanner_real.py.
FAKE_SCANNER = f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
arguments = sys.argv[1:]
root = Path.cwd()
seen = sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())
ignore_path = arguments[arguments.index("--gitleaks-ignore-path") + 1] \
    if "--gitleaks-ignore-path" in arguments else None
report = {{
    "arguments": [a for a in arguments if a != ignore_path],
    "cwd": str(root),
    "seen": seen,
    "gitleaks_variables": sorted(k for k in os.environ if k.upper().startswith("GITLEAKS_")),
    "path_variable": os.environ.get("PATH"),
    "ignore_path": ignore_path,
    "ignore_path_listing": sorted(os.listdir(ignore_path)) if ignore_path else None,
}}
Path(os.environ["SCANNER_LOG"]).write_text(json.dumps(report))
files = [path for path in root.rglob("*") if path.is_file()]
found = any({SEED!r} in path.read_text(errors="ignore") for path in files)
sys.exit(1 if found else int(os.environ.get("SCANNER_EXIT", "0")))
"""


def _scanner(tmp_path: Path) -> Path:
    path = write(tmp_path / "bin" / "gitleaks", FAKE_SCANNER)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _scan(
    tmp_path: Path,
    dist: Path,
    *,
    scanner: Path,
    exit_code: int = 0,
    caller_env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> tuple[int, str]:
    env = {
        **os.environ,
        "SCANNER_LOG": str(tmp_path / "scanner.json"),
        "SCANNER_EXIT": str(exit_code),
        **(caller_env or {}),
    }
    result = run_script("check_dist_content.py", dist, "--scanner", scanner, env=env, cwd=cwd)
    return result.returncode, result.stderr


def _logged(tmp_path: Path) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads((tmp_path / "scanner.json").read_text()))


@linux_only
def test_a_clean_dist_is_scanned_in_both_archives_and_passes(tmp_path: Path) -> None:
    """The scanner is handed the unpacked contents of the wheel and of the sdist.

    Expected: with a scanner that finds nothing, the gate exits 0 and the scanner was called with
    `dir . --redact --no-banner --exit-code 1 --gitleaks-ignore-path <directory>
    --ignore-gitleaks-allow`, from a working directory holding the members of both archives, and
    with no other argument.
    Source: the gate's contract in scripts/release/check_dist_content.py: each archive in dist/ is
    unpacked into a fresh directory and the scanner is run over what is inside.
    """
    dist = _good_dist(tmp_path / "dist")
    status, _ = _scan(tmp_path, dist, scanner=_scanner(tmp_path))
    logged = _logged(tmp_path)
    assert status == 0
    assert logged["arguments"] == [
        "dir", ".", "--redact", "--no-banner", "--exit-code", "1", "--gitleaks-ignore-path",
        "--ignore-gitleaks-allow",
    ]  # fmt: skip
    assert logged["seen"] == [
        "engrava_integrations-0.1.0-py3-none-any.whl/engrava_integrations-0.1.0.dist-info/METADATA",
        "engrava_integrations-0.1.0-py3-none-any.whl/engrava_integrations-0.1.0.dist-info/RECORD",
        "engrava_integrations-0.1.0-py3-none-any.whl/engrava_integrations-0.1.0.dist-info/WHEEL",
        "engrava_integrations-0.1.0-py3-none-any.whl/engrava_integrations/__init__.py",
        "engrava_integrations-0.1.0.tar.gz/engrava_integrations-0.1.0/PKG-INFO",
        "engrava_integrations-0.1.0.tar.gz/engrava_integrations-0.1.0/README.md",
    ]


@linux_only
def test_the_scanner_runs_in_the_scan_directory_not_in_the_callers(tmp_path: Path) -> None:
    """A file in the caller's working directory is not where the scanner looks for anything.

    Expected: with the gate started from a working directory of its own, the scanner's working
    directory is a different directory, the one that holds the unpacked archives and only them.
    Source: the gate's contract in scripts/release/check_dist_content.py: the scanner's working
    directory is the scan directory, so a configuration or ignore file in the caller's is not read.
    """
    dist = _good_dist(tmp_path / "dist")
    callers = tmp_path / "callers-directory"
    callers.mkdir()
    status, _ = _scan(tmp_path, dist, scanner=_scanner(tmp_path), cwd=callers)
    logged = _logged(tmp_path)
    assert status == 0
    assert logged["cwd"] != str(callers)
    assert {name.split("/")[0] for name in logged["seen"]} == {
        "engrava_integrations-0.1.0-py3-none-any.whl",
        "engrava_integrations-0.1.0.tar.gz",
    }


@linux_only
def test_the_scanner_is_given_an_empty_ignore_directory_and_no_configuration(
    tmp_path: Path,
) -> None:
    """No ignore file and no configuration file can change what the scanner reports.

    Expected: the scanner's --gitleaks-ignore-path names a directory that exists, is empty and is
    not the scanner's working directory, and the arguments hold neither --config nor -c.
    Source: the gate's contract in scripts/release/check_dist_content.py: no --config, and an
    empty directory as the ignore path, so built-in rules only.
    """
    dist = _good_dist(tmp_path / "dist")
    status, _ = _scan(tmp_path, dist, scanner=_scanner(tmp_path))
    logged = _logged(tmp_path)
    assert status == 0
    assert logged["ignore_path"] not in (None, logged["cwd"])
    assert logged["ignore_path_listing"] == []
    assert [flag for flag in logged["arguments"] if flag in ("--config", "-c")] == []


@linux_only
def test_the_scanner_is_told_to_ignore_inline_allow_markers(tmp_path: Path) -> None:
    """A `gitleaks:allow` comment in a shipped file is a suppression from the repository.

    Expected: the scanner is called with --ignore-gitleaks-allow.
    Source: the gate's contract in scripts/release/check_dist_content.py: built-in rules only, so an
    inline allow marker in a shipped file does not hide a finding.
    """
    dist = _good_dist(tmp_path / "dist")
    status, _ = _scan(tmp_path, dist, scanner=_scanner(tmp_path))
    assert status == 0
    assert "--ignore-gitleaks-allow" in _logged(tmp_path)["arguments"]


@linux_only
def test_no_gitleaks_variable_of_the_callers_reaches_the_scanner(tmp_path: Path) -> None:
    """A GITLEAKS_* variable can replace the scanner's rules, so none is passed on.

    Expected: with GITLEAKS_CONFIG, GITLEAKS_CONFIG_TOML and a lower-case gitleaks_config in the
    caller's environment, the scanner's environment holds no variable that starts with GITLEAKS_,
    in any case, and still holds the caller's PATH.
    Source: the gate's contract in scripts/release/check_dist_content.py: every GITLEAKS_*
    variable is removed from the scanner's environment, and nothing else is.
    """
    dist = _good_dist(tmp_path / "dist")
    hostile = {
        "GITLEAKS_CONFIG": "/nonexistent/allow-everything.toml",
        "GITLEAKS_CONFIG_TOML": "[allowlist]\nregexes = ['.*']\n",
        "gitleaks_config": "/nonexistent/lowercase.toml",
    }
    status, _ = _scan(tmp_path, dist, scanner=_scanner(tmp_path), caller_env=hostile)
    logged = _logged(tmp_path)
    assert status == 0
    assert logged["gitleaks_variables"] == []
    assert logged["path_variable"] == os.environ["PATH"]


@linux_only
@pytest.mark.parametrize("where", ["wheel", "sdist"])
def test_a_secret_in_either_archive_is_refused(tmp_path: Path, where: str) -> None:
    """A finding in the wheel's members or in the sdist's stops the release.

    Expected: with a seeded secret in a member of the wheel, or in a member of the sdist, and a
    scanner that reports it, the gate exits 1.
    Source: the gate's contract in scripts/release/check_dist_content.py: exit 1 when the scanner
    reports a finding in either archive.
    """
    dist = tmp_path / "dist"
    wheel_files = {
        "engrava_integrations/__init__.py": f"TOKEN = '{SEED}'\n" if where == "wheel" else ""
    }
    sdist_files = {"README.md": f"{SEED}\n" if where == "sdist" else "demo\n"}
    build_wheel(dist, "engrava-integrations", "0.1.0", wheel_files)
    build_sdist(dist, "engrava-integrations", "0.1.0", sdist_files)
    status, _ = _scan(tmp_path, dist, scanner=_scanner(tmp_path))
    assert status == 1


@linux_only
def test_a_scanner_that_fails_is_a_refusal(tmp_path: Path) -> None:
    """A scanner that errors out has not cleared the archives.

    Expected: with a scanner that exits 2 and finds nothing, the gate exits 1.
    Source: the gate's contract in scripts/release/check_dist_content.py: exit 1 when the scanner
    reports a finding or fails.
    """
    dist = _good_dist(tmp_path / "dist")
    status, _ = _scan(tmp_path, dist, scanner=_scanner(tmp_path), exit_code=2)
    assert status == 1


@linux_only
def test_a_missing_scanner_is_a_refusal(tmp_path: Path) -> None:
    """With no scanner installed the archives are unscanned, which is not a pass.

    Expected: with --scanner naming a file that does not exist, the gate exits 1 and the error
    output says the scanner is not an executable file.
    Source: the gate's contract in scripts/release/check_dist_content.py: exit 1 when the scanner
    is not installed.
    """
    dist = _good_dist(tmp_path / "dist")
    status, err = _scan(tmp_path, dist, scanner=tmp_path / "bin" / "absent")
    assert status == 1
    assert "is not an executable file" in err


@linux_only
def test_a_dist_with_nothing_to_scan_is_a_refusal(tmp_path: Path) -> None:
    """A directory with no wheel or sdist has not been scanned, which is not a pass.

    Expected: with a working scanner and a directory holding no wheel and no sdist, the gate exits 1
    and the error output says there is nothing to scan.
    Source: the gate's contract in scripts/release/check_dist_content.py: exit 1 when the directory
    holds no wheel or sdist.
    """
    dist = tmp_path / "dist"
    write(dist / "notes.txt", "x\n")
    status, err = _scan(tmp_path, dist, scanner=_scanner(tmp_path))
    assert status == 1
    assert "holds no wheel or sdist to scan" in err


@linux_only
def test_an_archive_that_cannot_be_unpacked_is_a_refusal(tmp_path: Path) -> None:
    """A damaged archive cannot have been scanned.

    Expected: with a wheel that is not a zip file, the gate exits 1 and the error output says it
    cannot unpack it.
    Source: the gate's contract in scripts/release/check_dist_content.py: exit 1 when an archive
    cannot be unpacked.
    """
    dist = _good_dist(tmp_path / "dist")
    (dist / "engrava_integrations-0.1.0-py3-none-any.whl").write_bytes(b"not a zip file")
    status, err = _scan(tmp_path, dist, scanner=_scanner(tmp_path))
    assert status == 1
    assert "cannot unpack" in err
