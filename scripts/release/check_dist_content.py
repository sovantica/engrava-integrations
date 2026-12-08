#!/usr/bin/env python3
# The scanner is the pinned binary run with fixed flags, and the sdist is unpacked with the data
# filter, which refuses members that escape the directory.
# ruff: noqa: S202, S603
"""Scan the unpacked contents of every archive in ``dist/`` for secrets.

The repository's ordinary secret scan reads committed history. What ships is the archives,
so this unpacks each wheel and sdist into a fresh directory and runs gitleaks over what is
inside, with its built-in rules only. The scanner is the pinned, checksum-verified binary that
``install_gitleaks.sh`` places at the repository root, or the one named by ``--scanner``.

Built-in rules only means that nothing from the repository or the caller changes what the scanner
reports. gitleaks reads a configuration file, an ignore file and ``GITLEAKS_*`` variables, any of
which can allow a finding. So the scanner runs:

* with no ``--config`` and with every ``GITLEAKS_*`` variable removed from its environment;
* with the scan directory as its working directory, and that directory as its target, so a file
  in the caller's working directory is not read for it;
* with ``--gitleaks-ignore-path`` naming an empty directory, so no ``.gitleaksignore`` is read;
* with ``--ignore-gitleaks-allow``, so an inline ``gitleaks:allow`` marker in a shipped file
  does not hide a finding.

Usage::

    python scripts/release/check_dist_content.py dist
    python scripts/release/check_dist_content.py dist --scanner /path/to/gitleaks

Exit status: 0 when the scanner reports nothing in either archive; 1 when it reports a
finding or fails, when it is not installed, or when an archive cannot be unpacked.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from _release_target import repo_root


def scanner_environment() -> dict[str, str]:
    """Return this process's environment without any ``GITLEAKS_*`` variable.

    gitleaks reads ``GITLEAKS_CONFIG`` and ``GITLEAKS_CONFIG_TOML``, which replace its rules, and
    its other flags have ``GITLEAKS_*`` forms. Every one is removed, whatever its case.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith("GITLEAKS_")
    }


def unpack(archive: Path, destination: Path) -> None:
    """Unpack a wheel or an sdist into ``destination``, refusing members that escape it."""
    destination.mkdir(parents=True)
    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as wheel:
            wheel.extractall(destination)
    else:
        with tarfile.open(archive, "r:gz") as sdist:
            sdist.extractall(destination, filter="data")


def main(argv: list[str] | None = None) -> int:
    """Unpack the archives and scan them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("dist", type=Path, help="the directory holding the built archives")
    parser.add_argument(
        "--scanner",
        type=Path,
        default=repo_root() / "gitleaks",
        help="the gitleaks binary (default: gitleaks at the repository root)",
    )
    arguments = parser.parse_args(argv)
    scanner = arguments.scanner.resolve()
    if not scanner.is_file() or not os.access(scanner, os.X_OK):
        sys.stderr.write(f"dist content: the scanner {scanner} is not an executable file\n")
        return 1
    archives = (
        sorted(
            entry for entry in arguments.dist.iterdir() if entry.name.endswith((".whl", ".tar.gz"))
        )
        if arguments.dist.is_dir()
        else []
    )
    if not archives:
        sys.stderr.write(f"dist content: {arguments.dist} holds no wheel or sdist to scan\n")
        return 1
    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as no_ignore_file:
        for archive in archives:
            try:
                unpack(archive, Path(work) / archive.name)
            except (OSError, tarfile.TarError, zipfile.BadZipFile) as error:
                sys.stderr.write(f"dist content: cannot unpack {archive}: {error}\n")
                return 1
        completed = subprocess.run(
            [
                str(scanner), "dir", ".",
                "--redact", "--no-banner", "--exit-code", "1",
                "--gitleaks-ignore-path", no_ignore_file,
                "--ignore-gitleaks-allow",
            ],
            cwd=work,
            env=scanner_environment(),
            check=False,
        )  # fmt: skip
    if completed.returncode != 0:
        sys.stderr.write(f"dist content: the scanner exited {completed.returncode}\n")
        return 1
    sys.stdout.write(f"dist content: nothing found in {[archive.name for archive in archives]}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
