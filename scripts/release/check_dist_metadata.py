#!/usr/bin/env python3
# The subprocess is this interpreter running twine on files listed from the directory, with no
# shell.
# ruff: noqa: S603
"""Run ``twine check`` over every file in a directory of built archives.

``twine check`` renders each archive's long description and validates its metadata the way
the package index will. The directory is listed here rather than left to a shell pattern,
so an empty directory fails instead of passing on a pattern that matched nothing.

Usage::

    python scripts/release/check_dist_metadata.py dist

Exit status: 0 when ``twine check`` passes for every file; 1 when it fails, when the
directory holds no file, or when ``twine`` cannot be run.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Run ``twine check`` on the directory's files."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("dist", type=Path, help="the directory holding the built archives")
    arguments = parser.parse_args(argv)
    if not arguments.dist.is_dir():
        sys.stderr.write(f"dist metadata: {arguments.dist} is not a directory\n")
        return 1
    files = sorted(str(entry) for entry in arguments.dist.iterdir() if entry.is_file())
    if not files:
        sys.stderr.write(f"dist metadata: {arguments.dist} holds no file to check\n")
        return 1
    completed = subprocess.run([sys.executable, "-m", "twine", "check", *files], check=False)
    if completed.returncode != 0:
        sys.stderr.write(f"dist metadata: twine check exited {completed.returncode}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
