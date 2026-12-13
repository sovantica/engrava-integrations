#!/usr/bin/env python3
"""Refuse a ``dist/`` that is not exactly one wheel and one sdist, both for the release version.

The metadata check, the secret scan, the digest manifest and the upload each act on a whole
directory, not on whichever pair a later pattern happens to pick. The pair has to be proven
unique, and named for the version being released, before any of them trusts it. A directory
with a stray file, a second version, a missing archive or a subdirectory fails.

Usage::

    python scripts/release/check_dist_cardinality.py dist 0.1.0

Exit status: 0 when the directory holds exactly
``engrava_integrations-<version>-py3-none-any.whl`` and ``engrava_integrations-<version>.tar.gz``;
1 otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _release_target import TargetError, require_version


def expected_names(version: str) -> list[str]:
    """Return the two file names a release of ``version`` produces, sorted."""
    return sorted(
        [
            f"engrava_integrations-{version}-py3-none-any.whl",
            f"engrava_integrations-{version}.tar.gz",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    """Compare the directory listing with the two expected names."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("dist", type=Path, help="the directory holding the built archives")
    parser.add_argument("version", help="the release version, MAJOR.MINOR.PATCH")
    arguments = parser.parse_args(argv)
    try:
        version = require_version(arguments.version, what="version")
    except TargetError as error:
        sys.stderr.write(f"dist cardinality: {error}\n")
        return 1
    if not arguments.dist.is_dir():
        sys.stderr.write(f"dist cardinality: {arguments.dist} is not a directory\n")
        return 1
    found = sorted(entry.name for entry in arguments.dist.iterdir())
    expected = expected_names(version)
    if found != expected:
        sys.stderr.write(
            f"dist cardinality: {arguments.dist} must hold exactly {expected}, found {found}\n"
        )
        return 1
    not_files = [name for name in found if not (arguments.dist / name).is_file()]
    if not_files:
        sys.stderr.write(f"dist cardinality: not regular files: {not_files}\n")
        return 1
    sys.stdout.write(f"dist cardinality: {arguments.dist} holds exactly {expected}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
