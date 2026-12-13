#!/usr/bin/env python3
"""Refuse a computed release version that differs from the declared target.

The commit analyzer computes the next version from the commit types since the last
release. ``release-target.json`` names the version the open release branch intends to
publish. This check runs first in the release preparation, so a history that computes
another version stops the run before anything is written, committed or tagged.

A pass establishes only that the two strings are equal. It does not establish that the
declared target is the right one, or that the commits are typed correctly: a wrong target
that agrees with a wrongly computed version passes.

It does not catch the other disagreement, where no version is computed at all and the
preparation never runs. ``check_target_published.py`` covers that one, from outside the
release tooling.

Usage::

    python scripts/release/check_target.py 0.1.0

Exit status: 0 when the argument equals the declared target; 1 when it differs, or when the
target file is absent, a symbolic link or unparsable.
"""

from __future__ import annotations

import argparse
import sys

from _release_target import TargetError, read_declared_target, require_version


def main(argv: list[str] | None = None) -> int:
    """Compare the computed version with the declared target."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("computed", help="the computed version, MAJOR.MINOR.PATCH, without a 'v'")
    arguments = parser.parse_args(argv)
    try:
        computed = require_version(arguments.computed, what="computed version")
        declared = read_declared_target()
    except TargetError as error:
        sys.stderr.write(f"release target check: {error}\n")
        return 1
    if computed != declared:
        sys.stderr.write(
            f"release target check: the computed version is {computed} but release-target.json "
            f"declares {declared}. Either the commits compute a different version than the "
            "release branch intends, or the declared target needs updating.\n"
        )
        return 1
    sys.stdout.write(f"release target check: {computed} equals the declared target\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
