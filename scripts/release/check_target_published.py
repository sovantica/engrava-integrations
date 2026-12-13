#!/usr/bin/env python3
# The only subprocess is git with fixed arguments and no shell.
# ruff: noqa: S603, S607
"""Refuse a run after which the declared target has no tag reachable from ``HEAD``.

``release-target.json`` names the version the open release branch intends to publish.
When every commit since the last release is a type that releases nothing, the release
tooling computes no version, runs no preparation and reports success. This check runs
after it, unconditionally, so that outcome is a failure while the declared target is
untagged.

It reads only what git reports: ``refs/tags/v<target>`` must be a real tag that peels to a
commit, and that commit must be an ancestor of ``HEAD``. It cannot tell this run's tag from
an earlier run's, so once the target has shipped, later pushes that release nothing keep
passing until the target moves on. It proves a tag exists, not that anything reached an
index.

Usage::

    python scripts/release/check_target_published.py

Exit status: 0 when the target's tag is reachable from ``HEAD``; 1 when the tag is absent,
names no commit, is not reachable, or the target file cannot be used.
"""

from __future__ import annotations

import subprocess
import sys

from _release_target import TargetError, read_declared_target, repo_root


def _git(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=repo_root(),
        check=False,
        capture_output=True,
        text=True,
    )


def _tag_commit(tag_ref: str) -> str | None:
    """Return the commit a real tag peels to, or ``None`` when the name is not such a tag."""
    symbolic = _git("symbolic-ref", "--quiet", tag_ref)
    if symbolic.returncode == 0:
        return None
    peeled = _git("rev-parse", "--verify", "--quiet", f"{tag_ref}^{{commit}}")
    return peeled.stdout.strip() if peeled.returncode == 0 else None


def main() -> int:
    """Check the declared target's tag against ``HEAD``."""
    try:
        target = read_declared_target()
    except TargetError as error:
        sys.stderr.write(f"release target tag check: {error}\n")
        return 1
    tag_ref = f"refs/tags/v{target}"
    commit = _tag_commit(tag_ref)
    if commit is None:
        sys.stderr.write(
            f"release target tag check: no tag v{target} names a commit in this checkout, so "
            "the declared target was not released by this run or an earlier one.\n"
        )
        return 1
    reachable = _git("merge-base", "--is-ancestor", commit, "HEAD")
    if reachable.returncode != 0:
        sys.stderr.write(
            f"release target tag check: tag v{target} names commit {commit}, which is not "
            "reachable from HEAD.\n"
        )
        return 1
    sys.stdout.write(f"release target tag check: tag v{target} is reachable from HEAD ({commit})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
