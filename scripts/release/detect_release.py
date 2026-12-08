#!/usr/bin/env python3
# The only subprocess is git with fixed arguments and no shell.
# ruff: noqa: S607
"""Tell whether the release tooling just published a version, by comparing tags at ``HEAD``.

Two steps bracket the run. ``record`` writes the tags pointing at ``HEAD`` before the
release tooling runs. ``detect`` runs after it and reports ``published=true`` only when a
``v<MAJOR>.<MINOR>.<PATCH>`` tag now points at ``HEAD`` that was not among the recorded ones.

Asking only whether a version tag points at ``HEAD`` is not enough. The release commit's own
push starts another run on a ``HEAD`` that already carries its tag, so that run would report
a release it never made and fail when asked to upload what it never built. Comparing against
the recorded tags makes that run report no release.

``detect`` writes ``published=true|false`` and, when true, ``version=<MAJOR.MINOR.PATCH>`` to
the file named by ``GITHUB_OUTPUT`` when it is set, and to standard output otherwise.

Usage::

    python scripts/release/detect_release.py record tags-before.txt
    python scripts/release/detect_release.py detect tags-before.txt

Exit status: 0 on success, including when nothing was published; 1 when the recorded file is
missing, git cannot answer, or more than one new version tag points at ``HEAD``.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

_VERSION_TAG = re.compile(r"v((?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))\Z")


def _tags_at_head() -> list[str]:
    completed = subprocess.run(
        ["git", "tag", "--points-at", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        message = f"git could not list the tags at HEAD: {completed.stderr.strip()}"
        raise RuntimeError(message)
    return sorted(line for line in completed.stdout.splitlines() if line)


def record(destination: Path) -> int:
    """Write the tags pointing at ``HEAD`` to ``destination``, one per line."""
    tags = _tags_at_head()
    destination.write_text("".join(f"{tag}\n" for tag in tags), encoding="utf-8")
    sys.stdout.write(f"release detection: recorded {len(tags)} tag(s) at HEAD\n")
    return 0


def detect(recorded_path: Path) -> int:
    """Report whether a version tag is new at ``HEAD`` compared with the recorded tags."""
    recorded = set(recorded_path.read_text(encoding="utf-8").split())
    fresh = [tag for tag in _tags_at_head() if tag not in recorded and _VERSION_TAG.match(tag)]
    if len(fresh) > 1:
        sys.stderr.write(f"release detection: more than one new version tag at HEAD: {fresh}\n")
        return 1
    lines = ["published=true", f"version={fresh[0][1:]}"] if fresh else ["published=false"]
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with Path(output).open("a", encoding="utf-8") as handle:
            handle.writelines(f"{line}\n" for line in lines)
    else:
        sys.stdout.writelines(f"{line}\n" for line in lines)
    sys.stdout.write(
        f"release detection: published {fresh[0]}\n"
        if fresh
        else "release detection: no new version tag\n"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run ``record`` or ``detect``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("action", choices=("record", "detect"))
    parser.add_argument("file", type=Path, help="where the tags before the run are recorded")
    arguments = parser.parse_args(argv)
    try:
        if arguments.action == "record":
            return record(arguments.file)
        return detect(arguments.file)
    except (OSError, RuntimeError) as error:
        sys.stderr.write(f"release detection: {error}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
