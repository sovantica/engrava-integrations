#!/usr/bin/env python3
"""Check that a downloaded release artefact is byte-identical to what the build recorded.

The release job records ``release-records/SHA256SUMS``, one ``<sha256>  dist/<name>`` line
per built archive, after every gate on ``dist/`` has passed. The publish job downloads the
artefact and runs this before anything is uploaded. It fails when a listed file is missing
or its digest differs, when ``dist/`` holds a file the manifest does not list, or when the
manifest is absent, empty or malformed. It never rebuilds anything.

Usage::

    python scripts/release/verify_manifest.py artefact

where ``artefact`` is the directory holding ``dist/`` and ``release-records/``.

Exit status: 0 when the files and the manifest agree exactly; 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

_LINE = re.compile(r"(?P<digest>[0-9a-f]{64})  dist/(?P<name>[^/\n]+)")


def read_manifest(path: Path) -> dict[str, str]:
    """Return ``{file name: sha256}`` from a manifest, raising ``ValueError`` when malformed."""
    entries: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        matched = _LINE.fullmatch(line)
        if matched is None:
            message = f"{path} line {number} is not '<sha256>  dist/<name>': {line!r}"
            raise ValueError(message)
        if matched["name"] in entries:
            message = f"{path} lists {matched['name']} twice"
            raise ValueError(message)
        entries[matched["name"]] = matched["digest"]
    if not entries:
        message = f"{path} lists no file"
        raise ValueError(message)
    return entries


def main(argv: list[str] | None = None) -> int:
    """Compare ``dist/`` with the manifest."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument(
        "artefact", type=Path, help="the directory holding dist/ and release-records/"
    )
    arguments = parser.parse_args(argv)
    dist = arguments.artefact / "dist"
    try:
        manifest = read_manifest(arguments.artefact / "release-records" / "SHA256SUMS")
        present = sorted(entry.name for entry in dist.iterdir())
        problems = [
            f"{dist} holds {name}, which the manifest does not list"
            for name in present
            if name not in manifest
        ]
        for name, digest in sorted(manifest.items()):
            path = dist / name
            if not path.is_file():
                problems.append(f"{name} is listed in the manifest but missing from {dist}")
            elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                problems.append(f"{name} differs from the manifest")
    except (OSError, ValueError) as error:
        sys.stderr.write(f"verify manifest: {error}\n")
        return 1
    for problem in problems:
        sys.stderr.write(f"verify manifest: {problem}\n")
    if problems:
        return 1
    sys.stdout.write(f"verify manifest: {len(manifest)} file(s) match the manifest\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
