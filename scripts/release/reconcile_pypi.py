#!/usr/bin/env python3
# The only URL opened is the index base this script is given, over http(s).
# ruff: noqa: S310
"""Decide which built archives still need uploading, by comparing the index with the manifest.

A publish can stop half way: one archive uploaded and the other not, or a client that cannot
tell whether an upload finished. A filename, once uploaded, can never be reused, so the
re-run must be resolved against what the index lists, never by rebuilding. This reads
``<index>/engrava-integrations/<version>/json`` (a 404 means nothing is listed), compares
every listed file with the recorded manifest, and:

* fails, uploading nothing, when the index lists a file the manifest does not hold, or a file
  whose sha256 differs from the manifest's;
* otherwise copies into ``--out`` only the archives the index does not list, and reports
  ``upload=true`` when any remain and ``upload=false`` when the index already holds both.

``upload=...`` goes to the file named by ``GITHUB_OUTPUT`` when it is set, and to standard
output otherwise.

Usage::

    python scripts/release/reconcile_pypi.py --version 0.1.0 --dist artefact/dist \
        --manifest artefact/release-records/SHA256SUMS --out upload

Exit status: 0 when the listed files all match the manifest; 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

HTTP_NOT_FOUND = 404
_LINE = re.compile(r"(?P<digest>[0-9a-f]{64})  dist/(?P<name>[^/\n]+)")


def read_manifest(path: Path) -> dict[str, str]:
    """Return ``{file name: sha256}`` from a manifest, raising ``ValueError`` when malformed."""
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        matched = _LINE.fullmatch(line)
        if matched is None:
            message = f"{path} holds a line that is not '<sha256>  dist/<name>': {line!r}"
            raise ValueError(message)
        entries[matched["name"]] = matched["digest"]
    if not entries:
        message = f"{path} lists no file"
        raise ValueError(message)
    return entries


def listed_files(index_url: str, version: str) -> dict[str, str]:
    """Return ``{file name: sha256}`` for the files the index lists for the version."""
    url = f"{index_url.rstrip('/')}/engrava-integrations/{version}/json"
    request = urllib.request.Request(url, headers={"User-Agent": "engrava-integrations-release"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            document = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == HTTP_NOT_FOUND:
            return {}
        raise
    listed: dict[str, str] = {}
    for entry in document.get("urls", []):
        listed[entry["filename"]] = entry["digests"]["sha256"]
    return listed


def main(argv: list[str] | None = None) -> int:
    """Reconcile the manifest with the index and stage what remains."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--version", required=True, help="the release version, without a 'v'")
    parser.add_argument("--dist", required=True, type=Path, help="the downloaded dist directory")
    parser.add_argument("--manifest", required=True, type=Path, help="the recorded SHA256SUMS")
    parser.add_argument("--out", required=True, type=Path, help="receives the archives to upload")
    parser.add_argument("--index-url", default="https://pypi.org/pypi", help="the index JSON base")
    arguments = parser.parse_args(argv)
    try:
        manifest = read_manifest(arguments.manifest)
        listed = listed_files(arguments.index_url, arguments.version)
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as error:
        sys.stderr.write(f"reconcile: {error}\n")
        return 1
    problems = [
        f"the index lists {name}, which the manifest does not hold"
        for name in sorted(listed)
        if name not in manifest
    ]
    problems += [
        f"the index lists {name} with sha256 {listed[name]}, the manifest records {manifest[name]}"
        for name in sorted(listed)
        if name in manifest and listed[name] != manifest[name]
    ]
    if problems:
        for problem in problems:
            sys.stderr.write(f"reconcile: {problem}\n")
        return 1
    remaining = sorted(name for name in manifest if name not in listed)
    try:
        arguments.out.mkdir(parents=True, exist_ok=True)
        for name in remaining:
            shutil.copy2(arguments.dist / name, arguments.out / name)
    except OSError as error:
        sys.stderr.write(f"reconcile: cannot stage the files to upload: {error}\n")
        return 1
    line = f"upload={'true' if remaining else 'false'}"
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with Path(output).open("a", encoding="utf-8") as handle:
            handle.write(f"{line}\n")
    else:
        sys.stdout.write(f"{line}\n")
    sys.stdout.write(f"reconcile: already listed {sorted(listed)}; to upload {remaining}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
