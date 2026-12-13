#!/usr/bin/env python3
# The only URL opened is the REST API base this script is given, over http(s).
# ruff: noqa: S310
"""Check that the release tag's tree on GitHub is the tree the archives were built from.

The build records the tree it built from in ``release-records/release-tree.txt``, before
the release commit exists. The release commit adds nothing but those files, so the tree of
the commit that tag ``v<version>`` finally names must equal the recorded one. This reads
the tag through the GitHub REST API, ``tag`` to ``commit`` to ``tree``, following an
annotated tag's object if there is one, and fails on any difference. No checkout is needed,
so the publish job never holds the source.

The API token is read from ``GITHUB_TOKEN`` when set; a public repository answers without
one at a lower rate limit.

Usage::

    python scripts/release/check_tag_tree.py --repository OWNER/NAME --version 0.1.0 \
        --recorded artefact/release-records/release-tree.txt

Exit status: 0 when the tag's tree equals the recorded tree; 1 on a difference, an API
failure, or an unreadable record.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

_SHA = re.compile(r"[0-9a-f]{40}\Z")
_MAX_TAG_DEPTH = 5


def _get(api: str, path: str) -> dict[str, object]:
    request = urllib.request.Request(
        f"{api.rstrip('/')}/{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "engrava-integrations-release",
        },
    )
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        document = json.load(response)
    if not isinstance(document, dict):
        message = f"{path}: the API did not answer with an object"
        raise TypeError(message)
    return document


def _object(document: dict[str, object], path: str) -> tuple[str, str]:
    reference = document.get("object")
    if not isinstance(reference, dict):
        message = f"{path}: the answer has no 'object'"
        raise TypeError(message)
    kind, sha = reference.get("type"), reference.get("sha")
    if not isinstance(kind, str) or not isinstance(sha, str):
        message = f"{path}: the answer's object has no type and sha"
        raise TypeError(message)
    return kind, sha


def tag_tree(api: str, repository: str, version: str) -> str:
    """Return the tree sha of the commit that ``v<version>`` names."""
    path = f"repos/{repository}/git/ref/tags/v{version}"
    kind, sha = _object(_get(api, path), path)
    for _ in range(_MAX_TAG_DEPTH):
        if kind != "tag":
            break
        path = f"repos/{repository}/git/tags/{sha}"
        kind, sha = _object(_get(api, path), path)
    if kind != "commit":
        message = f"tag v{version} names a {kind}, not a commit"
        raise ValueError(message)
    path = f"repos/{repository}/git/commits/{sha}"
    tree = _get(api, path).get("tree")
    tree_sha = tree.get("sha") if isinstance(tree, dict) else None
    if not isinstance(tree_sha, str):
        message = f"{path}: the commit has no tree"
        raise TypeError(message)
    return tree_sha


def read_recorded_tree(path: Path) -> str:
    """Return the tree sha recorded in ``path``, raising ``ValueError`` when it holds none."""
    recorded = path.read_text(encoding="utf-8").strip()
    if _SHA.fullmatch(recorded) is None:
        message = f"{path} does not hold a tree sha: {recorded!r}"
        raise ValueError(message)
    return recorded


def main(argv: list[str] | None = None) -> int:
    """Compare the tag's tree with the recorded one."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--repository", required=True, help="OWNER/NAME")
    parser.add_argument("--version", required=True, help="the release version, without a 'v'")
    parser.add_argument("--recorded", required=True, type=Path, help="the recorded tree file")
    parser.add_argument("--api-url", default="https://api.github.com", help="the REST API base")
    arguments = parser.parse_args(argv)
    try:
        recorded = read_recorded_tree(arguments.recorded)
        observed = tag_tree(arguments.api_url, arguments.repository, arguments.version)
    except (OSError, ValueError, TypeError, urllib.error.URLError) as error:
        sys.stderr.write(f"tag tree check: {error}\n")
        return 1
    if observed != recorded:
        sys.stderr.write(
            f"tag tree check: tag v{arguments.version} has tree {observed}, but the archives "
            f"were built from tree {recorded}\n"
        )
        return 1
    sys.stdout.write(f"tag tree check: tag v{arguments.version} has the recorded tree {recorded}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
