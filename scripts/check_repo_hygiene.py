#!/usr/bin/env python3
"""Repo hygiene: the two things that go wrong here without anyone noticing.

Run as one arm of `make gate`. Whether that gate also runs a linter, a type checker
or a test suite is the Makefile's business; this file makes no claim about it.

1. **A tracked JSON file that does not parse.** JSON is how this project describes
   itself to the tools that read it. A file that does not parse is not a style
   problem; it is a description nothing can load.

2. **The seam paragraph drifting.** The boundary between `engrava-integrations` and the
   repositories that own the neighbouring seams is a standing condition, not a one-time note:
   a catch-all name widens unless something keeps saying what it does not cover.
   `docs/seam-boundary.md` holds the wording between two markers, `README.md` must
   carry it, and the digest below pins it.

   **What this proves, and what it does not.** It catches drift inside this
   repository: changing `README.md` alone fails, and changing `README.md` and
   `docs/seam-boundary.md` together still fails. It does **not** establish that the
   sibling repository carries the same paragraph, and a single change that also
   edits the constant below passes. A constant living in the repository under test
   cannot be that repository's own authority over a shared boundary. Comparing the
   repositories against each other would have to run outside both; none runs today.

   It also checks presence, not surroundings: a README carrying the paragraph and
   qualifying it two lines later passes. No text comparison settles that; review
   does.

Exit code 0 = clean, 1 = at least one finding.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

CANONICAL_FILE = Path("docs/seam-boundary.md")
CANONICAL_START = "<!-- canonical:start -->"
CANONICAL_END = "<!-- canonical:end -->"
README = Path("README.md")

# SHA-256 of the normalised paragraph. It is a tripwire against drift, not an
# authority: see the module docstring.
CANONICAL_DIGEST = "3a1db56a67cc832aa684b7d603984fe8f970f8c29dad6a9eccdc3ae55eb617ac"


def repo_root() -> Path:
    """Return the root of the checkout THIS FILE lives in, whatever the cwd is.

    Deliberately derived from `__file__` rather than from `git rev-parse` in the
    current directory: those two are the same thing only when the caller happens to
    stand inside this repository. Run from inside a different checkout, the git
    answer would name that other repository, and the gate would cheerfully inspect
    the wrong tree -- and possibly pass. The file knows where it is; the cwd does not.
    """
    root = Path(__file__).resolve().parent.parent
    if not (root / ".git").exists():
        sys.stderr.write(
            f"repo hygiene: {root} does not look like a checkout (no .git). This "
            "script expects to sit in <repo>/scripts/.\n"
        )
        raise SystemExit(1)
    return root


def tracked_files(root: Path) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        check=False,
        capture_output=True,
        text=True,
        cwd=root,
    )
    if out.returncode != 0:
        sys.stderr.write(
            f"repo hygiene: could not list tracked files in {root} "
            f"(git said: {out.stderr.strip() or 'no output'}).\n"
        )
        raise SystemExit(1)
    return [root / name for name in out.stdout.split("\0") if name]


def normalise(text: str) -> str:
    """Collapse the differences that are formatting rather than wording.

    Leading blockquote markers and any run of whitespace (including line breaks)
    become a single space, so a paragraph quoted in README.md and hard-wrapped at
    a different column still compares equal to the canonical source. Nothing else
    is touched: punctuation, capitalisation and the words themselves must match.
    """
    stripped = "\n".join(re.sub(r"^\s*>\s?", "", line) for line in text.splitlines())
    return re.sub(r"\s+", " ", stripped).strip()


def check_json(root: Path, problems: list[str]) -> int:
    checked = 0
    for path in tracked_files(root):
        if path.suffix != ".json":
            continue
        checked += 1
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"{path.relative_to(root)}: {exc}")
    return checked


def check_seam(root: Path, problems: list[str]) -> None:
    canonical_path = root / CANONICAL_FILE
    readme_path = root / README

    for path in (canonical_path, readme_path):
        if not path.is_file():
            problems.append(f"{path.relative_to(root)}: missing")
            return

    source = canonical_path.read_text(encoding="utf-8")
    start = source.find(CANONICAL_START)
    end = source.find(CANONICAL_END)
    if start == -1 or end == -1 or end < start:
        problems.append(
            f"{CANONICAL_FILE}: the canonical markers are missing or out of order "
            f"({CANONICAL_START} ... {CANONICAL_END})"
        )
        return

    canonical = normalise(source[start + len(CANONICAL_START) : end])
    if not canonical:
        problems.append(f"{CANONICAL_FILE}: the canonical block is empty")
        return

    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if digest != CANONICAL_DIGEST:
        problems.append(
            f"{CANONICAL_FILE}: the canonical block does not match the pinned digest "
            f"({digest} != {CANONICAL_DIGEST}). This wording is shared with a sibling "
            f"repository, so revising it is a decision taken across both, not a local "
            f"edit. Editing CANONICAL_DIGEST to match would silence this check without "
            f"taking that decision."
        )

    if canonical not in normalise(readme_path.read_text(encoding="utf-8")):
        problems.append(
            f"{README}: does not carry the seam paragraph from {CANONICAL_FILE} verbatim"
        )


def main() -> int:
    root = repo_root()
    problems: list[str] = []

    checked = check_json(root, problems)
    check_seam(root, problems)

    if problems:
        print("repo hygiene: FAILED", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print(f"repo hygiene: OK ({checked} tracked JSON file(s) parse; seam paragraph in place)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
