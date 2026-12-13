# This directory holds scripts, not a package; scripts import this module by sibling path.
# ruff: noqa: INP001
"""Read ``release-target.json``, the version the open release branch intends to publish.

Shared by the release scripts that compare something against the declared target. The
file is a single JSON object with a ``version`` key holding a bare ``MAJOR.MINOR.PATCH``
string. It is read strictly: a missing file, a symbolic link, a document that is not an
object, and a version that is not a plain semantic version are all refused, because each
would let a check pass against something this checkout never declared.
"""

from __future__ import annotations

import json
import re
import stat
from pathlib import Path

TARGET_FILENAME = "release-target.json"

# Spelled out rather than ``\d+``: ``\d`` also matches digits of other scripts, and a leading
# zero would let "01.2.3" and "1.2.3" read as the same release. ``\Z`` rather than ``$``
# because ``$`` accepts a trailing newline.
_NUMBER = r"(?:0|[1-9][0-9]{0,17})"
VERSION_PATTERN = re.compile(rf"({_NUMBER})\.({_NUMBER})\.({_NUMBER})\Z")


class TargetError(RuntimeError):
    """The declared target, or a version compared against it, is unusable."""


def repo_root() -> Path:
    """Return the root of the checkout this script lives in, whatever the working directory is."""
    return Path(__file__).resolve().parents[2]


def require_version(text: str, *, what: str) -> str:
    """Return ``text`` unchanged when it is a bare ``MAJOR.MINOR.PATCH`` version, else raise."""
    if VERSION_PATTERN.fullmatch(text) is None:
        message = f"{what} {text!r} is not a bare MAJOR.MINOR.PATCH version"
        raise TargetError(message)
    return text


def read_declared_target(root: Path | None = None) -> str:
    """Return the version ``release-target.json`` declares.

    Raises:
        TargetError: the file is missing, is a symbolic link or another irregular file,
            cannot be parsed, is not an object with a string ``version``, or holds a
            version that is not a bare ``MAJOR.MINOR.PATCH``.

    """
    path = (root if root is not None else repo_root()) / TARGET_FILENAME
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as error:
        message = f"{path} does not exist; a release needs a declared target"
        raise TargetError(message) from error
    except OSError as error:
        message = f"cannot stat {path}: {error}"
        raise TargetError(message) from error
    if stat.S_ISLNK(mode):
        message = f"{path} is a symbolic link; the declared target must be a regular file"
        raise TargetError(message)
    if not stat.S_ISREG(mode):
        message = f"{path} is not a regular file"
        raise TargetError(message)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        message = f"cannot read {path}: {error}"
        raise TargetError(message) from error
    if not isinstance(document, dict) or not isinstance(document.get("version"), str):
        message = f"{path} must be a JSON object with a string 'version'"
        raise TargetError(message)
    return require_version(document["version"], what=f"{TARGET_FILENAME} version")
