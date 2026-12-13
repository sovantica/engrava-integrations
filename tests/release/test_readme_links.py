"""The README's links: every one is absolute, because PyPI shows the file as the project page.

PyPI renders the README byte for byte as the project description and does not rewrite relative
links, so a relative target is a dead link there.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

import pytest

from tests.release._support import tree

if TYPE_CHECKING:
    from pathlib import Path

#: The prefix every link into this repository carries.
REPO_URL = "https://github.com/sovantica/engrava-integrations"

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_CODE_SPAN = re.compile(r"(`+)(?:.+?)\1")
_INLINE = re.compile(r"\]\(\s*(?:<([^>]*)>|([^)\s]*))")
_REFERENCE = re.compile(r"^ {0,3}\[[^\]]+\]:\s*(?:<([^>]*)>|(\S+))")
_AUTOLINK = re.compile(r"<([^\s<>/][^\s<>]*[/.][^\s<>]*)>")
_HTML = re.compile(r"""\b(?:href|src)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>"']+))""", re.IGNORECASE)
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_INTO_REPO = re.compile(rf"^{re.escape(REPO_URL)}/(blob|tree)/main/(?P<path>[^#?]*)")


class Link(NamedTuple):
    """One link target found in a Markdown text."""

    line: int
    target: str


def links(markdown: str) -> list[Link]:
    """Return every link target in ``markdown`` outside fenced code blocks and code spans.

    Covers inline links and images, reference definitions, autolinks and the ``href`` and ``src``
    attributes of HTML.
    """
    found: list[Link] = []
    fence: str | None = None
    for number, raw in enumerate(markdown.splitlines(), start=1):
        opening = _FENCE.match(raw)
        if fence is not None:
            if (
                opening
                and opening.group(1)[0] == fence[0]
                and len(opening.group(1)) >= len(fence)
                and not opening.group(2).strip()
            ):
                fence = None
            continue
        if opening:
            fence = opening.group(1)
            continue
        line = _CODE_SPAN.sub(lambda span: "\0" * len(span.group(0)), raw)
        for pattern in (_INLINE, _REFERENCE, _AUTOLINK, _HTML):
            for match in pattern.finditer(line):
                target = next(group for group in match.groups() if group is not None)
                found.append(Link(number, target))
    return found


def relative_links(markdown: str) -> list[Link]:
    """Return the links whose target is not absolute and not a ``#fragment`` of the same file."""
    return [
        link
        for link in links(markdown)
        if link.target
        and not link.target.startswith(("#", "//"))
        and not _SCHEME.match(link.target)
    ]


def _readme() -> str:
    return (tree() / "README.md").read_text(encoding="utf-8")


def _describe(found: list[Link]) -> str:
    return "\n".join(
        f"README.md:{link.line}: relative link target {link.target!r}" for link in found
    )


def test_the_readme_has_no_relative_link() -> None:
    """Every link in the README is absolute, so it works on the PyPI project page.

    Expected: no inline link, reference definition, autolink or HTML href or src names a
    relative path; a ``#fragment`` of the same file is allowed.
    Source: PyPI shows the README as the project description and does not rewrite relative links.
    """
    found = relative_links(_readme())
    assert not found, _describe(found)


def missing_repo_links(markdown: str, root: Path) -> tuple[int, list[str]]:
    """Return how many links point into this repository, and the ones whose path ``root`` lacks."""
    missing: list[str] = []
    checked = 0
    for link in links(markdown):
        match = _INTO_REPO.match(link.target)
        if match is None:
            continue
        checked += 1
        path = root / match.group("path")
        exists = path.is_dir() if match.group(1) == "tree" else path.is_file()
        if not exists:
            missing.append(f"README.md:{link.line}: {link.target!r} names no such path")
    return checked, missing


def test_every_absolute_link_into_this_repository_names_a_path_that_exists() -> None:
    """A link into this repository on ``main`` points at something the working tree holds.

    Expected: each ``blob/main/<path>`` names a file and each ``tree/main/<path>`` a directory.
    Source: the links are absolute so that they work off GitHub, which makes a typo in the path
    invisible until a reader follows it.
    """
    checked, missing = missing_repo_links(_readme(), tree())
    assert checked, "the README links nowhere into this repository"
    assert not missing, "\n".join(missing)


def test_a_link_into_this_repository_to_a_missing_path_is_reported(tmp_path: Path) -> None:
    """A planted link to a file the tree lacks, a file named as a tree and a directory named as a
    blob are each reported; links to what exists are not.
    """
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "real.md").write_text("x", encoding="utf-8")
    planted = "\n".join(
        [
            f"[a]({REPO_URL}/blob/main/docs/nope.md)",
            f"[b]({REPO_URL}/tree/main/docs/real.md)",
            f"[c]({REPO_URL}/blob/main/docs)",
            f"[d]({REPO_URL}/blob/main/docs/real.md#section)",
            f"[e]({REPO_URL}/tree/main/docs)",
            "[f](https://example.org/blob/main/elsewhere)",
        ]
    )
    checked, missing = missing_repo_links(planted, tmp_path)
    assert checked == 5
    assert [entry.split(":")[1] for entry in missing] == ["1", "2", "3"]


@pytest.mark.parametrize(
    ("planted", "target"),
    [
        pytest.param("See [the guide](docs/guide.md) now.", "docs/guide.md", id="inline-link"),
        pytest.param("See [g](./docs/guide.md#top).", "./docs/guide.md#top", id="dot-slash"),
        pytest.param("See [the guide](/docs/guide.md).", "/docs/guide.md", id="root-relative"),
        pytest.param("![logo](assets/logo.png)", "assets/logo.png", id="inline-image"),
        pytest.param("[guide]: docs/guide.md", "docs/guide.md", id="reference-definition"),
        pytest.param('<img src="assets/logo.png" alt="logo">', "assets/logo.png", id="img-src"),
        pytest.param("<a href='docs/guide.md'>guide</a>", "docs/guide.md", id="html-href"),
        pytest.param("<docs/guide.md>", "docs/guide.md", id="autolink"),
    ],
)
def test_a_planted_relative_link_is_found(planted: str, target: str) -> None:
    """Each way of writing a relative link is reported with its line and target."""
    found = relative_links(f"intro\n\n{planted}\n")
    assert found == [Link(3, target)]
    assert f"README.md:3: relative link target {target!r}" in _describe(found)


@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param("[a](#compatibility)", id="fragment"),
        pytest.param(f"[a]({REPO_URL}/blob/main/LICENSE)", id="absolute-inline"),
        pytest.param("[a]: https://example.org/x", id="absolute-reference"),
        pytest.param("<https://example.org/x>", id="absolute-autolink"),
        pytest.param("<mailto:someone@example.org>", id="mailto-autolink"),
        pytest.param('<img src="https://example.org/logo.png">', id="absolute-img"),
        pytest.param("Use `[a](docs/guide.md)` in a span.", id="code-span"),
        pytest.param('```md\n[a](docs/guide.md)\n<img src="x.png">\n```', id="backtick-fence"),
        pytest.param("~~~\n[a](docs/guide.md)\n~~~", id="tilde-fence"),
        pytest.param("````\n```\n[a](docs/guide.md)\n```\n````", id="nested-fence"),
    ],
)
def test_an_absolute_link_a_fragment_or_code_is_not_reported(allowed: str) -> None:
    """Absolute targets, same-file fragments and anything inside code are not links to report."""
    assert relative_links(f"intro\n\n{allowed}\n") == []


def test_a_link_after_a_closed_fence_is_still_checked() -> None:
    """A fence ends where it closes: text after it is read again."""
    found = relative_links("```\n[a](inside.md)\n```\n[b](outside.md)\n")
    assert found == [Link(4, "outside.md")]
