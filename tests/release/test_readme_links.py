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
#: A code span runs from a run of backticks to the next run of the same length, within one block:
#: it may cross a line end, but not a block boundary (see ``_block_starts``).
_CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.DOTALL)
#: Lines that end the block before them and start one of their own.
_BLOCK_START = re.compile(r"^ {0,3}(?:#{1,6}(?:[ \t]|$)|[-*+][ \t]|\d{1,9}[.)][ \t])")
#: Lines that are a whole block of their own: the next line starts another.
_WHOLE_BLOCK = re.compile(r"^ {0,3}(?:#{1,6}(?:[ \t]|$)|(?:-[ \t]*|\*[ \t]*|_[ \t]*){3,}$)")
_INLINE = re.compile(r"\]\(\s*(?:<([^>]*)>|([^)\s]*))")
#: A reference definition's destination is on its line or on the next one.
_REFERENCE = re.compile(r"^ {0,3}\[[^\]\n]+\]:[ \t]*\n?[ \t]*(?:<([^>\n]*)>|(\S+))", re.MULTILINE)
_AUTOLINK = re.compile(r"<([^\s<>/][^\s<>]*[/.][^\s<>]*)>")
_HTML = re.compile(r"""\b(?:href|src)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>"']+))""", re.IGNORECASE)
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_INTO_REPO = re.compile(rf"^{re.escape(REPO_URL)}/(blob|tree)/main/(?P<path>[^#?]*)")


class Link(NamedTuple):
    """One link target found in a Markdown text."""

    line: int
    target: str


def _without_fences(markdown: str) -> str:
    """Return ``markdown`` with the lines of fenced code blocks emptied, line count unchanged."""
    kept: list[str] = []
    fence: str | None = None
    for raw in markdown.splitlines():
        opening = _FENCE.match(raw)
        if fence is not None:
            if (
                opening
                and opening.group(1)[0] == fence[0]
                and len(opening.group(1)) >= len(fence)
                and not opening.group(2).strip()
            ):
                fence = None
            kept.append("")
        elif opening:
            fence = opening.group(1)
            kept.append("")
        else:
            kept.append(raw)
    return "\n".join(kept)


def _without_code_spans(text: str) -> str:
    """Return ``text`` with every code span blanked out, line ends kept.

    A span is looked for inside one block at a time. A block ends at a blank line, begins at a
    list item or a blockquote, and a heading or a thematic break is a block by itself.
    """
    blocks: list[list[str]] = [[]]
    previous = ""
    for line in text.split("\n"):
        starts = (
            not line.strip()
            or bool(_BLOCK_START.match(line))
            or bool(_WHOLE_BLOCK.match(line))
            or (line.lstrip().startswith(">") and not previous.lstrip().startswith(">"))
            or bool(_WHOLE_BLOCK.match(previous))
        )
        if starts and blocks[-1]:
            blocks.append([])
        blocks[-1].append(line)
        previous = line
    masked = [
        _CODE_SPAN.sub(lambda span: re.sub(r"[^\n]", "\0", span.group(0)), "\n".join(block))
        for block in blocks
    ]
    return "\n".join(masked)


def links(markdown: str) -> list[Link]:
    """Return every link target in ``markdown`` outside fenced code blocks and code spans.

    Covers inline links and images, reference definitions, autolinks and the ``href`` and ``src``
    attributes of HTML, whether the target sits on the line of its opening or on a later one. Each
    link carries the line its target is written on.
    """
    text = _without_code_spans(_without_fences(markdown))
    found: dict[tuple[int, str], Link] = {}
    for pattern in (_INLINE, _REFERENCE, _AUTOLINK, _HTML):
        for match in pattern.finditer(text):
            index = next(
                i for i in range(1, (pattern.groups or 0) + 1) if match.group(i) is not None
            )
            offset, target = match.start(index), match.group(index)
            found.setdefault((offset, target), Link(text.count("\n", 0, offset) + 1, target))
    return [found[key] for key in sorted(found)]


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


@pytest.mark.parametrize(
    ("planted", "target", "line"),
    [
        pytest.param("[guide](\ndocs/guide.md)", "docs/guide.md", 4, id="inline-destination"),
        pytest.param("[guide](\n   <docs/guide.md>\n)", "docs/guide.md", 4, id="inline-angle"),
        pytest.param("[guide]:\n    docs/guide.md", "docs/guide.md", 4, id="reference-next-line"),
        pytest.param(
            '<img\n  alt="logo"\n  src=\n"assets/logo.png">', "assets/logo.png", 6, id="html-split"
        ),
        pytest.param(
            "<a\nhref\n=\n'docs/guide.md'>x</a>", "docs/guide.md", 6, id="html-name-split"
        ),
    ],
)
def test_a_planted_relative_link_written_across_lines_is_found(
    planted: str, target: str, line: int
) -> None:
    """A link whose destination or attribute value is on a later line is still a link.

    Expected: the target is reported with the source line it is written on.
    """
    assert relative_links(f"intro\n\n{planted}\n") == [Link(line, target)]


@pytest.mark.parametrize(
    "allowed",
    [
        pytest.param("A span `[a](docs/guide.md)\nruns on` here.", id="two-line-span"),
        pytest.param('A span ``[a](docs/guide.md)\n<img src="x.png">\nruns on`` here.', id="three"),
    ],
)
def test_a_link_inside_a_multiline_code_span_is_not_reported(allowed: str) -> None:
    """A code span may run over a line end; what it holds is code, not a link."""
    assert relative_links(f"intro\n\n{allowed}\n") == []


def test_a_backtick_in_one_paragraph_does_not_swallow_the_next() -> None:
    """A code span ends at a blank line, so a lone backtick hides nothing after it."""
    found = relative_links("A stray ` backtick.\n\n[b](outside.md) and `code`.\n")
    assert found == [Link(3, "outside.md")]


def test_a_reference_definition_is_not_taken_from_text_two_lines_down() -> None:
    """A destination is the next token or the next line, not whatever follows a blank line."""
    assert relative_links("[note]:\n\nprose after a blank line\n") == []


@pytest.mark.parametrize(
    ("text", "line"),
    [
        pytest.param(
            "## A stray ` backtick.\n[guide](docs/guide.md) and `code`\n", 2, id="heading"
        ),
        pytest.param(
            "- A stray ` backtick.\n- [guide](docs/guide.md) and `code`\n", 2, id="list-items"
        ),
        pytest.param(
            "1. A stray ` backtick.\n2. [guide](docs/guide.md) and `code`\n", 2, id="numbered"
        ),
        pytest.param("> A stray ` backtick.\n\n[guide](docs/guide.md) and `code`\n", 3, id="quote"),
        pytest.param("A stray `.\n***\n[guide](docs/guide.md) and `code`\n", 3, id="break"),
        pytest.param("Text ` here\n# Title\n[guide](docs/guide.md) `code`\n", 3, id="into-heading"),
    ],
)
def test_a_code_span_does_not_cross_a_block_boundary(text: str, line: int) -> None:
    """A stray backtick in one block hides nothing in the next.

    Expected: a heading line, a list-item start, a blockquote start, a thematic break and a blank
    line each end a code span's reach, so the link after the boundary is still reported.
    """
    assert relative_links(text) == [Link(line, "docs/guide.md")]


def test_two_links_with_one_target_on_one_line_are_two_findings() -> None:
    """Overlapping recognisers collapse, but two written occurrences do not."""
    found = relative_links("[a](docs/guide.md) [b](docs/guide.md)\n")
    assert found == [Link(1, "docs/guide.md"), Link(1, "docs/guide.md")]


def test_one_link_matched_by_two_recognisers_is_one_finding() -> None:
    """An angle-bracket destination is both an inline destination and an autolink."""
    assert relative_links("[a](<docs/guide.md>)\n") == [Link(1, "docs/guide.md")]
