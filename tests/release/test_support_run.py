"""The release tests' ``run`` helper shows a command's output even when it is not UTF-8."""

from __future__ import annotations

import sys

from tests.release._support import run


def test_output_that_is_not_utf8_is_decoded_not_raised() -> None:
    """A failing command's message must reach the test, not a decoding error.

    Expected: stderr holding the byte 0xff comes back as text with U+FFFD in its place, whatever the
    locale's own encoding is.
    Source: the helper's contract: output is decoded leniently.
    """
    code = "import sys; sys.stderr.buffer.write(b'bad \\xff name'); sys.exit(3)"
    result = run([sys.executable, "-c", code])
    assert result.returncode == 3
    assert result.stderr == "bad � name"
