"""The release workflow and the script describe the publish gate they run."""

from __future__ import annotations

import re

from tests.release._publish_denylist_support import ENV_NAME, REPO_ROOT, SCRIPT_PATH

RELEASE_PATH = REPO_ROOT / ".github" / "workflows" / "release.yml"
SOURCE_COMMIT = re.compile(r"[Pp]orted from engrava at ``[0-9a-f]{40}``")


def _header() -> str:
    """Return the leading comment block of the release workflow."""
    lines = RELEASE_PATH.read_text(encoding="utf-8").splitlines()
    block = []
    for line in lines:
        if not line.startswith("#"):
            break
        block.append(line.lstrip("#"))
    return " ".join(" ".join(block).split())


class TestScriptDocstring:
    def test_it_records_the_commit_it_was_ported_from(self) -> None:
        text = " ".join(SCRIPT_PATH.read_text(encoding="utf-8").split())
        assert SOURCE_COMMIT.search(text)

    def test_it_names_the_variable_and_the_three_modes_and_the_exit_codes(self) -> None:
        text = SCRIPT_PATH.read_text(encoding="utf-8")
        for needle in (ENV_NAME, "--tree --history", "--wheel", "--sdist", "--changelog", "--run"):
            assert needle in text
        for code in ("``0``", "``1``", "``2``"):
            assert code in text


class TestReleaseWorkflowHeader:
    def test_it_names_the_secret_and_the_script(self) -> None:
        header = _header()
        assert ENV_NAME in header
        assert "scripts/check_publish_denylist.py" in header

    def test_it_says_a_missing_secret_fails_the_job(self) -> None:
        assert "A missing or empty secret fails the job" in _header()

    def test_it_states_the_one_timing_limit(self) -> None:
        assert "only after it returns" in _header()
