"""Where the publish gate sits in the release workflow and the release config, and what those
configured commands do when run.

The workflow and the config are parsed. The commands are then taken from them as written and run
against a stand-in for ``build.sh`` and stand-in archives, with a sentinel behind them that stands
for publication: the next ``prepare`` command. Every term is invented (see
``_publish_denylist_support``).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import pytest

from tests.release._publish_denylist_support import (
    DENYLIST,
    ENV_NAME,
    REPO_ROOT,
    SCRIPT_PATH,
    SCRIPT_RELATIVE,
    SHORT_TERM,
    SINGLE_TERM,
    assert_no_term,
    clean_environment,
    clean_repo,
    commit,
    git,
    make_sdist,
    make_wheel,
    write_tracked,
)
from tests.release._support import linux_only, load_workflow

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

VERSION = "1.2.3"
WHEEL = f"engrava_integrations-{VERSION}-py3-none-any.whl"
SDIST = f"engrava_integrations-{VERSION}.tar.gz"
SECRET_REFERENCE = "${{ secrets.PUBLISH_DENYLIST }}"  # noqa: S105
SCAN_STEP = "Scan the tracked tree and the commit history for private names"
RELEASE_STEP = "Run semantic-release"
BUILD_COMMAND_TEXT = (
    f"python {SCRIPT_RELATIVE} --run -- bash scripts/release/build.sh ${{nextRelease.version}}"
)
SCAN_COMMAND_TEXT = (
    f"python {SCRIPT_RELATIVE} --wheel dist/engrava_integrations-${{nextRelease.version}}"
    "-py3-none-any.whl --sdist dist/engrava_integrations-${nextRelease.version}.tar.gz "
    "--changelog CHANGELOG.md"
)
#: Stands for publication: the ``prepare`` command that follows the gate.
SENTINEL = "NEXT_PREPARE_COMMAND_REACHED"
STEP_KEYS = {"name", "shell", "env", "run"}

pytestmark = linux_only


# -- the files, parsed ---------------------------------------------------------------------


def _release_steps() -> list[dict[str, Any]]:
    steps = load_workflow("release.yml")["jobs"]["release"]["steps"]
    assert isinstance(steps, list)
    return cast("list[dict[str, Any]]", steps)


def _step(name: str) -> dict[str, Any]:
    matching = [step for step in _release_steps() if step.get("name") == name]
    assert len(matching) == 1, f"expected exactly one step named {name!r}"
    return matching[0]


def _step_names() -> list[str]:
    return [str(step["name"]) for step in _release_steps()]


def _plugins() -> list[Any]:
    config = json.loads((REPO_ROOT / ".releaserc.json").read_text(encoding="utf-8"))
    plugins = config["plugins"]
    assert isinstance(plugins, list)
    return plugins


def _plugin_name(plugin: Any) -> str:  # noqa: ANN401
    return str(plugin if isinstance(plugin, str) else plugin[0])


def _prepare_entries() -> list[tuple[int, str]]:
    """Return the position and command of every exec plugin, in order."""
    return [
        (index, plugin[1]["prepareCmd"])
        for index, plugin in enumerate(_plugins())
        if _plugin_name(plugin) == "@semantic-release/exec"
    ]


def _entry_for(marker: str) -> tuple[int, str]:
    matching = [(index, cmd) for index, cmd in _prepare_entries() if marker in cmd]
    assert len(matching) == 1, f"expected exactly one prepare command containing {marker!r}"
    return matching[0]


def _build_entry() -> tuple[int, str]:
    return _entry_for("scripts/release/build.sh")


def _scan_entry() -> tuple[int, str]:
    return _entry_for("--wheel")


class TestReleaseWorkflow:
    def test_the_job_checks_out_the_full_history_first(self) -> None:
        first = _release_steps()[0]
        assert first["uses"].startswith("actions/checkout@")
        assert first["with"]["fetch-depth"] == 0

    def test_the_scan_is_the_first_step_that_runs_a_command_and_comes_before_semantic_release(
        self,
    ) -> None:
        names = _step_names()
        with_run = [step["name"] for step in _release_steps() if "run" in step]
        assert with_run[0] == SCAN_STEP
        assert names.index("Checkout") < names.index(SCAN_STEP) < names.index(RELEASE_STEP)
        assert names.index(SCAN_STEP) < names.index("Generate the release app token")

    def test_the_scan_step_runs_the_tree_and_history_scan(self) -> None:
        assert _step(SCAN_STEP)["run"] == f"python3 {SCRIPT_RELATIVE} --tree --history"

    def test_semantic_release_runs_through_the_wrapper_with_the_list(self) -> None:
        assert _step(RELEASE_STEP)["run"] == (
            f"python {SCRIPT_RELATIVE} --run --pass-denylist -- npx semantic-release"
        )

    def test_the_variable_is_set_on_exactly_the_two_release_job_steps(self) -> None:
        holders = [step["name"] for step in _release_steps() if ENV_NAME in step.get("env", {})]
        assert holders == [SCAN_STEP, RELEASE_STEP]
        for name in holders:
            assert _step(name)["env"][ENV_NAME] == SECRET_REFERENCE

    def test_the_secret_is_named_nowhere_else_in_the_workflow(self) -> None:
        workflow = load_workflow("release.yml")
        text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        assert text.count(SECRET_REFERENCE) == 2
        assert "env" not in workflow
        assert all(ENV_NAME not in job.get("env", {}) for job in workflow["jobs"].values())

    def test_the_publish_job_does_not_get_the_variable(self) -> None:
        publish = load_workflow("release.yml")["jobs"]["publish"]
        assert ENV_NAME not in json.dumps(publish)

    @pytest.mark.parametrize("name", [SCAN_STEP, RELEASE_STEP])
    def test_nothing_on_the_step_can_skip_it_or_excuse_its_failure(self, name: str) -> None:
        step = _step(name)
        assert set(step) <= STEP_KEYS
        assert step["shell"] == "bash"
        assert "||" not in step["run"]
        assert "true" not in step["run"].split()

    def test_no_script_that_reaches_a_container_names_the_variable(self) -> None:
        for path in sorted((REPO_ROOT / "scripts" / "release").iterdir()):
            if path.is_file():
                assert ENV_NAME not in path.read_text(encoding="utf-8"), path.name


class TestReleaseConfig:
    def test_the_build_entry_runs_through_the_wrapper_without_the_list(self) -> None:
        _, command = _build_entry()
        assert command == BUILD_COMMAND_TEXT
        assert "--pass-denylist" not in (REPO_ROOT / ".releaserc.json").read_text(encoding="utf-8")

    def test_the_scan_entry_is_the_explicit_scan_of_the_two_archives_and_the_changelog(
        self,
    ) -> None:
        assert _scan_entry()[1] == SCAN_COMMAND_TEXT

    def test_the_scan_entry_sits_directly_after_the_build_and_before_the_git_plugin(self) -> None:
        build, _ = _build_entry()
        scan, _ = _scan_entry()
        names = [_plugin_name(plugin) for plugin in _plugins()]
        assert scan == build + 1
        assert names.index("@semantic-release/git") == scan + 1

    def test_the_build_comes_after_the_four_earlier_gates(self) -> None:
        commands = [command for _, command in _prepare_entries()]
        assert commands.index(BUILD_COMMAND_TEXT) == 3
        assert commands[:3] == [
            "python scripts/release/check_target.py ${nextRelease.version}",
            "python scripts/release/write_version.py ${nextRelease.version}",
            (
                "python scripts/release/check_compatibility_record.py "
                "--release ${nextRelease.version} --online --frozen"
            ),
        ]


# -- the configured commands, run -----------------------------------------------------------

STUB_BUILD = """\
#!/usr/bin/env bash
set -euo pipefail
echo "$1" > built_version.txt
echo "${PUBLISH_DENYLIST+set}" > child_env.txt
mkdir -p dist
cp "$STUB_STAGED"/*.whl "$STUB_STAGED"/*.tar.gz dist/
cp "$STUB_STAGED/CHANGELOG.md" CHANGELOG.md
if [ -n "${STUB_UNREADABLE:-}" ]; then chmod 000 "dist/$STUB_UNREADABLE"; fi
printf '%s\\n' "${STUB_STDOUT:-build ok}"
if [ -n "${STUB_STDERR:-}" ]; then printf '%s\\n' "$STUB_STDERR" >&2; fi
exit "${STUB_STATUS:-0}"
"""

# The earlier gates are not under test; each is a stand-in that succeeds.
STUB_GATE = "import sys\n"

# What semantic-release does with the prepare entries: walk the plugins of .releaserc.json in
# order, run each exec plugin's prepareCmd, as written there, through a shell, stop at the first
# one that fails, and at the git plugin, where the release commit and the tag would follow, execute
# the sentinel. That is a real command: it writes a marker file, which no failed gate reaches.
STUB_NPX = f"""\
#!{sys.executable}
import json, pathlib, subprocess, sys
pathlib.Path("npx_started.txt").write_text("started\\n")
plugins = json.loads(pathlib.Path(".releaserc.json").read_text())["plugins"]
for plugin in plugins:
    name = plugin if isinstance(plugin, str) else plugin[0]
    if name == "@semantic-release/git":
        pathlib.Path("published.txt").write_text("{SENTINEL}\\n")
        break
    if name != "@semantic-release/exec":
        continue
    command = plugin[1]["prepareCmd"].replace("${{nextRelease.version}}", "{VERSION}")
    with pathlib.Path("order.txt").open("a") as log:
        log.write(command + "\\n")
    done = subprocess.run(["/bin/sh", "-c", command], check=False)
    with pathlib.Path("status.txt").open("a") as log:
        log.write(str(done.returncode) + " " + command + "\\n")
    if done.returncode:
        sys.exit(done.returncode)
"""


@dataclass
class Outcome:
    """What a run of configured commands did."""

    code: int
    stdout: str
    stderr: str
    reached: bool


@pytest.fixture
def shim(tmp_path: Path) -> Path:
    """A directory whose ``python``, ``python3`` and ``npx`` are what the release runner has."""
    directory = tmp_path / "shim"
    directory.mkdir()
    (directory / "python").symlink_to(sys.executable)
    (directory / "python3").symlink_to(sys.executable)
    npx = directory / "npx"
    npx.write_text(STUB_NPX, encoding="utf-8")
    npx.chmod(0o755)
    return directory


@pytest.fixture
def staged(tmp_path: Path) -> Path:
    """Clean stand-in archives and changelog, which the stand-in build copies into ``dist/``."""
    directory = tmp_path / "staged"
    directory.mkdir()
    make_wheel(
        directory / WHEEL,
        {"pkg/__init__.py": "VALUE = 1\n", "pkg-1.2.3.dist-info/METADATA": "x\n"},
    )
    make_sdist(directory / SDIST, {"pkg-1.2.3/PKG-INFO": "x\n", "pkg-1.2.3/pkg.py": "VALUE = 1\n"})
    (directory / "CHANGELOG.md").write_text("# Changelog\n\n- a clean entry\n", encoding="utf-8")
    return directory


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A directory shaped like the checkout: the gate, the stand-in build and the release config."""
    root = tmp_path / "checkout"
    (root / "scripts" / "release").mkdir(parents=True)
    shutil.copy(SCRIPT_PATH, root / SCRIPT_RELATIVE)
    shutil.copy(REPO_ROOT / ".releaserc.json", root / ".releaserc.json")
    build = root / "scripts" / "release" / "build.sh"
    build.write_text(STUB_BUILD, encoding="utf-8")
    build.chmod(0o755)
    for gate in ("check_target", "write_version", "check_compatibility_record"):
        (root / "scripts" / "release" / f"{gate}.py").write_text(STUB_GATE, encoding="utf-8")
    return root


def _environment(shim: Path, denylist: str | None, extra: Mapping[str, str]) -> dict[str, str]:
    env = clean_environment(denylist)
    env["PATH"] = f"{shim}:{env.get('PATH', '')}"
    env.update(extra)
    return env


def _sh(command: str, root: Path, env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    """Run a configured command the way the exec plugin does: through ``/bin/sh -c``."""
    return subprocess.run(  # noqa: S603
        ["/bin/sh", "-c", command.replace("${nextRelease.version}", VERSION)],
        cwd=root,
        env=dict(env),
        capture_output=True,
        text=True,
        check=False,
    )


def _release(
    root: Path,
    shim: Path,
    staged: Path,
    denylist: str | None = DENYLIST,
    **stub: str,
) -> Outcome:
    """Run the release workflow's own command; the stub ``npx`` walks the release config.

    ``reached`` is whether the sentinel, which the stub runs at the git plugin, wrote its marker.
    """
    env = _environment(shim, denylist, {"STUB_STAGED": str(staged), **stub})
    done = _sh(_step(RELEASE_STEP)["run"], root, env)
    return Outcome(done.returncode, done.stdout, done.stderr, (root / "published.txt").exists())


BUILD_RUN = BUILD_COMMAND_TEXT.replace("${nextRelease.version}", VERSION)
SCAN_RUN = SCAN_COMMAND_TEXT.replace("${nextRelease.version}", VERSION)


def _statuses(root: Path) -> list[tuple[int, str]]:
    """Return the status of every prepare command the stub ``npx`` ran, in order."""
    path = root / "status.txt"
    if not path.exists():
        return []
    rows = [line.split(" ", 1) for line in path.read_text(encoding="utf-8").splitlines()]
    return [(int(code), command) for code, command in rows]


def _last_gate(root: Path) -> tuple[int, str]:
    """Return the status and command of the last prepare command that ran."""
    return _statuses(root)[-1]


def _plant(directory: Path, kind: str, term: str = SINGLE_TERM) -> None:
    """Put ``term`` into one of the staged files."""
    if kind == "wheel-content":
        make_wheel(directory / WHEEL, {"pkg/__init__.py": f"NAME = '{term}'\n"})
    elif kind == "wheel-name":
        make_wheel(directory / WHEEL, {f"pkg/{term}.py": "VALUE = 1\n"})
    elif kind == "sdist-content":
        make_sdist(directory / SDIST, {"pkg-1.2.3/pkg.py": f"NAME = '{term}'\n"})
    elif kind == "sdist-name":
        make_sdist(directory / SDIST, {f"pkg-1.2.3/{term}.py": "VALUE = 1\n"})
    elif kind == "changelog":
        (directory / "CHANGELOG.md").write_text(f"# Changelog\n\n- {term}\n", encoding="utf-8")
    else:
        msg = f"unknown kind {kind}"
        raise AssertionError(msg)


FINDINGS = ["wheel-content", "wheel-name", "sdist-content", "sdist-name", "changelog"]


class TestTheReleaseStepWalkingTheConfiguredPrepareEntries:
    """Every case runs ``--run --pass-denylist -- npx semantic-release`` as release.yml has it."""

    def test_a_clean_run_walks_every_entry_in_order_and_reaches_the_sentinel(
        self, checkout: Path, shim: Path, staged: Path
    ) -> None:
        outcome = _release(checkout, shim, staged)
        assert (outcome.code, outcome.reached) == (0, True)
        assert "build ok" in outcome.stdout
        expected = [command for _, command in _prepare_entries()]
        ran = (checkout / "order.txt").read_text(encoding="utf-8").splitlines()
        assert ran == [command.replace("${nextRelease.version}", VERSION) for command in expected]
        assert [code for code, _ in _statuses(checkout)] == [0] * len(expected)
        # The gate's two commands are the last the walk runs before the sentinel.
        assert ran[-2:] == [
            BUILD_COMMAND_TEXT.replace("${nextRelease.version}", VERSION),
            SCAN_COMMAND_TEXT.replace("${nextRelease.version}", VERSION),
        ]
        assert_no_term(outcome.stdout, outcome.stderr)

    def test_the_build_does_not_see_the_list(
        self, checkout: Path, shim: Path, staged: Path
    ) -> None:
        assert _release(checkout, shim, staged).reached
        assert (checkout / "child_env.txt").read_text(encoding="utf-8") == "\n"

    @pytest.mark.parametrize("denylist", [None, "", "\n  \n"], ids=["unset", "empty", "blank"])
    def test_a_missing_secret_exits_two_and_semantic_release_never_starts(
        self, checkout: Path, shim: Path, staged: Path, denylist: str | None
    ) -> None:
        outcome = _release(checkout, shim, staged, denylist)
        assert (outcome.code, outcome.reached) == (2, False)
        assert not (checkout / "npx_started.txt").exists()
        assert not (checkout / "built_version.txt").exists()
        assert_no_term(outcome.stdout, outcome.stderr)

    @pytest.mark.parametrize("kind", FINDINGS)
    def test_a_finding_in_a_generated_archive_or_the_changelog_stops_the_run(
        self, checkout: Path, shim: Path, staged: Path, kind: str
    ) -> None:
        _plant(staged, kind)
        outcome = _release(checkout, shim, staged)
        assert (outcome.code, outcome.reached) == (1, False)
        assert _statuses(checkout)[-1] == (1, BUILD_RUN)
        assert SCAN_RUN not in [command for _, command in _statuses(checkout)]
        assert "build ok" not in outcome.stdout + outcome.stderr
        assert_no_term(outcome.stdout, outcome.stderr)

    @pytest.mark.parametrize("stream", ["STUB_STDOUT", "STUB_STDERR"])
    def test_a_finding_in_the_builds_own_output_stops_the_run_and_is_not_printed(
        self, checkout: Path, shim: Path, staged: Path, stream: str
    ) -> None:
        outcome = _release(checkout, shim, staged, **{stream: f"built {SINGLE_TERM} today"})
        assert (outcome.code, outcome.reached) == (1, False)
        assert _statuses(checkout)[-1] == (1, BUILD_RUN)
        assert SCAN_RUN not in [command for _, command in _statuses(checkout)]
        assert "built" not in outcome.stdout + outcome.stderr
        assert_no_term(outcome.stdout, outcome.stderr)

    @pytest.mark.parametrize("name", [WHEEL, SDIST])
    def test_a_malformed_archive_exits_two_and_stops_the_run(
        self, checkout: Path, shim: Path, staged: Path, name: str
    ) -> None:
        (staged / name).write_bytes(b"this is not an archive")
        outcome = _release(checkout, shim, staged)
        assert (outcome.code, outcome.reached) == (2, False)
        assert _statuses(checkout)[-1] == (2, BUILD_RUN)
        assert SCAN_RUN not in [command for _, command in _statuses(checkout)]
        assert_no_term(outcome.stdout, outcome.stderr)

    @pytest.mark.parametrize("name", [WHEEL, SDIST])
    def test_an_unreadable_archive_exits_two_and_stops_the_run(
        self, checkout: Path, shim: Path, staged: Path, name: str
    ) -> None:
        if os.geteuid() == 0:
            pytest.skip("root can read a file with mode 0")
        try:
            outcome = _release(checkout, shim, staged, STUB_UNREADABLE=name)
        finally:
            (checkout / "dist" / name).chmod(0o644)
        assert (outcome.code, outcome.reached) == (2, False)
        assert _statuses(checkout)[-1] == (2, BUILD_RUN)
        assert SCAN_RUN not in [command for _, command in _statuses(checkout)]
        assert_no_term(outcome.stdout, outcome.stderr)

    def test_a_failing_build_with_clean_output_keeps_its_own_status(
        self, checkout: Path, shim: Path, staged: Path
    ) -> None:
        outcome = _release(checkout, shim, staged, STUB_STATUS="7")
        assert (outcome.code, outcome.reached) == (7, False)
        assert _statuses(checkout)[-1] == (7, BUILD_RUN)
        assert SCAN_RUN not in [command for _, command in _statuses(checkout)]


def _explicit(root: Path, shim: Path, denylist: str | None = DENYLIST) -> Outcome:
    env = _environment(shim, denylist, {})
    done = _sh(_scan_entry()[1], root, env)
    return Outcome(done.returncode, done.stdout, done.stderr, reached=False)


@pytest.fixture
def built(checkout: Path, staged: Path) -> Path:
    """The checkout as the build leaves it: both archives in ``dist/`` and the changelog."""
    (checkout / "dist").mkdir()
    for path in staged.iterdir():
        target = (
            checkout / path.name if path.name == "CHANGELOG.md" else checkout / "dist" / path.name
        )
        shutil.copy(path, target)
    return checkout


class TestTheConfiguredScanOnItsOwn:
    """The inner wrapper would catch these first in the chain, so the scan runs alone here."""

    def test_clean_archives_pass(self, built: Path, shim: Path) -> None:
        outcome = _explicit(built, shim)
        assert outcome.code == 0
        assert_no_term(outcome.stdout, outcome.stderr)

    @pytest.mark.parametrize("kind", FINDINGS)
    def test_a_finding_exits_one_with_an_opaque_record(
        self, built: Path, shim: Path, kind: str
    ) -> None:
        if kind == "changelog":
            _plant(built, kind)
        else:
            _plant(built / "dist", kind)
        outcome = _explicit(built, shim)
        assert outcome.code == 1
        first = outcome.stderr.splitlines()[0]
        assert first.split(":")[0] in {"wheel", "sdist", "changelog"}
        assert first.endswith(": term 2") or "(name): term 2" in first
        assert_no_term(outcome.stdout, outcome.stderr)

    @pytest.mark.parametrize("denylist", [None, ""], ids=["unset", "empty"])
    def test_a_missing_secret_exits_two(
        self, built: Path, shim: Path, denylist: str | None
    ) -> None:
        outcome = _explicit(built, shim, denylist)
        assert outcome.code == 2
        assert_no_term(outcome.stdout, outcome.stderr)

    @pytest.mark.parametrize("name", [WHEEL, SDIST])
    def test_a_malformed_archive_exits_two(self, built: Path, shim: Path, name: str) -> None:
        (built / "dist" / name).write_bytes(b"this is not an archive")
        outcome = _explicit(built, shim)
        assert outcome.code == 2
        assert_no_term(outcome.stdout, outcome.stderr)

    @pytest.mark.parametrize("name", [WHEEL, SDIST])
    def test_a_missing_archive_exits_two(self, built: Path, shim: Path, name: str) -> None:
        (built / "dist" / name).unlink()
        assert _explicit(built, shim).code == 2

    def test_a_missing_changelog_exits_two(self, built: Path, shim: Path) -> None:
        (built / "CHANGELOG.md").unlink()
        assert _explicit(built, shim).code == 2

    @pytest.mark.parametrize("name", [WHEEL, SDIST])
    def test_a_file_the_process_cannot_read_exits_two(
        self, built: Path, shim: Path, name: str
    ) -> None:
        import os

        if os.geteuid() == 0:
            pytest.skip("root can read a file with mode 0")
        path = built / "dist" / name
        path.chmod(0)
        try:
            outcome = _explicit(built, shim)
        finally:
            path.chmod(0o644)
        assert outcome.code == 2
        assert_no_term(outcome.stdout, outcome.stderr)


# -- the tree and history step --------------------------------------------------------------


def _run_scan_step(repo: Path, shim: Path, denylist: str | None = DENYLIST) -> Outcome:
    """Run the scan step's block through the runner's bash template."""
    (repo / "scripts").mkdir(exist_ok=True)
    shutil.copy(SCRIPT_PATH, repo / SCRIPT_RELATIVE)
    git(repo, "add", SCRIPT_RELATIVE)
    commit(repo, "chore: add the gate")
    done = subprocess.run(  # noqa: S603
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", _step(SCAN_STEP)["run"]],  # noqa: S607
        cwd=repo,
        env=_environment(shim, denylist, {}),
        capture_output=True,
        text=True,
        check=False,
    )
    return Outcome(done.returncode, done.stdout, done.stderr, reached=False)


class TestTheTreeAndHistoryStepAsTheWorkflowRunsIt:
    def test_a_clean_repository_passes(self, tmp_path: Path, shim: Path) -> None:
        outcome = _run_scan_step(clean_repo(tmp_path / "repo"), shim)
        assert (outcome.code, outcome.stderr) == (0, "")

    def test_a_term_in_a_tracked_file_exits_one_without_the_term(
        self, tmp_path: Path, shim: Path
    ) -> None:
        repo = clean_repo(tmp_path / "repo")
        write_tracked(repo, "notes.txt", f"see {SINGLE_TERM}\n")
        outcome = _run_scan_step(repo, shim)
        assert outcome.code == 1
        assert_no_term(outcome.stdout, outcome.stderr)

    def test_a_term_in_a_commit_message_exits_one_without_the_term(
        self, tmp_path: Path, shim: Path
    ) -> None:
        repo = clean_repo(tmp_path / "repo")
        commit(repo, f"fix: handle {SHORT_TERM} and {SINGLE_TERM}")
        outcome = _run_scan_step(repo, shim)
        assert outcome.code == 1
        assert_no_term(outcome.stdout, outcome.stderr)

    @pytest.mark.parametrize("denylist", [None, "", "\n \n"], ids=["unset", "empty", "blank"])
    def test_a_missing_secret_exits_two(
        self, tmp_path: Path, shim: Path, denylist: str | None
    ) -> None:
        outcome = _run_scan_step(clean_repo(tmp_path / "repo"), shim, denylist)
        assert outcome.code == 2
        assert_no_term(outcome.stdout, outcome.stderr)
