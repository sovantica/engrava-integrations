"""The CI workflow's release-related parts: the dev trigger, the record check in the hygiene job and
in the six test jobs, and where the release tooling's own tests run.
"""

from __future__ import annotations

import re
import shlex
from typing import TYPE_CHECKING, Any, cast

import pytest

from tests.release._support import (
    commit_all,
    init_repo,
    linux_only,
    load_workflow,
    run_block,
    shell_environment,
    stub_scripts,
    triggers,
    write,
)

if TYPE_CHECKING:
    from pathlib import Path

FLOOR_JOBS = {
    "test-floor-openai-agents": ("floor", "engrava openai-agents"),
    "test-floor-google-adk": ("floor", "engrava google-adk"),
    "test-floor-langgraph": ("floor", "engrava langgraph-checkpoint"),
}
RESOLVED_JOBS = {
    "test-linux-openai-agents": ("highest", "engrava openai-agents"),
    "test-linux-google-adk": ("highest", "engrava google-adk"),
    "test-linux-langgraph": ("highest", "engrava langgraph-checkpoint"),
}
RECORD_JOBS = {**FLOOR_JOBS, **RESOLVED_JOBS}
RELEASE_TOOLING_PATHS = ["tests/release", "tests/test_compatibility_record.py"]
STEP_NAME = "Check the compatibility record against the installed versions"
SCRIPT = "scripts/release/check_compatibility_record.py"


def _jobs() -> dict[str, Any]:
    return cast("dict[str, Any]", load_workflow("ci.yml")["jobs"])


def _checkout(job: dict[str, Any]) -> dict[str, Any]:
    return next(
        step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@")
    )


PROTECTED = ["main", "dev", "release/**"]


@pytest.mark.parametrize(
    ("workflow", "push_branches"),
    [("ci.yml", ["dev"]), ("secret-scan.yml", PROTECTED)],
    ids=["ci", "secret-scan"],
)
def test_the_pipelines_run_on_pull_requests_to_the_protected_branches_and_on_pushes_as_listed(
    workflow: str, push_branches: list[str]
) -> None:
    """Pull requests start both pipelines for every protected branch; pushes start them as listed.

    Expected: in ci.yml and in secret-scan.yml, the pull_request trigger lists exactly main, dev
    and release/**; the push trigger of ci.yml lists dev only, and that of secret-scan.yml lists
    main, dev and release/**.
    Source: the CI and secret-scan workflows' trigger blocks: a pull request into main or a release
    branch runs CI on the merge result, and a release branch is pushed together with its pull
    request, so CI does not repeat it on the push; a tip pushed to main or release/** without a
    pull request gets no CI run. The secret scan still covers every push.
    """
    assert triggers(load_workflow(workflow)) == {
        "push": {"branches": push_branches},
        "pull_request": {"branches": PROTECTED},
    }


def test_a_newer_push_to_a_pull_request_cancels_the_older_run_and_a_push_is_never_cancelled() -> (
    None
):
    """The concurrency block is pinned to the exact strings that give that behaviour on GitHub.

    Expected: ci.yml's workflow-level concurrency block is exactly the group
    `ci-${{ github.event_name }}-${{ github.event.pull_request.number || github.run_id }}` and
    `cancel-in-progress: ${{ github.event_name == 'pull_request' }}`, and nothing else.
    Source: GitHub's concurrency rules: a pull request's group is its number, so a newer run
    cancels the older one; a push has no pull request number, so its group holds its own run id,
    and cancel-in-progress is false for it. A test cannot run GitHub's expressions, and a plausible
    edit breaks this silently (swapping the operands gives every pull request a group of its own;
    GitHub compares strings without case, so a changed literal can still match), so the strings
    are pinned exactly and any change has to be made on purpose in both places.
    """
    group = "ci-${{ github.event_name }}-${{ github.event.pull_request.number || github.run_id }}"
    assert load_workflow("ci.yml").get("concurrency") == {
        "group": group,
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }


def test_the_hygiene_job_checks_the_record_against_the_tags_on_every_event() -> None:
    """Pushes to dev and every pull request are checked against the release tags, with full history.

    Expected: the Repo hygiene job's checkout fetches full history (fetch-depth 0, which brings the
    tags); the job installs the runner's hash-pinned requirements file, with --require-hashes,
    before a step with no condition runs the record check with --frozen.
    Source: the contract in scripts/release/check_compatibility_record.py: --frozen reads the tags
    and the README at each tag, and the script reads versions with the packaging library, which this
    job does not otherwise install; it is installed from the hash-pinned file the release job uses.
    """
    job = _jobs()["hygiene"]
    runs = [step.get("run") for step in job["steps"] if "run" in step]
    record = [step for step in job["steps"] if "--frozen" in step.get("run", "")]
    assert job["name"] == "Repo hygiene"
    assert _checkout(job)["with"] == {"fetch-depth": 0}
    assert runs == [
        "python scripts/check_repo_hygiene.py",
        "pip install --require-hashes -r scripts/release/host-requirements.txt",
        f"python {SCRIPT} --frozen",
    ]
    assert [step.get("if") for step in record] == [None]


@pytest.mark.parametrize("name", list(RECORD_JOBS))
def test_the_endpoint_step_names_its_jobs_axes_and_runs_only_for_a_pull_request_into_dev(
    name: str,
) -> None:
    """Each floor and resolved job checks its own axes against the record's floor or highest.

    Expected: the job checks out full history, and its record step runs only for a pull request
    whose base is dev, with --installed floor (floor jobs) or highest (resolved jobs) and the axes
    engrava and its own framework distribution.
    Source: the contract in scripts/release/check_compatibility_record.py: --installed compares the
    installed versions of the named axes with the row; the floor jobs pin the floors and the
    resolved jobs install the highest versions.
    """
    job = _jobs()[name]
    step = next(step for step in job["steps"] if step.get("name") == STEP_NAME)
    which, axes = RECORD_JOBS[name]
    assert _checkout(job)["with"] == {"fetch-depth": 0}
    assert step["if"] == "github.event_name == 'pull_request' && github.base_ref == 'dev'"
    assert step["env"] == {"BASE_SHA": "${{ github.event.pull_request.base.sha }}"}
    assert (
        re.search(rf"python {SCRIPT} --installed {which} --axes {axes}\n", step["run"]) is not None
    )


def _pytest_run(name: str) -> str:
    """The run block of the one step of a job that starts pytest."""
    runs = [
        str(step["run"])
        for step in _jobs()[name]["steps"]
        if step.get("run", "").startswith("pytest")
    ]
    assert len(runs) == 1
    return runs[0]


def test_the_release_tooling_job_is_one_linux_run_on_python_3_12_with_the_dev_extra() -> None:
    """The release tooling's tests have a job of their own, whose check name is fixed.

    Expected: ci.yml has a job release-tooling named "test (ubuntu-latest, 3.12, release
    tooling)", on ubuntu-latest with a 10 minute timeout and no matrix, whose one setup-python step
    reads Python 3.12 with the pip cache, and whose run steps install ".[dev]" and then run pytest.
    Source: the CI workflow's check names: the job's name is the check a branch ruleset requires,
    and the release tooling's tests need the dev extra and no adapter extra.
    """
    jobs = _jobs()
    assert "release-tooling" in jobs
    job = jobs["release-tooling"]
    setups = [
        step for step in job["steps"] if step.get("uses", "").startswith("actions/setup-python@")
    ]
    runs = [str(step["run"]) for step in job["steps"] if "run" in step]
    assert job["name"] == "test (ubuntu-latest, 3.12, release tooling)"
    assert job["runs-on"] == "ubuntu-latest"
    assert job["timeout-minutes"] == 10
    assert "strategy" not in job
    assert [step["with"] for step in setups] == [{"python-version": "3.12", "cache": "pip"}]
    assert runs[0] == 'pip install -e ".[dev]"'
    assert [run.split()[0] for run in runs] == ["pip", "pytest"]


def test_the_release_tooling_job_runs_both_paths_with_the_external_tests_and_no_coverage() -> None:
    """Both release-tooling paths run once on Linux, the external tests included.

    Expected: the job's pytest line is exactly pytest with the options override that keeps only
    --strict-markers (so no coverage option applies and the default exclusion of external tests
    does not), then tests/release and tests/test_compatibility_record.py, and no marker selection.
    Source: the CI workflow's release-tooling job: the cases that download the pinned build tools,
    run the real scanner or start the build container are marked external and run here, where the
    runner has Docker and the index; the coverage gate is the adapter jobs' own.
    """
    assert shlex.split(_pytest_run("release-tooling")) == [
        "pytest",
        "-o",
        "addopts=--strict-markers",
        *RELEASE_TOOLING_PATHS,
    ]


@pytest.mark.parametrize("name", list(RECORD_JOBS))
def test_every_linux_per_adapter_job_ignores_the_two_release_tooling_paths(name: str) -> None:
    """The release tooling's tests run once, in their own job, not again in each adapter job.

    Expected: the job's pytest line has an --ignore option for tests/release and another for
    tests/test_compatibility_record.py.
    Source: the CI workflow's per-adapter jobs: each stays inside the 120 s budget of its own
    adapter's tests, and the release tooling's tests run in the release-tooling job.
    """
    ignored = {
        token.removeprefix("--ignore=")
        for token in shlex.split(_pytest_run(name))
        if token.startswith("--ignore=")
    }
    assert set(RELEASE_TOOLING_PATHS) <= ignored


def test_the_windows_and_macos_job_keeps_the_whole_suite() -> None:
    """The two non-Linux platforms run every test, the release tooling's included.

    Expected: the test job runs on windows-latest and macos-latest, and its pytest line is plain
    pytest, with no ignore and no path.
    Source: the CI workflow's test job: it runs the whole suite in one job, uncapped, on the
    platforms the adapter jobs do not cover.
    """
    job = _jobs()["test"]
    assert job["strategy"]["matrix"]["os"] == ["windows-latest", "macos-latest"]
    assert shlex.split(_pytest_run("test")) == ["pytest"]


def _step_run(name: str) -> str:
    job = _jobs()[name]
    return str(next(step["run"] for step in job["steps"] if step.get("name") == STEP_NAME))


def _repository(tmp_path: Path, *, base_has_target: bool) -> tuple[Path, str]:
    """A repository whose base commit does or does not hold release-target.json."""
    root = init_repo(tmp_path / "work")
    write(root / "README.md", "demo\n")
    if base_has_target:
        write(root / "release-target.json", '{"version": "0.1.0"}\n')
    base = commit_all(root, "chore: base")
    return root, base


@linux_only
@pytest.mark.parametrize(
    ("base_has_target", "change", "runs"),
    [
        (True, '{"version": "0.2.0"}\n', True),
        (False, '{"version": "0.1.0"}\n', True),
        (True, None, False),
    ],
    ids=["target changed", "target added", "target unchanged"],
)
def test_the_endpoint_step_runs_the_check_only_when_the_pull_request_changes_the_target(
    tmp_path: Path, base_has_target: bool, change: str | None, runs: bool
) -> None:
    """The check applies to the release pull request, an addition of the target included.

    Expected: when the diff between the base and HEAD changes release-target.json, or adds it, the
    step's block runs the record check; when the file is untouched it does not.
    Source: the contract in scripts/release/check_compatibility_record.py's use in CI: the endpoint
    check runs only for a pull request into dev whose diff against its base changes
    release-target.json, an addition included.
    """
    root, base = _repository(tmp_path, base_has_target=base_has_target)
    if change is not None:
        write(root / "release-target.json", change)
    write(root / "notes.txt", "a change that is not the target\n")
    commit_all(root, "docs: the pull request")
    log = tmp_path / "calls.log"
    log.touch()
    stub_scripts(root, [SCRIPT], None, log)
    result = run_block(
        _step_run("test-floor-openai-agents"),
        root,
        shell_environment(root, {"BASE_SHA": base}),
        ("bash", "-e"),
    )
    assert result.returncode == 0
    assert log.read_text(encoding="utf-8") == (
        f"{SCRIPT} --installed floor --axes engrava openai-agents\n" if runs else ""
    )
