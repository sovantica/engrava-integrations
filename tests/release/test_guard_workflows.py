"""The two guard workflows: their triggers, their steps, and what each step does on a real clone.

`main-carries-the-released-tag.yml` and `release-merge-discipline.yml` only call a script. The
tests read each workflow, then run its own shell block in a disposable repository, so a
command line that does not work on a runner-shaped checkout fails here.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, cast

import pytest

from tests.release._support import (
    copy_scripts,
    git,
    init_repo,
    invoked_scripts,
    linux_only,
    load_workflow,
    run,
    run_block,
    shell_environment,
    tree,
    triggers,
)

if TYPE_CHECKING:
    from pathlib import Path

MAIN_WORKFLOW = "main-carries-the-released-tag.yml"
MAIN_SCRIPT = "scripts/release/check_main_carries_the_released_tag.py"
MAIN_JOB = "check-main-carries-the-released-tag"
DISCIPLINE_WORKFLOW = "release-merge-discipline.yml"
DISCIPLINE_SCRIPT = "scripts/release/check_release_branch_merge_discipline.py"
DISCIPLINE_JOB = "merge-discipline"
GUARDS = [
    (MAIN_WORKFLOW, MAIN_JOB, MAIN_SCRIPT),
    (DISCIPLINE_WORKFLOW, DISCIPLINE_JOB, DISCIPLINE_SCRIPT),
]
RELEASE_BRANCH = "release/v9.9.9"


def _steps(workflow: str, job: str) -> list[dict[str, Any]]:
    jobs = cast("dict[str, Any]", load_workflow(workflow)["jobs"])
    return cast("list[dict[str, Any]]", jobs[job]["steps"])


def _gate_step(workflow: str, job: str, script: str) -> dict[str, Any]:
    matching = [
        step
        for step in _steps(workflow, job)
        if script in invoked_scripts(str(step.get("run", "")).replace("\\\n", " "))
    ]
    assert len(matching) == 1
    return matching[0]


def _used_versions(steps: list[dict[str, Any]]) -> dict[str, str]:
    return dict(
        cast("tuple[str, str]", step["uses"].split("@", 1))
        for step in steps
        if "@" in step.get("uses", "")
    )


def _ci_versions() -> dict[str, str]:
    jobs = cast("dict[str, Any]", load_workflow("ci.yml")["jobs"])
    return _used_versions([step for job in jobs.values() for step in job["steps"]])


@pytest.mark.parametrize(("workflow", "job", "script"), GUARDS)
def test_a_guard_reads_only_and_runs_its_script_with_the_actions_ci_uses(
    workflow: str, job: str, script: str
) -> None:
    """Each guard has read-only permissions, one job, and the same pinned actions as ci.yml.

    Expected: permissions are exactly contents: read, the job's checkout and setup-python are at
    the versions ci.yml uses, Python is 3.12, and the one job runs a script that exists.
    Source: the convention of ci.yml, and a workflow that installs nothing.
    """
    document = load_workflow(workflow)
    assert document["permissions"] == {"contents": "read"}
    assert list(document["jobs"]) == [job]
    steps = _steps(workflow, job)
    versions = _used_versions(steps)
    ci = _ci_versions()
    assert versions == {
        "actions/checkout": ci["actions/checkout"],
        "actions/setup-python": ci["actions/setup-python"],
    }
    python = next(
        step for step in steps if step.get("uses", "").startswith("actions/setup-python@")
    )
    assert python["with"]["python-version"] == "3.12"
    assert not any("run" in step and "pip " in step["run"] for step in steps)
    assert (tree() / script).is_file()


@pytest.mark.parametrize(("workflow", "job", "script"), GUARDS)
def test_a_guard_script_imports_the_standard_library_only(
    workflow: str, job: str, script: str
) -> None:
    """The workflows install nothing, so a script may import only the standard library.

    Expected: every module the script imports at module level is in the standard library.
    Source: the workflow's steps: checkout and setup-python, then the script.
    """
    imported = {
        line.split()[1].split(".")[0]
        for line in (tree() / script).read_text(encoding="utf-8").splitlines()
        if line.startswith(("import ", "from ")) and "__future__" not in line
    }
    assert imported <= set(sys.stdlib_module_names), imported - set(sys.stdlib_module_names)


@pytest.mark.parametrize(("workflow", "job", "script"), GUARDS)
def test_no_event_expression_reaches_a_shell_line(workflow: str, job: str, script: str) -> None:
    """Branch names come from the event, and are handed to the shell through env only.

    Expected: no run block of the workflow holds a ${{ }} expression.
    Source: the rule that a name an outside author chooses is never interpolated into a command.
    """
    for step in _steps(workflow, job):
        assert "${{" not in str(step.get("run", ""))


def test_main_check_runs_daily_and_on_every_push_to_main() -> None:
    """The check must notice a forgotten forward merge even when nothing is pushed.

    Expected: the triggers are exactly one daily schedule and pushes to main.
    Source: the workflow's purpose: a schedule for quiet periods, a push trigger to confirm a
    forward merge closed the gap.
    """
    assert triggers(load_workflow(MAIN_WORKFLOW)) == {
        "schedule": [{"cron": "17 4 * * *"}],
        "push": {"branches": ["main"]},
    }


def test_main_check_reads_main_with_full_history_and_tags() -> None:
    """The check needs every tag and the whole ancestry, and the main branch itself.

    Expected: the checkout names no ref (it takes the workflow's own revision, which carries the
    script), has fetch-depth 0 and no persisted credentials, and the gate step passes
    refs/remotes/origin/main.
    Source: this repository's main is the empty root until the first forward merge, so it cannot
    supply the script; a full-history checkout provides every tag and origin/main.
    """
    steps = _steps(MAIN_WORKFLOW, MAIN_JOB)
    checkout = next(step for step in steps if step.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"] == {"fetch-depth": 0, "persist-credentials": False}
    gate = _gate_step(MAIN_WORKFLOW, MAIN_JOB, MAIN_SCRIPT)
    assert gate["run"].split() == ["python", MAIN_SCRIPT, "--branch", "refs/remotes/origin/main"]


def test_discipline_check_runs_on_release_pushes_and_pull_requests_into_dev() -> None:
    """The check runs when a release branch moves and when it is proposed for dev.

    Expected: the triggers are pushes to release/** and pull requests into dev.
    Source: the workflow's purpose: a release branch never carries a merge commit.
    """
    assert triggers(load_workflow(DISCIPLINE_WORKFLOW)) == {
        "push": {"branches": ["release/**"]},
        "pull_request": {"branches": ["dev"]},
    }


def test_discipline_job_is_limited_to_release_branches_of_this_repository() -> None:
    """A pull_request trigger cannot filter on the head branch, so the job does.

    Expected: the job runs for pushes, and for pull requests only when the head branch starts
    with release/ and lives in this repository; the checkout fetches all history.
    Source: a fork's branch does not exist as origin/<branch> in the base repository.
    """
    jobs = cast("dict[str, Any]", load_workflow(DISCIPLINE_WORKFLOW)["jobs"])
    condition = " ".join(str(jobs[DISCIPLINE_JOB]["if"]).split())
    assert condition == (
        "github.event_name == 'push' || (startsWith(github.head_ref, 'release/') && "
        "github.event.pull_request.head.repo.full_name == github.repository)"
    )
    checkout = next(
        step
        for step in _steps(DISCIPLINE_WORKFLOW, DISCIPLINE_JOB)
        if step.get("uses", "").startswith("actions/checkout@")
    )
    assert checkout["with"] == {"fetch-depth": 0, "persist-credentials": False}


def test_discipline_step_passes_both_refs_explicitly_from_env() -> None:
    """A pull_request checkout is a detached merge ref, so the refs are named, never guessed.

    Expected: the step passes --branch refs/remotes/origin/$RELEASE_BRANCH and --base
    refs/remotes/origin/dev, fully qualified so a tag cannot shadow them, and its
    env sets RELEASE_BRANCH from the head branch, falling back to the pushed ref's name.
    Source: the script refuses a detached HEAD.
    """
    step = _gate_step(DISCIPLINE_WORKFLOW, DISCIPLINE_JOB, DISCIPLINE_SCRIPT)
    assert step["run"].replace("\\\n", " ").split() == [
        "python",
        DISCIPLINE_SCRIPT,
        "--branch",
        '"refs/remotes/origin/$RELEASE_BRANCH"',
        "--base",
        "refs/remotes/origin/dev",
    ]
    assert step["env"] == {"RELEASE_BRANCH": "${{ github.head_ref || github.ref_name }}"}


def _main_workflow_clone(tmp_path: Path, *, released: bool, forwarded: bool, on: str) -> Path:
    """A fresh clone, as a runner has it, of a repository in this repository's real layout.

    `main` is the empty root commit carrying the zero anchor `v0.0.0` until a forward merge;
    the scripts are tracked on `dev` only. ``released`` adds a release commit tagged `v0.1.0`
    on `dev`, ``forwarded`` merges `dev` into `main`, and ``on`` is the branch checked out
    (`dev` for a scheduled run, `main` for a push to it).
    """
    seed = init_repo(tmp_path / "seed")
    git(seed, "commit", "-q", "--allow-empty", "-m", "chore: initial commit")
    git(seed, "tag", "-a", "v0.0.0", "-m", "zero anchor")
    git(seed, "checkout", "-q", "-b", "dev")
    copy_scripts(seed)
    git(seed, "add", "scripts")
    git(seed, "commit", "-q", "-m", "ci: add the scripts")
    if released:
        git(seed, "commit", "-q", "--allow-empty", "-m", "chore(release): 0.1.0")
        git(seed, "tag", "v0.1.0")
    if forwarded:
        git(seed, "checkout", "-q", "main")
        git(seed, "merge", "-q", "--no-ff", "-m", "chore(release): promote 0.1.0 to stable", "dev")
    origin = tmp_path / "origin.git"
    result = run(["git", "clone", "-q", "--bare", seed, origin])
    assert result.returncode == 0, result.stderr
    git(origin, "symbolic-ref", "HEAD", f"refs/heads/{on}")
    clone = tmp_path / "clone"
    result = run(["git", "clone", "-q", origin, clone])
    assert result.returncode == 0, result.stderr
    return clone


@linux_only
@pytest.mark.parametrize(
    ("released", "forwarded", "on", "status"),
    [
        (False, False, "dev", 0),
        (True, False, "dev", 1),
        (True, True, "dev", 0),
        (True, True, "main", 0),
    ],
    ids=["anchor-only", "release-not-forwarded", "forwarded-scheduled", "forwarded-push-to-main"],
)
def test_main_workflow_command_gates_a_real_checkout(
    tmp_path: Path, *, released: bool, forwarded: bool, on: str, status: int
) -> None:
    """The workflow's own command, run in a fresh clone with the script tracked on dev only.

    Expected: with only the anchor v0.0.0 on main's root the command exits 0 from dev; with v0.1.0
    on dev and not in main it exits 1 and reports FAIL; after the forward merge it exits 0, from
    dev (a scheduled run) and from main (a push to main). No script is copied into a tree that
    would not have it.
    Source: this repository's states before 0.1.0, after a release whose forward merge is
    missing, and after it.
    """
    clone = _main_workflow_clone(tmp_path, released=released, forwarded=forwarded, on=on)
    assert git(clone, "rev-parse", "--abbrev-ref", "HEAD") == on
    assert (clone / MAIN_SCRIPT).is_file() is True
    assert git(clone, "ls-tree", "--name-only", "origin/main", "scripts") == (
        "scripts" if forwarded else ""
    )
    step = _gate_step(MAIN_WORKFLOW, MAIN_JOB, MAIN_SCRIPT)
    completed = run_block(step["run"], clone, shell_environment(clone))
    assert completed.returncode == status, completed.stdout + completed.stderr
    verdict = "PASS" if status == 0 else "FAIL"
    assert f"MAIN CARRIES THE VERSION TAG: {verdict}" in completed.stdout
    if status == 1:
        assert "forward-merge 'dev' into 'main'" in completed.stdout


def _discipline_clone(tmp_path: Path, *, merge: bool) -> Path:
    """A clone, like an Actions checkout, whose release branch is merged or squashed."""
    origin = tmp_path / "origin.git"
    seed = init_repo(tmp_path / "seed")
    git(seed, "commit", "-q", "--allow-empty", "-m", "chore: base")
    git(seed, "branch", "-m", "dev")
    git(seed, "checkout", "-q", "-b", RELEASE_BRANCH)
    git(seed, "checkout", "-q", "-b", "fix/thing")
    git(seed, "commit", "-q", "--allow-empty", "-m", "wip one")
    git(seed, "commit", "-q", "--allow-empty", "-m", "wip two")
    git(seed, "checkout", "-q", RELEASE_BRANCH)
    if merge:
        git(seed, "merge", "-q", "--no-ff", "-m", "Merge branch 'fix/thing'", "fix/thing")
    else:
        git(seed, "merge", "-q", "--squash", "fix/thing")
        git(seed, "commit", "-q", "--allow-empty", "-m", "fix(adapters): the thing")
    result = run(["git", "clone", "-q", "--bare", seed, origin])
    assert result.returncode == 0, result.stderr
    clone = tmp_path / "clone"
    result = run(["git", "clone", "-q", origin, clone])
    assert result.returncode == 0, result.stderr
    git(clone, "checkout", "-q", "--detach")  # a pull_request checkout is detached
    copy_scripts(clone)
    return clone


@linux_only
@pytest.mark.parametrize(
    ("merge", "status", "verdict"),
    [(True, 1, "FAIL"), (False, 0, "PASS")],
    ids=["merge-commit", "single-squash-commit"],
)
def test_discipline_workflow_command_gates_a_real_clone(
    tmp_path: Path, *, merge: bool, status: int, verdict: str
) -> None:
    """The workflow's own command, run in a clone with only remote-tracking refs, decides.

    Expected: a release branch merged with a merge commit exits 1 with FAIL; the same content
    squashed exits 0 with PASS.
    Source: BRANCHING.md: changes land on a release branch by squash or rebase, never as a merge
    commit.
    """
    clone = _discipline_clone(tmp_path, merge=merge)
    step = _gate_step(DISCIPLINE_WORKFLOW, DISCIPLINE_JOB, DISCIPLINE_SCRIPT)
    environment = shell_environment(clone, dict.fromkeys(step["env"], RELEASE_BRANCH))
    completed = run_block(step["run"], clone, environment)
    assert completed.returncode == status, completed.stdout + completed.stderr
    assert f"MERGE DISCIPLINE GATE: {verdict}" in completed.stdout


@linux_only
def test_discipline_workflow_command_is_not_shadowed_by_a_tag_named_origin_dev(
    tmp_path: Path,
) -> None:
    """A tag called origin/dev must not change the range the workflow checks.

    Expected: with a merge commit on the release branch and a tag origin/dev pointing at the
    release tip (which, if it won git's revision lookup, would make the range empty), the
    workflow's command still exits 1 with FAIL, and reports the fully qualified range.
    Source: git resolves refs/tags/<name> before refs/remotes/<name>, so abbreviated refs lose.
    """
    clone = _discipline_clone(tmp_path, merge=True)
    git(clone, "tag", "origin/dev", f"refs/remotes/origin/{RELEASE_BRANCH}")
    step = _gate_step(DISCIPLINE_WORKFLOW, DISCIPLINE_JOB, DISCIPLINE_SCRIPT)
    environment = shell_environment(clone, dict.fromkeys(step["env"], RELEASE_BRANCH))
    completed = run_block(step["run"], clone, environment)
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "MERGE DISCIPLINE GATE: FAIL" in completed.stdout
    assert f"range: refs/remotes/origin/dev..refs/remotes/origin/{RELEASE_BRANCH}" in (
        completed.stdout
    )
