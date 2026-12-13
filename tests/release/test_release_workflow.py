"""The release workflow: its triggers, jobs, step order, scripts, and what each gate step does when
a script refuses.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, cast

import pytest

from tests.release._support import (
    invoked_scripts,
    linux_only,
    load_workflow,
    run_block,
    shell_environment,
    stub_scripts,
    tree,
    triggers,
)

if TYPE_CHECKING:
    from pathlib import Path

SCAN_STEP = "Scan the tracked tree and the commit history for private names"
TARGET_TAG_CHECK = "Fail if the declared release target's tag is not reachable from HEAD"
RELEASE_STEPS = [
    "Checkout",
    "Setup Node",
    "Setup Python",
    SCAN_STEP,
    "Install the release tools",
    "Install gitleaks (pinned binary, checksum-verified)",
    "Install semantic-release",
    "Generate the release app token",
    "Record the tags at HEAD",
    "Run semantic-release",
    "Detect whether a release was published",
    TARGET_TAG_CHECK,
    "Upload the verified release artefact",
]
PUBLISH_STEPS = [
    "Download the release artefact",
    "Setup Python",
    "Fetch the release scripts at the tag",
    "Verify the artefact against the manifest",
    "Verify the tag's tree is the tree that was built",
    "Check the metadata of the artefact that ships",
    "Reconcile with what PyPI already lists",
    "Publish to PyPI (trusted publishing)",
]
RUNS = {
    SCAN_STEP: "python3 scripts/check_publish_denylist.py --tree --history",
    "Install the release tools": (
        "python -m pip install --require-hashes -r scripts/release/host-requirements.txt"
    ),
    "Install gitleaks (pinned binary, checksum-verified)": (
        "bash scripts/release/install_gitleaks.sh"
    ),
    "Record the tags at HEAD": (
        'python scripts/release/detect_release.py record "$RUNNER_TEMP/tags-before.txt"'
    ),
    "Run semantic-release": (
        "python scripts/check_publish_denylist.py --run --pass-denylist -- npx semantic-release"
    ),
    "Detect whether a release was published": (
        'python scripts/release/detect_release.py detect "$RUNNER_TEMP/tags-before.txt"'
    ),
    TARGET_TAG_CHECK: "python scripts/release/check_target_published.py",
    "Verify the artefact against the manifest": "python tools/verify_manifest.py artefact",
    "Verify the tag's tree is the tree that was built": (
        'python tools/check_tag_tree.py --repository "$GITHUB_REPOSITORY" --version "$VERSION" '
        "--recorded artefact/release-records/release-tree.txt"
    ),
    "Check the metadata of the artefact that ships": (
        'bash tools/in_container.sh --ro "$PWD/tools" --ro "$PWD/artefact/dist" '
        '-- bash "$PWD/tools/container_twine_check.sh" "$PWD/tools" "$PWD/artefact/dist"'
    ),
    "Reconcile with what PyPI already lists": (
        'python tools/reconcile_pypi.py --version "$VERSION" --dist artefact/dist '
        "--manifest artefact/release-records/SHA256SUMS --out upload"
    ),
}
#: The whole `if:` of every step that has one; a step not listed has none.
CONDITIONS = {
    "release": {
        "Upload the verified release artefact": "steps.detect.outputs.published == 'true'",
    },
    "publish": {
        "Publish to PyPI (trusted publishing)": "steps.reconcile.outputs.upload == 'true'",
    },
}
NPM_PACKAGES = [
    "semantic-release@24.2.9",
    "@semantic-release/commit-analyzer@13.0.1",
    "@semantic-release/release-notes-generator@14.1.1",
    "@semantic-release/changelog@6.0.3",
    "@semantic-release/git@10.0.1",
    "@semantic-release/exec@7.1.0",
    "@semantic-release/github@11.0.6",
    "conventional-changelog-conventionalcommits@8.0.0",
]


def _jobs() -> dict[str, Any]:
    return cast("dict[str, Any]", load_workflow("release.yml")["jobs"])


def _steps(job: str) -> dict[str, dict[str, Any]]:
    return {step["name"]: step for step in _jobs()[job]["steps"]}


def test_the_workflow_runs_on_a_push_to_dev_only_and_never_cancels_a_run() -> None:
    """A release run starts from a push to dev, and a newer push waits for it.

    Expected: the workflow's only trigger is a push to the branch dev; its concurrency group is the
    ref, with cancel-in-progress false; its token permission is contents read; its jobs are release
    then publish.
    Source: the release workflow's own header: a push to dev computes and publishes the next
    version, and a release in progress must not be cancelled.
    """
    workflow = load_workflow("release.yml")
    assert triggers(workflow) == {"push": {"branches": ["dev"]}}
    assert workflow["concurrency"] == {
        "group": "release-${{ github.ref }}",
        "cancel-in-progress": False,
    }
    assert workflow["permissions"] == {"contents": "read"}
    assert list(workflow["jobs"]) == ["release", "publish"]


def test_the_release_job_runs_its_steps_in_the_documented_order() -> None:
    """Detection brackets the semantic-release run, and the artefact is uploaded last.

    Expected: the release job's step names are exactly the documented sequence: checkout, Node,
    Python, the private-name scan, tools, scanner, semantic-release install, token, record, run,
    detect, target-tag check, upload; it runs on ubuntu-latest and exposes the detection step's two
    outputs.
    Source: the release workflow: the tags are recorded before semantic-release runs and compared
    after it, and the target's tag is checked unconditionally after that.
    """
    job = _jobs()["release"]
    assert list(_steps("release")) == RELEASE_STEPS
    assert job["runs-on"] == "ubuntu-latest"
    assert job["outputs"] == {
        "published": "${{ steps.detect.outputs.published }}",
        "version": "${{ steps.detect.outputs.version }}",
    }


def test_the_release_environment_and_installs_are_the_documented_ones() -> None:
    """The job checks out full history without credentials and installs exact tool versions.

    Expected: the checkout has fetch-depth 0 and persist-credentials false; Node is 22 and Python is
    3.12; the semantic-release install names exactly the eight pinned packages, the github plugin
    at 11.0.6; the Python tools come from scripts/release/requirements.txt.
    Source: the release workflow: semantic-release needs full history, the credentials are the app's
    and not the checkout's, and every tool version is pinned. The github plugin is the 11 line that
    semantic-release 24.2.9 itself depends on (^11.0.0), so the install holds one copy of it. Node
    is 22 because Node 20 is past its end of life and the plugin's dependency content-type 3.x
    declares node >=22.
    """
    steps = _steps("release")
    install = re.findall(
        r"(\S+@\S+?)(?: \\|$)",
        steps["Install semantic-release"]["run"].replace("npm install --no-save", "").strip(),
        flags=re.MULTILINE,
    )
    assert steps["Checkout"]["with"] == {"fetch-depth": 0, "persist-credentials": False}
    assert steps["Setup Node"]["with"] == {"node-version": "22"}
    assert steps["Setup Python"]["with"] == {"python-version": "3.12"}
    assert steps["Install the release tools"]["run"] == RUNS["Install the release tools"]
    assert install == NPM_PACKAGES


def test_the_release_token_comes_from_the_app_and_only_semantic_release_reads_it() -> None:
    """The app's token is what lets the release commit and tag be pushed to the protected branch.

    Expected: the token step uses actions/create-github-app-token with the secrets RELEASE_APP_ID
    and RELEASE_APP_PRIVATE_KEY, and the semantic-release step takes GITHUB_TOKEN from its output;
    no other release step is given that token.
    Source: the release workflow: the app is a bypass actor on dev, the default token is not.
    """
    steps = _steps("release")
    token = steps["Generate the release app token"]
    assert token["uses"].startswith("actions/create-github-app-token@")
    assert token["with"] == {
        "app-id": "${{ secrets.RELEASE_APP_ID }}",
        "private-key": "${{ secrets.RELEASE_APP_PRIVATE_KEY }}",
    }
    assert steps["Run semantic-release"]["env"] == {
        "GITHUB_TOKEN": "${{ steps.app-token.outputs.token }}",
        "PUBLISH_DENYLIST": "${{ secrets.PUBLISH_DENYLIST }}",
    }
    holders = [name for name, step in steps.items() if "GITHUB_TOKEN" in step.get("env", {})]
    assert holders == ["Run semantic-release"]


@pytest.mark.parametrize("job", ["release", "publish"])
def test_every_shell_step_runs_its_documented_command(job: str) -> None:
    """Each step's run block invokes its script with the documented arguments.

    Expected: every step of the job that has a run block, other than the install of the
    semantic-release packages and the fetch of the tag's scripts, runs exactly the documented
    command, so a step that runs another command, or `true`, is a difference.
    Source: the release workflow: each gate is a script, and the step invokes it with these
    arguments.
    """
    observed = {name: step["run"] for name, step in _steps(job).items() if "run" in step}
    for skipped in ("Install semantic-release", "Fetch the release scripts at the tag"):
        observed.pop(skipped, None)
    assert observed == {name: RUNS[name] for name in observed}
    assert observed  # the job has steps that run commands


def test_every_run_step_declares_the_runners_bash_and_no_default_shell_overrides_it() -> None:
    """The runner executes `shell: bash` as bash --noprofile --norc -eo pipefail, so a refusal stops
    the block.

    Expected: every step with a run block declares shell: bash exactly, and neither the workflow nor
    any job sets defaults.run.shell.
    Source: GitHub Actions' documented behaviour: shell bash runs the block with `bash --noprofile
    --norc -eo pipefail {0}`, which stops at the first failing command; a custom shell template does
    not.
    """
    workflow = load_workflow("release.yml")
    shells = {
        (job, step["name"]): step.get("shell")
        for job, body in workflow["jobs"].items()
        for step in body["steps"]
        if "run" in step
    }
    assert set(shells.values()) == {"bash"}
    assert "defaults" not in workflow
    assert [job for job, body in workflow["jobs"].items() if "defaults" in body] == []


def test_no_step_at_or_after_the_first_gate_can_continue_past_a_failure() -> None:
    """A failed gate must fail the job; nothing later may run in its place or hide it.

    Expected: no step of either job carries continue-on-error, and no step's `if` runs it after a
    failure (always(), failure() or !cancelled()); the publish job's upload step comes after every
    check in that job.
    Source: the release workflow: the gates stop the run before a tag exists, and the upload comes
    last because it cannot be undone.
    """
    for job in _jobs().values():
        for step in job["steps"]:
            assert "continue-on-error" not in step
            assert not re.search(r"always\(\)|failure\(\)|!cancelled\(\)", str(step.get("if", "")))
    publish = list(_steps("publish"))
    assert publish.index("Publish to PyPI (trusted publishing)") == len(publish) - 1
    assert publish.index("Reconcile with what PyPI already lists") < publish.index(
        "Publish to PyPI (trusted publishing)"
    )


def test_the_release_artefact_is_uploaded_only_after_a_release_and_kept_ninety_days() -> None:
    """dist/ and the records travel together, named for the version, and only when a release
    happened.

    Expected: the upload step runs only when detection reported published=true, names the artefact
    for the detected version, uploads dist/ and release-records/, fails if either is missing, and
    retains it 90 days.
    Source: the release workflow: the tag and the GitHub Release already exist when this artefact
    does, so the publish job must still find it if it is re-run.
    """
    upload = _steps("release")["Upload the verified release artefact"]
    assert upload["if"] == "steps.detect.outputs.published == 'true'"
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"] == {
        "name": "release-${{ steps.detect.outputs.version }}",
        "path": "dist/\nrelease-records/\n",
        "if-no-files-found": "error",
        "retention-days": 90,
    }


def test_the_target_tag_check_runs_whether_or_not_a_release_was_published() -> None:
    """The run the check guards against is one the detection step reports as a clean no-op.

    Expected: the step that checks the declared target's tag has no `if` condition.
    Source: the release workflow's comment: that check runs unconditionally after semantic-release.
    """
    step = _steps("release")[TARGET_TAG_CHECK]
    assert "if" not in step


def test_the_publish_job_waits_for_approval_and_never_checks_out_the_source() -> None:
    """The upload happens under the pypi environment, from the artefact, with trusted publishing.

    Expected: the publish job needs the release job, runs only when a release was published, is in
    environment pypi with permissions id-token write and contents read, has the documented steps,
    and uses no checkout; the final step uploads the reconciled directory only when the
    reconciliation says there is something to upload.
    Source: the release workflow: the publish job never checks out the source and never rebuilds,
    and the pypi environment's approval rule gates the upload.
    """
    job = _jobs()["publish"]
    steps = _steps("publish")
    assert (job["needs"], job["if"], job["environment"]) == (
        "release",
        "needs.release.outputs.published == 'true'",
        "pypi",
    )
    assert job["permissions"] == {"id-token": "write", "contents": "read"}
    assert job["env"] == {"VERSION": "${{ needs.release.outputs.version }}"}
    assert list(steps) == PUBLISH_STEPS
    assert [
        name
        for name, step in steps.items()
        if str(step.get("uses", "")).startswith("actions/checkout")
    ] == []
    upload = steps["Publish to PyPI (trusted publishing)"]
    assert upload["uses"] == "pypa/gh-action-pypi-publish@release/v1"
    assert upload["if"] == "steps.reconcile.outputs.upload == 'true'"
    assert upload["with"] == {"packages-dir": "upload"}


def test_the_publish_job_fetches_exactly_the_scripts_it_runs_at_the_release_tag() -> None:
    """With no checkout, the job gets its few scripts from the tag through the API.

    Expected: the fetch step reads from the contents API at ref v$VERSION, with the job's token, the
    seven files requirements.txt, in_container.sh, container_twine_check.sh, verify_manifest.py,
    check_tag_tree.py, check_dist_metadata.py and reconcile_pypi.py, and writes them under tools/.
    Source: the release workflow: the publish job downloads the few files it needs at the tag
    through the API instead of checking out the source.
    """
    step = _steps("publish")["Fetch the release scripts at the tag"]
    fetched = re.search(r"for script in (?P<names>[^;]+); do", step["run"])
    assert fetched is not None
    assert fetched["names"].split() == [
        "requirements.txt",
        "in_container.sh",
        "container_twine_check.sh",
        "verify_manifest.py",
        "check_tag_tree.py",
        "check_dist_metadata.py",
        "reconcile_pypi.py",
    ]
    assert step["env"] == {"GH_TOKEN": "${{ github.token }}"}
    assert 'contents/scripts/release/${script}?ref=v${VERSION}" > "tools/${script}"' in step["run"]


def test_the_publish_job_installs_nothing_on_the_runner() -> None:
    """Nothing is resolved from a package index in the job that holds the upload's identity.

    Expected: no run block of the publish job installs anything (no pip, npm, apt or install
    command), and the one check that needs a package, `twine check`, runs through the container
    runner with only tools/ and the artefact's dist/ mounted, both read-only.
    Source: the container boundary of the release mechanism: the publish job installs nothing on its
    runner, so no code from the index can request the job's OIDC token.
    """
    runs = {name: step["run"] for name, step in _steps("publish").items() if "run" in step}
    assert [
        name for name, run in runs.items() if re.search(r"\b(pip|npm|apt|apt-get|install)\b", run)
    ] == []
    twine = runs["Check the metadata of the artefact that ships"]
    mounts = re.findall(r"--(ro|rw) (\S+)", twine.split(" -- ")[0])
    assert mounts == [("ro", '"$PWD/tools"'), ("ro", '"$PWD/artefact/dist"')]


@pytest.mark.parametrize("job", ["release", "publish"])
def test_every_step_carries_exactly_its_documented_condition(job: str) -> None:
    """A gate that is skipped is a gate that did not refuse, so no gate has a condition.

    Expected: in each job of release.yml, the whole `if:` of every step equals the documented one:
    the artefact upload only after a release, the PyPI upload only when reconciliation says
    so, and none on any other step, none of the gates included.
    Source: the release workflow: every check runs on every run of its job, and only the two
    uploads are conditional.
    """
    observed = {step["name"]: step["if"] for step in _jobs()[job]["steps"] if "if" in step}
    assert observed == CONDITIONS[job]


def test_only_github_owned_and_verified_publisher_actions_are_used_at_the_documented_majors() -> (
    None
):
    """Every `uses` is a GitHub-owned action or the PyPA publish action, at a pinned major.

    Expected: the actions used across both jobs are exactly checkout v7, setup-node v7, setup-python
    v7, create-github-app-token v3, upload-artifact v7, download-artifact v8 and pypa/gh-action-
    pypi-publish release/v1.
    Source: the release workflow's header: only GitHub-owned and verified-publisher actions are
    used.
    """
    used = {step["uses"] for job in _jobs().values() for step in job["steps"] if "uses" in step}
    assert used == {
        "actions/checkout@v7",
        "actions/setup-node@v7",
        "actions/setup-python@v7",
        "actions/create-github-app-token@v3",
        "actions/upload-artifact@v7",
        "actions/download-artifact@v8",
        "pypa/gh-action-pypi-publish@release/v1",
    }


# -- output references ----------------------------------------------------------------------

#: The outputs of the actions the workflows reference; an action not listed produces none.
ACTION_OUTPUTS = {"actions/create-github-app-token": frozenset({"token"})}
_STEP_REFERENCE = re.compile(r"steps\.([\w-]+)\.outputs\.([\w-]+)")
_NEEDS_REFERENCE = re.compile(r"needs\.([\w-]+)\.outputs\.([\w-]+)")
_INVOKED = re.compile(r"(?:python|bash)\s+(?:tools|scripts/release)/([\w.-]+\.(?:py|sh))")


def _strings(node: object) -> list[str]:
    """Every string value in a parsed YAML node."""
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [text for value in node.values() for text in _strings(value)]
    if isinstance(node, list):
        return [text for value in node for text in _strings(value)]
    return []


def _produced(step: dict[str, Any]) -> set[str]:
    """The output names a step produces: an action's listed ones, or what its run block writes.

    A run step produces `<name>` when its block, or a repository script it invokes, writes `<name>=`
    to $GITHUB_OUTPUT.
    """
    action = str(step.get("uses", "")).partition("@")[0]
    if action:
        return set(ACTION_OUTPUTS.get(action, frozenset()))
    block = str(step.get("run", ""))
    sources = [block]
    for name in _INVOKED.findall(block):
        path = tree() / "scripts" / "release" / name
        if path.is_file():
            sources.append(path.read_text(encoding="utf-8"))
    text = "\n".join(sources)
    if "GITHUB_OUTPUT" not in text:
        return set()
    return set(re.findall(r"""["']([\w-]+)=""", text))


def _unresolved_references(workflow: dict[str, Any]) -> list[str]:
    """The output references of a workflow that name no producer, as readable strings."""
    problems = []
    jobs = workflow["jobs"]
    for job_name, job in jobs.items():
        steps = job["steps"]
        needs = job.get("needs", [])
        needed = [needs] if isinstance(needs, str) else list(needs)
        job_level = {key: value for key, value in job.items() if key != "steps"}
        scopes: list[tuple[str, Any, int]] = [(f"{job_name} job", job_level, len(steps))]
        scopes += [
            (f"{job_name}: {step.get('name')}", step, index) for index, step in enumerate(steps)
        ]
        for label, node, before in scopes:
            for text in _strings(node):
                for step_id, output in _STEP_REFERENCE.findall(text):
                    producers = [step for step in steps[:before] if step.get("id") == step_id]
                    if not producers or output not in _produced(producers[0]):
                        problems.append(f"{label}: steps.{step_id}.outputs.{output}")
                for needed_job, output in _NEEDS_REFERENCE.findall(text):
                    declared = jobs.get(needed_job, {}).get("outputs", {})
                    if needed_job not in needed or output not in declared:
                        problems.append(f"{label}: needs.{needed_job}.outputs.{output}")
    return problems


@pytest.mark.parametrize("name", ["release.yml", "ci.yml"])
def test_every_output_reference_resolves_to_its_producer(name: str) -> None:
    """A step id or output key that is renamed under an unchanged reference makes it read empty.

    Expected: in each workflow, every `steps.<id>.outputs.<name>` names a step with that id earlier
    in the same job (or any step of the job, for a job's `outputs`) that produces <name>, either a
    run step whose block or invoked script writes `<name>=` to $GITHUB_OUTPUT or an action whose
    outputs the test lists; and every `needs.<job>.outputs.<name>` names a job in `needs` whose
    `outputs` map holds <name>.
    Source: GitHub Actions' expression contexts: a reference to an unknown step or output evaluates
    to an empty string, so the step condition it feeds is silently false.
    """
    assert _unresolved_references(load_workflow(name)) == []


# -- what a gate step does when its script refuses ----------------------------------------


def _gate_cases() -> list[tuple[str, str, int]]:
    cases = []
    for job in ("release", "publish"):
        for name, step in _steps(job).items():
            if "run" in step:
                cases += [(job, name, index) for index in range(len(invoked_scripts(step["run"])))]
    return cases


@linux_only
@pytest.mark.parametrize(("job", "name", "which"), _gate_cases())
def test_a_script_that_refuses_stops_its_step_before_anything_after_it(
    tmp_path: Path, job: str, name: str, which: int
) -> None:
    """A refusing script makes its step fail at once, through the runner's own shell template.

    Expected: running the step's block with `bash --noprofile --norc -eo pipefail`, with the
    script at that position replaced by one that exits 23, ends with exit status 23 and no script
    that follows it in the block was started.
    Source: GitHub Actions' documented behaviour for `shell: bash`: the block runs with
    `-eo pipefail`, so the first failing command ends it.
    """
    block = _steps(job)[name]["run"]
    scripts = invoked_scripts(block)
    root = tmp_path / "work"
    root.mkdir()
    log = tmp_path / "calls.log"
    log.touch()
    stub_scripts(root, scripts, scripts[which], log)
    result = run_block(block, root, shell_environment(root))
    started = [line.split()[0] for line in log.read_text(encoding="utf-8").splitlines()]
    assert result.returncode == 23
    assert started == scripts[: which + 1]
