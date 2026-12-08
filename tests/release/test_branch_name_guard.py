"""The rule the branch-name guard applies to a pull request's head and base branches."""

from __future__ import annotations

import pytest

from tests.release._support import linux_only, load_workflow, run, tree


def _guard(head: str, base: str) -> tuple[int, str]:
    result = run(["bash", tree() / "scripts" / "check_branch_name.sh", head, base])
    return result.returncode, result.stdout


@linux_only
@pytest.mark.parametrize(
    "head", ["feature/add-a-thing", "fix/a-bug", "release/v0.1.0", "hotfix/v0.1.1", "docs/readme"]
)
def test_a_pull_request_into_main_from_a_branch_other_than_dev_is_refused(head: str) -> None:
    """Only the forward merge reaches main.

    Expected: for a pull request into main from a feature, fix, release, hotfix or docs branch, the
    guard exits 1 and says that main takes pull requests from dev only.
    Source: the guard's documented rule in scripts/check_branch_name.sh: a pull request into main
    is allowed only from dev.
    """
    status, out = _guard(head, "main")
    assert status == 1
    assert out.startswith(f"A pull request into 'main' must come from 'dev', not from '{head}'.")


@linux_only
@pytest.mark.parametrize("base", ["release/v0.1.0", "feature/other-work", "hotfix/v0.1.1", "dev"])
def test_a_pull_request_from_dev_into_a_branch_other_than_main_is_refused(base: str) -> None:
    """dev is the release trigger and opens one kind of pull request only.

    Expected: for a pull request from dev into a release branch, a feature branch, a hotfix branch
    or dev itself, the guard exits 1 and says that dev may open a pull request only into main.
    Source: the guard's documented rule in scripts/check_branch_name.sh: a pull request from dev is
    allowed only into main.
    """
    status, out = _guard("dev", base)
    assert status == 1
    assert out.startswith(f"'dev' may open a pull request only into 'main', not into '{base}'.")


@linux_only
def test_a_pull_request_from_dev_into_main_passes() -> None:
    """The forward merge after a release is the one pull request main takes.

    Expected: for a pull request from dev into main, the guard exits 0 and says it is the forward
    merge.
    Source: the guard's documented rule in scripts/check_branch_name.sh: a pull request from dev
    into main passes.
    """
    assert _guard("dev", "main") == (0, "Forward merge OK: 'dev' into 'main'\n")


@linux_only
@pytest.mark.parametrize("base", ["release/v0.1.0", "dev"])
@pytest.mark.parametrize(
    "head",
    [
        "feature/priority-signal-hybrid-search",
        "fix/empty-count",
        "docs/quickstart-update",
        "content/blog-post",
        "release/v0.1.0",
        "release/v1.2.3-rc.1",
        "hotfix/v0.1.1",
        "feature/" + "a" * 42,
    ],
)
def test_a_name_that_follows_the_naming_rules_is_accepted_into_a_release_or_dev(
    head: str, base: str
) -> None:
    """Every pull request that is not into or from main keeps the naming rules.

    Expected: for the accepted branch shapes (a typed kebab-case work branch, a release or hotfix
    version branch, a name of exactly 50 characters) into a release branch or dev, the guard
    exits 0.
    Source: the guard's documented rule in scripts/check_branch_name.sh: <type>/<kebab-description>
    or release/hotfix/v<X.Y.Z>, 50 characters at most.
    """
    assert len(head) <= 50
    status, out = _guard(head, base)
    assert (status, out) == (0, f"Branch shape OK: '{head}' ({len(head)} chars)\n")


@linux_only
@pytest.mark.parametrize(
    "head",
    [
        "Feature/upper-case",
        "feature/Has_Underscore",
        "feature/has space",
        "wip/not-a-type",
        "feature",
        "release/0.1.0",
        "release/v0.1",
        "feature/" + "a" * 43,
    ],
)
def test_a_name_that_breaks_the_naming_rules_is_refused(head: str) -> None:
    """A branch that is not <type>/<kebab-description> or a version branch is refused.

    Expected: for a name with upper case, an underscore, a space, an unknown type, no type, a
    release branch without the 'v', a two-part version or 51 characters, the guard exits 1.
    Source: the guard's documented rule in scripts/check_branch_name.sh: other pull requests keep
    the naming rules and the 50-character limit.
    """
    status, _ = _guard(head, "release/v0.1.0")
    assert status == 1


def test_the_workflow_hands_the_head_and_the_base_to_the_script() -> None:
    """The guard job runs the script with the pull request's head and base branches.

    Expected: the workflow's only job is named 'Validate branch name', skips Dependabot, and its
    validating step runs scripts/check_branch_name.sh with the head and base branch names taken
    from the event.
    Source: the branch-name-guard workflow: the check's name is what the branch rules require, and
    the rule itself lives in the script.
    """
    jobs = load_workflow("branch-name-guard.yml")["jobs"]
    job = jobs["check"]
    step = next(step for step in job["steps"] if step.get("name") == "Validate shape")
    assert (list(jobs), job["name"], job["if"]) == (
        ["check"],
        "Validate branch name",
        "github.actor != 'dependabot[bot]'",
    )
    assert step["env"] == {"BRANCH": "${{ github.head_ref }}", "BASE": "${{ github.base_ref }}"}
    assert step["run"] == 'bash scripts/check_branch_name.sh "$BRANCH" "$BASE"'
