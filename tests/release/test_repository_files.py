"""The files a release depends on: the changelog title, the build pins, the scanner pin, the ignore
rules and the contributor text.
"""

from __future__ import annotations

import json
import re
import tomllib
from typing import TYPE_CHECKING

import yaml

from tests.release._support import (
    commit_all,
    git,
    init_repo,
    linux_only,
    load_workflow,
    tree,
    write,
)

if TYPE_CHECKING:
    from pathlib import Path


def _text(name: str) -> str:
    return (tree() / name).read_text(encoding="utf-8")


def test_the_changelog_is_the_configured_title_until_a_release_writes_the_first_entry() -> None:
    """The pipeline writes every entry, so before the first release the file is the title alone.

    Expected: the changelog plugin's configured title, plus one final newline, is exactly the text
    of CHANGELOG.md while the file holds no release section; once it does, the file starts with
    that title.
    Source: the changelog plugin's documented behaviour: it writes its title, then the notes, and
    strips an existing copy of the title from the file first, so the file must carry that title
    character for character.
    """
    title = next(
        entry[1]["changelogTitle"]
        for entry in json.loads(_text(".releaserc.json"))["plugins"]
        if isinstance(entry, list) and entry[0] == "@semantic-release/changelog"
    )
    changelog = _text("CHANGELOG.md")
    if re.search(r"^## \[\d+\.\d+\.\d+\]", changelog, flags=re.MULTILINE):
        assert changelog.startswith(title)
    else:
        assert changelog == title + "\n"


def test_the_installer_and_the_secret_scan_pin_the_same_scanner() -> None:
    """Two places name the scanner binary; they must name the same one.

    Expected: the version and the SHA-256 in scripts/release/install_gitleaks.sh equal the
    GITLEAKS_VERSION and GITLEAKS_SHA256 in the secret-scan workflow.
    Source: the installer's header: it is the one place that names which gitleaks binary the release
    trusts, and the scan of the built archives must trust the binary the repository scan trusts.
    """
    installer = _text("scripts/release/install_gitleaks.sh")
    environment = load_workflow("secret-scan.yml")["env"]
    pinned = {
        name: re.search(rf'^{name}="([^"]+)"$', installer, flags=re.MULTILINE)[1]  # type: ignore[index]
        for name in ("GITLEAKS_VERSION", "GITLEAKS_SHA256")
    }
    assert pinned == environment


def test_the_build_backend_is_pinned_exactly_with_nothing_else() -> None:
    """The release is built by one setuptools version, and the build system asks for nothing more.

    Expected: pyproject.toml's [build-system] requires is the single entry setuptools==84.2.1, and
    the backend is setuptools.build_meta.
    Source: the build recipe: the wheel's Generator names one exact setuptools version, so a rebuild
    of the release commit can be compared with what was published.
    """
    system = tomllib.loads(_text("pyproject.toml"))["build-system"]
    assert system == {"requires": ["setuptools==84.2.1"], "build-backend": "setuptools.build_meta"}


def _requirements(path: str) -> list[str]:
    """The requirement lines of a requirements file, joined over continuations, without comments."""
    joined = re.sub(r"\\\n\s*", " ", _text(path))
    return [line for line in joined.splitlines() if line.strip() and not line.startswith("#")]


def test_the_container_tool_is_pinned_exactly() -> None:
    """The tool that runs in the container beside the build environment is the same on every run.

    Expected: scripts/release/requirements.txt names twine alone, pinned with == to a dotted release
    version; in particular not the build packages or the runner's package.
    Source: the metadata gate installs this file's twine pin in its container; the build
    environment's packages are in build-requirements.txt, by hash.
    """
    pins = {
        name: version
        for name, _, version in (
            line.partition("==") for line in _requirements("scripts/release/requirements.txt")
        )
    }
    assert sorted(pins) == ["twine"]
    assert all(re.fullmatch(r"\d+(?:\.\d+)+", version) for version in pins.values())


def test_the_build_environment_is_pinned_by_hash_and_matches_the_declared_setuptools() -> None:
    """The four packages of the build environment are the same files on every run.

    Expected: scripts/release/build-requirements.txt names exactly setuptools, build, packaging
    and pyproject-hooks, each pinned with == to a dotted release version and carrying at least one
    sha256 hash, and its setuptools version equals the one pyproject.toml's [build-system] pins.
    Source: the recipe in scripts/release/build_dist.sh: the build environment is installed from
    this file with --require-hashes, and the declared [build-system] pin stays the declared one.
    """
    lines = _requirements("scripts/release/build-requirements.txt")
    parsed = [
        re.fullmatch(r"([a-z-]+)==(\d+(?:\.\d+)+)((?:\s+--hash=sha256:[0-9a-f]{64})+)", line)
        for line in lines
    ]
    assert None not in parsed
    pins = {match[1]: match[2] for match in parsed if match is not None}
    assert sorted(pins) == ["build", "packaging", "pyproject-hooks", "setuptools"]
    system = tomllib.loads(_text("pyproject.toml"))["build-system"]
    assert system["requires"] == [f"setuptools=={pins['setuptools']}"]


def test_the_runners_one_package_is_pinned_with_hashes() -> None:
    """The only package the release runner installs is checked against hashes.

    Expected: scripts/release/host-requirements.txt names packaging alone, pinned with == to a
    dotted release version, with at least one sha256 hash.
    Source: the release workflow and the hygiene job install this file with --require-hashes, so
    the package the record check imports cannot change under a pinned version.
    """
    lines = _requirements("scripts/release/host-requirements.txt")
    assert len(lines) == 1
    match = re.fullmatch(
        r"packaging==(\d+(?:\.\d+)+)((?:\s+--hash=sha256:[0-9a-f]{64})+)", lines[0]
    )
    assert match is not None


@linux_only
def test_the_release_outputs_are_ignored_by_git(tmp_path: Path) -> None:
    """The release tooling's files never make the working tree look dirty.

    Expected: with the repository's .gitignore, a gitleaks binary at the root, release-records/,
    dist/ and node_modules/ leave `git status --porcelain --untracked-files=all` empty.
    Source: the build script's first rule: the working tree may differ only in the three release
    files and in untracked files .gitignore covers.
    """
    repo = init_repo(tmp_path / "repo")
    write(repo / ".gitignore", _text(".gitignore"))
    commit_all(repo, "chore: start")
    for path in (
        "gitleaks",
        "release-records/SHA256SUMS",
        "dist/pkg.whl",
        "node_modules/pkg/index.js",
    ):
        write(repo / path, "x")
    assert git(repo, "status", "--porcelain", "--untracked-files=all") == ""


def test_contributing_describes_the_release_flow_and_no_longer_the_manual_one() -> None:
    """The branches section says how work reaches dev and main now.

    Expected: CONTRIBUTING.md's "Branches and pull requests" section tells contributors that work
    goes into the open release branch and a change that bumps no version goes into dev; that dev is
    the release trigger and main follows it by forward merge; that versions and the changelog are
    computed with no manual tags; that a breaking change carries both ! and a BREAKING CHANGE:
    footer; and that a revert uses git's form and takes no version bump; and it no longer says
    nothing is released from automation.
    Source: the repository's branching rules in BRANCHING.md: feature branches go into the release
    branch, dev triggers the release and main is forward-merged from dev.
    """
    section = (
        _text("CONTRIBUTING.md").split("## Branches and pull requests\n", 1)[1].split("\n## ", 1)[0]
    )
    flattened = " ".join(section.split())
    for statement in (
        "goes into the open `release/vX.Y.Z` branch",
        "A change that bumps no version goes straight into `dev`",
        "`dev` is the release trigger",
        "`main` follows `dev` by a forward merge",
        "no manual tags",
        "`!` after the type or scope and a `BREAKING CHANGE:` footer",
        "A revert uses git's own form",
        "takes no version bump",
    ):
        assert statement in flattened
    assert "nothing is released from automation" not in flattened
    assert "Branch from `main`" not in flattened


def test_the_readme_branching_row_names_dev_main_and_the_release_branches() -> None:
    """The repository-shape table describes the same flow as the contributor text.

    Expected: the README's Branching row names the release branches, dev as the release trigger and
    main following it by forward merge.
    Source: the repository's branching rules in BRANCHING.md.
    """
    row = next(line for line in _text("README.md").splitlines() if line.startswith("| Branching |"))
    assert row == (
        "| Branching | work goes into the open `release/vX.Y.Z` branch; "
        "`dev` triggers the release and "
        "`main` follows it by forward merge |"
    )


#: The README headings that open an adapter's section.
ADAPTER_HEADINGS = (
    "## OpenAI Agents SDK session adapter",
    "## Google ADK memory service",
    "## LangGraph store",
)
CONFIG_HEADING = "## The configuration file"
_YAML_BLOCK = re.compile(r"^```yaml\n(.*?)^```$", re.MULTILINE | re.DOTALL)


def configuration_section_problems(readme: str) -> list[str]:
    """Return what is wrong with the README's configuration-file section; empty when it is sound.

    The section must exist, come before the first adapter's heading, and hold a ``yaml`` block that
    parses to a mapping with ``database.path``.
    """
    lines = readme.splitlines()
    if CONFIG_HEADING not in lines:
        return [f"the README has no {CONFIG_HEADING!r} heading"]
    start = lines.index(CONFIG_HEADING)
    adapters = [lines.index(heading) for heading in ADAPTER_HEADINGS if heading in lines]
    if adapters and start > min(adapters):
        return [f"{CONFIG_HEADING!r} comes after an adapter heading"]
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    block = _YAML_BLOCK.search("\n".join(lines[start:end]) + "\n")
    if block is None:
        return ["the section holds no yaml block"]
    try:
        parsed = yaml.safe_load(block.group(1))
    except yaml.YAMLError as error:
        return [f"the yaml block does not parse: {error}"]
    database = parsed.get("database") if isinstance(parsed, dict) else None
    if not isinstance(database, dict) or not database.get("path"):
        return ["the yaml block has no database.path"]
    return []


def test_the_readme_explains_the_configuration_file_before_the_first_adapter() -> None:
    """The quick start opens ``engrava.yaml``, so the README says what that file holds first.

    Expected: a ``## The configuration file`` heading before the first adapter heading, whose
    section holds a ``yaml`` block that parses and carries ``database.path``.
    Source: every adapter example opens a store from ``engrava.yaml``; a reader who copies one
    meets a missing file unless the README shows the file.
    """
    assert configuration_section_problems(_text("README.md")) == []


def test_a_readme_without_a_sound_configuration_section_is_reported() -> None:
    """The counter-states: each way the section can be missing or wrong is named.

    Expected: the block removed, the heading moved after an adapter, the heading removed, an
    unparseable block and a block without ``database.path`` are each reported; the README as it
    stands is not.
    Source: the check above would also pass if it could not fail.
    """
    readme = _text("README.md")
    section = readme[readme.index(CONFIG_HEADING) : readme.index(ADAPTER_HEADINGS[0])]
    block = section[section.index("```yaml") : section.rindex("```") + 3]
    config_line = "  path: ./agent-sessions.db"
    moved = readme.replace(section, "").replace(ADAPTER_HEADINGS[1], section + ADAPTER_HEADINGS[1])
    states = {
        "block removed": readme.replace(block, ""),
        "heading moved after an adapter": moved,
        "heading removed": readme.replace(CONFIG_HEADING, "## Configuration"),
        "yaml does not parse": readme.replace(config_line, "  path: [unclosed"),
        "no database.path": readme.replace(config_line, "  file: ./agent-sessions.db"),
    }
    assert configuration_section_problems(readme) == []
    for name, text in states.items():
        assert text != readme, name
        assert configuration_section_problems(text), name


README_TITLE = "# Engrava Integrations"


def test_the_readme_is_titled_with_the_product_name() -> None:
    """The README opens with the product name, not the package name.

    Expected: the first line of README.md is exactly ``# Engrava Integrations``; the package name
    ``# engrava-integrations`` and a README with no title line are each refused.
    Source: the README is the repository's front page, which names the product; the package name
    stays in code spans and install commands.
    """
    readme = _text("README.md")
    assert readme.splitlines()[0] == README_TITLE
    for name, text in {
        "package name as title": readme.replace(README_TITLE, "# engrava-integrations", 1),
        "no title line": readme.split("\n", 1)[1],
    }.items():
        assert text.splitlines()[0] != README_TITLE, name
