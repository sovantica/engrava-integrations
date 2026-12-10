# Contributing to engrava-integrations

Thanks for your interest. This repository holds adapters that expose Engrava
through an agent framework's own memory interface. Before proposing a change,
please check [README.md](README.md) for what belongs here: a bundle for an
agent host belongs in `engrava-plugins`, and memory behaviour itself belongs in
`engrava`.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
make install   # editable install + dev dependencies + git hooks
make check     # the full local gate
```

`make install` also needs Node and npm on your PATH: the commit-msg hook runs
commitlint, which is installed there.

## Quality bar

A change is not done until all of this holds (`make check` runs it):

- **Linting:** `ruff check` and `ruff format --check` clean, no rule disabled
  without a comment saying why.
- **Typing:** `mypy --strict` clean. No bare `Any`, no unexplained
  `# type: ignore`.
- **Coverage:** 90% minimum, enforced by `--cov-fail-under=90`.
- **Docstrings:** Google-style on every public symbol.
- **Errors:** typed exceptions; never a bare `except`; never a silently
  swallowed error.
- **No shortcuts:** no `TODO`/`FIXME`/`HACK` in shipped code; open an issue.
- **Repo hygiene:** `scripts/check_repo_hygiene.py` requires `README.md` to
  carry the seam paragraph from `docs/seam-boundary.md` verbatim, and every
  tracked JSON file to parse.

Two rules apply here:

- **An adapter translates; it does not decide.** No retrieval tuning per
  framework, and no second implementation of memory.
- **No framework package becomes a base dependency.** Each framework arrives
  through its own extra, and only for the install that asks for it.

## Git hooks

`make install` points git at this repository's own `.githooks/` directory and
installs commitlint locally so the hook can run it. Both steps live in
`scripts/install_hooks.sh`, which you can also run directly, **from the primary
checkout only**. It refuses to run from a linked worktree, naming the primary
checkout to run it from instead: `core.hooksPath` lives in the shared
`.git/config`, so installing from a worktree would repoint every checkout's
hooks at that worktree's own `.githooks/`, which disappears the moment the
worktree is removed.

- **`.githooks/commit-msg`** lints the message of the commit being created,
  including the commit `git merge --squash` creates, whose message is
  hand-written and does not exist until the merge runs. It skips only a true
  merge commit, whose message git writes itself.
- `make install` sets `core.hooksPath` to an **absolute** path, not the literal
  string `.githooks`. A relative value is resolved separately by every checkout,
  so a linked worktree on a branch laid out differently would silently run a
  different copy, or no hook at all, with the commit still succeeding.
- **If commitlint cannot be resolved at all, the commit is refused**, with a
  message naming the checkout to run `make install` from. A missing linter fails
  the gate even when the hook file exists.
- The hook first runs any locally installed hook at the standard git hooks
  path shared by every worktree, **before** the grammar check. A linter
  problem therefore never skips that hook, and wiring this hook never silently
  disables one that was already protecting the repository.
- `make gate` checks that `core.hooksPath` is set to a working absolute path
  **and** that commitlint actually resolves from the current checkout, not
  merely that a hook file is present and executable.

**What this does not cover.** A commit created by `git rebase -i` with a
`squash` action fires no `commit-msg` hook at all: git's own sequencer passes
`--no-verify` to the `git commit` it runs internally. On a branch that goes
through a pull request, CI's `commitlint.yml` still lints that commit as an
ordinary part of the branch. Prefer `git merge --squash` over `git rebase -i` +
`squash` on a branch that will not go through a pull request.

## Commit messages

[Conventional Commits 1.0.0](https://www.conventionalcommits.org/): `<type>(<scope>): <description>`.

- Types: `feat`, `fix`, `perf`, `docs`, `style`, `refactor`, `test`, `build`,
  `ci`, `chore`, `revert`.
- Scopes: the allowlist in [`commit-scopes.json`](commit-scopes.json). Add a
  scope there, not in `.commitlintrc.js`.
- Header: 100 characters maximum, imperative mood, no trailing period.
- Keep messages terse. The header carries the change; the diff is already in
  git.

## Branches and pull requests

- Name a work branch `<type>/<kebab-description>`, 50 characters maximum, enforced by CI.
  Work that releases a version (a `feat`, `fix` or `perf` commit, or a breaking change) goes into
  the open `release/vX.Y.Z` branch; open one first if none is. A change that bumps no version
  goes straight into `dev`.
- `dev` is the release trigger: merging a release branch into `dev` computes the version and
  publishes it. `main` follows `dev` by a forward merge, and a pull request into `main` comes
  from `dev` only. Two workflows hold these invariants: `release-merge-discipline.yml` fails a
  `release/*` branch when the commits on it that are not on `dev` include a merge commit, and
  `main-carries-the-released-tag.yml` fails, daily and on every push to `main`, when `main` does
  not contain the newest version tag.
- Versions and the CHANGELOG are computed from Conventional Commit messages at release. There are
  no manual tags and no hand-written release sections.
- A breaking change carries both `!` after the type or scope and a `BREAKING CHANGE:` footer.
- A revert uses git's own form, `Revert "<original header>"`, and takes no version bump.
- The release pull request into `dev` is titled `chore(release): X.Y.Z`, and the forward merge into
  `main` is titled `chore(release): promote X.Y.Z to stable`.
- One focused change per pull request. Open an issue first if the change is non-trivial.
- Run `make check` locally before pushing. CI is a check, not a write loop.

## Public-surface hygiene

Assume every commit message, branch name, pull-request title and code comment in
this repository is world-visible, because it is. Use the repository's own GitHub
issue and pull-request numbers as durable identifiers. If a reference would only
make sense to someone with access to a private workflow, leave it out.
