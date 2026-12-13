#!/usr/bin/env bash
# Decide whether a pull request's head branch is allowed, given the branch it targets.
#
# Usage: scripts/check_branch_name.sh <head-branch> <base-branch>
#
# In this order:
#   1. a pull request into `main` is allowed only from `dev`;
#   2. a pull request from `dev` is allowed only into `main`;
#   3. a pull request from `dev` into `main` passes (the forward merge after a release);
#   4. every other pull request keeps the naming rules: <type>/<kebab-description> for ordinary
#      work branches, or release/v<X.Y.Z> and hotfix/v<X.Y.Z> for version branches, 50 characters
#      at most.
#
# Exit status: 0 when the branch is allowed, 1 when it is not.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: check_branch_name.sh <head-branch> <base-branch>" >&2
  exit 2
fi
BRANCH="$1"
BASE="$2"

if [ "$BASE" = "main" ] && [ "$BRANCH" != "dev" ]; then
  echo "A pull request into 'main' must come from 'dev', not from '$BRANCH'."
  echo "'main' follows 'dev' by forward merge after a release."
  echo ""
  echo "See BRANCHING.md"
  exit 1
fi

if [ "$BRANCH" = "dev" ] && [ "$BASE" != "main" ]; then
  echo "'dev' may open a pull request only into 'main', not into '$BASE'."
  echo ""
  echo "See BRANCHING.md"
  exit 1
fi

if [ "$BRANCH" = "dev" ] && [ "$BASE" = "main" ]; then
  echo "Forward merge OK: 'dev' into 'main'"
  exit 0
fi

# Schema: <type>/<kebab-description> for ordinary work branches;
# release/hotfix branches carry a semantic version (release/vX.Y.Z),
# so they have their own arm that permits the dots a kebab slug forbids.
KEBAB='^(feature|fix|chore|docs|style|refactor|perf|test|build|ci|revert|content)/[a-z0-9-]+$'
SEMVER='^(release|hotfix)/v[0-9]+\.[0-9]+\.[0-9]+(-[a-z0-9.-]+)?(\+[a-z0-9.-]+)?$'
if [[ ! "$BRANCH" =~ $KEBAB && ! "$BRANCH" =~ $SEMVER ]]; then
  echo "Invalid branch name: '$BRANCH'"
  echo ""
  echo "Required format:"
  echo "  - work branches: <type>/<kebab-description>"
  echo "    (types: feature, fix, chore, docs, style, refactor, perf,"
  echo "     test, build, ci, revert, content; lowercase, kebab-case)"
  echo "  - release/hotfix: release/v<X.Y.Z> or hotfix/v<X.Y.Z>"
  echo ""
  echo "See BRANCHING.md"
  exit 1
fi

if [ ${#BRANCH} -gt 50 ]; then
  echo "Branch name too long (${#BRANCH} chars, max 50): '$BRANCH'"
  exit 1
fi

echo "Branch shape OK: '$BRANCH' (${#BRANCH} chars)"
