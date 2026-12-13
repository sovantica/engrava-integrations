#!/usr/bin/env bash
# The metadata gate, for a place that has no twine installed: create a fresh environment holding the
# pinned twine, then run check_dist_metadata.py with it over a directory of built archives.
#
# Usage: scripts/release/container_twine_check.sh <scripts-directory> <dist-directory>
#   <scripts-directory> holds requirements.txt (the pin) and check_dist_metadata.py.
#
# Both callers run it inside the container of in_container.sh: build.sh for the metadata gate of the
# build, and the publish job for its own check of the artefact it ships. twine and its dependencies
# come from the package index, so they must not run in a process tree that holds a credential or
# can request one. The directories are only read.
#
# BUILD_PYTHON names the interpreter that creates the environment; it defaults to python3.12.
set -euo pipefail

fail() { echo "twine check: $*" >&2; exit 1; }

[ "$#" -eq 2 ] || fail "usage: container_twine_check.sh <scripts-directory> <dist-directory>"
scripts="$1"
dist="$2"
python="${BUILD_PYTHON:-python3.12}"

pin="$(sed -n 's/^\(twine==[0-9][0-9.]*\)$/\1/p' "$scripts/requirements.txt")"
[ -n "$pin" ] || fail "$scripts/requirements.txt has no exact 'twine==X.Y.Z' pin"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

"$python" -m venv --without-pip "$work/venv"
"$python" -m pip --python "$work/venv/bin/python" install --disable-pip-version-check --no-input "$pin"
"$work/venv/bin/python" "$scripts/check_dist_metadata.py" "$dist"
