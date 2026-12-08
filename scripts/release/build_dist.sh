#!/usr/bin/env bash
# Build the sdist and the wheel from a source tree, by the one recipe the release is built by.
#
# Usage: scripts/release/build_dist.sh <source-directory> <dist-directory> <build-tools-file>
#
# The source directory is `git archive <tree>` of the release tree, extracted by build.sh. It is
# only read: the build runs in a copy of it, so the directory can be mounted read-only.
#
# The recipe, so that a rebuild of the release commit can be compared with what was published:
#   * the source is that extracted tree, never the working tree;
#   * the build environment is a fresh virtual environment holding exactly four packages, setuptools,
#     the `build` frontend and its two dependencies, installed from build-requirements.txt by version and
#     sha256 (wheels only, `--require-hashes`), and nothing else. That file's setuptools version must equal
#     the `[build-system]` pin of the copy's pyproject.toml, which stays the declared one;
#   * `python -m build --no-isolation` keeps its default route: the sdist first, then the wheel
#     built from that sdist;
#   * the build's environment is built with `env -i` from an allowlist, so nothing from the
#     invoking shell reaches it: PATH with the environment's bin first, a fresh empty HOME and
#     TMPDIR, LANG=C.UTF-8 and SETUPTOOLS_USE_DISTUTILS=local (setuptools uses the distutils it
#     bundles). No PYTHONPATH, no other PYTHON* variable and no DIST_EXTRA_CONFIG get through;
#   * before building, it asserts that no distutils.cfg lies beside the bundled distutils, a file
#     setuptools reads even inside an isolated build.
#
# build.sh runs this inside the container of in_container.sh, because the packages it installs
# come from the index and must not run in the release run's process tree.
#
# BUILD_PYTHON names the interpreter that creates the environment; it defaults to python3.12.
# pip's own configuration is inherited, so the pinned packages come from wherever pip is told.
set -euo pipefail

fail() { echo "build: $*" >&2; exit 1; }

[ "$#" -eq 3 ] || fail "usage: build_dist.sh <source-directory> <dist-directory> <build-tools-file>"
source_directory="$1"
dist="$2"
tools_file="$3"
[ -d "$source_directory" ] || fail "$source_directory is not a directory"

python="${BUILD_PYTHON:-python3.12}"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir "$work/src" "$work/home" "$work/tmp"

cp -R "$source_directory/." "$work/src/"

setuptools_pin="$("$python" - "$work/src/pyproject.toml" <<'PY'
import re
import sys
import tomllib

with open(sys.argv[1], "rb") as handle:
    requires = tomllib.load(handle)["build-system"]["requires"]
if len(requires) != 1 or not re.fullmatch(r"setuptools==[0-9]+\.[0-9]+\.[0-9]+", requires[0]):
    sys.exit(f"[build-system] requires must be exactly one 'setuptools==X.Y.Z' pin, found {requires}")
print(requires[0].partition("==")[2])
PY
)"
requirements_file="$work/src/scripts/release/build-requirements.txt"
requirement_version() {   # the version a requirement line of the file pins, from `name==X.Y.Z` at a line start
  sed -n "s/^$1==\\([0-9][0-9.]*\\)\\( .*\\)\\{0,1\\}\$/\\1/p" "$requirements_file"
}
build_pin="$(requirement_version build)"
[ -n "$build_pin" ] || fail "scripts/release/build-requirements.txt has no exact 'build==X.Y.Z' pin"
file_setuptools_pin="$(requirement_version setuptools)"
[ "$file_setuptools_pin" = "$setuptools_pin" ] \
  || fail "scripts/release/build-requirements.txt pins setuptools '$file_setuptools_pin' but [build-system] requires '$setuptools_pin'"

venv="$work/venv"
"$python" -m venv --without-pip "$venv"
"$python" -m pip --python "$venv/bin/python" install --disable-pip-version-check --no-input \
  --require-hashes --only-binary=:all: -r "$requirements_file"

# The environment holds the two pins and the frontend's own dependencies, and nothing else.
installed="$("$venv/bin/python" -I -c '
import importlib.metadata as metadata
print(" ".join(sorted(d.metadata["Name"].lower().replace("_", "-") for d in metadata.distributions())))
')"
[ "$installed" = "build packaging pyproject-hooks setuptools" ] \
  || fail "the build environment holds [$installed], expected exactly [build packaging pyproject-hooks setuptools]"

build_env=(
  env -i
  PATH="$venv/bin:/usr/bin:/bin"
  HOME="$work/home"
  TMPDIR="$work/tmp"
  LANG=C.UTF-8
  SETUPTOOLS_USE_DISTUTILS=local
)

distutils_dir="$("${build_env[@]}" "$venv/bin/python" -c 'import os, setuptools, distutils; print(os.path.dirname(distutils.__file__))')"
[ ! -e "$distutils_dir/distutils.cfg" ] \
  || fail "$distutils_dir/distutils.cfg exists; it would change what the build produces"

rm -rf "$dist"
mkdir -p "$dist"
(cd "$work/src" && "${build_env[@]}" "$venv/bin/python" -m build --no-isolation --outdir "$dist")

{
  echo "python $("$venv/bin/python" -c 'import platform; print(platform.python_version())')"
  echo "setuptools $setuptools_pin"
  echo "build $build_pin"
  echo "distutils $distutils_dir"
} > "$tools_file"
