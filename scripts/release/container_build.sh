#!/usr/bin/env bash
# The build container's part of the release build: the sdist and the wheel, from the extracted release
# tree, by the one recipe. build.sh runs it inside the first container of in_container.sh and nowhere
# else, so that the packages the build installs from the package index never run in the release run's
# process tree, which holds the release token.
#
# Usage: scripts/release/container_build.sh <source> <out>
#   <source>  the extracted release tree (`git archive` of the tree T); only read
#   <out>     the directory that receives dist/ and build-tools.txt; written
#
# build_dist.sh does the work. The gates are not run here: they run in a second
# container (container_gates.sh) that cannot change what this one built.
#
# BUILD_PYTHON names the interpreter used; it defaults to python3.12.
set -euo pipefail

fail() { echo "container build: $*" >&2; exit 1; }

[ "$#" -eq 2 ] || fail "usage: container_build.sh <source> <out>"
source_directory="$1"
out="$2"

bash "$source_directory/scripts/release/build_dist.sh" "$source_directory" "$out/dist" "$out/build-tools.txt"
