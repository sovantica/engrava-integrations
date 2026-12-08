#!/usr/bin/env bash
# The gates container's part of the release build: every gate, on the built archives. build.sh
# runs it inside the second container of in_container.sh, which mounts dist/, this directory and the
# scanner read-only and writes nothing the host reads back but this script's exit status. So the code
# the install gate loads from the package index cannot change what an earlier gate passed; the host
# also hashes dist/ before and after and refuses if a byte moved.
#
# Usage: scripts/release/container_gates.sh <version> <dist> <scanner>
#   <version>  the release version, MAJOR.MINOR.PATCH
#   <dist>     the directory of built archives; only read
#   <scanner>  the pinned gitleaks binary; only read
#
# In order, each gate stopping this script if it refuses: exactly one wheel and one sdist for the
# version; `twine check`; a secret scan of both unpacked archives; and four fresh environments that
# install the wheel (base and each extra). The working directory is the directory that holds dist/.
#
# BUILD_PYTHON names the interpreter used; it defaults to python3.12.
set -euo pipefail

fail() { echo "container gates: $*" >&2; exit 1; }

[ "$#" -eq 3 ] || fail "usage: container_gates.sh <version> <dist> <scanner>"
version="$1"
dist="$2"
scanner="$3"
python="${BUILD_PYTHON:-python3.12}"
scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ "$(basename "$dist")" = dist ] || fail "$dist is not a directory named dist"

cd "$(dirname "$dist")"
"$python" "$scripts/check_dist_cardinality.py" dist "$version"
bash "$scripts/container_twine_check.sh" "$scripts" dist
"$python" "$scripts/check_dist_content.py" dist --scanner "$scanner"
"$python" "$scripts/check_installs.py" dist "$version"
