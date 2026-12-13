#!/usr/bin/env bash
# The one place that names which gitleaks binary the release trusts and how that trust is
# checked. The release job installs it here, before the release tooling runs, and the
# content scan of the built archives (check_dist_content.py) finds it at the repository root.
#
# The binary is downloaded from the project's own release page and checked against a SHA-256
# pinned in this file, not against a checksum fetched from the same page at run time. No
# third-party action is used: this repository's workflows use GitHub-owned and
# verified-publisher actions only.
#
# Usage: scripts/release/install_gitleaks.sh [destination-directory]
#   The destination defaults to the repository root. The binary is written there as
#   "gitleaks" (Linux x86_64 only: the release job runs on ubuntu-latest).
set -euo pipefail

GITLEAKS_VERSION="8.30.1"
GITLEAKS_SHA256="551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
destination="${1:-$root}"
mkdir -p "$destination"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

archive="$work/gitleaks.tar.gz"
url="https://github.com/gitleaks/gitleaks/releases/download/v${GITLEAKS_VERSION}/gitleaks_${GITLEAKS_VERSION}_linux_x64.tar.gz"

echo "install gitleaks: downloading v${GITLEAKS_VERSION}" >&2
curl -sSfL "$url" -o "$archive"
echo "${GITLEAKS_SHA256}  ${archive}" | sha256sum -c -

tar -xzf "$archive" -C "$work" gitleaks
chmod +x "$work/gitleaks"
mv "$work/gitleaks" "$destination/gitleaks"

"$destination/gitleaks" version
