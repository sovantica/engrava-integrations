#!/usr/bin/env bash
# The release build: one build of one tree, gated, run inside the release tooling's `prepare`
# step after the version has been written, so a refusal anywhere stops the run before a commit,
# a tag or a release exists.
#
# Usage: scripts/release/build.sh <version>
#
# In order:
#   1. the working tree must show changes only to the three files the release commit holds
#      (CHANGELOG.md, pyproject.toml, src/engrava_integrations/__init__.py), unstaged, and no
#      untracked file that .gitignore does not cover;
#   2. those files are staged in a private index, and `git write-tree` on it names the tree T the
#      release commit will hold. The repository's own index is left untouched on purpose: the
#      release commit is made afterwards by the git plugin, which commits only the files that
#      differ from the index, so files staged here would be skipped and no release commit made;
#   3. `git archive T` is extracted into a fresh directory;
#   4. in the build container (in_container.sh), container_build.sh builds the sdist and the wheel from
#      that directory by the one recipe (build_dist.sh). When it exits, the host checks what it left
#      (it follows no link the container left, see below) and hashes every file in dist/;
#   5. in the gates container, container_gates.sh runs the gates on dist/, mounted read-only: exactly
#      one wheel and one sdist for the version; `twine check`; a secret scan of both unpacked archives;
#      and four fresh environments that install the wheel (base and each extra). It writes nothing
#      the host reads back but its exit status;
#   6. only when both containers exited 0 and dist/ holds exactly the same files with the same sha256
#      as before the gates ran, on the host: dist/ is copied out and the records are written to
#      release-records/: release-tree.txt (T), build-tools.txt and SHA256SUMS, which is the hash list
#      of step 4. A refusal before this step leaves no dist/ and no record, so nothing can be uploaded
#      as if it had passed.
#
# What the host reads back from the build container is dist/ and build-tools.txt, and nothing it
# cannot vouch for. A host process that opens a link opens its target with its own rights and its own
# /proc/self: a build-tools.txt linked to /proc/self/environ would make the host's `cp` copy its own
# environment, the release token included, into the records that are uploaded. So, before the gates
# container starts and before any record is written, the host refuses unless dist/ is a real directory
# of regular files, and build-tools.txt is a regular file of at most 4 KiB, tested for its type before
# anything reads it (a FIFO would block the read), whose bytes are exactly the four lines build_dist.sh
# writes, in order, each ended by a newline, with the setuptools and build versions the extracted tree
# pins.
# The containers have exited by then, so nothing can change between the check and the copy.
#
# Why two containers: this step runs as a descendant of semantic-release, which holds the release
# token in its environment, and any process of the same user can read an ancestor's environment
# through /proc. The packages the build and the gates install come from the package index, so their
# code must not run in this process tree. And the gates must not be able to change what the build
# made: the install gate loads index code after the other gates have passed, so it runs where dist/ is
# read-only, and the host compares hashes around it. What stays on the host is git, this repository's
# own scripts and the standard library (see in_container.sh for the boundary of each container).
#
# The scanner is the pinned gitleaks binary that install_gitleaks.sh places at the repository root.
set -euo pipefail

fail() { echo "build: $*" >&2; exit 1; }

[ "$#" -eq 1 ] || fail "usage: build.sh <version>"
version="$1"
[[ "$version" =~ ^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]] \
  || fail "'$version' is not a bare MAJOR.MINOR.PATCH version"

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
assets=(CHANGELOG.md pyproject.toml src/engrava_integrations/__init__.py)

# Output of an earlier attempt must not be mistaken for this one's.
rm -rf dist release-records

status="$(git status --porcelain --untracked-files=all)"
unexpected=""
while IFS= read -r line; do
  [ -n "$line" ] || continue
  code="${line:0:2}"
  path="${line:3}"
  allowed=no
  case "$code" in
    " M")
      for asset in "${assets[@]}"; do
        [ "$path" = "$asset" ] && allowed=yes
      done
      ;;
  esac
  [ "$allowed" = yes ] || unexpected+="  $line"$'\n'
done <<< "$status"
[ -z "$unexpected" ] || fail $'the working tree holds changes beyond the release files:\n'"$unexpected"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# The tree the release commit will hold: HEAD's tree with the three files as they are now, taken in
# a private index so the repository's own index stays as it is.
export GIT_INDEX_FILE="$work/index"
git read-tree HEAD
git add -- "${assets[@]}"
tree="$(git write-tree)"
unset GIT_INDEX_FILE

src="$work/src"
out="$work/out"
mkdir "$src" "$out"
git archive "$tree" | tar -x -C "$src"

scanner="$root/gitleaks"
[ -f "$scanner" ] || fail "the scanner $scanner is not installed; scripts/release/install_gitleaks.sh installs it"

# The hashes of every file of a directory, as `<sha256>  <name>` lines sorted by name. It fails for a
# missing directory and for anything in it that is not a regular file (a link, a directory, a device).
dist_hashes() {
  local directory="$1"
  [ -d "$directory" ] || return 1
  [ -z "$(find "$directory" -mindepth 1 ! -type f -print -quit)" ] || return 1
  (cd "$directory" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum) | sed 's|  \./|  |'
}

# Refuses unless the build container's output is what the host is willing to read back (see the header).
check_build_output() {
  local output="$1" setuptools_pin="$2" build_pin="$3" tools="$1/build-tools.txt" lines
  [ ! -L "$output/dist" ] || fail "the build container left dist/ as a link"
  [ -d "$output/dist" ] || fail "the build container left no dist/"
  [ ! -L "$tools" ] || fail "the build container left build-tools.txt as a link"
  [ -f "$tools" ] || fail "the build container left no build-tools.txt of a regular file"
  [ "$(wc -c < "$tools")" -le 4096 ] || fail "build-tools.txt is larger than 4 KiB"
  mapfile -t lines < "$tools"
  [ "${#lines[@]}" -eq 4 ] || fail "build-tools.txt does not hold exactly four lines"
  [[ "${lines[0]}" =~ ^python\ [0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "build-tools.txt: line 1 is not 'python X.Y.Z'"
  [ "${lines[1]}" = "setuptools $setuptools_pin" ] || fail "build-tools.txt: line 2 is not 'setuptools $setuptools_pin'"
  [ "${lines[2]}" = "build $build_pin" ] || fail "build-tools.txt: line 3 is not 'build $build_pin'"
  [[ "${lines[3]}" =~ ^distutils\ /[A-Za-z0-9_./+-]+$ ]] || fail "build-tools.txt: line 4 is not 'distutils' and an absolute path"
  # A bash string cannot hold a NUL byte, so a line read above ends at one while `cp` would copy what
  # follows it: the file must be exactly the accepted lines, each ended by a newline.
  cmp -s "$tools" <(printf '%s\n' "${lines[@]}") || fail "build-tools.txt holds bytes beyond its four lines"
}

bash scripts/release/in_container.sh --ro "$src" --rw "$out" \
  -- bash "$src/scripts/release/container_build.sh" "$src" "$out"

# The versions the extracted tree pins, read on the host from the tree itself.
setuptools_pin="$(sed -n 's/^requires = \["setuptools==\([0-9][0-9.]*\)"\]$/\1/p' "$src/pyproject.toml")"
build_pin="$(sed -n 's/^build==\([0-9][0-9.]*\)\( .*\)\{0,1\}$/\1/p' "$src/scripts/release/build-requirements.txt")"
[ -n "$setuptools_pin" ] || fail "cannot read the setuptools pin of [build-system] from the extracted tree"
[ -n "$build_pin" ] || fail "cannot read the build pin from the extracted tree's build-requirements.txt"
check_build_output "$out" "$setuptools_pin" "$build_pin"

built="$(dist_hashes "$out/dist")" || fail "the build container left no dist/ of regular files"
[ -n "$built" ] || fail "the build container left an empty dist/"

bash scripts/release/in_container.sh --ro "$src/scripts/release" --ro "$out/dist" --ro "$scanner" \
  -- bash "$src/scripts/release/container_gates.sh" "$version" "$out/dist" "$scanner"

after="$(dist_hashes "$out/dist")" || fail "dist/ is no longer a directory of regular files after the gates"
[ "$after" = "$built" ] || fail "dist/ is not what the build container left: a file changed, appeared or went while the gates ran"

cp -R "$out/dist" dist
mkdir release-records
printf '%s\n' "$tree" > release-records/release-tree.txt
cp "$out/build-tools.txt" release-records/build-tools.txt
printf '%s\n' "$built" | sed 's|^\([0-9a-f]*\)  |\1  dist/|' | LC_ALL=C sort -k2 > release-records/SHA256SUMS
cat release-records/SHA256SUMS
