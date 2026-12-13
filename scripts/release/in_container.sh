#!/usr/bin/env bash
# Run one command in a throwaway container, so that code resolved from the package index at
# release time never runs in the release run's process tree. This is the only place that names
# the image and the flags.
#
# Why a container: semantic-release holds the release token in its environment, and every
# `prepare` command runs as its descendant. Removing variables from a child's environment does
# not hide the token, because any process of the same user can read an ancestor's
# /proc/<pid>/environ. A package that builds or runs on install would be such a process. In the
# container the process table is the container's own, and the environment is the allowlist below.
#
# Usage: in_container.sh [--ro PATH]... [--rw PATH]... -- COMMAND [ARGUMENT...]
#   --ro PATH   mount the host path read-only, at the same path inside
#   --rw PATH   mount the host path read-write, at the same path inside
# Mounting at the same path means a command names a path the same way inside and outside.
#
# The container:
#   * is the python:3.12-slim image, pinned by digest (resolved 2026-11-03 with `docker pull`
#     and `docker inspect`);
#   * shares no host namespace: no host PID, IPC, network or user namespace, and runs as the
#     invoking user, not as root, with every capability dropped and no new privileges;
#   * has no environment but the allowlist below. No credential is named anywhere in this file,
#     there is no `--env-file`, and no `-e NAME` without a value, which would pass the host's;
#   * sees only the mounts the caller names, on the default bridge network, which the package
#     index needs. /tmp is a memory-backed temporary directory, gone with the container.
#
# The exit status is the command's.
set -euo pipefail

IMAGE="python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30"

fail() { echo "in_container: $*" >&2; exit 1; }

mounts=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --ro | --rw)
      [ "$#" -ge 2 ] || fail "$1 needs a path"
      path="$2"
      [[ "$path" = /* ]] || fail "'$path' is not an absolute path"
      [[ "$path" != *,* ]] || fail "'$path' holds a comma, which a mount specification cannot carry"
      [ -e "$path" ] || fail "'$path' does not exist"
      if [ "$1" = --ro ]; then
        mounts+=(--mount "type=bind,source=$path,target=$path,readonly")
      else
        mounts+=(--mount "type=bind,source=$path,target=$path")
      fi
      shift 2
      ;;
    --)
      shift
      break
      ;;
    *)
      fail "unknown option '$1' (usage: in_container.sh [--ro PATH]... [--rw PATH]... -- COMMAND...)"
      ;;
  esac
done
[ "$#" -ge 1 ] || fail "no command after --"

exec docker run --rm \
  --network bridge \
  --ipc private \
  --cap-drop ALL \
  --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,exec,nosuid,nodev,size=8g \
  --workdir /tmp \
  --env HOME=/tmp/home \
  --env LANG=C.UTF-8 \
  --env PIP_DISABLE_PIP_VERSION_CHECK=1 \
  --env PIP_NO_CACHE_DIR=1 \
  --env PIP_NO_INPUT=1 \
  "${mounts[@]}" \
  "$IMAGE" "$@"
