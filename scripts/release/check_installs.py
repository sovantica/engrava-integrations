#!/usr/bin/env python3
# Every subprocess is this interpreter or the environment's own, with fixed arguments and no
# shell.
# ruff: noqa: S603
"""Install the built wheel into fresh virtual environments and check what an install gets.

Four fresh environments are created, each holding nothing before the wheel goes in,
and the wheel is installed from ``dist/`` with its dependencies resolved from the package
index (or from whatever pip is configured to use):

* **base**: ``import engrava_integrations`` works, and no ``openai-agents``, ``google-adk`` or
  ``langgraph*`` distribution is installed, because no framework is a base dependency;
* **openai-agents**, **google-adk** and **langgraph**: the wheel is installed with that extra.
  A fixed list of the subpackage's public names must all import, and the installed
  ``__all__`` must equal that list, so a wheel missing a class, or exporting nothing, fails.

In every environment ``engrava_integrations.__version__`` must equal the release version.

The lists below are the subpackages' ``__all__`` at the base of the first release. A test
holds them equal to the source, so adding or removing a public name changes both together.

Usage::

    python scripts/release/check_installs.py dist 0.1.0
    python scripts/release/check_installs.py dist 0.1.0 --only base --only langgraph

Exit status: 0 when every selected environment passes; 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from _release_target import TargetError, require_version

#: extra name -> (subpackage, its public names, sorted)
PUBLIC_NAMES: dict[str, tuple[str, tuple[str, ...]]] = {
    "openai-agents": (
        "openai_agents",
        (
            "EngravaSession",
            "EngravaSessionStore",
            "InvalidSessionIdError",
            "LifecycleOnEventLoopError",
            "SessionReentryError",
            "SessionStoreClosedError",
            "SessionStoreDiedError",
            "SessionWriteVetoedError",
        ),
    ),
    "google-adk": (
        "google_adk",
        (
            "EngravaMemoryService",
            "InvalidMemoryEntryError",
            "InvalidMemoryEventError",
            "LifecycleOnEventLoopError",
            "MemoryServiceClosedError",
            "MemoryServiceDiedError",
            "MemoryServiceReentryError",
            "MemoryWriteVetoedError",
        ),
    ),
    "langgraph": (
        "langgraph",
        (
            "EngravaStore",
            "InvalidStoreOperationError",
            "StoreClosedError",
            "StoreDiedError",
            "StoreOnEventLoopError",
            "StoreReentryError",
            "StoreWriteVetoedError",
            "UnsupportedStoreConfigurationError",
        ),
    ),
}
AXES = ("base", *PUBLIC_NAMES)
FRAMEWORK_PREFIXES = ("openai-agents", "google-adk", "langgraph")

# Run inside the environment under test with ``-I``: reports what is installed and importable.
_PROBE = r"""
import importlib, importlib.metadata, json, sys
subpackage, names = sys.argv[1], json.loads(sys.argv[2])
report = {"distributions": sorted({d.metadata["Name"] for d in importlib.metadata.distributions()})}
import engrava_integrations
report["version"] = engrava_integrations.__version__
if subpackage:
    module = importlib.import_module(f"engrava_integrations.{subpackage}")
    report["missing"] = [n for n in names if not hasattr(module, n)]
    report["all"] = list(getattr(module, "__all__", None) or [])
json.dump(report, sys.stdout)
"""


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=False, capture_output=True, text=True)


def check_axis(axis: str, wheel: Path, version: str) -> list[str]:
    """Install the wheel for one axis in a fresh environment and return the problems found."""
    with tempfile.TemporaryDirectory() as work:
        env_dir = Path(work) / "env"
        created = _run([sys.executable, "-m", "venv", "--without-pip", str(env_dir)])
        if created.returncode != 0:
            return [f"{axis}: cannot create the environment: {created.stderr.strip()}"]
        python = env_dir / "bin" / "python"
        requirement = str(wheel) if axis == "base" else f"{wheel}[{axis}]"
        installed = _run(
            [
                sys.executable, "-m", "pip", "--python", str(python), "install",
                "--disable-pip-version-check", "--no-input", requirement,
            ]
        )  # fmt: skip
        if installed.returncode != 0:
            return [f"{axis}: the wheel does not install: {installed.stderr.strip()[-400:]}"]
        subpackage, names = PUBLIC_NAMES.get(axis, ("", ()))
        probed = _run([str(python), "-I", "-c", _PROBE, subpackage, json.dumps(list(names))])
        if probed.returncode != 0:
            return [
                f"{axis}: the installed package does not import: {probed.stderr.strip()[-400:]}"
            ]
        report = json.loads(probed.stdout)
    problems = []
    if report["version"] != version:
        problems.append(f"{axis}: __version__ is {report['version']!r}, expected {version!r}")
    if axis == "base":
        frameworks = [
            name
            for name in report["distributions"]
            if name.lower().replace("_", "-").startswith(FRAMEWORK_PREFIXES)
        ]
        if frameworks:
            problems.append(f"base: a framework is installed without its extra: {frameworks}")
    else:
        if report["missing"]:
            problems.append(f"{axis}: public names do not import: {report['missing']}")
        if sorted(report["all"]) != sorted(names) or len(report["all"]) != len(set(report["all"])):
            problems.append(f"{axis}: __all__ is {report['all']}, expected {list(names)}")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Install and check each selected axis."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("dist", type=Path, help="the directory holding the built archives")
    parser.add_argument("version", help="the release version, MAJOR.MINOR.PATCH")
    parser.add_argument("--only", action="append", choices=AXES, help="check only this axis")
    arguments = parser.parse_args(argv)
    try:
        version = require_version(arguments.version, what="version")
    except TargetError as error:
        sys.stderr.write(f"install check: {error}\n")
        return 1
    wheels = sorted(arguments.dist.glob("*.whl")) if arguments.dist.is_dir() else []
    if len(wheels) != 1:
        sys.stderr.write(f"install check: expected one wheel in {arguments.dist}, found {wheels}\n")
        return 1
    problems: list[str] = []
    for axis in arguments.only or AXES:
        found = check_axis(axis, wheels[0], version)
        problems.extend(found)
        sys.stdout.write(f"install check: {axis}: {'FAILED' if found else 'ok'}\n")
    for problem in problems:
        sys.stderr.write(f"install check: {problem}\n")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
