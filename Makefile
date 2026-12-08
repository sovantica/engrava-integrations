# Canonical entry points for this repository. Agents and contributors call
# these targets rather than copying commands out of the documentation.
.PHONY: help install lint fmt-check typecheck test gate check hooks-active mutation

BLUE  := \033[0;34m
GREEN := \033[0;32m
RESET := \033[0m

# Prefer a local virtualenv when one exists, so the same command works whether
# or not the shell has it activated.
PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; \
                  elif [ -x .venv/Scripts/python.exe ]; then echo .venv/Scripts/python.exe; \
                  else echo python3; fi)
PIP := $(PYTHON) -m pip

help:
	@echo ""
	@echo "$(BLUE)engrava-integrations$(RESET)"
	@echo ""
	@echo "  install       Install the package (editable) + dev deps + git hooks"
	@echo "  lint          ruff check"
	@echo "  fmt-check     ruff format --check"
	@echo "  typecheck     mypy --strict"
	@echo "  test          pytest with coverage floor"
	@echo "  gate          Fast static gate: hooks wired + lint + format + types + hygiene"
	@echo "  check         gate + test  <- the target to run before a pull request"
	@echo "  hooks-active  Confirm core.hooksPath is actually wired"
	@echo "  mutation      Mutation testing (mutmut) -- once per milestone, on demand"
	@echo ""

install:
	@echo "$(BLUE)>> Installing engrava-integrations + dev dependencies$(RESET)"
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install -e ".[dev,openai-agents,google-adk]"
	@bash scripts/install_hooks.sh
	@echo "$(GREEN)>> Done. Run 'make check' to verify the quality gate.$(RESET)"

lint:
	$(PYTHON) -m ruff check src/ tests/

fmt-check:
	$(PYTHON) -m ruff format --check src/ tests/

typecheck:
	$(PYTHON) -m mypy --strict src/ tests/

test:
	$(PYTHON) -m pytest

# core.hooksPath has gone silently unset in this repository family before, and a
# hook that has quietly stopped running is worse than no hook at all: the
# absence of failures reads as a pass.
hooks-active:
	@bash scripts/check_hooks_active.sh

# Fast gate, deliberately WITHOUT the test suite, so it stays fast enough to run
# before every merge; `check` below adds the tests. Mirrors ci.yml's static jobs
# and additionally confirms the local commit-msg hook is still wired, since that
# hook is this repository's only defence for the message of a commit a local
# squash merge creates.
gate: hooks-active
	@echo "$(BLUE)>> Fast gate (lint + format + types + hygiene)$(RESET)"
	@$(MAKE) lint
	@$(MAKE) fmt-check
	@$(MAKE) typecheck
	@$(PYTHON) scripts/check_repo_hygiene.py
	@echo "$(GREEN)>> gate PASSED$(RESET)"

check: gate
	@$(MAKE) test
	@echo "$(GREEN)>> Quality gate PASSED$(RESET)"

# Mutation testing (mutmut), scoped by [tool.mutmut] in pyproject.toml to the
# modules this package's own deep tests cover. Never part of `make check`,
# `gate`, or any CI job -- it is run once per milestone, on demand, by a
# maintainer, within its own budget (at most 6 hours wall clock, at most 2
# parallel workers on the project VPS). Requires the separate `mutation`
# dependency group (`pip install -e ".[dev,openai-agents,mutation]"`), not
# installed by `make install`. Compiled caches are cleared first so a stale
# .pyc from a previous run is never silently reused across mutants.
mutation:
	@echo "$(BLUE)>> Mutation testing (mutmut) -- once per milestone, on demand$(RESET)"
	@find src tests -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	$(PYTHON) -m mutmut run --max-children 2
