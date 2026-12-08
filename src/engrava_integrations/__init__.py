"""Adapters exposing Engrava through an agent framework's own memory interface.

The package is the shared core the per-framework extras build on. It translates
between a framework's namespace and an Engrava query; it never re-implements
memory and never re-tunes retrieval per framework.

Each framework adapter lives behind its own extra (see ``openai_agents`` for
the first one). This module carries the package version and nothing else,
so that the version has one source and the packaging is exercised from the
first commit rather than the first release.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
