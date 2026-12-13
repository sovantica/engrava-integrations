"""An ``ExtensionManifest`` installing a raising trigger, for the ``manifests`` config key.

Loaded by dotted path (``module.path:ATTRIBUTE``) through Engrava's public
``manifests.paths`` config -- the documented, config-driven way to apply a
schema migration at store open. The wrapper-free counterpart to
``_veto_manifest.py``: that one silently vetoes a deletion, this one makes
the deletion itself raise.
"""

from __future__ import annotations

from pathlib import Path

from engrava import DefaultEngravaHooks, ExtensionManifest

MANIFEST = ExtensionManifest(
    name="engrava-integrations-test-fixtures",
    version="0.0.0",
    hooks_class=DefaultEngravaHooks,
    schema_migrations=[Path(__file__).parent / "fixtures" / "raise_on_marked_delete.sql"],
)
