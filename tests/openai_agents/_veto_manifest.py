"""An ``ExtensionManifest`` installing a veto trigger, for the ``manifests`` config key.

Loaded by dotted path (``module.path:ATTRIBUTE``) through Engrava's public
``manifests.paths`` config -- not a private API, and not an escape-hatch
reach into internals this package avoids: it is the documented,
config-driven way to apply a schema migration at store open.
"""

from __future__ import annotations

from pathlib import Path

from engrava import DefaultEngravaHooks, ExtensionManifest

MANIFEST = ExtensionManifest(
    name="engrava-integrations-test-fixtures",
    version="0.0.0",
    hooks_class=DefaultEngravaHooks,
    schema_migrations=[Path(__file__).parent / "fixtures" / "veto_newest_delete.sql"],
)
