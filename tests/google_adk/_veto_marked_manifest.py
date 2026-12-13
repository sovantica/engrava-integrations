"""An ``ExtensionManifest`` vetoing the delete of a marked record, for the ``manifests`` config key.

Loaded by dotted path through Engrava's public ``manifests`` config, as
the OpenAI adapter suite's own veto manifest is.
"""

from __future__ import annotations

from pathlib import Path

from engrava import DefaultEngravaHooks, ExtensionManifest

MANIFEST = ExtensionManifest(
    name="engrava-integrations-test-fixtures-marked-veto",
    version="0.0.0",
    hooks_class=DefaultEngravaHooks,
    schema_migrations=[Path(__file__).parent / "fixtures" / "veto_marked_delete.sql"],
)
