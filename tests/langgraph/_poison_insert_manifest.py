"""An ``ExtensionManifest`` installing an insert-poisoning trigger, for the ``manifests`` key.

Loaded by dotted path (``module.path:ATTRIBUTE``) through Engrava's
public ``manifests.paths`` config -- not a private API, and not an
escape-hatch reach into internals this package avoids: it is the
documented, config-driven way to apply a schema migration at store open.

Companion to ``tests.openai_agents._veto_manifest``, which installs a
*delete*-time veto: that trigger fires before any insert in the same
batch is ever attempted (deletes run first), so it cannot inject a
failure during or after the insert phase. This manifest's own trigger
(``fixtures/poison_insert.sql``) fires *after* a specific, marked row's
insert, which is what a rollback test needs to show that a batch failing
with an insert (or a replacement's delete-then-insert pair) already in
flight stores nothing of itself, including writes that came earlier in
the same transaction.
"""

from __future__ import annotations

from pathlib import Path

from engrava import DefaultEngravaHooks, ExtensionManifest

MANIFEST = ExtensionManifest(
    name="engrava-integrations-test-fixtures-poison-insert",
    version="0.0.0",
    hooks_class=DefaultEngravaHooks,
    schema_migrations=[Path(__file__).parent / "fixtures" / "poison_insert.sql"],
)
