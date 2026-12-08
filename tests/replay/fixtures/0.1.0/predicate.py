"""Version 0.1.0's own predicate generator for "items of session S" -- frozen.

This file is an archived reader, not a live one: it must not import
anything from ``engrava_integrations``. Importing today's mapping would
make this an alias for *today's* predicate rather than 0.1.0's own, and the
replay gate would stop proving that this released version can still read
records a newer release wrote -- the whole point of keeping a copy per
version. Every value below is literal text, frozen at the point this
version shipped; a later mapping revision changes the live code and a new
version's own frozen copy, never this one.
"""

from __future__ import annotations

_SESSION_ITEM_KIND = "openai_agents_session_item"

#: Exactly ``engrava_integrations._mapping.SESSION_ITEMS_WHERE_SQL`` as it
#: read in version 0.1.0, copied here as literal text rather than imported.
_WHERE_SQL = (
    "json_extract(metadata_json, '$.engrava_integrations.kind') = ? "
    "AND json_extract(metadata_json, '$.engrava_integrations.session_id') = ? "
    "AND json_extract(metadata_json, '$.engrava_integrations.thought_id') = thought_id"
)


def where_sql_and_params(session_id: str) -> tuple[str, tuple[object, ...]]:
    """Return the WHERE fragment and bound params this version's adapter reads with."""
    return _WHERE_SQL, (_SESSION_ITEM_KIND, session_id)
