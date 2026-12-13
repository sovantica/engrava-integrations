"""Build raw store-item rows directly through the core, bypassing the adapter's own writer.

Used by the liveness, replay-gate and trust-boundary tests to construct
rows this package's own ``put`` could never produce on its own: archived,
expired, each decoder rule broken once, a maintenance copy, and a row
whose stored data a hostile or merely different writer produced.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, cast

from engrava import LifecycleStatus, Priority, ThoughtRecord, ThoughtType

from engrava_integrations._mapping import NAMESPACE_KEY
from engrava_integrations.langgraph import _mapping

if TYPE_CHECKING:
    from collections.abc import Sequence

    from engrava import SqliteEngravaCore


def build_namespace_object(
    *,
    namespace: Sequence[str] = ("ns",),
    key: str = "k",
    row_id: str | None = None,
    value: dict[str, object] | None = None,
    indexed: bool = True,
    created_at: str | None = None,
    updated_at: str | None = None,
    kind: str = _mapping.KIND,
    **overrides: object,
) -> dict[str, object]:
    """Build a valid ``engrava_integrations`` namespace object, then apply field overrides.

    ``row_id`` defaults to the real identity for ``(namespace, key)`` so
    the result decodes; pass a mismatched one, or any ``overrides`` key,
    to break exactly one decoder rule.
    """
    value = value if value is not None else {"text": "placeholder"}
    resolved_row_id = row_id if row_id is not None else _mapping.thought_id(tuple(namespace), key)
    now = datetime.now(UTC)
    created = created_at if created_at is not None else _mapping.format_timestamp(now)
    updated = updated_at if updated_at is not None else _mapping.format_timestamp(now)
    namespace_obj: dict[str, object] = {
        "mapping_version": _mapping.MAPPING_VERSION,
        "kind": kind,
        "thought_id": resolved_row_id,
        "namespace_json": _mapping.frozen_json(list(namespace)),
        "ns": {f"l{i}": label for i, label in enumerate(namespace)},
        "ns_depth": len(namespace),
        "key": key,
        "value_json": _mapping.frozen_json(value),
        "indexed": indexed,
        "created_at": created,
        "updated_at": updated,
    }
    namespace_obj.update(overrides)
    return namespace_obj


async def insert_raw_record(
    core: SqliteEngravaCore,
    *,
    thought_id: str,
    namespace_obj: dict[str, object],
    content: str = "placeholder",
    essence: str = "placeholder",
    lifecycle_status: LifecycleStatus = LifecycleStatus.ACTIVE,
    pinned: bool = True,
    source: str = _mapping.SOURCE_LABEL,
    thought_type: ThoughtType = ThoughtType.NOTE,
    expires_at: str | None = None,
) -> None:
    """Insert one raw row with exactly the given fields, through ``bulk_store``."""
    record = ThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=essence,
        content=content,
        priority=Priority.P3,
        lifecycle_status=lifecycle_status,
        source=source,
        pinned=pinned,
        expires_at=expires_at,
        metadata=cast("dict[str, Any]", {NAMESPACE_KEY: namespace_obj}),
    )
    await core.bulk_store([record], deduplicate=False)


def past_timestamp(seconds_ago: float = 3600.0) -> str:
    """An ISO-8601 UTC timestamp safely in the past, in Engrava's own format."""
    when = datetime.now(UTC) - timedelta(seconds=seconds_ago)
    return when.isoformat()


def future_timestamp(seconds_ahead: float = 3600.0) -> str:
    when = datetime.now(UTC) + timedelta(seconds=seconds_ahead)
    return when.isoformat()
