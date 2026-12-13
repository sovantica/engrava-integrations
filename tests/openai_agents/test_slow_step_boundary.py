"""The slow-step boundary: a second writer observes the core's own blocking.

The claim under test: a second writer arriving while a derived-child
embedding is in flight observes the core's own blocking and its own bound,
rather than anything the adapter imposes or removes.

Verified at source (engrava 0.7.2, ``SqliteEngravaCore._bulk_store_inner``
and ``_persist_derived_child``): the batch's own ``suspend_auto_commit``
window (and its write lock) is released *before* post-commit derivation
dispatch runs, and the derived child is then persisted taking the write
lock afresh for its own auto-embed. So a slow derived-child embed
genuinely blocks a second writer, through the real lock -- not something
this test or the adapter manufactures. The slow provider is configured
through the public factory path: the allowed ``openai-compatible`` provider
pointed at a local, deliberately slow HTTP server.

A lower bound alone cannot tell "the adapter adds no blocking of its own"
from "the adapter adds *extra* blocking beyond the core's own" -- both
satisfy it. So the scenario also runs as a baseline that uses **no part of
the adapter**: a separate database file, a core opened through the factory
on this test's own plain event loop, and its own writers calling the core
directly. Any delay the adapter added would show up on one side only; the
two blocked gaps are compared within a stated tolerance, in both
directions.
"""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
import time
from typing import TYPE_CHECKING, Self
from uuid import uuid4

import pytest
from engrava import (
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

from tests.conftest import write_config

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

pytestmark = pytest.mark.integration


_EMBED_DELAY_SECONDS = 1.0
_EMBEDDING_DIMENSION = 8
#: How much the adapter's measured gap may differ from the baseline's before
#: this test concludes the adapter is adding (or removing) blocking of its
#: own, rather than merely observing the core's.
_TOLERANCE_SECONDS = 0.6


class _EmbeddingServer:
    """A local embedding endpoint where only the derived child's embed is slow.

    The first request is the source item's own batch embed; the second is
    the derived child's embed, which sets :attr:`child_embed_arrived` -- the
    handshake writer B starts on, so B arrives while that slow embed is
    genuinely in flight -- and then takes ``_EMBED_DELAY_SECONDS``. Every
    response is a valid, successful embedding: this is about timing, not a
    failure path.
    """

    def __init__(self) -> None:
        self.request_log: list[float] = []
        self.child_embed_arrived = threading.Event()
        log = self.request_log
        child_embed_arrived = self.child_embed_arrived

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                count = len(json.loads(self.rfile.read(length)).get("input", []))
                index = len(log)
                log.append(time.monotonic())
                if index == 1:
                    child_embed_arrived.set()
                    time.sleep(_EMBED_DELAY_SECONDS)
                data = [
                    {"index": i, "embedding": [0.0] * _EMBEDDING_DIMENSION} for i in range(count)
                ]
                body = json.dumps({"data": data}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._server.shutdown()
        self._server.server_close()  # shutdown() stops serve_forever(); this frees the socket
        self._thread.join(timeout=5)

    def b_blocked_gap(self) -> float:
        """How long B's first embed was delayed behind the derived child's in-flight one."""
        assert len(self.request_log) >= 3, self.request_log
        _source_embed_at, child_embed_at, b_first_embed_at = self.request_log[:3]
        return b_first_embed_at - child_embed_at


def _write_derive_config(tmp_path: Path, port: int) -> Path:
    return write_config(
        tmp_path,
        extra_yaml=(
            "embeddings:\n"
            "  provider: openai-compatible\n"
            f'  base_url: "http://127.0.0.1:{port}"\n'
            '  api_key: "test"\n'
            "  auto_embed: true\n"
            "derive:\n"
            "  enabled: true\n"
            "  on_error: raise\n"
            "hooks:\n"
            '  class: "tests.openai_agents._derive_producer.OneObservationChildProducer"\n'
        ),
    )


async def _two_writers(
    server: _EmbeddingServer,
    write_a: Callable[[], Awaitable[None]],
    write_b: Callable[[], Awaitable[None]],
) -> None:
    """A writes; B writes once the derived child of A's item is embedding."""

    async def _b_once_the_child_embeds() -> None:
        await asyncio.to_thread(server.child_embed_arrived.wait, 5)
        await write_b()

    await asyncio.gather(write_a(), _b_once_the_child_embeds())


async def _measure_through_the_adapter(tmp_path: Path) -> float:
    from engrava_integrations.openai_agents import EngravaSessionStore

    with _EmbeddingServer() as server:
        config_path = _write_derive_config(tmp_path, server.port)
        store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
        try:

            async def _write_a() -> None:
                await store.session("boundary-a").add_items([{"role": "user", "content": "a"}])

            async def _write_b() -> None:
                await store.session("boundary-b").add_items([{"role": "user", "content": "b"}])

            await _two_writers(server, _write_a, _write_b)
        finally:
            await asyncio.to_thread(store.close)
        return server.b_blocked_gap()


def _baseline_records(label: str) -> list[ThoughtRecord]:
    """One plain record for the baseline's own writers; the derive hook reacts to any write."""
    return [
        ThoughtRecord(
            thought_id=str(uuid4()),
            thought_type=ThoughtType.NOTE,
            essence=label,
            content=json.dumps({"role": "user", "content": label}),
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="slow-step-baseline",
            pinned=True,
        )
    ]


async def _measure_the_direct_core_baseline(tmp_path: Path) -> float:
    """The same scenario with no part of the adapter: factory-opened core, this plain loop."""
    with _EmbeddingServer() as server:
        config_path = _write_derive_config(tmp_path, server.port)
        core = await SqliteEngravaCore.from_config(config_path)
        try:

            async def _write_a() -> None:
                await core.bulk_store(_baseline_records("a"), deduplicate=False)

            async def _write_b() -> None:
                await core.bulk_store(_baseline_records("b"), deduplicate=False)

            await _two_writers(server, _write_a, _write_b)
        finally:
            await core.close()
        return server.b_blocked_gap()


async def test_second_writer_blocks_on_a_derived_child_s_in_flight_embed(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "adapter"
    baseline_dir = tmp_path / "baseline"
    adapter_dir.mkdir()
    baseline_dir.mkdir()
    adapter_gap = await _measure_through_the_adapter(adapter_dir)
    baseline_gap = await _measure_the_direct_core_baseline(baseline_dir)

    # Lower bound, on both sides: B's first embed was issued only after the
    # derived child's embed had been in flight for about the whole delay --
    # B waited on the core's own lock, held across that embed.
    assert baseline_gap >= _EMBED_DELAY_SECONDS * 0.9, baseline_gap
    assert adapter_gap >= _EMBED_DELAY_SECONDS * 0.9, adapter_gap

    # Both directions, against the adapter-free baseline: an adapter that
    # added blocking of its own would widen the gap past the baseline's; one
    # that raced past the core's lock would narrow it.
    assert abs(adapter_gap - baseline_gap) <= _TOLERANCE_SECONDS, (
        f"adapter gap {adapter_gap:.3f}s vs direct-core baseline gap {baseline_gap:.3f}s "
        f"differ by more than the {_TOLERANCE_SECONDS}s tolerance"
    )
