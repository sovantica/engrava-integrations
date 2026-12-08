"""The read barrier: a concurrent read never sees a write that rolls back.

A concurrent ``get_items`` must never return the items of a batch that is
still inside its own commit. Two independent ways a batch can block and then
fail before its commit are covered: the auto-embed call (through the real
factory path,
``embeddings.provider: openai-compatible``, against a local HTTP server this
test controls -- real network behaviour of an allowed provider, not a bypass
of the factory) and the host's own pre-commit ``on_store`` hook (through the
real factory path too, ``hooks.class``, pointed at a hooks subclass this test
supplies).
"""

from __future__ import annotations

import asyncio
import http.server
import threading
import time
from typing import TYPE_CHECKING

import pytest
from engrava import DefaultEngravaHooks

from engrava_integrations.openai_agents import EngravaSessionStore
from tests.conftest import write_config

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from engrava import ThoughtRecord

pytestmark = pytest.mark.integration


_EMBED_DELAY_SECONDS = 1.0
_HOOK_DELAY_SECONDS = 1.0


class _SlowFailingEmbeddingsHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        time.sleep(_EMBED_DELAY_SECONDS)
        body = b"forced failure for the read-barrier test"
        self.send_response(400)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 -- stdlib signature
        return  # quiet; a failing-request log line is expected and not useful here


@pytest.fixture
def slow_failing_embedding_config(tmp_path: Path) -> Iterator[Path]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowFailingEmbeddingsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        yield write_config(
            tmp_path,
            extra_yaml=(
                "embeddings:\n"
                "  provider: openai-compatible\n"
                f'  base_url: "http://127.0.0.1:{port}"\n'
                '  api_key: "test"\n'
                "  auto_embed: true\n"
            ),
        )
    finally:
        server.shutdown()
        server.server_close()  # shutdown() stops serve_forever(); this frees the socket itself
        thread.join(timeout=5)


async def test_concurrent_get_items_never_sees_a_batch_that_rolls_back(
    slow_failing_embedding_config: Path,
) -> None:
    store = await asyncio.to_thread(EngravaSessionStore.open, slow_failing_embedding_config)
    try:
        session = store.session("read-barrier")

        add_task = asyncio.ensure_future(
            session.add_items([{"role": "user", "content": "will roll back"}])
        )
        await asyncio.sleep(_EMBED_DELAY_SECONDS / 4)  # let add_items reach the embed call

        read_started_at = time.monotonic()
        items_during_write = await session.get_items()
        read_duration = time.monotonic() - read_started_at

        with pytest.raises(RuntimeError, match="embeddings API error"):
            await add_task

        # The read waited behind the write (the documented cost of the read
        # barrier) rather than racing it, and never observed the batch that
        # rolled back.
        assert read_duration >= _EMBED_DELAY_SECONDS / 2
        assert items_during_write == []

        # Nothing was persisted: the batch's own rollback is real, not just
        # invisible to this one read.
        assert await session.get_items() == []
    finally:
        await asyncio.to_thread(store.close)


class _SlowFailingPreCommitHooks(DefaultEngravaHooks):
    """Blocks, then fails, from inside the pre-commit ``on_store`` hook.

    A different failure point than the embedding call above -- ``on_store``
    runs, and can itself fail, before the batch's commit, independent of
    whether a provider is configured at all.
    """

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        await asyncio.sleep(_HOOK_DELAY_SECONDS)
        msg = "forced failure for the read-barrier test (pre-commit hook)"
        raise RuntimeError(msg)


@pytest.fixture
def slow_failing_hook_config(tmp_path: Path) -> Path:
    return write_config(
        tmp_path,
        extra_yaml=(
            'hooks:\n  class: "tests.openai_agents.test_read_barrier._SlowFailingPreCommitHooks"\n'
        ),
    )


async def test_concurrent_get_items_never_sees_a_batch_whose_precommit_hook_rolls_it_back(
    slow_failing_hook_config: Path,
) -> None:
    store = await asyncio.to_thread(EngravaSessionStore.open, slow_failing_hook_config)
    try:
        session = store.session("read-barrier-hook")

        add_task = asyncio.ensure_future(
            session.add_items([{"role": "user", "content": "will roll back"}])
        )
        await asyncio.sleep(_HOOK_DELAY_SECONDS / 4)  # let add_items reach the hook

        read_started_at = time.monotonic()
        items_during_write = await session.get_items()
        read_duration = time.monotonic() - read_started_at

        with pytest.raises(RuntimeError, match="forced failure"):
            await add_task

        # The read waited behind the write rather than racing it, and never
        # observed the batch that rolled back.
        assert read_duration >= _HOOK_DELAY_SECONDS / 2
        assert items_during_write == []

        # Nothing was persisted: the batch's own rollback is real, not just
        # invisible to this one read.
        assert await session.get_items() == []
    finally:
        await asyncio.to_thread(store.close)
