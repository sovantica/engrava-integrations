"""Disclosure at open, exactly when each condition holds."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

import pytest
from engrava import load_config

from engrava_integrations.openai_agents import EngravaSessionStore
from tests.conftest import write_config

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.integration


_LOGGER_NAME = "engrava_integrations.openai_agents"

_NOT_EMBEDDED_TAIL = (
    "they are stored and replayed normally but are written without a vector. "
    "See Engrava's embeddings guide."
)
_NO_PROVIDER_MESSAGE = (
    "Session records are not embedded on write for this store "
    f"(no embedding provider is configured): {_NOT_EMBEDDED_TAIL}"
)
_AUTO_EMBED_OFF_MESSAGE = (
    "Session records are not embedded on write for this store "
    f"(auto_embed is off): {_NOT_EMBEDDED_TAIL}"
)


async def test_info_line_names_the_config_and_database_path(
    config_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    expected_database_path = load_config(config_path).database_path
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        info_messages = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.INFO and r.name.startswith(_LOGGER_NAME)
        ]
        # The opened line, then the no-provider message (this config has no provider).
        assert len(info_messages) == 2, info_messages
        assert info_messages[1] == _NO_PROVIDER_MESSAGE
        # Exact: the full path the config resolves to, not merely its file
        # name, and the exact wording -- a reworded or case-altered record
        # must fail this just as surely as a missing one would.
        assert info_messages[0] == (
            "Engrava-backed OpenAI Agents SDK session store opened "
            f"(config={config_path}, database={expected_database_path})"
        )
    finally:
        await asyncio.to_thread(store.close)


async def test_logs_at_info_when_no_embedding_provider_is_configured(
    config_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: opening a store with no embedding provider logs the no-provider message once, at
    INFO level, with this exact text, and nothing about embeddings at WARNING or above.

    Source: the README's list of what the store logs at open: an INFO line when nothing will be
    embedded on write because no provider is configured; a missing provider is an ordinary setup.
    """
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        records = [(r.levelno, r.getMessage()) for r in caplog.records]
        assert [r for r in records if "not embedded" in r[1]] == [
            (logging.INFO, _NO_PROVIDER_MESSAGE)
        ], records
        assert not any(
            level >= logging.WARNING and "embed" in message for level, message in records
        ), records
    finally:
        await asyncio.to_thread(store.close)


async def test_logs_at_info_as_for_no_provider_when_embeddings_is_configured_but_has_no_provider(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An ``embeddings:`` section with no ``provider:`` is still "no provider configured".

    Unlike the no-``embeddings:``-key case above, ``config.embeddings`` is
    not ``None`` here -- only its own ``provider`` is -- so this is the one
    case that tells the two checks apart.

    Expected: the adapter still logs the "no provider configured"
    message, at INFO level, and nothing about embeddings at WARNING or above.
    Source: the adapter's documented contract: embeddings are usable
    only once a provider is actually configured.
    """
    config_path = write_config(tmp_path, extra_yaml="embeddings:\n  auto_embed: false\n")
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        records = [(r.levelno, r.getMessage()) for r in caplog.records]
        assert (logging.INFO, _NO_PROVIDER_MESSAGE) in records, records
        assert not any(
            level >= logging.WARNING and "embed" in message for level, message in records
        ), records
    finally:
        await asyncio.to_thread(store.close)


async def test_warns_when_a_provider_is_configured_but_auto_embed_is_off(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: opening a store with a provider but auto_embed off logs the auto_embed warning,
    at WARNING level, with this exact text, and does not name a missing provider.

    Source: the README's list of what the store declares at open: a WARNING when a provider is
    configured with auto_embed off, naming auto_embed as the reason.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            'embeddings:\n  provider: openai-compatible\n  api_key: "test"\n  auto_embed: false\n'
        ),
    )
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        warnings = [(r.levelno, r.getMessage()) for r in caplog.records]
        assert (logging.WARNING, _AUTO_EMBED_OFF_MESSAGE) in warnings, warnings
        # A provider is configured, so the warning does not name a missing one.
        assert not any("no embedding provider" in message for _, message in warnings)
    finally:
        await asyncio.to_thread(store.close)


async def test_does_not_warn_about_embeddings_when_a_provider_and_auto_embed_are_both_on(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            'embeddings:\n  provider: openai-compatible\n  api_key: "test"\n  auto_embed: true\n'
        ),
    )
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        warnings = [r.getMessage() for r in caplog.records]
        assert not any("not embedded on write" in w for w in warnings), warnings
    finally:
        await asyncio.to_thread(store.close)


async def test_warns_when_a_default_ttl_is_configured(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: opening a store with a default TTL logs exactly one record about it, at WARNING
    level, with this text.

    Source: the README's list of what the store declares at open: a warning when the store has a
    default TTL configured, saying that session records get an expiry from it, that engrava's TTL
    cleanup keeps every record this adapter writes because all are pinned, and that session
    history therefore never expires from the session.
    """
    config_path = write_config(tmp_path, extra_yaml="ttl:\n  default_ttl_seconds: 3600\n")
    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        warnings = [(r.levelno, r.getMessage()) for r in caplog.records]
        expected = (
            "This store has a default TTL configured: session records get an expiry "
            "from it when they are written, and Engrava's TTL cleanup keeps every "
            "record this adapter writes, because all of them are pinned, so session "
            "history never expires from the session."
        )
        assert [w for w in warnings if "default TTL" in w[1]] == [(logging.WARNING, expected)]
    finally:
        await asyncio.to_thread(store.close)


async def test_does_not_warn_about_ttl_when_none_is_configured(
    config_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: opening a store with no default TTL logs no warning that mentions a TTL or an
    expiry.

    Source: the README's list of what the store declares at open: the TTL warning is logged only
    when the store has a default TTL configured.
    """
    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        warnings = [r.getMessage() for r in caplog.records]
        assert not any("TTL" in w or "expir" in w for w in warnings)
    finally:
        await asyncio.to_thread(store.close)
