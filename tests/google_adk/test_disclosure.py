"""Disclosure at open, exactly when each condition holds."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

import pytest
from engrava import load_config

from engrava_integrations.google_adk import EngravaMemoryService
from tests.conftest import write_config

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.integration


_LOGGER_NAME = "engrava_integrations.google_adk"

_NO_PROVIDER_MESSAGE = (
    "Memories are not embedded on write for this store, and no search "
    "query is embedded either: no embedding provider is configured, so "
    "no search uses vectors. See Engrava's embeddings guide."
)
_AUTO_EMBED_OFF_MESSAGE = (
    "New and changed memories are not re-embedded for this store: "
    "auto_embed is off, so a write never calls the provider. A new "
    "memory is written without a vector, and an update leaves any "
    "vector a memory already has untouched, so a memory whose text "
    "changes can be left with a stale one. See Engrava's embeddings "
    "guide."
)


async def test_info_line_names_the_config_and_database_path(
    config_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: Info line names the config and database path.

    Source: this file's own documented contract.
    """
    expected_database_path = load_config(config_path).database_path
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        info_messages = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.INFO and r.name.startswith(_LOGGER_NAME)
        ]
        # The opened line, then the no-provider message (this config has no provider).
        assert len(info_messages) == 2, info_messages
        assert info_messages[1] == _NO_PROVIDER_MESSAGE
        assert info_messages[0] == (
            "Engrava-backed Google ADK memory service opened "
            f"(config={config_path}, database={expected_database_path})"
        )
    finally:
        await asyncio.to_thread(service.close)


async def test_logs_at_info_when_no_embedding_provider_is_configured(
    config_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: opening a service with no embedding provider logs the no-provider message once,
    at INFO level, with this exact text, and nothing about embeddings at WARNING or above.

    Source: the README's statement that, like the OpenAI adapter's session store, this service
    discloses at open whether anything will be embedded on write: with no provider, no search uses
    vectors; a missing provider is an ordinary setup, so this is not a warning.
    """
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        records = [(r.levelno, r.getMessage()) for r in caplog.records]
        assert [r for r in records if "not embedded" in r[1]] == [
            (logging.INFO, _NO_PROVIDER_MESSAGE)
        ], records
        assert not any(
            level >= logging.WARNING and "embed" in message for level, message in records
        ), records
    finally:
        await asyncio.to_thread(service.close)


async def test_logs_at_info_as_for_no_provider_when_embeddings_is_configured_but_has_no_provider(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: an embeddings section with no provider logs the same no-provider message, at
    INFO level, with this exact text, and nothing about embeddings at WARNING or above.

    Source: the README's statement that, like the OpenAI adapter's session store, this service
    discloses at open whether anything will be embedded on write: a section without a provider is
    still no provider.
    """
    config_path = write_config(tmp_path, extra_yaml="embeddings:\n  auto_embed: false\n")
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        records = [(r.levelno, r.getMessage()) for r in caplog.records]
        assert (logging.INFO, _NO_PROVIDER_MESSAGE) in records, records
        assert not any(
            level >= logging.WARNING and "embed" in message for level, message in records
        ), records
    finally:
        await asyncio.to_thread(service.close)


async def test_warns_when_a_provider_is_configured_but_auto_embed_is_off(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: a provider with auto_embed off logs the auto_embed warning, at WARNING level,
    with this exact text, and does not name a missing provider.

    Source: the README's statement that, with a provider configured but auto_embed off, a write
    never calls the provider: a new memory is written without a vector, and an update leaves any
    vector a memory already has untouched.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            'embeddings:\n  provider: openai-compatible\n  api_key: "test"\n  auto_embed: false\n'
        ),
    )
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        warnings = [(r.levelno, r.getMessage()) for r in caplog.records]
        assert (logging.WARNING, _AUTO_EMBED_OFF_MESSAGE) in warnings, warnings
        assert not any("no embedding provider" in message for _, message in warnings)
    finally:
        await asyncio.to_thread(service.close)


async def test_does_not_warn_about_embeddings_when_a_provider_and_auto_embed_are_both_on(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: Does not warn about embeddings when a provider and auto embed are both on.

    Neither embedding warning appears -- not the no-provider one, and not
    the auto_embed one either: with no TTL configured as well, this
    adapter's own logger records nothing at warning level or above
    while the store opens.

    Source: this file's own documented contract.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            'embeddings:\n  provider: openai-compatible\n  api_key: "test"\n  auto_embed: true\n'
        ),
    )
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        adapter_warnings = [
            r.getMessage()
            for r in caplog.records
            if r.levelno >= logging.WARNING and r.name.startswith(_LOGGER_NAME)
        ]
        assert adapter_warnings == []
        # Captured at INFO: a wrongly logged no-provider message would show here.
        assert not any("not embedded" in r.getMessage() for r in caplog.records), caplog.records
    finally:
        await asyncio.to_thread(service.close)


async def test_warns_when_a_default_ttl_is_configured(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: opening a service with a default TTL logs exactly one record about it, at WARNING
    level, with this text.

    Source: the README's TTL passage for the memory service: a store default TTL gives each new
    record an expiry, engrava's TTL cleanup keeps every record this adapter writes because all are
    pinned, an expired memory stays out of search, and adding its session again does not restore it.
    """
    config_path = write_config(tmp_path, extra_yaml="ttl:\n  default_ttl_seconds: 3600\n")
    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        warnings = [(r.levelno, r.getMessage()) for r in caplog.records]
        expected = (
            "This store has a default TTL configured: memory records get an expiry "
            "from it when they are written, and Engrava's TTL cleanup keeps every "
            "record this adapter writes, because all of them are pinned; an expired "
            "memory stays out of search, and adding its session again does not "
            "restore it."
        )
        assert [w for w in warnings if "default TTL" in w[1]] == [(logging.WARNING, expected)]
    finally:
        await asyncio.to_thread(service.close)


async def test_does_not_warn_about_ttl_when_none_is_configured(
    config_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: opening a service with no default TTL logs no warning that mentions a TTL or an
    expiry.

    Source: the README's TTL passage for the memory service: the TTL warning is logged only when
    the store has a default TTL configured.
    """
    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        warnings = [r.getMessage() for r in caplog.records]
        assert not any("TTL" in w or "expir" in w for w in warnings)
    finally:
        await asyncio.to_thread(service.close)
