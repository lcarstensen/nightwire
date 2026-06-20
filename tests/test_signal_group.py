"""Tests for Signal group channel support."""

from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from nightwire.bot import SignalBot
from nightwire.config import Config


TEST_ACCOUNT = "+15551234567"
TEST_GROUP = "test-group-id-base64"


def _make_config(tmp_path, settings):
    cfg = Config.__new__(Config)
    cfg.config_dir = tmp_path
    cfg.settings = settings
    cfg.projects = {"projects": []}
    return cfg


def test_signal_group_id_from_settings():
    cfg = _make_config(None, {"signal_group_id": TEST_GROUP})
    assert cfg.signal_group_id == TEST_GROUP


def test_signal_group_id_from_env(monkeypatch):
    monkeypatch.setenv("SIGNAL_GROUP_ID", "env-group-id")
    cfg = _make_config(None, {})
    assert cfg.signal_group_id == "env-group-id"


def test_signal_group_id_env_takes_precedence(monkeypatch):
    monkeypatch.setenv("SIGNAL_GROUP_ID", "env-group-id")
    cfg = _make_config(None, {"signal_group_id": TEST_GROUP})
    assert cfg.signal_group_id == "env-group-id"


def test_signal_group_id_none_when_unset():
    cfg = _make_config(None, {})
    assert cfg.signal_group_id is None


def test_signal_group_id_whitespace_trimmed():
    cfg = _make_config(None, {"signal_group_id": "  " + TEST_GROUP + "  "})
    assert cfg.signal_group_id == TEST_GROUP


class _MockResponse:
    def __init__(self, status):
        self.status = status

    async def text(self):
        return "ok"

    async def __aexit__(self, *args):
        pass

    async def __aenter__(self):
        return self


class _MockSession:
    def __init__(self, status=201):
        self.status = status
        self.posts = []

    def post(self, url, json=None):
        self.posts.append((url, json))
        return _MockResponse(self.status)


@pytest.fixture
def bot(tmp_path, monkeypatch):
    monkeypatch.setattr("nightwire.bot.is_authorized", lambda _sender: True)
    bot = SignalBot.__new__(SignalBot)
    bot.account = TEST_ACCOUNT
    bot.config = SimpleNamespace(
        instance_name="nightwire",
        signal_api_url="http://127.0.0.1:8080",
        signal_group_id=None,
        attachments_dir=tmp_path,
        allowed_numbers=[TEST_ACCOUNT],
    )
    bot._processed_messages = OrderedDict()
    bot._ws_connected_at = 0
    bot._last_signal_receive_error_notified = 0
    return bot


@pytest.mark.asyncio
async def test_send_message_uses_recipients_without_group(bot):
    session = _MockSession()
    bot.session = session

    await bot._send_message(TEST_ACCOUNT, "hello")

    assert len(session.posts) == 1
    _url, payload = session.posts[0]
    assert payload["recipients"] == [TEST_ACCOUNT]
    assert payload["message"].startswith("[nightwire]")


@pytest.mark.asyncio
async def test_send_message_uses_configured_group(bot):
    bot.config.signal_group_id = TEST_GROUP
    session = _MockSession()
    bot.session = session

    await bot._send_message(TEST_ACCOUNT, "hello")

    _url, payload = session.posts[0]
    assert payload["recipients"] == [TEST_GROUP]


@pytest.mark.asyncio
async def test_send_message_explicit_group_overrides_config(bot):
    bot.config.signal_group_id = "config-group"
    session = _MockSession()
    bot.session = session

    await bot._send_message(TEST_ACCOUNT, "hello", group_id=TEST_GROUP)

    _url, payload = session.posts[0]
    assert payload["recipients"] == [TEST_GROUP]


@pytest.mark.asyncio
async def test_handle_signal_message_processes_matching_group(bot):
    bot.config.signal_group_id = TEST_GROUP
    bot._process_message = AsyncMock()
    msg = {
        "envelope": {
            "source": TEST_ACCOUNT,
            "timestamp": 1234567890000,
            "dataMessage": {
                "message": "/status",
                "groupInfo": {"groupId": TEST_GROUP},
                "attachments": [],
            },
        },
    }

    await bot._handle_signal_message(msg)

    bot._process_message.assert_awaited_once_with(
        TEST_ACCOUNT,
        "/status",
        image_paths=[],
        group_id=TEST_GROUP,
    )


@pytest.mark.asyncio
async def test_handle_signal_message_ignores_non_matching_group(bot):
    bot.config.signal_group_id = TEST_GROUP
    bot._process_message = AsyncMock()
    msg = {
        "envelope": {
            "source": TEST_ACCOUNT,
            "timestamp": 1234567890001,
            "dataMessage": {
                "message": "/status",
                "groupInfo": {"groupId": "other-group"},
                "attachments": [],
            },
        },
    }

    await bot._handle_signal_message(msg)

    bot._process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_signal_message_ignores_group_without_config(bot):
    bot._process_message = AsyncMock()
    msg = {
        "envelope": {
            "source": TEST_ACCOUNT,
            "timestamp": 1234567890002,
            "dataMessage": {
                "message": "/status",
                "groupInfo": {"groupId": TEST_GROUP},
                "attachments": [],
            },
        },
    }

    await bot._handle_signal_message(msg)

    bot._process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_handle_signal_message_direct_message_without_group(bot):
    bot._process_message = AsyncMock()
    msg = {
        "envelope": {
            "source": TEST_ACCOUNT,
            "timestamp": 1234567890003,
            "dataMessage": {
                "message": "/status",
                "attachments": [],
            },
        },
    }

    await bot._handle_signal_message(msg)

    bot._process_message.assert_awaited_once_with(
        TEST_ACCOUNT,
        "/status",
        image_paths=[],
        group_id=None,
    )


@pytest.mark.asyncio
async def test_handle_signal_message_canonicalizes_group_id(bot):
    """Incoming raw base64 groupId must match a configured group.<base64> ID."""
    # dGVzdA== is valid base64; _canonical_group_id normalizes both forms.
    raw_group = "dGVzdA=="
    prefixed_group = "group.dGVzdA=="
    bot.config.signal_group_id = prefixed_group
    bot._process_message = AsyncMock()
    msg = {
        "envelope": {
            "source": TEST_ACCOUNT,
            "timestamp": 1234567890004,
            "dataMessage": {
                "message": "/help",
                "groupInfo": {"groupId": raw_group},
                "attachments": [],
            },
        },
    }

    await bot._handle_signal_message(msg)

    # Should use the configured (sendable) format, not the raw incoming one.
    bot._process_message.assert_awaited_once_with(
        TEST_ACCOUNT,
        "/help",
        image_paths=[],
        group_id=prefixed_group,
    )


@pytest.mark.asyncio
async def test_handle_signal_message_canonicalizes_group_id_reversed(bot):
    """Incoming group.<base64> groupId must match a configured raw base64 ID."""
    raw_group = "dGVzdA=="
    prefixed_group = "group.dGVzdA=="
    bot.config.signal_group_id = raw_group
    bot._process_message = AsyncMock()
    msg = {
        "envelope": {
            "source": TEST_ACCOUNT,
            "timestamp": 1234567890005,
            "dataMessage": {
                "message": "/help",
                "groupInfo": {"groupId": prefixed_group},
                "attachments": [],
            },
        },
    }

    await bot._handle_signal_message(msg)

    bot._process_message.assert_awaited_once_with(
        TEST_ACCOUNT,
        "/help",
        image_paths=[],
        group_id=raw_group,
    )


@pytest.mark.asyncio
async def test_handle_signal_message_canonical_mismatch_still_ignored(bot):
    """Canonical comparison must still reject messages from the wrong group."""
    bot.config.signal_group_id = "group.dGVzdA=="
    bot._process_message = AsyncMock()
    msg = {
        "envelope": {
            "source": TEST_ACCOUNT,
            "timestamp": 1234567890006,
            "dataMessage": {
                "message": "/help",
                "groupInfo": {"groupId": "b3RoZXI="},
                "attachments": [],
            },
        },
    }

    await bot._handle_signal_message(msg)

    bot._process_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_group_message_prefers_sourceNumber_over_uuid_source(bot):
    """When source is a UUID but sourceNumber is present, use the phone number."""
    bot.config.signal_group_id = TEST_GROUP
    bot._process_message = AsyncMock()
    msg = {
        "envelope": {
            "source": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            "sourceNumber": TEST_ACCOUNT,
            "timestamp": 1234567890007,
            "dataMessage": {
                "message": "/help",
                "groupInfo": {"groupId": TEST_GROUP},
                "attachments": [],
            },
        },
    }

    await bot._handle_signal_message(msg)

    bot._process_message.assert_awaited_once_with(
        TEST_ACCOUNT,
        "/help",
        image_paths=[],
        group_id=TEST_GROUP,
    )
