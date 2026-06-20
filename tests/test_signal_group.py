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
    assert "groupId" not in payload
    assert payload["message"].startswith("[nightwire]")


@pytest.mark.asyncio
async def test_send_message_uses_configured_group(bot):
    bot.config.signal_group_id = TEST_GROUP
    session = _MockSession()
    bot.session = session

    await bot._send_message(TEST_ACCOUNT, "hello")

    _url, payload = session.posts[0]
    assert payload["groupId"] == TEST_GROUP
    assert "recipients" not in payload


@pytest.mark.asyncio
async def test_send_message_explicit_group_overrides_config(bot):
    bot.config.signal_group_id = "config-group"
    session = _MockSession()
    bot.session = session

    await bot._send_message(TEST_ACCOUNT, "hello", group_id=TEST_GROUP)

    _url, payload = session.posts[0]
    assert payload["groupId"] == TEST_GROUP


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
