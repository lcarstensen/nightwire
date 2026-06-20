"""Tests for Kilo CLI runner support."""

import asyncio
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nightwire.claude_runner import ClaudeRunner, ErrorCategory
from nightwire.config import Config
from nightwire.sandbox import SandboxConfig, build_sandbox_command

try:
    from nightwire.bot import SignalBot
except Exception:
    SignalBot = None


def _make_config(monkeypatch, settings):
    def _fake_init(self, config_dir=None):
        self.settings = settings
        self.projects = {"projects": []}

    monkeypatch.setattr(Config, "__init__", _fake_init)
    return Config()


def _make_runner(monkeypatch, runner_type="claude", runner_path="kilo"):
    cfg = SimpleNamespace(
        config_dir=Path("/tmp"),
        runner_type=runner_type,
        runner_name="Kilo" if runner_type == "kilo" else "Claude",
        runner_path=runner_path,
        claude_path="claude",
        claude_max_turns=8,
        claude_timeout=60,
        sandbox_config={},
        runner_model=None,
        runner_reasoning_effort=None,
    )
    monkeypatch.setattr("nightwire.claude_runner.get_config", lambda: cfg)
    return ClaudeRunner()


def test_runner_type_kilo(monkeypatch):
    config = _make_config(monkeypatch, {"runner": {"type": "kilo"}})
    assert config.runner_type == "kilo"


def test_runner_name_and_display_name_kilo(monkeypatch):
    config = _make_config(monkeypatch, {"runner": {"type": "kilo"}})
    assert config.runner_name == "Kilo"
    assert config.runner_display_name == "Kilo CLI"


def test_runner_path_kilo_prefers_configured_path(monkeypatch):
    config = _make_config(
        monkeypatch,
        {"runner": {"type": "kilo", "path": "/custom/kilo"}},
    )
    assert config.runner_path == "/custom/kilo"


def test_runner_path_kilo_falls_back_to_which(monkeypatch, tmp_path):
    config = _make_config(
        monkeypatch,
        {"runner": {"type": "kilo"}, "claude_path": "/fallback/claude"},
    )
    monkeypatch.setattr("nightwire.config.shutil.which", lambda name: "/usr/bin/kilo" if name == "kilo" else None)

    assert config.runner_path == "/usr/bin/kilo"


def test_runner_path_kilo_falls_back_to_common_locations(monkeypatch, tmp_path):
    config = _make_config(
        monkeypatch,
        {"runner": {"type": "kilo"}, "claude_path": "/fallback/claude"},
    )
    monkeypatch.setattr("nightwire.config.shutil.which", lambda _name: None)
    monkeypatch.setattr("nightwire.config.Path.home", lambda: tmp_path)

    npm_global = tmp_path / ".npm-global" / "bin" / "kilo"
    npm_global.parent.mkdir(parents=True)
    npm_global.touch()

    assert config.runner_path == str(npm_global)


def test_runner_path_kilo_falls_back_to_claude_path(monkeypatch, tmp_path):
    config = _make_config(
        monkeypatch,
        {"runner": {"type": "kilo"}, "claude_path": "/fallback/claude"},
    )
    monkeypatch.setattr("nightwire.config.shutil.which", lambda _name: None)
    monkeypatch.setattr("nightwire.config.Path.home", lambda: tmp_path)

    assert config.runner_path == "/fallback/claude"


def test_kilo_command_includes_model_when_configured(monkeypatch):
    cfg = SimpleNamespace(
        config_dir=Path("/tmp"),
        runner_type="kilo",
        runner_name="Kilo",
        runner_path="/usr/local/bin/kilo",
        claude_path="claude",
        claude_max_turns=8,
        claude_timeout=60,
        sandbox_config={},
        runner_model="anthropic/claude-sonnet-4-20250514",
        runner_reasoning_effort=None,
    )
    monkeypatch.setattr("nightwire.claude_runner.get_config", lambda: cfg)
    runner = ClaudeRunner()

    cmd = runner._build_runner_command(Path("/tmp/project"), "do the thing")

    assert cmd == [
        "/usr/local/bin/kilo",
        "run",
        "--format",
        "json",
        "--dir",
        "/tmp/project",
        "--auto",
        "-m",
        "anthropic/claude-sonnet-4-20250514",
        "--",
        "do the thing",
    ]


def test_kilo_command_omits_model_flag_when_not_configured(monkeypatch):
    runner = _make_runner(monkeypatch, runner_type="kilo", runner_path="/usr/local/bin/kilo")

    cmd = runner._build_runner_command(Path("/tmp/project"), "do the thing")

    assert cmd == [
        "/usr/local/bin/kilo",
        "run",
        "--format",
        "json",
        "--dir",
        "/tmp/project",
        "--auto",
        "--",
        "do the thing",
    ]


def test_kilo_command_inserts_end_of_options_before_prompt(monkeypatch):
    """Prompts that start with dashes (e.g. memory context) must not be parsed as flags."""
    runner = _make_runner(monkeypatch, runner_type="kilo", runner_path="/usr/local/bin/kilo")

    cmd = runner._build_runner_command(Path("/tmp/project"), "---\n## Current Task\n\nwhat is 1+1?")

    assert "--" in cmd
    dash_idx = cmd.index("--")
    assert cmd[:dash_idx] == [
        "/usr/local/bin/kilo",
        "run",
        "--format",
        "json",
        "--dir",
        "/tmp/project",
        "--auto",
    ]
    assert cmd[dash_idx + 1] == "---\n## Current Task\n\nwhat is 1+1?"


def test_subprocess_env_kilo_has_xdg_only(monkeypatch):
    monkeypatch.setenv("HOME", "/tmp/home")
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin")
    monkeypatch.setenv("USER", "nightwire")
    monkeypatch.setenv("LANG", "C.UTF-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    monkeypatch.setenv("XDG_CONFIG_HOME", "/tmp/xdg-config")
    monkeypatch.setenv("XDG_DATA_HOME", "/tmp/xdg-data")
    monkeypatch.setenv("XDG_STATE_HOME", "/tmp/xdg-state")
    monkeypatch.setenv("KILO_API_KEY", "kilo-key")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "cf-account")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-token")
    monkeypatch.setenv("CLOUDFLARE_GATEWAY_ID", "cf-gateway")

    runner = _make_runner(monkeypatch, runner_type="kilo", runner_path="kilo")
    env = runner._build_subprocess_env()

    assert env["XDG_CONFIG_HOME"] == "/tmp/xdg-config"
    assert env["XDG_DATA_HOME"] == "/tmp/xdg-data"
    assert env["XDG_STATE_HOME"] == "/tmp/xdg-state"
    assert env["KILO_API_KEY"] == "kilo-key"
    assert env["CLOUDFLARE_ACCOUNT_ID"] == "cf-account"
    assert env["CLOUDFLARE_API_TOKEN"] == "cf-token"
    assert env["CLOUDFLARE_GATEWAY_ID"] == "cf-gateway"
    assert "ANTHROPIC_API_KEY" not in env


def test_kilo_subprocess_env_skips_unset_cloudflare_vars(monkeypatch):
    """Cloudflare variables should only be forwarded when actually set."""
    monkeypatch.setenv("KILO_API_KEY", "kilo-key")
    for cf_var in (
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_GATEWAY_ID",
    ):
        monkeypatch.delenv(cf_var, raising=False)

    runner = _make_runner(monkeypatch, runner_type="kilo", runner_path="kilo")
    env = runner._build_subprocess_env()

    assert env["KILO_API_KEY"] == "kilo-key"
    for cf_var in (
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_GATEWAY_ID",
    ):
        assert cf_var not in env


def test_extract_kilo_text_uses_opencode_extractor(monkeypatch):
    runner = _make_runner(monkeypatch, runner_type="kilo", runner_path="kilo")
    output = "\n".join(
        [
            json.dumps({"type": "text", "text": "line 1"}),
            json.dumps(
                {"type": "content", "content": ["line 2", {"type": "text", "text": "line 3"}]}
            ),
        ]
    )

    assert runner._extract_kilo_text(output) == "line 1\nline 2\nline 3"


@pytest.mark.asyncio
async def test_kilo_execution_closes_stdin_and_does_not_send_prompt_bytes():
    runner = _make_runner_no_monkeypatch(runner_type="kilo", runner_path="/usr/local/bin/kilo")

    class DummyProcess:
        def __init__(self):
            self.returncode = 0
            self.pid = 1234

        async def communicate(self, input=None):
            self.input = input
            return (
                b'{"type":"text","text":"OK"}\n',
                b"",
            )

    proc = DummyProcess()

    with patch("nightwire.claude_runner.asyncio.create_subprocess_exec", return_value=proc) as mock_exec:
        success, output, category = await runner._execute_claude_once(
            cmd=runner._build_runner_command(Path("/tmp/project"), "Fix the bug"),
            prompt="Fix the bug",
            timeout=5,
            project_path=Path("/tmp/project"),
        )

    assert success is True
    assert output == "OK"
    assert category.value == "permanent"
    assert proc.input is None
    assert mock_exec.call_args.kwargs["stdin"] == asyncio.subprocess.DEVNULL


def _make_runner_no_monkeypatch(runner_type, runner_path):
    """Build a runner with a manually attached config for asyncio tests.

    Avoids monkeypatch because async tests create a fresh event loop and
    the monkeypatch fixture does not cross the boundary reliably.
    """
    runner = ClaudeRunner()
    runner.config = SimpleNamespace(
        config_dir=Path("/tmp"),
        runner_type=runner_type,
        runner_name="Kilo",
        runner_path=runner_path,
        claude_path="claude",
        claude_max_turns=8,
        claude_timeout=60,
        sandbox_config={},
        runner_model=None,
        runner_reasoning_effort=None,
    )
    return runner


def test_sandbox_kilo_env_passthrough(monkeypatch):
    """Kilo mode should pass required env vars and auth mounts."""
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "cf-account")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-token")
    monkeypatch.setenv("CLOUDFLARE_GATEWAY_ID", "cf-gateway")

    config = SandboxConfig(enabled=True, runner_type="kilo")
    cmd = ["kilo", "run", "--format", "json"]
    project_path = Path("/home/user/projects/myapp")

    result = build_sandbox_command(cmd, project_path, config)

    env_vars = []
    for i, arg in enumerate(result):
        if arg == "-e" and i + 1 < len(result):
            env_vars.append(result[i + 1])

    assert "HOME" in env_vars
    assert "XDG_CONFIG_HOME" in env_vars
    assert "XDG_DATA_HOME" in env_vars
    assert "XDG_STATE_HOME" in env_vars
    assert "KILO_API_KEY" in env_vars
    assert "CLOUDFLARE_ACCOUNT_ID" in env_vars
    assert "CLOUDFLARE_API_TOKEN" in env_vars
    assert "CLOUDFLARE_GATEWAY_ID" in env_vars
    assert "ANTHROPIC_API_KEY" not in env_vars
    assert any(
        arg == f"{Path.home() / '.config/kilo'}:/home/sandbox/.config/kilo:ro"
        for arg in result
    )
    assert any(
        arg == f"{Path.home() / '.local/share/kilo'}:/home/sandbox/.local/share/kilo:ro"
        for arg in result
    )


def test_sandbox_kilo_command_wrapping():
    """Kilo inner command should be preserved in docker wrapping."""
    config = SandboxConfig(enabled=True, runner_type="kilo")
    cmd = ["kilo", "run", "--format", "json", "--dir", "/tmp/project"]
    project_path = Path("/home/user/projects/myapp")

    result = build_sandbox_command(cmd, project_path, config)
    image_idx = result.index(config.image)
    assert result[image_idx + 1:] == cmd


@pytest.mark.asyncio
async def test_execute_once_missing_binary_message_mentions_kilo(monkeypatch, tmp_path):
    runner = _make_runner(monkeypatch, runner_type="kilo", runner_path="kilo")

    async def _raise_not_found(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr("nightwire.claude_runner.asyncio.create_subprocess_exec", _raise_not_found)

    success, message, category = await runner._execute_claude_once(
        cmd=["kilo", "run"],
        prompt="test",
        timeout=5,
        project_path=tmp_path,
    )

    assert not success
    assert category == ErrorCategory.INFRASTRUCTURE
    assert "Kilo CLI not found" in message
    assert "Claude CLI not found" not in message


@pytest.mark.skipif(SignalBot is None, reason="nightwire.bot dependencies not available")
@pytest.mark.asyncio
async def test_signal_message_exec_path_uses_kilo(monkeypatch, tmp_path):
    """End-to-end test that /do routes through Kilo runner."""
    cfg = SimpleNamespace(
        config_dir=tmp_path,
        runner_type="kilo",
        runner_name="Kilo",
        runner_path="/usr/local/bin/kilo",
        claude_path="claude",
        claude_max_turns=8,
        claude_timeout=60,
        sandbox_config={},
        memory_max_context_tokens=1000,
        runner_model=None,
        runner_reasoning_effort=None,
    )
    monkeypatch.setattr("nightwire.claude_runner.get_config", lambda: cfg)

    captured_commands = []

    class _FakeProcess:
        returncode = 0

        async def communicate(self, input=None):
            return b'{"type":"text","text":"ok"}\n', b""

        def kill(self):
            self.returncode = -9

        async def wait(self):
            return self.returncode

    async def _fake_create_subprocess_exec(*cmd, **kwargs):
        captured_commands.append(list(cmd))
        return _FakeProcess()

    monkeypatch.setattr(
        "nightwire.claude_runner.asyncio.create_subprocess_exec",
        _fake_create_subprocess_exec,
    )

    runner = ClaudeRunner()

    bot = SignalBot.__new__(SignalBot)
    bot.config = SimpleNamespace(memory_max_context_tokens=1000, runner_name="Kilo")
    bot.runner = runner
    bot.project_manager = SimpleNamespace(
        get_current_project=lambda _sender: "demo-project",
        get_current_path=lambda _sender: tmp_path,
        get_project_path=lambda _name: tmp_path,
    )
    bot.memory = SimpleNamespace(
        store_message=AsyncMock(return_value=None),
        get_relevant_context=AsyncMock(return_value=None),
    )
    bot.plugin_loader = SimpleNamespace(get_sorted_matchers=lambda: [])
    bot.cooldown_manager = None
    bot._sender_tasks = {}
    bot._task_semaphore = asyncio.Semaphore(2)
    bot.nightwire_runner = None
    bot._send_message = AsyncMock(return_value=None)

    started_task = {}
    original_start_background_task = SignalBot._start_background_task

    def _capture_background_task(
        self,
        sender,
        task_description,
        project_name,
        image_paths=None,
        group_id=None,
    ):
        original_start_background_task(
            self,
            sender,
            task_description,
            project_name,
            image_paths=image_paths,
            group_id=group_id,
        )
        task_key = (sender, project_name)
        started_task["task"] = self._sender_tasks[task_key]["task"]

    bot._start_background_task = MethodType(_capture_background_task, bot)

    monkeypatch.setattr("nightwire.bot.is_authorized", lambda _sender: True)
    monkeypatch.setattr("nightwire.bot.check_rate_limit", lambda _sender: "allowed")

    await SignalBot._process_message(bot, "+15555550123", "run this")
    await started_task["task"]

    assert captured_commands
    cmd = captured_commands[0]
    assert cmd[0] == "/usr/local/bin/kilo"
    assert cmd[1:5] == ["run", "--format", "json", "--dir"]
    assert cmd[5] == str(tmp_path)
    assert cmd[6] == "--auto"
    assert cmd[7] == "--"
    assert "run this" in cmd[8]
