import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

import app
from opencode_agent import agent_config, parse_events


class AgentResultTests(TestCase):
    def test_error_event_overrides_text_and_zero_exit(self):
        history = "\n".join(json.dumps(value) for value in [
            {"type": "text", "part": {"text": "partial answer"}},
            {"type": "error", "error": {"name": "APIError", "data": {"message": "context limit"}}},
        ])
        result, error = parse_events(history)
        self.assertEqual(result, "partial answer")
        self.assertIn("context limit", error)

    def test_tool_events_and_reasoning_are_not_assistant_answers(self):
        history = "\n".join(json.dumps(value) for value in [
            {"type": "reasoning", "part": {"text": "private reasoning"}},
            {"type": "tool_use", "part": {"text": "tool content"}},
            {"type": "text", "part": {"text": "completed"}},
            {"type": "step_finish", "part": {"reason": "stop"}},
        ])
        self.assertEqual(parse_events(history), ("completed", ""))

    def test_worker_uses_grant_and_disables_recursive_execution(self):
        cfg = agent_config("http://localhost/lease", "qwen", 8192, 4096, True, ["restricted"])
        self.assertEqual(cfg["provider"]["local-broker"]["models"]["qwen"]["limit"], {"context": 8192, "output": 4096})
        self.assertFalse(cfg["mcp"]["restricted"]["enabled"])
        self.assertEqual(cfg["permission"].get("edit", cfg["permission"]["*"]), "deny")
        self.assertEqual(cfg["permission"].get("task", cfg["permission"]["*"]), "deny")

    def test_explicit_profile_servers_reach_the_opencode_worker(self):
        import agent_mcp
        from opencode_agent import agent_config
        config = {
            "agent_mcp": {
                "servers": {
                    "editor": {"type": "local", "command": ["/bin/true"]},
                    "searxng": {"type": "remote", "url": "http://127.0.0.1:3000/mcp", "tools": ["searxng_web_search", "web_url_read"], "deny": ["agent_*"]},
                    "browse": {"type": "local", "command": ["/bin/true"]},
                },
                "profiles": {
                    "default": {"servers": ["searxng"]},
                    "project": {"workspaces": ["/srv/project"], "servers": ["searxng", "editor"]},
                },
            }
        }
        game = agent_mcp.granted(config, "/srv/project")
        self.assertEqual([entry["name"] for entry in game], ["searxng", "editor"])
        cfg = agent_config("http://x", "m", 1000, 100, False, (), servers=game)
        self.assertTrue(cfg["mcp"]["editor"]["enabled"])
        self.assertTrue(cfg["mcp"]["searxng"]["enabled"])
        self.assertFalse(cfg["mcp"]["searxng"]["codemode"])
        self.assertNotIn("browse", cfg["mcp"])
        self.assertEqual(cfg["permission"]["editor_*"], "allow")
        self.assertEqual(cfg["permission"]["searxng_*"], "deny")
        self.assertEqual(cfg["permission"]["searxng_searxng_web_search"], "allow")
        self.assertEqual(cfg["permission"]["web_url_read"] if "web_url_read" in cfg["permission"] else cfg["permission"]["searxng_web_url_read"], "allow")
        self.assertEqual(cfg["permission"]["searxng_agent_*"], "deny")
        outsider = agent_mcp.granted(config, "/srv/other")
        self.assertEqual([entry["name"] for entry in outsider], ["searxng"])
        no_servers = agent_config("http://x", "m", 1000, 100, False, (), servers=agent_mcp.granted({"agent_mcp": {"servers": {}, "profiles": {}}}, "/srv/project"))
        self.assertEqual(no_servers["mcp"], {})


    def test_tool_allowlist_and_deny_are_enforced(self):
        entries = [
            {"name": "s", "server": {"url": "http://x"}, "tools": ["a", "b"], "tools_specified": True, "deny": ["b"], "timeout_seconds": None},
            {"name": "empty", "server": {"url": "http://y"}, "tools": [], "tools_specified": True, "deny": [], "timeout_seconds": None},
        ]
        cfg = agent_config("http://x", "m", 1000, 100, False, (), servers=entries)
        self.assertFalse(cfg["mcp"]["s"]["codemode"])
        self.assertEqual(cfg["permission"]["s_*"], "deny")
        self.assertEqual(cfg["permission"]["s_a"], "allow")
        self.assertEqual(cfg["permission"]["s_b"], "deny")
        self.assertEqual(cfg["permission"]["empty_*"], "deny")

    def test_opencode_deny_beats_overlapping_allow_patterns(self):
        entries = [
            {"name": "s", "server": {"url": "http://x"}, "tools": ["safe_good_1", "safe_*"], "tools_specified": True, "deny": ["safe_good_*", "safe_*"], "timeout_seconds": None},
            {"name": "n", "server": {"url": "http://x"}, "tools": ["safe_*"], "tools_specified": True, "deny": ["safe_bad_*"], "timeout_seconds": None},
        ]
        cfg = agent_config("http://x", "m", 1000, 100, False, (), servers=entries)
        self.assertEqual(cfg["permission"]["s_safe_good_1"], "deny")
        self.assertEqual(cfg["permission"]["s_safe_*"], "deny")
        self.assertNotIn("s_safe_good_1", {k for k, v in cfg["permission"].items() if v == "allow"})
        self.assertEqual(cfg["permission"]["n_safe_*"], "allow")
        self.assertEqual(cfg["permission"]["n_safe_bad_*"], "deny")

    def test_compaction_leaves_room_for_a_full_summary(self):
        cfg = agent_config("http://localhost/lease", "qwen", 249036, 32768, False)
        self.assertEqual(cfg["compaction"], {"auto": True, "background": False, "buffer": 24576})
        self.assertNotIn("reserved", cfg["compaction"])
        small = agent_config("http://localhost/lease", "qwen", 65536, 16384, False)
        self.assertEqual(small["compaction"]["buffer"], 16384)
        default = agent_config("http://localhost/lease", "qwen", 199229, 49807, False)
        self.assertEqual(199229 - default["compaction"]["buffer"], 174653)

    def test_vision_and_frame_reads_are_opt_in(self):
        plain = agent_config("http://localhost/lease", "qwen", 8192, 4096, False)
        self.assertEqual(plain["provider"]["local-broker"]["models"]["qwen"]["modalities"]["input"], ["text"])
        self.assertNotIn("external_directory", plain["permission"])
        seen = agent_config("http://localhost/lease", "qwen", 8192, 4096, False, vision=True, read_dirs=["/tmp/frames/"])
        model = seen["provider"]["local-broker"]["models"]["qwen"]
        self.assertEqual(model["modalities"]["input"], ["text", "image"])
        self.assertTrue(model["attachment"])
        self.assertEqual(seen["permission"]["external_directory"], {"*": "deny", "/tmp/frames/**": "allow"})
        self.assertEqual(seen["permission"]["edit"], {"*": "allow", "/tmp/frames/**": "deny"})
        asked = agent_config("http://localhost/lease", "qwen", 8192, 4096, True, read_dirs=["/tmp/frames"])
        self.assertNotIn("edit", asked["permission"])
        self.assertIn("read tool", seen["agent"]["broker-worker"]["prompt"])

    def test_history_reads_count_the_shell_tool(self):
        from opencode_agent import run_facts
        history = json.dumps({"type": "tool_use", "part": {"tool": "shell", "state": {"input": {"command": "git log -5"}}}})
        self.assertEqual(run_facts(history)["history_reads"], ["git log -5"])

    def test_unicode_line_separators_do_not_split_events(self):
        history = json.dumps({"type": "text", "part": {"text": "first\u2028second\x85third"}}, ensure_ascii=False)
        self.assertEqual(parse_events(history), ("first\u2028second\x85third", ""))


class LocalProviderTests(IsolatedAsyncioTestCase):
    def make_broker(self, response=None, error=None):
        return SimpleNamespace(canonical_model=lambda name: name, require_supported_input=lambda name, body: None, ledger_on=lambda: False, config={"default_reasoning_level": "xhigh"}, acquire_waiting=AsyncMock(return_value={"lease_id": "lease-1"}), proxy=AsyncMock(return_value=response, side_effect=error), release=AsyncMock())

    async def test_stream_holds_lease_until_body_finishes(self):
        async def body():
            yield b"data: hello\n\n"
        broker = self.make_broker(StreamingResponse(body()))
        with patch.object(app, "broker", broker):
            response = await app.local_chat_completions({"model": "qwen3.8-27b"}, None)
            broker.release.assert_not_awaited()
            self.assertEqual([chunk async for chunk in response.body_iterator], [b"data: hello\n\n"])
        broker.release.assert_awaited_once_with("lease-1")

    async def test_inference_failure_releases_lease(self):
        broker = self.make_broker(error=HTTPException(422, "invalid input"))
        with patch.object(app, "broker", broker), self.assertRaises(HTTPException):
            await app.local_chat_completions({"model": "qwen3.8-27b"}, None)
        broker.release.assert_awaited_once_with("lease-1")

    async def test_stream_disconnect_releases_lease(self):
        async def body():
            yield b"first"
            raise asyncio.CancelledError()
        broker = self.make_broker(StreamingResponse(body()))
        with patch.object(app, "broker", broker):
            response = await app.local_chat_completions({"model": "qwen3.8-27b"}, None)
            with self.assertRaises(asyncio.CancelledError):
                async for _ in response.body_iterator:
                    pass
        broker.release.assert_awaited_once_with("lease-1")

    async def test_nonstream_upstream_error_releases_lease(self):
        broker = self.make_broker(JSONResponse({"error": "busy"}, status_code=503))
        with patch.object(app, "broker", broker):
            response = await app.local_chat_completions({"model": "qwen3.8-27b"}, None)
            self.assertEqual(response.status_code, 503)
        broker.release.assert_awaited_once_with("lease-1")


class AgentStreamCaptureTests(IsolatedAsyncioTestCase):
    async def capture_child_output(self, script):
        broker = object.__new__(app.Broker)
        process = await asyncio.create_subprocess_exec(sys.executable, "-c", script, stdout=asyncio.subprocess.PIPE)
        error_tail = [""]
        output = []
        await broker.capture_agent_stream(process.stdout, error_tail, output)
        await process.wait()
        return "".join(output), error_tail[0]

    async def test_event_line_longer_than_stream_limit_is_kept_whole(self):
        text = "\u0436" * 300000
        script = "import json, sys; sys.stdout.buffer.write((json.dumps({'type': 'text', 'part': {'text': '\\u0436' * 300000}}, ensure_ascii=False) + chr(10)).encode()); sys.stdout.flush()"
        output, error_tail = await self.capture_child_output(script)
        self.assertEqual(parse_events(output), (text, ""))
        self.assertEqual(len(error_tail), 4000)
        self.assertNotIn("\ufffd", output)

    async def test_truncated_utf8_at_end_of_stream_is_replaced(self):
        output, _ = await self.capture_child_output("import sys; sys.stdout.buffer.write(b'ok\\xd0'); sys.stdout.flush()")
        self.assertEqual(output, "ok\ufffd")


class AgentWorktreeTests(IsolatedAsyncioTestCase):
    def make_broker(self, config=None):
        broker = object.__new__(app.Broker)
        broker.config = config or {}
        broker.agent_processes = {}
        return broker

    async def test_worktree_creation_uses_large_repository_timeout(self):
        broker = self.make_broker()
        process = SimpleNamespace(returncode=0, communicate=AsyncMock())
        timeouts = []
        real_wait_for = asyncio.wait_for
        async def record_timeout(awaitable, timeout):
            timeouts.append(timeout)
            return await real_wait_for(awaitable, timeout=timeout)
        process.communicate.return_value = (b"", b"")
        with patch("app.asyncio.create_subprocess_exec", new=AsyncMock(return_value=process)) as spawn, patch("app.asyncio.wait_for", side_effect=record_timeout):
            await broker.create_agent_worktree("job-1", "/home/test/repo", "/home/test/worktree", "branch-1")
        self.assertEqual(timeouts, [1800])
        self.assertNotIn("--no-checkout", spawn.await_args.args)
        self.assertNotIn("job-1", broker.agent_processes)

    async def test_timed_out_worktree_creation_terminates_process_tree(self):
        broker = self.make_broker({"agent_worktree_timeout_seconds": 900})
        process = SimpleNamespace(returncode=None, communicate=AsyncMock())
        async def terminate(child):
            self.assertIs(child, process)
            child.returncode = -9
        async def timed_out(awaitable, timeout):
            awaitable.close()
            raise asyncio.TimeoutError
        broker.terminate_agent_process = AsyncMock(side_effect=terminate)
        timeouts = []
        async def record_timeout(awaitable, timeout):
            timeouts.append(timeout)
            return await timed_out(awaitable, timeout)
        with patch("app.asyncio.create_subprocess_exec", new=AsyncMock(return_value=process)), patch("app.asyncio.wait_for", side_effect=record_timeout):
            with self.assertRaisesRegex(TimeoutError, "timed out after 900 seconds; terminated checkout process tree"):
                await broker.create_agent_worktree("job-2", "/home/test/repo", "/home/test/worktree", "branch-2")
        self.assertEqual(timeouts, [900])
        broker.terminate_agent_process.assert_awaited_once_with(process)
        self.assertNotIn("job-2", broker.agent_processes)

    async def test_sparse_worktree_runs_configured_paths_in_order(self):
        workspace = str(app.Path("/home/test/repo").resolve())
        paths = ["AGENTS.md", "persona_rag/src", "persona_rag/tests"]
        broker = self.make_broker({"agent_worktree_timeout_seconds": 30, "agent_worktree_sparse_paths_by_workspace": {workspace: paths}})
        processes = [SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"", b""))) for _ in range(4)]
        timeouts = []
        real_wait_for = asyncio.wait_for
        async def record_timeout(awaitable, timeout):
            timeouts.append(timeout)
            return await real_wait_for(awaitable, timeout=timeout)
        with patch("app.asyncio.create_subprocess_exec", new=AsyncMock(side_effect=processes)) as spawn, patch("app.asyncio.wait_for", side_effect=record_timeout):
            await broker.create_agent_worktree("job-3", "/home/test/repo", "/home/test/worktree", "branch-3")
        commands = [call.args for call in spawn.await_args_list]
        self.assertEqual(commands[0], ("git", "-C", "/home/test/repo", "worktree", "add", "--no-checkout", "-b", "branch-3", "/home/test/worktree", "HEAD"))
        self.assertEqual(commands[1], ("git", "-C", "/home/test/worktree", "sparse-checkout", "init", "--cone"))
        self.assertEqual(commands[2], ("git", "-C", "/home/test/worktree", "sparse-checkout", "set", "--cone", "--", *paths))
        self.assertEqual(commands[3], ("git", "-C", "/home/test/worktree", "checkout", "HEAD"))
        self.assertEqual(spawn.await_args_list[2].args[-len(paths):], tuple(paths))
        self.assertEqual(timeouts, [30] * 4)
        self.assertEqual(broker.agent_processes, {})

    async def test_sparse_worktree_preserves_primary_checkout_and_excludes_unselected_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "repo"
            repo.mkdir()
            files = {
                "AGENTS.md": "instructions\n",
                "persona_rag/src/module.py": "value = 1\n",
                "persona_rag/tests/test_module.py": "assert True\n",
                "dataset_v2/scripts/tool.py": "value = 2\n",
                "data/private.json": "{}\n",
            }
            for relative, contents in files.items():
                path = repo / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents, encoding="utf-8")
            commands = [
                ["git", "-C", str(repo), "init"],
                ["git", "-C", str(repo), "config", "user.name", "Sparse test"],
                ["git", "-C", str(repo), "config", "user.email", "sparse-test@example.invalid"],
                ["git", "-C", str(repo), "add", "--all"],
                ["git", "-C", str(repo), "commit", "-m", "fixture"],
            ]
            for command in commands:
                subprocess.run(command, check=True, capture_output=True, text=True)
            worktree = root / "worktree"
            sparse_paths = ["AGENTS.md", "persona_rag/src", "persona_rag/tests", "dataset_v2/scripts"]
            broker = self.make_broker({"agent_worktree_sparse_paths_by_workspace": {str(repo.resolve()): sparse_paths}})
            await broker.create_agent_worktree("job-integration", str(repo), str(worktree), "branch-integration")
            for relative in ("AGENTS.md", "persona_rag/src/module.py", "persona_rag/tests/test_module.py", "dataset_v2/scripts/tool.py"):
                self.assertTrue((worktree / relative).is_file(), relative)
            self.assertFalse((worktree / "data/private.json").exists())
            self.assertTrue((repo / "data/private.json").is_file())
            primary_sparse_config = subprocess.run(["git", "-C", str(repo), "config", "--bool", "core.sparseCheckout"], capture_output=True, text=True)
            self.assertNotEqual(primary_sparse_config.returncode, 0)

    async def test_sparse_checkout_timeout_terminates_its_process(self):
        workspace = str(app.Path("/home/test/repo").resolve())
        broker = self.make_broker({"agent_worktree_sparse_paths_by_workspace": {workspace: ["persona_rag/src"]}})
        first = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))
        second = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))
        third = SimpleNamespace(returncode=None)
        async def communicate_timeout():
            raise asyncio.TimeoutError
        third.communicate = communicate_timeout
        async def terminate(process):
            process.returncode = -9
        broker.terminate_agent_process = AsyncMock(side_effect=terminate)
        real_wait_for = asyncio.wait_for
        async def wait_with_real_timeout(awaitable, timeout):
            return await real_wait_for(awaitable, timeout=timeout)
        with patch("app.asyncio.create_subprocess_exec", new=AsyncMock(side_effect=[first, second, third])), patch("app.asyncio.wait_for", side_effect=wait_with_real_timeout):
            with self.assertRaisesRegex(TimeoutError, "Git worktree command timed out"):
                await broker.create_agent_worktree("job-4", "/home/test/repo", "/home/test/worktree", "branch-4")
        broker.terminate_agent_process.assert_awaited_once_with(third)
        self.assertEqual(broker.agent_processes, {})

    async def test_cancelled_sparse_command_terminates_its_process(self):
        broker = self.make_broker()
        started = asyncio.Event()
        process = SimpleNamespace(returncode=None)
        async def communicate():
            started.set()
            await asyncio.Event().wait()
        process.communicate = communicate
        async def terminate(child):
            self.assertIs(child, process)
            child.returncode = -9
        broker.terminate_agent_process = AsyncMock(side_effect=terminate)
        real_wait_for = asyncio.wait_for
        async def wait_with_real_timeout(awaitable, timeout):
            return await real_wait_for(awaitable, timeout=timeout)
        with patch("app.asyncio.create_subprocess_exec", new=AsyncMock(return_value=process)), patch("app.asyncio.wait_for", side_effect=wait_with_real_timeout):
            task = asyncio.create_task(broker.run_agent_git_command("job-5", ["-C", "/home/test/worktree", "sparse-checkout", "set", "--cone", "--", "persona_rag/src"]))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        broker.terminate_agent_process.assert_awaited_once_with(process)
        self.assertEqual(broker.agent_processes, {})


class CloudAgentConfigTests(TestCase):
    def test_cloud_worker_uses_single_base_model_and_denies_recursion(self):
        from opencode_agent import cloud_agent_config
        cloud = {"provider": "lithosai", "model": "deepseek-ai/DeepSeek-V4.1-Flash", "base_url": "https://example.test/v1"}
        cfg = cloud_agent_config(cloud, "key", True, ["restricted"])
        self.assertEqual(cfg["model"], "lithosai/deepseek-ai/DeepSeek-V4.1-Flash")
        self.assertEqual(cfg["enabled_providers"], ["lithosai"])
        self.assertEqual(list(cfg["provider"]["lithosai"]["models"]), ["deepseek-ai/DeepSeek-V4.1-Flash"])
        self.assertFalse(cfg["mcp"]["restricted"]["enabled"])
        self.assertEqual(cfg["permission"].get("edit", cfg["permission"]["*"]), "deny")
        self.assertEqual(cloud_agent_config(cloud, "key", False)["permission"]["bash"], "allow")


class CleanConfigHomeTests(TestCase):
    def test_mirrors_config_without_opencode(self):
        from opencode_agent import clean_config_home
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "config"
            (source / "opencode").mkdir(parents=True)
            (source / "opencode" / "AGENTS.md").write_text("personal")
            (source / "gh").mkdir()
            root = clean_config_home(Path(tmp) / "home", source)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["gh"])
            self.assertTrue((root / "gh").is_symlink())
            (source / "gh").rmdir()
            (source / "pip").mkdir()
            clean_config_home(root, source)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["pip"])
