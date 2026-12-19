import json
import tempfile
import tomllib
from pathlib import Path
from unittest import TestCase

import pi_agent
from opencode_agent import compaction_buffer, parse_events, run_facts

CONFIG = Path(__file__).resolve().parents[1] / "config" / "broker.toml"


def events(*values):
    return "\n".join(json.dumps(value) for value in values)


def assistant(text=None, stop="stop", usage=None, error=None):
    message = {"role": "assistant", "content": [{"type": "thinking", "thinking": "private"}] + ([{"type": "text", "text": text}] if text else []), "stopReason": stop, "usage": usage or {}}
    if error:
        message["errorMessage"] = error
    return {"type": "message_end", "message": message}


def pi_resolve(entry, tool):
    overrides = entry.get("toolExposure") or {}
    if tool in overrides:
        return overrides[tool]
    import re
    for pattern, value in overrides.items():
        if "*" in pattern and re.fullmatch(re.escape(pattern).replace("\\*", ".*"), tool):
            return value
    return entry.get("exposure", "codemode")


class PiAgentDirTests(TestCase):
    def test_agents_get_only_the_explicit_profile_servers(self):
        import agent_mcp
        config = {
            "agent_mcp": {
                "servers": {
                    "editor": {"type": "local", "command": ["/bin/true", "serve"], "environment": {"EDITOR_HINTS": "off", "TOKEN": "{env:EDITOR_TOKEN}"}},
                    "cad": {"type": "local", "command": ["/bin/true"]},
                    "newtool": {"type": "remote", "url": "http://x/mcp", "headers": {"Authorization": "Bearer {env:NEW}"}},
                    "searxng": {"type": "remote", "url": "http://s/mcp", "tools": ["searxng_web_search", "web_url_read"], "deny": ["agent_*"]},
                    "browse": {"type": "local", "command": ["/bin/true", "b"]},
                    "off": {"type": "local", "command": ["/bin/true", "o"], "enabled": False},
                },
                "profiles": {
                    "default": {"servers": ["searxng"]},
                    "demo": {"workspaces": ["/srv/project"], "servers": ["cad", "editor", "newtool", "searxng"]},
                },
            }
        }
        entries = agent_mcp.granted(config, "/srv/project", "/srv")
        with tempfile.TemporaryDirectory() as tmp:
            root = pi_agent.write_agent_dir(Path(tmp) / "agent", entries, "http://b/v1/leases/l1", "local", 131072, 32768, timeout_seconds=900)
            servers = json.loads((root / "mcp.json").read_text())["mcpServers"]
            self.assertEqual(sorted(servers), ["cad", "editor", "newtool", "searxng"])
            self.assertEqual(servers["editor"], {"command": "/bin/true", "args": ["serve"], "env": {"EDITOR_HINTS": "off", "TOKEN": "${EDITOR_TOKEN}"}, "timeout": 900, "exposure": "direct"})
            self.assertEqual(servers["cad"]["exposure"], "direct")
            self.assertEqual(servers["newtool"]["headers"], {"Authorization": "Bearer ${NEW}"})
            self.assertEqual(servers["searxng"]["exposure"], "hidden")
            self.assertEqual(servers["searxng"]["toolExposure"], {"searxng_web_search": "direct", "web_url_read": "direct", "agent_*": "hidden", "*": "hidden"})
            self.assertEqual(sorted(path.name for path in root.iterdir()), ["mcp.json", "models.json", "settings.json"])
            other = agent_mcp.granted(config, "/srv/elsewhere", "/srv")
            other_root = pi_agent.write_agent_dir(Path(tmp) / "other", other, "http://b", "local", 131072, 32768)
            self.assertEqual(sorted(json.loads((other_root / "mcp.json").read_text())["mcpServers"]), ["searxng"])

    def test_empty_agent_config_has_no_servers_and_no_personal_config_is_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            (home / ".config" / "opencode").mkdir(parents=True)
            (home / ".config" / "opencode" / "opencode.json").write_text('{"mcp": {"servers": {"demo": {"url": "http://game"}}}}')
            root = pi_agent.write_agent_dir(Path(tmp) / "agent", [], "http://b", "local", 131072, 32768)
            self.assertEqual(json.loads((root / "mcp.json").read_text()), {"mcpServers": {}})

    def test_deny_only_and_empty_allow_list_hide_tools(self):
        entries = [
            {"name": "s", "server": {"url": "http://x"}, "tools": [], "tools_specified": True, "deny": [], "timeout_seconds": None},
            {"name": "d", "server": {"url": "http://y"}, "tools": [], "tools_specified": False, "deny": ["danger_*"], "timeout_seconds": None},
            {"name": "o", "server": {"url": "http://z"}, "tools": ["a", "danger_*"], "tools_specified": True, "deny": ["danger_*"], "timeout_seconds": None},
        ]
        servers = pi_agent.agent_mcp(entries)["mcpServers"]
        self.assertEqual(servers["s"]["exposure"], "hidden")
        self.assertEqual(servers["s"]["toolExposure"], {"*": "hidden"})
        self.assertEqual(servers["d"]["exposure"], "hidden")
        self.assertEqual(servers["d"]["toolExposure"], {"danger_*": "hidden", "*": "direct"})
        self.assertEqual(servers["o"]["exposure"], "hidden")
        self.assertEqual(servers["o"]["toolExposure"], {"a": "direct", "danger_*": "hidden", "*": "hidden"})

    def test_tool_rule_priority_matches_pi_semantics(self):
        entries = [
            {"name": "exact", "server": {"url": "http://x"}, "tools": ["safe", "danger_1"], "tools_specified": True, "deny": ["danger_*"], "timeout_seconds": None},
            {"name": "narrow_deny", "server": {"url": "http://x"}, "tools": ["safe_*"], "tools_specified": True, "deny": ["safe_bad_*"], "timeout_seconds": None},
            {"name": "broad_deny", "server": {"url": "http://x"}, "tools": ["safe_good_*"], "tools_specified": True, "deny": ["safe_*"], "timeout_seconds": None},
            {"name": "reverse", "server": {"url": "http://x"}, "tools": ["safe_good_1"], "tools_specified": True, "deny": ["safe_*"], "timeout_seconds": None},
            {"name": "deny_only", "server": {"url": "http://x"}, "tools": [], "tools_specified": False, "deny": ["secret_*"], "timeout_seconds": None},
            {"name": "all_hidden", "server": {"url": "http://x"}, "tools": [], "tools_specified": True, "deny": [], "timeout_seconds": None},
            {"name": "no_list", "server": {"url": "http://x"}, "tools": [], "tools_specified": False, "deny": [], "timeout_seconds": None},
        ]
        servers = pi_agent.agent_mcp(entries)["mcpServers"]
        self.assertEqual(pi_resolve(servers["exact"], "safe"), "direct")
        self.assertEqual(pi_resolve(servers["exact"], "danger_1"), "hidden")
        self.assertEqual(pi_resolve(servers["narrow_deny"], "safe_bad_1"), "hidden")
        self.assertEqual(pi_resolve(servers["narrow_deny"], "safe_good_1"), "direct")
        self.assertEqual(pi_resolve(servers["broad_deny"], "safe_good_1"), "hidden")
        self.assertEqual(pi_resolve(servers["reverse"], "safe_good_1"), "hidden")
        self.assertEqual(pi_resolve(servers["deny_only"], "secret_1"), "hidden")
        self.assertEqual(pi_resolve(servers["deny_only"], "public"), "direct")
        self.assertEqual(pi_resolve(servers["all_hidden"], "anything"), "hidden")
        self.assertEqual(pi_resolve(servers["no_list"], "anything"), "direct")

    def test_model_and_compaction_follow_the_grant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pi_agent.write_agent_dir(tmp, [], "http://b/v1/leases/l1", "local", 131072, 32768, vision=True)
            provider = json.loads((root / "models.json").read_text())["providers"]["local-broker"]
            self.assertEqual(provider["baseUrl"], "http://b/v1/leases/l1")
            model = provider["models"][0]
            self.assertEqual((model["id"], model["contextWindow"], model["maxTokens"], model["input"]), ("local", 131072, 32768, ["text", "image"]))
            settings = json.loads((root / "settings.json").read_text())
            self.assertEqual(settings["compaction"]["reserveTokens"], 131072 - int(131072 * 0.85))

    def test_context_is_only_the_worktree_root_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "AGENTS.md").write_text("owner home rules")
            worktree = base / "broker" / "worktrees" / "a1"
            (worktree / "sub").mkdir(parents=True)
            (base / "broker" / "AGENTS.md").write_text("broker rules")
            (worktree / "sub" / "AGENTS.md").write_text("nested")
            self.assertEqual(pi_agent.context_files(worktree), [])
            (worktree / "AGENTS.md").write_text("repo rules")
            (worktree / "CLAUDE.md").write_text("repo claude")
            self.assertEqual(pi_agent.context_files(worktree), [worktree / "AGENTS.md", worktree / "CLAUDE.md"])
            agent = pi_agent.write_agent_dir(base / "agent", [], "http://b", "local", 131072, 32768)
            self.assertFalse(any(path.name in pi_agent.CONTEXT_NAMES for path in agent.iterdir()))
            args = pi_agent.agent_args("/pi", agent, "local", "worker", "Task", False, pi_agent.context_files(worktree))
            self.assertIn("--no-context-files", args)
            appended = [args[index + 1] for index, value in enumerate(args) if value == "--append-system-prompt"]
            self.assertEqual(appended, ["worker", str(worktree / "AGENTS.md"), str(worktree / "CLAUDE.md")])

    def test_settings_keep_long_waits_and_skip_cache_warming(self):
        settings = pi_agent.agent_settings(131072, 32768, "high")
        self.assertEqual(settings["compaction"], {"enabled": True, "reserveTokens": 19661, "keepRecentTokens": 20000})
        self.assertEqual(settings["httpIdleTimeoutMs"], 21660000)
        self.assertEqual(settings["cacheWarming"], "off")
        self.assertEqual(settings["defaultThinkingLevel"], "xhigh")
        retry = settings["retry"]
        waits = [min(retry["baseDelayMs"] * 2 ** (attempt - 1), retry["maxAgentDelayMs"]) for attempt in range(1, retry["maxRetries"] + 1)]
        self.assertTrue(retry["enabled"])
        self.assertGreaterEqual(sum(waits), 180000)
        self.assertEqual(pi_agent.agent_settings(131072, 32768, "off")["defaultThinkingLevel"], "off")
        self.assertEqual(pi_agent.agent_settings(131072, 32768)["defaultThinkingLevel"], "medium")
        model = pi_agent.agent_models("http://b", "local", 131072, 32768)["providers"]["local-broker"]["models"][0]
        self.assertEqual({key: value for key, value in model["thinkingLevelMap"].items() if value}, {"off": "none", "low": "low", "medium": "medium", "xhigh": "xhigh"})
        self.assertNotIn("samplingParams", model)

    def test_arguments_isolate_the_agent(self):
        args = pi_agent.agent_args("/pi", "/dir/a1", "local", "worker", "Task: x", False, ["/w/AGENTS.md"], ["/w/f.py"])
        for flag in ("--no-context-files", "--no-approve", "--offline", "--no-session", "--no-skills"):
            self.assertIn(flag, args)
        self.assertEqual(args[args.index("--agent-dir") + 1], "/dir/a1")
        self.assertEqual(args[args.index("--model") + 1], "local-broker/local")
        self.assertIn("/w/AGENTS.md", args)
        self.assertNotIn("--tools", args)
        self.assertEqual(args[-3:], ["--", "@/w/f.py", "Task: x"])
        asked = pi_agent.agent_args("/pi", "/dir/a1", "local", "worker", "Task: x", True)
        self.assertEqual(asked[asked.index("--tools") + 1], "read,grep,find,ls,mcp__*")


class PiEventTests(TestCase):
    def test_answer_is_the_assistant_text(self):
        history = events({"type": "session"}, {"type": "message_end", "message": {"role": "user", "content": "task"}}, assistant("looking"), {"type": "tool_execution_start", "toolName": "bash", "args": {"command": "ls"}}, assistant("done"))
        self.assertEqual(parse_events(history), ("looking\n\ndone", ""))

    def test_final_error_fails_the_run(self):
        result, error = parse_events(events(assistant("partial"), assistant(stop="error", error="context limit")))
        self.assertEqual(result, "partial")
        self.assertIn("context limit", error)

    def test_recovered_error_does_not_fail_the_run(self):
        self.assertEqual(parse_events(events(assistant(stop="error", error="429"), assistant("ok"))), ("ok", ""))

    def test_output_limit_fails_the_run(self):
        self.assertIn("output token limit", parse_events(events(assistant("cut", stop="length")))[1])

    def test_usage_and_history_reads(self):
        facts = run_facts(events(assistant("a", "toolUse", {"input": 100, "output": 50, "reasoning": 20, "cacheRead": 1000}), {"type": "tool_execution_start", "toolName": "bash", "args": {"command": "git log -5"}}, assistant("b", usage={"input": 10, "output": 5, "cacheRead": 2000})))
        self.assertEqual(facts["usage"], {"steps": 2, "input": 110, "output": 35, "reasoning": 20, "cache_read": 3000, "total": 3165})
        self.assertEqual(facts["history_reads"], ["git log -5"])


class PiDenyTests(TestCase):
    def test_denied_mcp_tools_are_excluded_from_the_run(self):
        entries = [{"name": "mifblender", "deny": ["run_python"]}, {"name": "searxng", "deny": ["agent_*", "searxng_x"]}, {"name": "my-tool", "deny": []}]
        self.assertEqual(pi_agent.excluded_tools(entries), ["mcp__mifblender__run_python", "mcp__searxng__agent_*", "mcp__searxng__x"])
        args = pi_agent.agent_args("/pi", "/d", "local", "w", "Task", False, exclude=pi_agent.excluded_tools(entries))
        self.assertEqual(args[args.index("--exclude-tools") + 1], "mcp__mifblender__run_python,mcp__searxng__agent_*,mcp__searxng__x")
        self.assertNotIn("--exclude-tools", pi_agent.agent_args("/pi", "/d", "local", "w", "Task", False))


class CompactionPlanTests(TestCase):
    def test_compaction_starts_at_85_percent_of_the_granted_window(self):
        for window in (100000, 300000):
            plan = pi_agent.compaction_plan(window, 16384)
            self.assertEqual(plan["threshold_tokens"], int(window * 0.85))
            self.assertLessEqual(plan["output_tokens"], plan["reserve_tokens"])

    def test_small_windows_keep_room_for_the_summary_and_scale_the_recent_tail(self):
        plan = pi_agent.compaction_plan(32768, 8192)
        self.assertEqual(plan["reserve_tokens"], 8192)
        self.assertEqual(plan["threshold_tokens"], 24576)
        self.assertEqual(plan["keep_recent_tokens"], 32768 // 5)
        self.assertLess(plan["keep_recent_tokens"] + plan["reserve_tokens"], plan["threshold_tokens"])

    def test_a_reply_started_below_the_threshold_fits_the_window(self):
        for window, output in ((32768, 8192), (100000, 16384), (300000, 16384), (1048576, 32768)):
            plan = pi_agent.compaction_plan(window, output)
            self.assertLessEqual(plan["threshold_tokens"] + plan["output_tokens"], window)

    def test_threshold_is_configurable_and_clamped(self):
        self.assertEqual(pi_agent.compaction_plan(100000, 16384, 0.9)["threshold_tokens"], 90000)
        self.assertEqual(pi_agent.compaction_plan(100000, 16384, 0.99)["threshold_tokens"], 100000 - 8192)
        settings = pi_agent.agent_settings(100000, 16384, None, 0.9)
        self.assertEqual(settings["compaction"]["reserveTokens"], 10000)


class BriefTests(TestCase):
    def test_the_task_lives_in_the_system_prompt_which_compaction_never_summarizes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            path = pi_agent.write_brief(root, "Edit only src/a.py. Do not touch tests.")
            self.assertTrue(path.read_text(encoding="utf-8").endswith("Edit only src/a.py. Do not touch tests."))
            args = pi_agent.agent_args("pi", root, "m", "worker", pi_agent.START_MESSAGE, False, [path])
            self.assertEqual(args[args.index(str(path)) - 1], "--append-system-prompt")
            self.assertEqual(args[-1], pi_agent.START_MESSAGE)
            self.assertNotIn("Do not touch tests", " ".join(args))
