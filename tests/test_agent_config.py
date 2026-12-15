import os
import stat
import tempfile
import unittest
from pathlib import Path

import agent_mcp
import config_loader
import runners
from test_config_loader import BROKER, MODEL, write_config


def with_top(broker, extra):
    return broker.replace("[container_runtime]", extra + "\n[container_runtime]")


def fake_runner(root, version="1.10.0"):
    path = Path(root) / "runner"
    path.write_text(f"#!/bin/sh\necho {version}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(path)


class AgentConfigTests(unittest.TestCase):
    def make(self, directory, extra="", profiles="", servers=""):
        broker = with_top(BROKER, extra) + "\n[agent_mcp]\n" + servers + profiles
        write_config(directory, broker=broker)

    def test_shipped_defaults_disable_agents_and_explicit_mcp(self):
        import shutil
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            shipped = Path(directory) / "config"
            shutil.copytree(root / "config", shipped, ignore=shutil.ignore_patterns("local"))
            config = config_loader.load(shipped)
        self.assertEqual(config["agent_runner"], "none")
        self.assertEqual(config["agent_mcp"], {"servers": {}, "profiles": {}})
        text = (root / "config" / "broker.toml").read_text(encoding="utf-8")
        for old in ("agent_mcp_exclude", "agent_web_mcp", "opencode.json"):
            self.assertNotIn(old, text)

    def test_deprecated_personal_mcp_keys_are_rejected_with_migration_hint(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker=with_top(BROKER, 'agent_mcp_exclude = ["browse"]'))
            problems = config_loader.validate(config_loader.load(directory))
        self.assertTrue(any("agent_mcp_exclude" in item and "agent_mcp.profiles" in item for item in problems))

    def test_invalid_runner_and_missing_or_wrong_runner_version_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker=with_top(BROKER, 'agent_runner = "nope"'))
            self.assertTrue(any("agent_runner" in item for item in config_loader.validate(config_loader.load(directory))))
        with tempfile.TemporaryDirectory() as directory:
            runner = fake_runner(directory)
            write_config(directory, broker=with_top(BROKER, f'agent_runner = "pi"\npi_executable = "{runner}"'))
            config = config_loader.load(directory)
            self.assertEqual(config_loader.validate(config), [])
            self.assertEqual(config_loader.validate_runtime(config, directory), [])
            self.assertEqual(runners.probe(config, directory)["version"], "1.10.0")
        with tempfile.TemporaryDirectory() as directory:
            runner = fake_runner(directory, "1.9.0")
            write_config(directory, broker=with_top(BROKER, f'agent_runner = "pi"\npi_executable = "{runner}"'))
            problems = config_loader.validate_runtime(config_loader.load(directory), directory)
            self.assertTrue(any("does not match required 1.10.0" in item for item in problems))
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker=with_top(BROKER, 'agent_runner = "pi"\npi_executable = "/no/such/pi"'))
            problems = config_loader.validate_runtime(config_loader.load(directory), directory)
            self.assertTrue(any("not runnable" in item for item in problems))

    def test_enabled_runner_requires_a_runnable_opencode(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker=with_top(BROKER, 'agent_runner = "opencode"\nopencode_executable = "/no/such/opencode"'))
            problems = config_loader.validate_runtime(config_loader.load(directory), directory)
            self.assertTrue(any("OpenCode" in item and "not runnable" in item for item in problems))
        with tempfile.TemporaryDirectory() as directory:
            runner = fake_runner(directory, "2.5.1")
            write_config(directory, broker=with_top(BROKER, f'agent_runner = "opencode"\nopencode_executable = "{runner}"'))
            self.assertEqual(config_loader.validate_runtime(config_loader.load(directory), directory), [])

    def test_mcp_profile_selection_uses_verified_workspace_and_never_leaks_game_tools(self):
        servers = '''
[agent_mcp.servers.searxng]
type = "remote"
url = "http://127.0.0.1:3000/mcp"
tools = ["searxng_web_search", "web_url_read"]
deny = ["agent_*"]

[agent_mcp.servers.editor]
type = "local"
command = ["/bin/true", "serve"]

[agent_mcp.servers.cad]
type = "local"
command = ["/bin/true", "unity"]
'''
        profiles = '''
[agent_mcp.profiles.default]
servers = ["searxng"]

[agent_mcp.profiles.game]
workspaces = ["/srv/projects/demo"]
servers = ["searxng", "editor", "cad"]
'''
        with tempfile.TemporaryDirectory() as directory:
            self.make(directory, servers=servers, profiles=profiles)
            config = config_loader.load_checked(directory)
            self.assertEqual(config_loader.validate_runtime(config, directory), [])
        self.assertEqual([item["name"] for item in agent_mcp.granted(config, "/srv/projects/demo")], ["searxng", "editor", "cad"])
        self.assertEqual([item["name"] for item in agent_mcp.granted(config, "/srv/other-project")], ["searxng"])
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker=BROKER + servers, models={"m1": MODEL}, aliases='local = "m1"\n')
            self.assertFalse((Path(directory) / "local").exists())
            config = config_loader.load(directory)
        self.assertEqual(agent_mcp.granted(config, "/srv/anywhere"), [])

    def test_mcp_validation_reports_bad_servers_profiles_and_missing_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker=BROKER + '''
[agent_mcp.servers.badurl]
type = "remote"
url = "ftp://nope"
[agent_mcp.servers.both]
type = "local"
command = ["/bin/true"]
url = "http://x"
[agent_mcp.servers.badcmd]
type = "local"
command = []
[agent_mcp.servers.missing]
type = "local"
command = ["/no/such/mcp-server"]
[agent_mcp.profiles.default]
servers = ["missing", "unknown"]
[agent_mcp.profiles.other]
servers = []
''')
            config = config_loader.load(directory)
            problems = config_loader.validate(config)
            text = "\n".join(problems)
            self.assertIn("http(s) URL", text)
            self.assertIn("either url or command", text)
            self.assertIn("nonempty string or list", text)
            self.assertIn("server 'unknown' is not defined", text)
            self.assertIn("more than one default profile", text)
            runtime = config_loader.validate_runtime(config, directory)
            self.assertTrue(any("not found or not executable" in item and "/no/such/mcp-server" in item for item in runtime))

    def test_malformed_mcp_tables_do_not_crash_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker=BROKER + '\n[agent_mcp.profiles.default]\nservers = 5\n[agent_mcp.servers.bad]\nx = "bad"\n')
            config = config_loader.load(directory)
            problems = config_loader.validate(config)
            self.assertTrue(any("servers must be a list" in item for item in problems))
            self.assertEqual(config_loader.validate_runtime(config, directory), [])
            self.assertEqual(config_loader.validate_runtime(config, directory), [])

    def test_cloud_agents_require_a_runnable_opencode(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker=with_top(BROKER, 'agent_runner = "none"\nopencode_executable = "/no/such/opencode"\n[cloud_agents]\nenabled = true\nprovider = "cloud"\nmodel = "m"\nbase_url = "https://example.test/v1"\ncredentials_file = "c.json"\n'))
            config = config_loader.load(directory)
            problems = config_loader.validate_runtime(config, directory)
            self.assertTrue(any("cloud_agents" in item and "OpenCode" in item for item in problems))

    def test_guidance_path_sets_the_guidance_source(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker=with_top(BROKER, 'guidance_path = "custom/guidance.toml"'))
            custom = Path(directory).parent / "custom"
            custom.mkdir(exist_ok=True)
            (custom / "guidance.toml").write_text('[levels.a]\nreasoning_level = "low"\n[forms.F1]\ntitle = "x"\ntemplate = "{task}"\n')
            config = config_loader.load_checked(directory)
            self.assertEqual(config["guidance_path"], str((custom / "guidance.toml").resolve()))
            self.assertIn("a", config["guidance"]["levels"])
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker=with_top(BROKER, 'guidance_path = "missing.toml"'))
            with self.assertRaises(config_loader.ConfigError) as caught:
                config_loader.load(directory)
            self.assertIn("missing.toml", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
