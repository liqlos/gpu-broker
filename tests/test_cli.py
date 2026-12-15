import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import cli


class CliTests(unittest.TestCase):
    def run_cli(self, argv, responses):
        calls = []

        def fake_call(path, body=None, method=None, timeout=3600):
            calls.append((method or ("GET" if body is None else "POST"), path, body))
            value = responses[path] if path in responses else responses.get("*")
            return value(path) if callable(value) else value

        out = io.StringIO()
        with patch.object(cli, "call", fake_call), redirect_stdout(out):
            code = None
            try:
                cli.main(argv)
            except SystemExit as exit_:
                code = exit_.code
        return calls, out.getvalue(), code

    def test_agent_start_posts_the_task_with_options(self):
        calls, out, _ = self.run_cli(["agent", "start", "fix it", "--workspace", "/tmp/w", "--file", "a.py", "--test", "pytest", "--reasoning", "low", "--temperature", "0.5"], {"/v1/agent-jobs": {"agent_id": "x"}})
        method, path, body = calls[0]
        self.assertEqual((method, path), ("POST", "/v1/agent-jobs"))
        self.assertEqual(body["task"], "fix it")
        self.assertEqual(body["files"], ["a.py"])
        self.assertEqual(body["reasoning_level"], "low")
        self.assertEqual(body["temperature"], 0.5)
        self.assertEqual(json.loads(out)["agent_id"], "x")

    def test_agent_wait_follows_until_final_and_sets_exit_code(self):
        states = iter([{"state": "running"}, {"state": "succeeded", "agent_id": "x"}])
        _, out, code = self.run_cli(["agent", "wait", "x"], {"*": lambda path: next(states)})
        self.assertEqual(code, 0)
        states = iter([{"state": "failed", "agent_id": "x"}])
        _, _, code = self.run_cli(["agent", "wait", "x"], {"*": lambda path: next(states)})
        self.assertEqual(code, 1)

    def test_reserve_and_release(self):
        calls, _, _ = self.run_cli(["reserve", "--owner", "studio", "--gpus", "0,1", "--ttl", "60"], {"/v1/gpu-reservations": {"reservation_id": "r"}})
        self.assertEqual(calls[0][2], {"owner": "studio", "ttl_seconds": 60, "gpus": [0, 1]})
        calls, _, _ = self.run_cli(["release", "r", "--owner", "studio"], {"*": {"state": "released"}})
        self.assertEqual(calls[0][:2], ("DELETE", "/v1/gpu-reservations/r"))
        calls, _, _ = self.run_cli(["release", "r"], {"*": {"state": "released"}})
        self.assertEqual(calls[0][2], None)
        calls, _, _ = self.run_cli(["release", "r", "--gpus", "1"], {"*": {"state": "released"}})
        self.assertEqual(calls[0][1], "/v1/gpu-reservations/r/release")

    def test_restart_refuses_while_busy_without_when_idle(self):
        busy = {"agents": [{"status": "running"}], "inference": {"active_requests": 1}, "admission": {"active_batches": []}}
        calls, out, code = self.run_cli(["restart"], {"/v1/status": busy})
        self.assertEqual(code, 3)
        self.assertEqual(json.loads(out)["busy"], ["1 agent(s) running", "1 model request(s) in flight"])
        for status in ("waiting_capacity", "cancelling"):
            calls, out, code = self.run_cli(["restart"], {"/v1/status": {"agents": [{"status": status}], "inference": {}, "admission": {}}})
            self.assertEqual(code, 3)
            self.assertIn("agent(s) running", json.loads(out)["busy"][0])

    def test_events_prints_broker_and_queue_lines(self):
        pages = {"/v1/events?after_cursor=0&wait_seconds=0": {"events": [{"id": 1, "lease_id": None, "event": "MODEL_STATE", "payload": {"state": "ready"}, "created": 1.0}], "cursor": 1}, "/v1/queue/events?after=0": [{"seq": 5, "job_id": "abc", "ts": 2.0, "kind": "started", "detail": None}]}
        _, out, _ = self.run_cli(["events", "--history"], pages)
        self.assertIn("MODEL_STATE", out)
        self.assertIn("started", out)

    def test_resources_prints_holders_with_actions(self):
        data = {"holders": [{"kind": "job", "class": "background", "id": "abc", "gpus": [0], "action": "preempt"}]}
        calls, out, _ = self.run_cli(["resources", "--as", "normal"], {"*": data})
        self.assertEqual(calls[0][1], "/v1/resources?requester=normal")
        self.assertIn("preempt", out)

    def test_docs_prints_markdown_from_the_shipped_config(self):
        _, out, _ = self.run_cli(["docs"], {})
        self.assertIn("Local agents of the GPU broker", out)
        _, out, _ = self.run_cli(["docs", "acceptance"], {})
        self.assertIn("Accept by git and tests", out)

    def test_model_use_rewrites_the_alias_and_reloads(self):
        import tempfile, os, shutil
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(os.path.join(os.path.dirname(os.path.dirname(cli.__file__)), "config"), tmp, dirs_exist_ok=True, ignore=shutil.ignore_patterns("local"))
            os.makedirs(os.path.join(tmp, "models"), exist_ok=True)
            from test_config_loader import MODEL
            open(os.path.join(tmp, "models", "first.toml"), "w").write(MODEL)
            open(os.path.join(tmp, "models", "other.toml"), "w").write(MODEL.replace("18070", "19999").replace('"c1"', '"c2"'))
            os.makedirs(os.path.join(tmp, "local"), exist_ok=True)
            open(os.path.join(tmp, "local", "aliases.toml"), "w").write('local = "first"\n')
            with patch.dict(os.environ, {"GPU_BROKER_CONFIG": tmp}):
                calls, out, code = self.run_cli(["model", "use", "other"], {"/v1/config/reload": {"changed": ["model_aliases"]}})
                self.assertIn('local = "other"', open(os.path.join(tmp, "local", "aliases.toml")).read())
                self.assertEqual(calls[0][1], "/v1/config/reload")
                before = open(os.path.join(tmp, "local", "aliases.toml")).read()
                _, out, code = self.run_cli(["model", "use", "nosuch"], {})
                self.assertEqual(code, 1)
                self.assertEqual(open(os.path.join(tmp, "local", "aliases.toml")).read(), before)
                _, out, code = self.run_cli(["model", "use", "other", "--alias", "my alias"], {})
                self.assertEqual(code, 1)
                self.assertEqual(open(os.path.join(tmp, "local", "aliases.toml")).read(), before)

    def test_model_check_uses_one_card_on_a_single_gpu_broker(self):
        config = {"model_aliases": {"local": "first"},
                  "container_runtime": {"models": {"first": {}}}}
        with patch("config_loader.load", return_value=config), patch.object(cli.os, "execvp") as execvp:
            calls, _, _ = self.run_cli(["model", "check"], {"/v1/machine": {"managed_gpus": [0]}})
        command = execvp.call_args.args[1]
        self.assertEqual(calls, [("GET", "/v1/machine", None)])
        self.assertEqual(command[4:6], ["--cards", "0"])
        self.assertEqual(command[-1], "first")

    def test_model_check_uses_pinned_cards_unless_overridden(self):
        config = {"model_aliases": {},
                  "container_runtime": {"models": {"first": {"gpu_indices": [1, 3]}}}}
        with patch("config_loader.load", return_value=config), patch.object(cli.os, "execvp") as execvp:
            calls, _, _ = self.run_cli(["model", "check", "first"], {})
            self.assertEqual(calls, [])
            self.assertEqual(execvp.call_args.args[1][4:6], ["--cards", "1,3"])
            calls, _, _ = self.run_cli(["model", "check", "first", "--gpus", "1"], {})
            self.assertEqual(calls, [])
            self.assertEqual(execvp.call_args.args[1][4:6], ["--gpus", "1"])

    def test_stats_day_means_24_hours(self):
        calls, _, _ = self.run_cli(["stats", "--day"], {"*": {"summary": {}}})
        self.assertEqual(calls[0][1], "/v1/metrics?hours=24.0")

    def test_parser_has_the_documented_commands(self):
        parser = cli.build_parser()
        for argv in (["status"], ["top"], ["stats", "--hours", "2"], ["model", "ls"], ["model", "unload", "--force"], ["agent", "ls"], ["config", "reload"], ["restart", "--when-idle"], ["events", "-f"], ["unload"], ["job", "x"]):
            parser.parse_args(argv)


if __name__ == "__main__":
    unittest.main()
