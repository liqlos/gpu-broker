import unittest

from fastapi import HTTPException

from app import Broker, llamacpp_template_body
from reasoning import apply_llamacpp_reasoning
import test_broker_direct_runtime


class LlamaCppBackendTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self):
        broker = test_broker_direct_runtime.DirectRuntimeTests().make_broker()
        broker.config["container_runtime"] = {
            "managed_label": "io.codex.gpu-broker.managed",
            "models": {
                "qwen4-35b-a3b": {
                    "backend": "llamacpp",
                    "container_name": "gpu-broker-llamacpp",
                    "image": "ghcr.io/ggml-org/llama.cpp:server-cuda13",
                    "host_port": 18070,
                    "max_context_tokens": 498073,
                    "max_concurrency": 4,
                    "kv_pool_tokens": 524288,
                    "display_name": "Qwen4-35B-A3B (local)",
                }
            },
        }
        broker.kv_capacity_tokens = Broker.kv_capacity_tokens.__get__(broker)
        broker.config["model_aliases"] = {"local": "qwen4-35b-a3b"}
        broker.config["codex_model_names"] = ["qwen4-35b-a3b"]
        return broker

    def test_limits_use_profile(self):
        broker = self.make_broker()
        self.assertEqual(broker.backend_limits({"name": "qwen4-35b-a3b"}), {"max-model-len": 498073, "max-num-seqs": 4})

    async def test_kv_capacity_is_the_pool_minus_reserve(self):
        broker = self.make_broker()
        self.assertEqual(await broker.kv_capacity_tokens({"name": "qwen4-35b-a3b"}), int(524288 * 0.95))

    async def test_kv_capacity_never_exceeds_context_times_seats(self):
        broker = self.make_broker()
        broker.config["container_runtime"]["models"]["qwen4-35b-a3b"]["kv_pool_tokens"] = 4000000
        self.assertEqual(await broker.kv_capacity_tokens({"name": "qwen4-35b-a3b"}), 498073 * 4)

    def test_alias_resolves_to_the_configured_model(self):
        broker = self.make_broker()
        self.assertEqual(broker.canonical_model("local"), "qwen4-35b-a3b")
        self.assertEqual(broker.canonical_model("qwen4-35b-a3b"), "qwen4-35b-a3b")
        self.assertEqual(broker.canonical_model("other"), "other")
        self.assertIsNone(broker.canonical_model(None))
        self.assertEqual(broker.resolve_agent_model("local"), "qwen4-35b-a3b")
        self.assertEqual(broker.resolve_agent_model(None), "qwen4-35b-a3b")

    def test_model_info_reports_grantable_context(self):
        broker = self.make_broker()
        info = broker.model_public_info("qwen4-35b-a3b")
        self.assertEqual(info["context_length"], int(524288 * 0.95))
        self.assertEqual(info["backend"], "llamacpp")
        self.assertEqual(info["max_concurrency"], 4)

    def test_agent_default_context_and_label(self):
        broker = self.make_broker()
        self.assertEqual(broker.default_agent_context("qwen4-35b-a3b"), 498073 // 4)
        self.assertEqual(broker.default_agent_context("qwen4-35b-a3b", 1000), 1000)
        self.assertEqual(broker.model_label("qwen4-35b-a3b", True), "Qwen4-35B-A3B (local)")

    def test_agent_default_context_follows_measured_pool(self):
        broker = self.make_broker()
        broker.kv_capacity_by_model = {"qwen4-35b-a3b": 1672000}
        self.assertEqual(broker.default_agent_context("qwen4-35b-a3b"), min(498073, 1672000 // 4))
        broker.kv_capacity_by_model["qwen4-35b-a3b"] = 200000
        self.assertEqual(broker.default_agent_context("qwen4-35b-a3b"), 50000)

    def test_reasoning_levels_map_to_qwen4_efforts(self):
        expected = {"off": "off", "low": "low", "medium": "high", "xhigh": "xhigh", "high": "xhigh", "max": "xhigh"}
        for level, effort in expected.items():
            body = apply_llamacpp_reasoning({"thinking_token_budget": 5, "reasoning_budget_tokens": 7, "chat_template_kwargs": {"x": 1, "reasoning_effort": "off"}, "reasoning_effort": "off"}, level)
            if level == "off":
                self.assertNotIn("reasoning_effort", body)
                self.assertEqual(body["chat_template_kwargs"], {"x": 1, "enable_thinking": False})
            else:
                self.assertEqual(body["reasoning_effort"], effort)
                self.assertEqual(body["chat_template_kwargs"], {"x": 1, "reasoning_effort": effort})
            self.assertNotIn("thinking_token_budget", body)
            self.assertNotIn("reasoning_budget_tokens", body)

    def test_off_uses_non_thinking_sampling_unless_client_sets_it(self):
        body = apply_llamacpp_reasoning({}, "off")
        self.assertEqual((body["temperature"], body["top_p"], body["presence_penalty"]), (0.7, 0.8, 1.5))
        body = apply_llamacpp_reasoning({"temperature": 0.2, "top_p": 0.5, "presence_penalty": 0}, "off")
        self.assertEqual((body["temperature"], body["top_p"], body["presence_penalty"]), (0.2, 0.5, 0))
        body = apply_llamacpp_reasoning({}, "medium")
        self.assertNotIn("temperature", body)
        self.assertNotIn("presence_penalty", body)

    def test_reasoning_rejects_bad_template_kwargs(self):
        with self.assertRaises(HTTPException):
            apply_llamacpp_reasoning({"chat_template_kwargs": "x"}, "low")

    def test_template_body_drops_images_and_keeps_tools(self):
        body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:x"}}]}, {"role": "assistant", "content": "ok"}], "tools": [{"type": "function"}], "temperature": 1}
        result = llamacpp_template_body(body)
        self.assertEqual(result["messages"][0]["content"], [{"type": "text", "text": "hi"}])
        self.assertEqual(result["messages"][1], {"role": "assistant", "content": "ok"})
        self.assertEqual(result["tools"], [{"type": "function"}])
        self.assertNotIn("temperature", result)

    def test_agent_report_has_summary_and_patch(self):
        import json, subprocess, tempfile
        from pathlib import Path
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory) / "repo"
            repo.mkdir()
            run = lambda *args: subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
            run("init", "-q")
            run("config", "user.email", "a@b")
            run("config", "user.name", "a")
            (repo / "a.txt").write_text("one\n")
            run("add", "-A")
            run("commit", "-qm", "base")
            (repo / "a.txt").write_text("two\n")
            (repo / "b.txt").write_text("new\n")
            broker.config["agent_report_root"] = str(Path(directory) / "reports")
            broker.agent_job = lambda agent_id: {"id": agent_id, "state": "failed", "error": "boom", "progress": "x", "result": "last words\n\nFinal test: failed - t"}
            broker.write_agent_report("agent1", repo, str(repo), "br")
            report = json.loads((Path(directory) / "reports" / "agent1.json").read_text())
            self.assertEqual(report["error"], "boom")
            self.assertEqual(report["last_message"], "last words")
            self.assertTrue(report["tests"].startswith("Final test: failed"))
            self.assertIn("a.txt", report["diff_stat"])
            self.assertIn("b.txt", report["diff_stat"])
            self.assertIn("two", Path(report["patch"]).read_text())


if __name__ == "__main__":
    unittest.main()
