import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app import HTTPException, LeaseRequest, trusted_client
import test_broker_direct_runtime


class ModelArtifactTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self, image_present, model_dir):
        broker = test_broker_direct_runtime.DirectRuntimeTests().make_broker()
        broker.config["container_runtime"] = {
            "models": {
                "qwen3.8-27b": {
                    "backend": "openai",
                    "image": "sha256:missing",
                    "max_context_tokens": 2048,
                    "max_concurrency": 4,
                    "mounts": [{"type": "bind", "source": model_dir, "target": "/model", "read_only": True}],
                }
            }
        }
        broker.docker = SimpleNamespace(image_exists=AsyncMock(return_value=image_present))
        return broker

    async def test_report_lists_missing_image_and_mount(self):
        broker = self.make_broker(False, "/nonexistent/ninfer-stage/model")
        report = await broker.missing_artifacts("qwen3.8-27b")
        self.assertFalse(report["ready"])
        self.assertFalse(report["image_present"])
        self.assertEqual(report["missing_mounts"], ["/nonexistent/ninfer-stage/model"])

    async def test_report_is_ready_when_everything_exists(self):
        with tempfile.TemporaryDirectory() as directory:
            broker = self.make_broker(True, directory)
            report = await broker.missing_artifacts("qwen3.8-27b")
            self.assertTrue(report["ready"])
            await broker.require_artifacts("qwen3.8-27b")

    async def test_acquire_fails_cleanly_without_creating_a_lease(self):
        broker = self.make_broker(False, "/nonexistent/ninfer-stage/model")
        broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 0, "ready_replicas": 0, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=4"]})
        with self.assertRaises(HTTPException) as raised:
            await broker.acquire(LeaseRequest(owner="Codex", kind="agent", model_name="qwen3.8-27b"))
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(raised.exception.detail["code"], "model_artifacts_missing")
        self.assertEqual(raised.exception.detail["reason"], "image_missing")
        self.assertFalse(raised.exception.detail["retryable"])
        self.assertEqual(broker.db.execute("SELECT COUNT(*) FROM leases").fetchone()[0], 0)
        self.assertEqual(broker.model_state, "error")

    async def test_unknown_image_state_does_not_block_start(self):
        with tempfile.TemporaryDirectory() as directory:
            broker = self.make_broker(True, directory)
            broker.docker = SimpleNamespace(image_exists=AsyncMock(side_effect=RuntimeError("daemon down")))
            report = await broker.missing_artifacts("qwen3.8-27b")
            self.assertIsNone(report["image_present"])
            self.assertTrue(report["ready"])


class TrustedClientTests(unittest.TestCase):
    def test_loopback_and_tailscale_ranges_are_trusted(self):
        for host in ("127.0.0.1", "::1", "localhost", "100.64.0.1", "100.100.100.100", "100.127.255.254", "fd7a:115c:a1e0::1", "::ffff:100.93.53.50"):
            self.assertTrue(trusted_client(host), host)

    def test_configured_lan_networks_are_trusted(self):
        import app
        saved = app.LAN_NETWORKS
        app.LAN_NETWORKS = (app.ipaddress.ip_network("192.168.1.0/24"),)
        try:
            self.assertTrue(trusted_client("192.168.1.5"))
            self.assertTrue(trusted_client("::ffff:192.168.1.20"))
            self.assertFalse(trusted_client("192.168.2.5"))
            self.assertFalse(trusted_client("10.0.0.1"))
        finally:
            app.LAN_NETWORKS = saved

    def test_other_addresses_are_rejected(self):
        import app
        saved = app.LAN_NETWORKS
        app.LAN_NETWORKS = ()
        try:
            for host in ("192.168.1.5", "10.0.0.1", "100.128.0.1", "100.63.255.255", "8.8.8.8", "2001:db8::1", "not-an-address"):
                self.assertFalse(trusted_client(host), host)
        finally:
            app.LAN_NETWORKS = saved


if __name__ == "__main__":
    unittest.main()
