import time
import unittest
from unittest.mock import AsyncMock

import app as broker_module
from app import HTTPException, LeaseRequest, RuntimeMaintenanceRequest, RuntimeMaintenanceRenewal
from batch import BatchManager
import test_broker_direct_runtime as _direct_runtime_tests


class RuntimeMaintenanceTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self):
        broker = _direct_runtime_tests.DirectRuntimeTests().make_broker()
        broker.config.update({
            "runtime_backend": "docker",
            "external_attribution_interval_seconds": 5,
            "container_runtime": {
                "distribution": "native",
                "models": {
                    "qwen3.8-27b": {"container_name": "managed-qwen"},
                    "aux": {"container_name": "managed-aux"},
                },
            },
        })
        broker.db.executescript("""
            CREATE TABLE IF NOT EXISTS runtime_maintenance_reservations(id TEXT PRIMARY KEY,owner TEXT NOT NULL,expires REAL NOT NULL,state TEXT NOT NULL,created REAL NOT NULL,updated REAL NOT NULL);
            CREATE UNIQUE INDEX IF NOT EXISTS active_runtime_maintenance_reservation ON runtime_maintenance_reservations(state) WHERE state='active';
            CREATE TABLE inference_batches(id TEXT PRIMARY KEY,state TEXT NOT NULL);
        """)
        broker.external_snapshot.update({"active_engines": [], "external_memory_bytes": 0, "sampled_monotonic": time.monotonic(), "available": True})
        return broker

    async def grant(self, broker, token="a" * 32):
        return await broker.acquire_runtime_maintenance("watchdog", token, 60)

    async def test_grant_renew_release_and_expiry(self):
        broker = self.make_broker()
        grant = await self.grant(broker)
        self.assertEqual(grant["managed_container_names"], ["managed-aux", "managed-qwen"])
        self.assertEqual(grant["windows_gpu"]["active_engines"], [])
        self.assertIn("sampled_age_seconds", grant["windows_gpu"])
        self.assertTrue(broker.draining)
        with self.assertRaises(HTTPException) as blocked:
            await broker.acquire(LeaseRequest(owner="test", kind="agent", model_name="qwen3.8-27b"))
        self.assertIn("service_draining", str(blocked.exception.detail))
        renewed = await broker.renew_runtime_maintenance("a" * 32, 90)
        self.assertEqual(renewed["managed_container_names"], grant["managed_container_names"])
        self.assertIn("windows_gpu", renewed)
        broker.db.execute("UPDATE runtime_maintenance_reservations SET expires=? WHERE id=?", (time.time() - 1, "a" * 32))
        broker._expire_runtime_maintenance()
        self.assertFalse(broker.draining)
        self.assertEqual(broker.drain_owner, None)

    async def test_renew_survives_desktop_gpu_activity(self):
        broker = self.make_broker()
        await self.grant(broker)
        broker.external_snapshot.update({"active_engines": [{"name": "gnome-shell", "pid": 1, "util": 30.0}], "sampled_monotonic": time.monotonic()})
        renewed = await broker.renew_runtime_maintenance("a" * 32, 90)
        self.assertEqual(renewed["state"], "active")
        self.assertNotIn("windows_gpu", renewed)
        self.assertTrue(broker.draining)

    async def test_rejects_busy_work_and_does_not_take_other_drain(self):
        broker = self.make_broker()
        now = time.time()
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?)", ("lease", "owner", "agent", "qwen3.8-27b", 1, 4096, now + 100, "active", now, now))
        with self.assertRaises(HTTPException):
            await self.grant(broker)
        self.assertFalse(broker.draining)
        broker.db.execute("DELETE FROM leases")
        broker.calls[object()] = {"lease_id": "request"}
        with self.assertRaises(HTTPException):
            await self.grant(broker)
        broker.calls.clear()
        broker.inference_reservations["request"] = {"lease_id": "lease"}
        with self.assertRaises(HTTPException):
            await self.grant(broker)
        broker.inference_reservations.clear()
        broker.agent_tasks["job"] = object()
        with self.assertRaises(HTTPException):
            await self.grant(broker)
        broker.agent_tasks.clear()
        broker.db.execute("INSERT INTO agent_jobs(id,state,created,updated) VALUES(?,?,?,?)", ("job", "queued", now, now))
        with self.assertRaises(HTTPException):
            await self.grant(broker)
        broker.db.execute("DELETE FROM agent_jobs")
        broker.draining = True
        broker.drain_owner = "photo-reservation"
        with self.assertRaises(HTTPException):
            await self.grant(broker)
        self.assertEqual(broker.drain_owner, "photo-reservation")

    async def test_rejects_uncertain_external_gpu_snapshot(self):
        broker = self.make_broker()
        broker.external_snapshot["sampled_monotonic"] = time.monotonic() - 20
        with self.assertRaises(HTTPException):
            await self.grant(broker)
        broker.external_snapshot.update({"sampled_monotonic": time.monotonic(), "external_memory_bytes": 1_073_741_824})
        with self.assertRaises(HTTPException):
            await self.grant(broker)
        broker.external_snapshot.update({"external_memory_bytes": 0, "active_engines": [{"process": "unknown"}]})
        with self.assertRaises(HTTPException):
            await self.grant(broker)

    async def test_release_invalidates_cached_runtime_identity(self):
        broker = self.make_broker()
        broker.model_cache = {}
        broker.model_cache["qwen3.8-27b"] = (time.monotonic(), {"Id": "old", "State": {"Status": "running"}})
        broker.kv_capacity_by_instance["old"] = 99
        broker.backend_snapshots = {"old": {"capacity": {"kv_capacity_tokens": 99}}}
        grant = await self.grant(broker)
        await broker.release_runtime_maintenance(grant["maintenance_id"])
        self.assertFalse(broker.model_ready)
        self.assertIsNone(broker.ready_container_id)
        self.assertFalse(broker.docker_available)
        self.assertEqual(broker.model_cache, {})
        self.assertEqual(broker.kv_capacity_by_instance, {})
        self.assertEqual(broker.backend_snapshots, {})

    async def test_http_routes_are_registered(self):
        routes = {(route.path, method) for route in broker_module.app.routes for method in getattr(route, "methods", ())}
        self.assertIn(("/v1/runtime-maintenance", "POST"), routes)
        self.assertIn(("/v1/runtime-maintenance/{maintenance_id}/renew", "POST"), routes)
        self.assertIn(("/v1/runtime-maintenance/{maintenance_id}", "DELETE"), routes)
        request = RuntimeMaintenanceRequest(owner="watchdog", maintenance_id="a" * 32, ttl_seconds=15)
        renewal = RuntimeMaintenanceRenewal(ttl_seconds=300)
        self.assertEqual(request.maintenance_id, "a" * 32)
        self.assertEqual(renewal.ttl_seconds, 300)
        with self.assertRaises(ValueError):
            RuntimeMaintenanceRequest(owner="watchdog", maintenance_id="A" * 32)
        with self.assertRaises(ValueError):
            RuntimeMaintenanceRenewal(ttl_seconds=301)

    async def test_status_exposes_admission_without_bearer_token(self):
        broker = self.make_broker()
        broker.config["codex_model_names"] = []
        del broker.status
        broker.evaluate_external_pressure = AsyncMock()
        broker.observe_external = AsyncMock(return_value={"available": True, "external_memory_bytes": 0})
        broker.gpu_memory_snapshot = AsyncMock(return_value=None)
        await self.grant(broker)
        status = await broker.status()
        self.assertTrue(status["admission"]["draining"])
        self.assertTrue(status["admission"]["runtime_maintenance"]["active"])
        self.assertEqual(status["managed_container_names"], ["managed-aux", "managed-qwen"])
        self.assertNotIn("maintenance_id", status["admission"]["runtime_maintenance"])

    async def test_blocks_photo_unload_batch_submit_and_batch_retry(self):
        broker = self.make_broker()
        manager = BatchManager(broker, LeaseRequest)
        grant = await self.grant(broker)
        with self.assertRaises(HTTPException):
            await broker.reserve_photo_gpu("photo")
        self.assertEqual((await broker.unload_model())["state"], "busy")
        with self.assertRaises(HTTPException):
            await manager.submit("test", [{"item_id": "x", "prompt": "hello"}])
        self.assertTrue(broker.draining)
        await broker.release_runtime_maintenance(grant["maintenance_id"])
        self.assertFalse(broker.draining)

    async def test_active_batch_database_row_blocks_maintenance(self):
        broker = self.make_broker()
        manager = BatchManager(broker, LeaseRequest)
        now = time.time()
        broker.db.execute("INSERT INTO inference_batches(id,state) VALUES(?,?)", ("batch", "running"))
        with self.assertRaises(HTTPException):
            await self.grant(broker)
        self.assertFalse(broker.draining)
        self.assertEqual(broker._active_batch_ids(), ["batch"])
        manager.tasks.clear()


if __name__ == "__main__":
    unittest.main()
