import asyncio
import sqlite3
import time
import unittest
from unittest.mock import AsyncMock

from app import Broker, HTTPException, LeaseRequest


class IdentifiedLeaseRequestTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self):
        broker = Broker.__new__(Broker)
        broker.config = {"external_reserve_fraction": 0.3, "managed_models": ["qwen3.8-27b"], "codex_model_names": ["qwen3.8-27b"], "max_agent_leases": 64, "external_monitor_interval_seconds": 1, "public_url": "http://127.0.0.1:8096", "container_runtime": {"models": {"qwen3.8-27b": {"vram_claim_bytes": 0}}}}
        broker.db = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        broker.db.row_factory = sqlite3.Row
        broker.db.executescript("""
            CREATE TABLE leases(id TEXT PRIMARY KEY,owner TEXT,kind TEXT,model_name TEXT,requested_agents INTEGER,context_length INTEGER,expires REAL,state TEXT,created REAL,updated REAL,context_mode TEXT NOT NULL DEFAULT 'fixed',context_grant INTEGER,grant_page_tokens INTEGER);
            CREATE TABLE events(id INTEGER PRIMARY KEY AUTOINCREMENT,lease_id TEXT,event TEXT,payload TEXT,created REAL);
            CREATE TABLE agent_jobs(id TEXT PRIMARY KEY,owner TEXT,workspace TEXT,lease_id TEXT,pid INTEGER,state TEXT,progress TEXT,result TEXT,error TEXT,worktree_path TEXT,branch TEXT,created REAL,updated REAL,idempotency_key TEXT,request_hash TEXT,context_length INTEGER,task_summary TEXT,context_mode TEXT NOT NULL DEFAULT 'fixed',request TEXT);
            CREATE TABLE photo_gpu_reservations(id TEXT PRIMARY KEY,owner TEXT NOT NULL,expires REAL NOT NULL,state TEXT NOT NULL,created REAL NOT NULL,updated REAL NOT NULL);
            CREATE UNIQUE INDEX active_photo_gpu_reservation ON photo_gpu_reservations(state) WHERE state IN ('starting','active');
            CREATE TABLE runtime_maintenance_reservations(id TEXT PRIMARY KEY,owner TEXT NOT NULL,expires REAL NOT NULL,state TEXT NOT NULL,created REAL NOT NULL,updated REAL NOT NULL);
            CREATE UNIQUE INDEX active_runtime_maintenance_reservation ON runtime_maintenance_reservations(state) WHERE state='active';
        """)
        broker.lock = asyncio.Lock()
        broker.model_start_lock = asyncio.Lock()
        broker.calls = {}
        broker.inference_reservations = {}
        broker.model_state = "ready"
        broker.model_ready = True
        broker.draining = False
        broker.drain_owner = None
        broker.last_model_activity = time.monotonic()
        broker.max_agent_leases = 64
        broker.timeout = 10
        broker.external_pressure_active = False
        broker.external_pressure_leases = set()
        broker.pressure_sampled_monotonic = time.monotonic()
        broker.pressure_telemetry_available = True
        broker.budget_revision = 0
        broker.capacity_changed = asyncio.Event()
        broker.uses_docker = lambda: True
        broker.observe_external = AsyncMock(return_value={"available": True, "external_memory_bytes": 0})
        broker.evaluate_external_pressure = AsyncMock()
        broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=4"]})
        broker.measure_capacity = AsyncMock(return_value={"capacity_estimate": [{"external_reserve_satisfied": True}], "windows_gpu": {"available": True}})
        broker.set_replicas = AsyncMock()
        broker.wait_model = AsyncMock()
        broker.check_model_capacity = lambda *args: None
        return broker

    def spec(self, request_id, owner="RAG request 1", model_name="qwen3.8-27b"):
        return LeaseRequest(owner=owner, kind="agent", model_name=model_name, request_id=request_id, context_length=2048)

    async def test_cancel_before_lease_insert_leaves_tombstone_and_blocks_late_admission(self):
        broker = self.make_broker()
        request_id = "a" * 32
        spec = self.spec(request_id)
        entered = asyncio.Event()
        proceed = asyncio.Event()

        async def observe_external():
            entered.set()
            await proceed.wait()
            return {"available": True, "external_memory_bytes": 0}

        broker.observe_external = observe_external
        acquisition = asyncio.create_task(broker.acquire(spec))
        await asyncio.wait_for(entered.wait(), 5)
        statements = []
        broker.db.set_trace_callback(statements.append)
        result = await broker.cancel_lease_request(request_id, spec)
        broker.db.set_trace_callback(None)
        self.assertEqual(result, {"request_id": request_id, "lease_id": request_id, "owner": spec.owner, "state": "cancelled", "acknowledged": True})
        upper = [statement.strip().upper() for statement in statements]
        begin_index = upper.index("BEGIN IMMEDIATE")
        lease_index = next(index for index, statement in enumerate(upper) if statement.startswith("INSERT INTO LEASES"))
        event_index = next(index for index, statement in enumerate(upper) if statement.startswith("INSERT INTO EVENTS"))
        commit_index = upper.index("COMMIT")
        self.assertLess(begin_index, lease_index)
        self.assertLess(lease_index, event_index)
        self.assertLess(event_index, commit_index)
        self.assertEqual(upper.count("BEGIN IMMEDIATE"), 1)
        self.assertEqual(upper.count("COMMIT"), 1)
        proceed.set()
        with self.assertRaises(HTTPException) as caught:
            await acquisition
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(caught.exception.detail["code"], "lease_request_id_already_used")
        self.assertEqual(broker.lease(request_id)["state"], "cancelled")
        self.assertEqual(broker.active_leases(), [])

    async def test_preinsert_cancel_write_failure_rolls_back_tombstone_and_event(self):
        broker = self.make_broker()
        request_id = "8" * 32
        spec = self.spec(request_id)
        original_event = broker.event

        def insert_then_fail(lease_id, name, **payload):
            original_event(lease_id, name, **payload)
            raise RuntimeError("injected event failure")

        budget_revision = broker.budget_revision
        broker.event = insert_then_fail
        with self.assertRaisesRegex(RuntimeError, "injected event failure"):
            await broker.cancel_lease_request(request_id, spec)
        self.assertIsNone(broker.db.execute("SELECT id FROM leases WHERE id=?", (request_id,)).fetchone())
        self.assertEqual(broker.db.execute("SELECT COUNT(*) FROM events WHERE lease_id=?", (request_id,)).fetchone()[0], 0)
        self.assertEqual(broker.budget_revision, budget_revision)
        broker.event = original_event
        acquired = await broker.acquire(spec)
        self.assertEqual(acquired["lease_id"], request_id)

    async def test_starting_cancel_write_failure_rolls_back_state_and_event(self):
        broker = self.make_broker()
        request_id = "7" * 32
        spec = self.spec(request_id)
        now = time.time()
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated,context_mode) VALUES(?,?,?,?,?,?,?,?,?,?,?)", (request_id, spec.owner, spec.kind, spec.model_name, spec.requested_agents, spec.context_length, now + spec.ttl_seconds, "starting", now, now, spec.context_mode))
        broker.event(request_id, "LEASE_REQUESTED", owner=spec.owner, kind=spec.kind, model=spec.model_name)
        before = broker.db.execute("SELECT state,updated FROM leases WHERE id=?", (request_id,)).fetchone()
        event_count = broker.db.execute("SELECT COUNT(*) FROM events WHERE lease_id=?", (request_id,)).fetchone()[0]
        budget_revision = broker.budget_revision
        original_event = broker.event

        def insert_then_fail(lease_id, name, **payload):
            original_event(lease_id, name, **payload)
            raise RuntimeError("injected event failure")

        broker.event = insert_then_fail
        with self.assertRaisesRegex(RuntimeError, "injected event failure"):
            await broker.cancel_lease_request(request_id, spec)
        after = broker.db.execute("SELECT state,updated FROM leases WHERE id=?", (request_id,)).fetchone()
        self.assertEqual(tuple(after), tuple(before))
        self.assertEqual(broker.db.execute("SELECT COUNT(*) FROM events WHERE lease_id=?", (request_id,)).fetchone()[0], event_count)
        self.assertEqual(broker.budget_revision, budget_revision)
        broker.event = original_event
        statements = []
        broker.db.set_trace_callback(statements.append)
        result = await broker.cancel_lease_request(request_id, spec)
        broker.db.set_trace_callback(None)
        self.assertEqual(result["state"], "cancelled")
        upper = [statement.strip().upper() for statement in statements]
        begin_index = upper.index("BEGIN IMMEDIATE")
        update_index = next(index for index, statement in enumerate(upper) if statement.startswith("UPDATE LEASES SET STATE="))
        event_index = next(index for index, statement in enumerate(upper) if statement.startswith("INSERT INTO EVENTS"))
        commit_index = upper.index("COMMIT")
        self.assertLess(begin_index, update_index)
        self.assertLess(update_index, event_index)
        self.assertLess(event_index, commit_index)
        self.assertEqual(upper.count("COMMIT"), 1)
        self.assertEqual(upper.count("BEGIN IMMEDIATE"), 1)
        self.assertEqual(broker.lease(request_id)["state"], "cancelled")

    async def test_cancel_during_model_start_prevents_late_grant_and_skips_loader_cleanup(self):
        broker = self.make_broker()
        request_id = "b" * 32
        spec = self.spec(request_id)
        model = {"name": "qwen3.8-27b", "replicas": 0, "ready_replicas": 0, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=4"]}
        ready = {**model, "replicas": 1, "ready_replicas": 1}
        broker.model = AsyncMock(side_effect=[model, model, ready])
        entered = asyncio.Event()
        proceed = asyncio.Event()

        async def set_replicas(*args):
            entered.set()
            await proceed.wait()

        broker.set_replicas.side_effect = set_replicas
        acquisition = asyncio.create_task(broker.acquire(spec))
        await asyncio.wait_for(entered.wait(), 5)
        result = await broker.cancel_lease_request(request_id, spec)
        self.assertEqual(result["state"], "cancelled")
        proceed.set()
        with self.assertRaises(HTTPException) as caught:
            await acquisition
        self.assertEqual(caught.exception.detail["code"], "lease_expired_during_start")
        self.assertEqual(broker.lease(request_id)["state"], "cancelled")
        self.assertEqual(broker.set_replicas.await_count, 1)
        self.assertEqual(broker.active_leases(), [])

    async def test_cancelled_loader_does_not_overwrite_photo_drain_state(self):
        broker = self.make_broker()
        request_id = "9" * 32
        spec = self.spec(request_id)
        model = {"name": "qwen3.8-27b", "replicas": 0, "ready_replicas": 0, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=4"]}
        ready = {**model, "replicas": 1, "ready_replicas": 1}
        broker.model = AsyncMock(side_effect=[model, model, ready])
        entered = asyncio.Event()
        proceed = asyncio.Event()
        unload_entered = asyncio.Event()

        async def set_replicas(*args):
            entered.set()
            await proceed.wait()

        async def unload_for_photo():
            unload_entered.set()
            async with broker.model_start_lock:
                return {"unloaded": True}

        broker.set_replicas.side_effect = set_replicas
        broker._unload_model_for_photo = unload_for_photo
        acquisition = asyncio.create_task(broker.acquire(spec))
        await asyncio.wait_for(entered.wait(), 5)
        result = await broker.cancel_lease_request(request_id, spec)
        self.assertEqual(result["state"], "cancelled")
        photo = asyncio.create_task(broker.reserve_photo_gpu("visual-reader", 30, "1" * 32))
        await asyncio.wait_for(unload_entered.wait(), 5)
        self.assertTrue(broker.draining)
        self.assertEqual(broker.model_state, "draining")
        proceed.set()
        with self.assertRaises(HTTPException) as caught:
            await asyncio.wait_for(acquisition, 5)
        self.assertEqual(caught.exception.detail["code"], "lease_expired_during_start")
        self.assertEqual(broker.model_state, "draining")
        reservation = await asyncio.wait_for(photo, 5)
        self.assertEqual(reservation["state"], "active")
        self.assertEqual(broker.model_state, "draining")
        self.assertTrue(broker.draining)

    async def test_cancel_after_grant_releases_only_identified_lease(self):
        broker = self.make_broker()
        request_id = "c" * 32
        spec = self.spec(request_id)
        acquired = await broker.acquire(spec)
        self.assertEqual(acquired["lease_id"], request_id)
        result = await broker.cancel_lease_request(request_id, spec)
        self.assertEqual(result["state"], "released")
        self.assertTrue(result["acknowledged"])
        self.assertEqual(broker.lease(request_id)["state"], "released")
        repeated = await broker.cancel_lease_request(request_id, spec)
        self.assertEqual(repeated["state"], "released")

    async def test_identity_and_path_must_match_and_duplicate_ids_cannot_be_reused(self):
        broker = self.make_broker()
        request_id = "d" * 32
        spec = self.spec(request_id)
        await broker.cancel_lease_request(request_id, spec)
        with self.assertRaises(HTTPException) as wrong_owner:
            await broker.cancel_lease_request(request_id, self.spec(request_id, owner="Other"))
        self.assertEqual(wrong_owner.exception.status_code, 409)
        with self.assertRaises(HTTPException) as wrong_model:
            await broker.cancel_lease_request(request_id, self.spec(request_id, model_name="other-model"))
        self.assertEqual(wrong_model.exception.status_code, 409)
        with self.assertRaises(HTTPException) as wrong_kind:
            await broker.cancel_lease_request(request_id, LeaseRequest(owner=spec.owner, kind="video", model_name=spec.model_name, request_id=request_id))
        self.assertEqual(wrong_kind.exception.status_code, 409)
        with self.assertRaises(HTTPException) as wrong_path:
            await broker.cancel_lease_request("e" * 32, spec)
        self.assertEqual(wrong_path.exception.status_code, 422)
        with self.assertRaises(HTTPException) as duplicate:
            await broker.acquire(spec)
        self.assertEqual(duplicate.exception.status_code, 409)
        self.assertEqual(duplicate.exception.detail["code"], "lease_request_id_already_used")
        replay = await broker.cancel_lease_request(request_id, spec)
        self.assertEqual(replay["state"], "cancelled")

    async def test_active_cancellation_rejects_inflight_request(self):
        broker = self.make_broker()
        request_id = "f" * 32
        spec = self.spec(request_id)
        await broker.acquire(spec)
        broker.calls["call-1"] = {"lease_id": request_id}
        with self.assertRaises(HTTPException) as caught:
            await broker.cancel_lease_request(request_id, spec)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(broker.lease(request_id)["state"], "active")
        broker.calls.clear()

    async def test_legacy_acquire_without_request_id_keeps_server_generated_id(self):
        broker = self.make_broker()
        lease = await broker.acquire(LeaseRequest(owner="Legacy", kind="agent", model_name="qwen3.8-27b", context_length=2048))
        self.assertEqual(len(lease["lease_id"]), 32)
        self.assertNotEqual(lease["lease_id"], "0" * 32)
        self.assertEqual(broker.lease(lease["lease_id"])["state"], "active")


if __name__ == "__main__":
    unittest.main()
