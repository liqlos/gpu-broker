import asyncio
import contextlib
import httpx
import json
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

import app as broker_module
import metrics
from app import Broker, HTTPException, LeaseRequest, gpu_memory_budget


GIB = 1024 ** 3


class TokenResponse:
    def __init__(self, count):
        self.count = count

    def raise_for_status(self):
        return None

    def json(self):
        return {"count": self.count}


class TokenClient:
    def __init__(self, count):
        self.count = count

    async def post(self, *args, **kwargs):
        return TokenResponse(self.count)


class StreamResponse:
    def __init__(self, status_code, chunks, headers=None):
        self.status_code = status_code
        self._chunks = list(chunks)
        self.headers = headers or {}

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self):
        pass

    async def aread(self):
        return b"".join(self._chunks)


class StreamClient:
    def __init__(self, token_count, stream_response):
        self._token_count = token_count
        self._stream_response = stream_response

    async def post(self, *args, **kwargs):
        return TokenResponse(self._token_count)

    def build_request(self, *args, **kwargs):
        return "request"

    async def send(self, *args, **kwargs):
        return self._stream_response


class DirectRuntimeTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self):
        broker = Broker.__new__(Broker)
        broker.config = {"external_reserve_fraction": 0.3, "managed_models": ["qwen3.8-27b"], "codex_model_names": ["qwen3.8-27b"], "max_agent_leases": 64, "post_start_settle_seconds": 0, "agent_max_queue_wait_seconds": 60, "agent_queue_retry_seconds": 0.1, "agent_worktree_root": "/tmp/codex-agent-tests", "system_disk_min_free_bytes": 0, "agent_dirty_worktrees_max": 0, "agent_dirty_worktrees_max_bytes": 0, "allowed_workspace_roots": [], "default_inference_output_tokens": 30, "public_url": "http://127.0.0.1:8096", "interactive_reserved_seats": 0, "inference_capacity_wait_seconds": 0, "agent_runner": "opencode", "opencode_executable": "/bin/echo"}
        broker.db = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        broker.db.row_factory = sqlite3.Row
        broker.db.executescript("""
            CREATE TABLE leases(id TEXT PRIMARY KEY,owner TEXT,kind TEXT,model_name TEXT,requested_agents INTEGER,context_length INTEGER,expires REAL,state TEXT,created REAL,updated REAL,context_mode TEXT NOT NULL DEFAULT 'fixed',context_grant INTEGER,grant_page_tokens INTEGER);
            CREATE TABLE events(id INTEGER PRIMARY KEY AUTOINCREMENT,lease_id TEXT,event TEXT,payload TEXT,created REAL);
            CREATE TABLE agent_jobs(id TEXT PRIMARY KEY,owner TEXT,workspace TEXT,lease_id TEXT,pid INTEGER,state TEXT,progress TEXT,result TEXT,error TEXT,worktree_path TEXT,branch TEXT,created REAL,updated REAL,idempotency_key TEXT,request_hash TEXT,context_length INTEGER,task_summary TEXT,context_mode TEXT NOT NULL DEFAULT 'fixed',unit TEXT,spec TEXT,request TEXT);
            CREATE TABLE photo_gpu_reservations(id TEXT PRIMARY KEY,owner TEXT NOT NULL,expires REAL NOT NULL,state TEXT NOT NULL,created REAL NOT NULL,updated REAL NOT NULL);
            CREATE UNIQUE INDEX active_photo_gpu_reservation ON photo_gpu_reservations(state) WHERE state IN ('starting','active');
            CREATE TABLE runtime_maintenance_reservations(id TEXT PRIMARY KEY,owner TEXT NOT NULL,expires REAL NOT NULL,state TEXT NOT NULL,created REAL NOT NULL,updated REAL NOT NULL);
            CREATE UNIQUE INDEX active_runtime_maintenance_reservation ON runtime_maintenance_reservations(state) WHERE state='active';
            CREATE TABLE seat_windows(seat TEXT PRIMARY KEY,model_name TEXT,lease_id TEXT,state TEXT NOT NULL,updated REAL NOT NULL);
        """)
        broker.lock = asyncio.Lock()
        broker.model_start_lock = asyncio.Lock()
        broker.calls = {}
        broker.inference_reservations = {}
        broker.speed = metrics.SpeedMeter()
        broker.agent_tasks = {}
        broker.cloud_tasks = {}
        broker.agent_processes = {}
        broker.agent_leases = {}
        broker.kv_capacity_by_instance = {}
        broker.external_snapshot = {"available": True, "external_memory_bytes": 0, "sampled_monotonic": time.monotonic()}
        broker.external_lock = threading.Lock()
        broker.external_sample_revision = 0
        broker.external_pressure_active = False
        broker.external_pressure_leases = set()
        broker.budget_revision = 0
        broker.capacity_changed = asyncio.Event()
        broker.model_state = "ready"
        broker.model_ready = True
        broker.draining = False
        broker.drain_owner = None
        broker.last_model_activity = time.monotonic()
        broker.max_agent_leases = 64
        broker.timeout = 10
        broker.runtime_gpu_baseline = {}
        broker.docker_available = True
        broker.runtime_error = None
        broker.client = TokenClient(60)
        broker.uses_docker = lambda: True
        broker.observe_external = AsyncMock(return_value={"available": True, "external_memory_bytes": 0})
        broker.evaluate_external_pressure = AsyncMock()
        broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=4"]})
        broker.status = AsyncMock(return_value={"capacity_estimate": [{"external_reserve_satisfied": True}], "windows_gpu": {"available": True}})
        broker.measure_capacity = AsyncMock(return_value={"capacity_estimate": [{"external_reserve_satisfied": True}], "windows_gpu": {"available": True}})
        broker.route = AsyncMock(return_value={"base_url": "http://127.0.0.1:8000"})
        broker.kv_capacity_tokens = AsyncMock(return_value=100)
        return broker

    def add_lease(self, broker, lease_id="lease-1", context_length=128):
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?)", (lease_id, "Codex", "agent", "qwen3.8-27b", 1, context_length, 9999999999, "active", 1, 1))

    def test_external_vram_examples_use_one_shared_formula(self):
        total = 24 * GIB
        cases = ((0, 24 * GIB), (1, 227 * GIB // 10), (2, 214 * GIB // 10), (8, 136 * GIB // 10))
        for external_gib, target_bytes in cases:
            result = gpu_memory_budget(total, external_gib * GIB, external_gib * GIB)
            self.assertEqual(result["target_llm_bytes"], target_bytes)
            self.assertEqual(result["available_llm_bytes"], target_bytes)

    def test_unknown_external_telemetry_is_not_zero(self):
        self.assertFalse(gpu_memory_budget(24 * GIB, 0, None)["known"])
        self.assertIsNone(gpu_memory_budget(24 * GIB, 0, None)["target_llm_bytes"])

    def test_external_release_updates_budget_without_a_stale_peak(self):
        broker = self.make_broker()
        broker.record_external_sample({"available": True, "external_memory_bytes": 8 * GIB})
        first_revision = broker.budget_revision
        broker.record_external_sample({"available": True, "external_memory_bytes": 0})
        self.assertGreater(broker.budget_revision, first_revision)
        self.assertEqual(broker.external_snapshot["external_memory_bytes"], 0)
        self.assertNotIn("rolling_peak_external_memory_bytes", broker.external_snapshot)

    async def test_cpu_idle_agents_do_not_consume_inference_sequence_slots(self):
        broker = self.make_broker()
        requests = [LeaseRequest(owner=f"Codex {index}", kind="agent", model_name="qwen3.8-27b", context_length=2048) for index in range(7)]
        leases = await asyncio.gather(*(broker.acquire(request) for request in requests))
        self.assertEqual(len(leases), 7)
        self.assertEqual(len(broker.active_leases("agent")), 7)
        self.assertEqual(broker.inference_reservations, {})
        self.assertEqual(broker.backend_limits(await broker.model("qwen3.8-27b"))["max-num-seqs"], 4)

    async def test_warm_lease_uses_recent_pressure_without_status_probe(self):
        broker = self.make_broker()
        broker.pressure_sampled_monotonic = time.monotonic()
        broker.pressure_telemetry_available = True
        lease = await broker.acquire(LeaseRequest(owner="Codex", kind="agent", model_name="qwen3.8-27b", context_length=2048))
        self.assertEqual(lease["state"], "active")
        broker.measure_capacity.assert_not_awaited()
        broker.evaluate_external_pressure.assert_not_awaited()

    async def test_concurrent_requests_atomically_reserve_measured_kv_tokens(self):
        broker = self.make_broker()
        broker.client = TokenClient(60)
        self.add_lease(broker)
        body = {"messages": [{"role": "user", "content": "small"}], "max_tokens": 30}
        outcomes = await asyncio.gather(*(broker.reserve_inference("lease-1", dict(body), "chat/completions") for _ in range(2)), return_exceptions=True)
        accepted = [item for item in outcomes if not isinstance(item, BaseException)]
        rejected = [item for item in outcomes if isinstance(item, HTTPException)]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0].detail["code"], "inference_capacity_exceeded")
        self.assertEqual(rejected[0].detail["limiting_factor"], "measured_kv_capacity")
        call_id = accepted[0][0]
        broker.release_inference_reservation(call_id)
        self.assertEqual(broker.inference_reservations, {})

    async def test_max_sequences_limits_requests_not_agents(self):
        broker = self.make_broker()
        broker.client = TokenClient(10)
        for index in range(5):
            self.add_lease(broker, f"lease-{index}")
        results = await asyncio.gather(*(broker.reserve_inference(f"lease-{index}", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1}, "chat/completions") for index in range(5)), return_exceptions=True)
        accepted = [item for item in results if not isinstance(item, BaseException)]
        rejected = [item for item in results if isinstance(item, HTTPException)]
        self.assertEqual(len(accepted), 4)
        self.assertEqual(rejected[0].detail["limiting_factor"], "max_num_seqs")

    async def test_coding_agent_output_limit_reaches_proxy_request(self):
        broker = self.make_broker()
        self.add_lease(broker, context_length=65536)
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "vllm"}}}
        broker.agent_output_limits = {"lease-1": 32768}
        broker.agent_reasoning_levels = {"lease-1": "xhigh"}
        broker.reserve_inference = AsyncMock(side_effect=HTTPException(418, "captured"))
        body = {"messages": [{"role": "user", "content": "write code"}]}
        with self.assertRaises(HTTPException):
            await broker.proxy("lease-1", body, None)
        self.assertEqual(body["max_tokens"], 32768)
        self.assertEqual(body["thinking_token_budget"], 12288)

    async def test_agent_temperature_overrides_client_value(self):
        broker = self.make_broker()
        self.add_lease(broker, context_length=65536)
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "vllm"}}}
        broker.agent_temperatures = {"lease-1": 0.2}
        broker.reserve_inference = AsyncMock(side_effect=HTTPException(418, "captured"))
        body = {"messages": [{"role": "user", "content": "write code"}], "temperature": 0.55}
        with self.assertRaises(HTTPException):
            await broker.proxy("lease-1", body, None)
        self.assertEqual(body["temperature"], 0.2)
        other = {"messages": [{"role": "user", "content": "write code"}], "temperature": 0.55}
        broker.agent_temperatures = {}
        with self.assertRaises(HTTPException):
            await broker.proxy("lease-1", other, None)
        self.assertEqual(other["temperature"], 0.55)

    async def test_inference_uses_fresh_pressure_sample(self):
        broker = self.make_broker()
        broker.pressure_sampled_monotonic = time.monotonic()
        broker.pressure_telemetry_available = True
        await broker.ensure_recent_pressure()
        broker.evaluate_external_pressure.assert_not_awaited()
        broker.pressure_sampled_monotonic = time.monotonic() - 10
        await broker.ensure_recent_pressure()
        broker.evaluate_external_pressure.assert_awaited_once()

    async def test_concurrent_inference_shares_pressure_refresh(self):
        broker = self.make_broker()
        broker.pressure_sampled_monotonic = 0
        broker.pressure_telemetry_available = True
        calls = 0

        async def refresh():
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.01)
            broker.pressure_sampled_monotonic = time.monotonic()

        broker.evaluate_external_pressure = refresh
        await asyncio.gather(*(broker.ensure_recent_pressure() for _ in range(8)))
        self.assertEqual(calls, 1)

    async def test_auto_coding_output_shrinks_with_longer_history(self):
        broker = self.make_broker()
        self.add_lease(broker, context_length=65536)
        broker.client = TokenClient(34901)
        broker.model = AsyncMock(return_value={"name": "qwen3.8-27b", "backend_parameters": ["--max-model-len=65536", "--max-num-seqs=4"]})
        broker.kv_capacity_tokens = AsyncMock(return_value=100000)
        body = {"messages": [{"role": "user", "content": "long history"}], "max_tokens": 32768, "thinking_token_budget": 12288}
        reservation_id, input_tokens, output_tokens, reserved_tokens = await broker.reserve_inference("lease-1", body, "chat/completions", auto_output=True)
        self.assertEqual((input_tokens, output_tokens, reserved_tokens), (34901, 30635, 43093))
        self.assertEqual(body["max_tokens"], 30635)
        broker.release_inference_reservation(reservation_id)

    async def test_reservation_release_increments_revision_and_wakes_waiter(self):
        broker = self.make_broker()
        broker.inference_reservations["call"] = {"lease_id": "lease-1", "reserved_tokens": 7, "choices": 1}
        revision = broker.budget_revision
        waiter = broker.capacity_changed
        broker.release_inference_reservation("call")
        self.assertGreater(broker.budget_revision, revision)
        self.assertTrue(waiter.is_set())

    async def test_submit_is_idempotent_and_rejects_key_reuse_for_other_input(self):
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            subprocess_result = __import__("subprocess").run(["git", "init", str(root)], capture_output=True, text=True)
            self.assertEqual(subprocess_result.returncode, 0)
            broker.config["allowed_workspace_roots"] = [str(root)]
            broker.config["agent_worktree_root"] = str(Path(directory) / "worktrees")
            broker.run_agent = AsyncMock()
            first = await broker.start_agent("Codex", "inspect this", str(root), 2048, idempotency_key="attempt-1")
            second = await broker.start_agent("Codex", "inspect this", str(root), 2048, idempotency_key="attempt-1")
            self.assertEqual(first["job_id"], second["job_id"])
            self.assertTrue(second["deduplicated"])
            self.assertEqual(broker.db.execute("SELECT COUNT(*) FROM agent_jobs").fetchone()[0], 1)
            with self.assertRaises(HTTPException) as caught:
                await broker.start_agent("Codex", "different input", str(root), 2048, idempotency_key="attempt-1")
            self.assertEqual(caught.exception.detail["code"], "idempotency_key_reused")
            for task in broker.agent_tasks.values():
                task.cancel()
            await asyncio.gather(*broker.agent_tasks.values(), return_exceptions=True)

    async def test_growing_agents_default_to_the_growth_ceiling(self):
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            self.assertEqual(__import__("subprocess").run(["git", "init", str(root)], capture_output=True, text=True).returncode, 0)
            broker.config.update({"allowed_workspace_roots": [str(root)], "agent_worktree_root": str(Path(directory) / "worktrees"), "context_ledger": True, "context_growth": True, "agent_runner": "pi", "agent_default_context_tokens": 215040})
            broker.backend_limits = lambda model: {"max-model-len": 524288, "max-num-seqs": 32}
            broker.run_agent = AsyncMock()
            await broker.start_agent("Codex", "inspect this", str(root))
            self.assertEqual(broker.run_agent.call_args.args[4], 409600)
            await asyncio.gather(*broker.agent_tasks.values(), return_exceptions=True)

    async def test_disabled_agent_runner_returns_503(self):
        broker = self.make_broker()
        broker.config["agent_runner"] = "none"
        with self.assertRaises(HTTPException) as caught:
            await broker.start_agent("Codex", "task", "/tmp")
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(caught.exception.detail["code"], "agent_runner_unavailable")

    async def test_base_ref_pins_the_agent_start_commit(self):
        broker = self.make_broker()
        run = __import__("subprocess").run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            git = ["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t"]
            run(["git", "init", "-q", str(root)], check=True)
            (root / "old.py").write_text("a = 1\n")
            run([*git, "add", "."], check=True)
            run([*git, "commit", "-qm", "base"], check=True)
            base = run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
            (root / "old.py").unlink()
            (root / "new.py").write_text("b = 2\n")
            run([*git, "add", "-A"], check=True)
            run([*git, "commit", "-qm", "next"], check=True)
            broker.config["allowed_workspace_roots"] = [str(root)]
            broker.config["agent_worktree_root"] = str(Path(directory) / "worktrees")
            broker.run_agent = AsyncMock()
            with self.assertRaises(HTTPException) as caught:
                await broker.start_agent("Codex", "task", str(root), 2048, base_ref="no-such-ref")
            self.assertEqual(caught.exception.detail["code"], "invalid_base_ref")
            await broker.start_agent("Codex", "task", str(root), 2048, files=["old.py"], base_ref=base[:10])
            await asyncio.gather(*broker.agent_tasks.values(), return_exceptions=True)
            self.assertEqual(broker.run_agent.call_args.kwargs["base_ref"], base)
            self.assertEqual(broker.run_agent.call_args.args[5], ["old.py"])
            worktree = Path(directory) / "wt"
            await broker.create_agent_worktree("a", str(root), worktree, "b", base)
            self.assertTrue((worktree / "old.py").exists())
            self.assertFalse((worktree / "new.py").exists())

    async def test_video_lease_gets_explicit_unsupported_response(self):
        broker = self.make_broker()
        with self.assertRaises(HTTPException) as caught:
            await broker.acquire(LeaseRequest(owner="old Studio", kind="video"))
        self.assertEqual(caught.exception.status_code, 501)
        self.assertEqual(caught.exception.detail["code"], "unsupported_operation")

    async def test_photo_reservation_refuses_foreign_lease_without_unloading_it(self):
        broker = self.make_broker()
        self.add_lease(broker)
        broker._unload_model_for_photo = AsyncMock()
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("photo tool", 900)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(caught.exception.detail["code"], "gpu_admission_busy")
        self.assertEqual(broker.lease("lease-1")["state"], "active")
        self.assertFalse(broker.draining)
        broker._unload_model_for_photo.assert_not_awaited()

    async def test_photo_reservation_blocks_concurrent_agent_admission(self):
        broker = self.make_broker()
        entered = asyncio.Event()
        finish_unload = asyncio.Event()

        async def unload():
            entered.set()
            await finish_unload.wait()
            return {"unloaded": True}

        broker._unload_model_for_photo = unload
        reserve_task = asyncio.create_task(broker.reserve_photo_gpu("photo tool", 900))
        await entered.wait()
        with self.assertRaises(HTTPException) as caught:
            await broker.acquire(LeaseRequest(owner="Codex", kind="agent", model_name="qwen3.8-27b", context_length=2048))
        self.assertEqual(caught.exception.detail["code"], "service_draining")
        finish_unload.set()
        reservation = await reserve_task
        await broker.release_photo_gpu(reservation["reservation_id"])
        self.assertFalse(broker.draining)

    async def test_photo_reservation_survives_regular_unload_and_releases_admission(self):
        broker = self.make_broker()
        broker._unload_model_for_photo = AsyncMock(return_value={"unloaded": True})
        reservation = await broker.reserve_photo_gpu("photo tool", 900)
        result = await broker.unload_model(False, 0)
        self.assertFalse(result["unloaded"])
        self.assertTrue(broker.draining)
        renewed = await broker.renew_photo_gpu(reservation["reservation_id"], 1200)
        self.assertGreater(renewed["expires_at"], reservation["expires_at"])
        released = await broker.release_photo_gpu(reservation["reservation_id"])
        self.assertEqual(released["state"], "released")
        self.assertFalse(broker.draining)

    async def test_photo_reservation_expiry_reopens_admission(self):
        broker = self.make_broker()
        broker._unload_model_for_photo = AsyncMock(return_value={"unloaded": True})
        reservation = await broker.reserve_photo_gpu("photo tool", 900)
        broker.db.execute("UPDATE photo_gpu_reservations SET expires=? WHERE id=?", (time.time() - 1, reservation["reservation_id"]))
        broker._expire_photo_reservation()
        self.assertEqual(broker.db.execute("SELECT state FROM photo_gpu_reservations WHERE id=?", (reservation["reservation_id"],)).fetchone()["state"], "expired")
        self.assertFalse(broker.draining)
        self.assertIsNone(broker.drain_owner)

    async def test_photo_reservation_waits_for_ram_while_holding_admission(self):
        broker = self.make_broker()
        broker._unload_model_for_photo = AsyncMock(return_value={"unloaded": True})
        broker.photo_ram_poll_seconds = 0.01
        free = {"gb": 10.0}
        broker._mem_available_gb = lambda: free["gb"]
        reserve_task = asyncio.create_task(broker.reserve_photo_gpu("studio-gate", 900, None, 36, 60))
        for _ in range(20):
            await asyncio.sleep(0.01)
        self.assertFalse(reserve_task.done())
        current = broker.current_photo_reservation()
        self.assertTrue(current["held"])
        self.assertEqual(current["state"], "starting")
        self.assertEqual(current["required_ram_gb"], 36.0)
        self.assertTrue(broker.draining)
        with self.assertRaises(HTTPException) as caught:
            await broker.acquire(LeaseRequest(owner="Codex", kind="agent", model_name="qwen3.8-27b", context_length=2048))
        self.assertEqual(caught.exception.detail["code"], "service_draining")
        free["gb"] = 40.0
        reservation = await asyncio.wait_for(reserve_task, 2)
        self.assertEqual(reservation["state"], "active")
        self.assertEqual(broker.current_photo_reservation()["state"], "active")
        await broker.release_photo_gpu(reservation["reservation_id"])
        self.assertEqual(broker.current_photo_reservation(), {"held": False})
        self.assertFalse(broker.draining)

    async def test_photo_reservation_ram_wait_keeps_starting_reservation_alive(self):
        broker = self.make_broker()
        broker._unload_model_for_photo = AsyncMock(return_value={"unloaded": True})
        broker.photo_ram_poll_seconds = 0.01
        free = {"gb": 10.0}
        broker._mem_available_gb = lambda: free["gb"]
        reserve_task = asyncio.create_task(broker.reserve_photo_gpu("studio-gate", 900, None, 36, 60))
        await asyncio.sleep(0.05)
        broker.db.execute("UPDATE photo_gpu_reservations SET expires=?", (time.time() + 0.5,))
        await asyncio.sleep(0.05)
        expires = broker.db.execute("SELECT expires FROM photo_gpu_reservations").fetchone()["expires"]
        self.assertGreater(expires, time.time() + 30)
        free["gb"] = 40.0
        reservation = await asyncio.wait_for(reserve_task, 2)
        await broker.release_photo_gpu(reservation["reservation_id"])

    async def test_photo_reservation_ram_timeout_keeps_reservation_and_resumes(self):
        broker = self.make_broker()
        broker._unload_model_for_photo = AsyncMock(return_value={"unloaded": True})
        broker.photo_ram_poll_seconds = 0.01
        broker._mem_available_gb = lambda: 12.0
        broker._top_memory_processes = lambda limit=5: [{"name": "Unity", "rss_gb": 6.4, "unit": "run-p1.scope"}]
        rid = "a" * 32
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("studio-gate", 900, rid, 36, 0)
        self.assertEqual(caught.exception.status_code, 409)
        detail = caught.exception.detail
        self.assertEqual(detail["code"], "photo_gpu_ram_unavailable")
        self.assertTrue(detail["reservation_kept"])
        self.assertEqual(detail["required_gb"], 36.0)
        self.assertEqual(detail["available_gb"], 12.0)
        self.assertEqual(detail["top_processes"][0]["name"], "Unity")
        # kept: admission stays closed and other host jobs still see it held
        self.assertEqual(broker.db.execute("SELECT state FROM photo_gpu_reservations").fetchone()["state"], "starting")
        self.assertTrue(broker.current_photo_reservation()["held"])
        self.assertTrue(broker.draining)
        with self.assertRaises(HTTPException) as busy:
            await broker.reserve_photo_gpu("someone else", 900, None, 36, 0)
        self.assertEqual(busy.exception.detail["code"], "gpu_admission_busy")
        # the same id resumes the wait without unloading again and activates once RAM is free
        broker._mem_available_gb = lambda: 40.0
        reservation = await broker.reserve_photo_gpu("studio-gate", 900, rid, 36, 60)
        self.assertEqual(reservation["state"], "active")
        broker._unload_model_for_photo.assert_awaited_once()
        await broker.release_photo_gpu(rid)
        self.assertEqual(broker.current_photo_reservation(), {"held": False})
        self.assertFalse(broker.draining)

    async def test_kept_ram_wait_expires_when_the_caller_never_returns(self):
        broker = self.make_broker()
        broker._unload_model_for_photo = AsyncMock(return_value={"unloaded": True})
        broker._mem_available_gb = lambda: 12.0
        broker._top_memory_processes = lambda limit=5: []
        rid = "b" * 32
        with self.assertRaises(HTTPException):
            await broker.reserve_photo_gpu("studio-gate", 900, rid, 36, 0)
        broker.db.execute("UPDATE photo_gpu_reservations SET expires=? WHERE id=?", (time.time() - 1, rid))
        self.assertEqual(broker.current_photo_reservation(), {"held": False})
        self.assertFalse(broker.draining)
        self.assertNotIn(rid, broker.photo_ram_waiting)
        self.assertNotIn(rid, broker.photo_ram_requirements)

    async def test_photo_reservation_without_ram_requirement_does_not_read_memory(self):
        broker = self.make_broker()
        broker._unload_model_for_photo = AsyncMock(return_value={"unloaded": True})

        def fail():
            raise AssertionError("read meminfo")

        broker._mem_available_gb = fail
        reservation = await broker.reserve_photo_gpu("photo tool", 900)
        self.assertEqual(reservation["state"], "active")
        await broker.release_photo_gpu(reservation["reservation_id"])

    async def test_top_memory_processes_reports_names_not_command_lines(self):
        broker = self.make_broker()
        rows = broker._top_memory_processes(3)
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(set(row), {"name", "rss_gb", "unit"})

    async def test_photo_reservation_unload_failure_clears_admission_gate(self):
        broker = self.make_broker()
        broker._unload_model_for_photo = AsyncMock(side_effect=HTTPException(503, {"code": "unload_failed"}))
        with self.assertRaises(HTTPException):
            await broker.reserve_photo_gpu("photo tool", 900)
        row = broker.db.execute("SELECT state FROM photo_gpu_reservations").fetchone()
        self.assertFalse(broker.draining)

    async def test_photo_request_identity_is_stable_and_cannot_rebind_another_owner(self):
        broker = self.make_broker()
        broker._unload_model_for_photo = AsyncMock(return_value={"unloaded": True})
        broker.sample_external = AsyncMock()
        request_id = "a" * 32
        first = await broker.reserve_photo_gpu("photo tool", 900, reservation_id=request_id)
        second = await broker.reserve_photo_gpu("photo tool", 900, reservation_id=request_id)
        self.assertEqual(first["reservation_id"], request_id)
        self.assertEqual(second["reservation_id"], request_id)
        broker._unload_model_for_photo.assert_awaited_once()
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("another owner", 900, reservation_id=request_id)
        self.assertEqual(caught.exception.status_code, 409)
        with self.assertRaises(HTTPException) as caught:
            await broker.release_photo_gpu(request_id, owner="another owner")
        self.assertEqual(caught.exception.detail["code"], "photo_gpu_reservation_owner_mismatch")
        self.assertEqual(broker.db.execute("SELECT state FROM photo_gpu_reservations WHERE id=?", (request_id,)).fetchone()[0], "active")
        self.assertTrue(broker.draining)
        await broker.release_photo_gpu(request_id)
        with self.assertRaises(HTTPException):
            await broker.reserve_photo_gpu("photo tool", 900, reservation_id=request_id)
        self.assertFalse(broker.draining)

    async def test_cancel_starting_photo_keeps_admission_closed_until_unload_finishes(self):
        broker = self.make_broker()
        broker.sample_external = AsyncMock()
        entered = asyncio.Event()
        finish = asyncio.Event()
        request_id = "b" * 32
        async def unload():
            entered.set()
            await finish.wait()
        broker._unload_model_for_photo = unload
        reserve_task = asyncio.create_task(broker.reserve_photo_gpu("photo tool", 900, reservation_id=request_id))
        await asyncio.wait_for(entered.wait(), 1)
        release_task = asyncio.create_task(broker.release_photo_gpu(request_id))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertFalse(release_task.done())
        self.assertTrue(broker.draining)
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("other request", 900)
        self.assertEqual(caught.exception.detail["code"], "gpu_admission_busy")
        finish.set()
        with self.assertRaises(HTTPException):
            await reserve_task
        await asyncio.wait_for(release_task, 1)
        self.assertFalse(broker.draining)
        self.assertEqual(broker.db.execute("SELECT state FROM photo_gpu_reservations WHERE id=?", (request_id,)).fetchone()[0], "released")

    async def test_disconnected_photo_http_request_releases_a_late_grant(self):
        broker = self.make_broker()
        broker._unload_model_for_photo = AsyncMock(return_value={"unloaded": True})
        broker.sample_external = AsyncMock()
        request = unittest.mock.Mock()
        request.is_disconnected = AsyncMock(side_effect=[False, True])
        spec = broker_module.PhotoReservationRequest(owner="photo tool", reservation_id="c" * 32)
        with unittest.mock.patch.object(broker_module, "broker", broker):
            with self.assertRaises(HTTPException) as caught:
                await broker_module.photo_gpu_reservation(spec, request)
        self.assertEqual(caught.exception.status_code, 499)
        self.assertFalse(broker.draining)
        self.assertEqual(broker.db.execute("SELECT state FROM photo_gpu_reservations WHERE id=?", ("c" * 32,)).fetchone()[0], "failed")

    async def test_already_disconnected_photo_request_does_not_unload_or_admit(self):
        broker = self.make_broker()
        broker._unload_model_for_photo = AsyncMock()
        request = unittest.mock.Mock()
        request.is_disconnected = AsyncMock(return_value=True)
        spec = broker_module.PhotoReservationRequest(owner="photo tool")
        with unittest.mock.patch.object(broker_module, "broker", broker):
            with self.assertRaises(HTTPException):
                await broker_module.photo_gpu_reservation(spec, request)
        broker._unload_model_for_photo.assert_not_awaited()
        self.assertEqual(broker.db.execute("SELECT COUNT(*) FROM photo_gpu_reservations").fetchone()[0], 0)

    async def test_event_cursor_reports_job_updates(self):
        broker = self.make_broker()
        broker.job_event("job-1", "running", "started")
        response = await broker.wait_events(0, 0)
        self.assertEqual(response["events"][0]["payload"]["job_id"], "job-1")
        self.assertGreater(response["cursor"], 0)

    async def test_stream_completion_releases_reservation(self):
        broker = self.make_broker()
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "vllm"}}}
        self.add_lease(broker)
        sse_chunks = [
            b'data: {"id":"1","choices":[{"delta":{"content":"hi"}}]}\n\n',
            b'data: {"id":"1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n\n',
            b'data: [DONE]\n\n',
        ]
        broker.client = StreamClient(10, StreamResponse(200, sse_chunks))
        response = await broker.proxy("lease-1", {"messages": [{"role": "user", "content": "hello"}], "stream": True}, None)
        async for _ in response.body_iterator:
            pass
        self.assertEqual(broker.inference_reservations, {})

    async def test_http_error_response_releases_reservation(self):
        broker = self.make_broker()
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "vllm"}}}
        self.add_lease(broker)
        broker.client = StreamClient(10, StreamResponse(500, [b'{"error":"internal"}']))
        response = await broker.proxy("lease-1", {"messages": [{"role": "user", "content": "hello"}]}, None)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(broker.inference_reservations, {})

    async def test_interrupted_stream_releases_reservation(self):
        broker = self.make_broker()
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "vllm"}}}
        self.add_lease(broker)

        class InterruptedStreamResponse(StreamResponse):
            async def aiter_bytes(self):
                yield b'data: {"id":"1","choices":[{"delta":{"content":"hi"}}]}\n\n'
                raise ConnectionError("interrupted")

        broker.client = StreamClient(10, InterruptedStreamResponse(200, []))
        response = await broker.proxy("lease-1", {"messages": [{"role": "user", "content": "hello"}]}, None)
        with self.assertRaises(ConnectionError):
            async for _ in response.body_iterator:
                pass
        self.assertEqual(broker.inference_reservations, {})

    async def test_openai_engine_client_disconnect_cancels_only_owned_send_and_preserves_sibling_reservation(self):
        broker = self.make_broker()
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "openai", "max_context_tokens": 128, "max_concurrency": 2}}}
        self.add_lease(broker)
        self.add_lease(broker, "lease-2", context_length=128)
        broker.route = AsyncMock(return_value={"base_url": "http://127.0.0.1:8000", "backend": "openai"})
        broker.model = AsyncMock(return_value={"name": "qwen3.8-27b", "backend": "openai"})
        broker.kv_capacity_tokens = AsyncMock(return_value=512)
        send_started = {"owned request": asyncio.Event(), "sibling request": asyncio.Event()}
        sibling_release = asyncio.Event()
        cancelled_requests = []

        class WaitingClient(StreamClient):
            async def post(self, *args, **kwargs):
                return TokenResponse(5)

            def build_request(self, method, url, *, json, timeout):
                return json

            async def send(self, request, stream):
                label = request["messages"][0]["content"]
                send_started[label].set()
                try:
                    if label == "sibling request":
                        await sibling_release.wait()
                        return StreamResponse(200, [b'{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1}}'])
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled_requests.append(label)
                    raise

        class DisconnectRequest:
            def __init__(self):
                self.disconnected = asyncio.Event()

            async def is_disconnected(self):
                return self.disconnected.is_set()

        broker.client = WaitingClient(10, None)
        owned_request = DisconnectRequest()
        sibling_request = DisconnectRequest()
        sibling_task = asyncio.create_task(broker.proxy(
            "lease-2", {"messages": [{"role": "user", "content": "sibling request"}], "max_tokens": 10}, sibling_request,
        ))
        task = asyncio.create_task(broker.proxy(
            "lease-1", {"messages": [{"role": "user", "content": "owned request"}], "max_tokens": 10}, owned_request,
        ))
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in send_started.values())), timeout=3)
        except TimeoutError:
            if not task.done():
                task.cancel()
            if not sibling_task.done():
                sibling_task.cancel()
            await asyncio.gather(task, sibling_task, return_exceptions=True)
            self.fail("broker did not start both independent upstream requests")
        owned_request.disconnected.set()

        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(cancelled_requests, ["owned request"])
        self.assertFalse(sibling_task.done())
        self.assertTrue(any(call["lease_id"] == "lease-2" for call in broker.calls.values()))
        self.assertFalse(any(call["lease_id"] == "lease-1" for call in broker.calls.values()))
        self.assertEqual(len(broker.inference_reservations), 1)
        sibling_reservation = next(iter(broker.inference_reservations.values()))
        self.assertEqual(sibling_reservation["lease_id"], "lease-2")
        event = broker.db.execute("SELECT event,payload FROM events WHERE lease_id='lease-1'").fetchone()
        self.assertEqual(event["event"], "INFERENCE_CLIENT_DISCONNECTED")
        self.assertEqual(json.loads(event["payload"])["phase"], "upstream_headers")
        sibling_release.set()
        sibling_response = await sibling_task
        async for _ in sibling_response.body_iterator:
            pass
        self.assertEqual(broker.inference_reservations, {})
        self.assertEqual((await broker.release("lease-1"))["state"], "released")

    async def test_openai_engine_disconnect_after_headers_cancels_only_owned_body_and_releases_reservation(self):
        broker = self.make_broker()
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "openai", "max_context_tokens": 128, "max_concurrency": 2}}}
        self.add_lease(broker)
        self.add_lease(broker, "lease-2", context_length=128)
        broker.route = AsyncMock(return_value={"base_url": "http://127.0.0.1:8000", "backend": "openai"})
        broker.model = AsyncMock(return_value={"name": "qwen3.8-27b", "backend": "openai"})
        broker.kv_capacity_tokens = AsyncMock(return_value=512)
        body_started = {"owned request": asyncio.Event(), "sibling request": asyncio.Event()}
        sibling_body_release = asyncio.Event()
        body_cancelled = []
        upstream_closed = []

        class HeaderReceivedResponse(StreamResponse):
            def __init__(self, label):
                super().__init__(200, [])
                self.label = label

            async def aiter_bytes(self):
                body_started[self.label].set()
                try:
                    if self.label == "sibling request":
                        await sibling_body_release.wait()
                    else:
                        await asyncio.Event().wait()
                    yield b'{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1}}'
                except asyncio.CancelledError:
                    body_cancelled.append(self.label)
                    raise

            async def aclose(self):
                upstream_closed.append(self.label)

        class WaitingBodyClient(StreamClient):
            async def post(self, *args, **kwargs):
                return TokenResponse(5)

            def build_request(self, method, url, *, json, timeout):
                return json

            async def send(self, request, stream):
                return HeaderReceivedResponse(request["messages"][0]["content"])

        class DisconnectRequest:
            def __init__(self):
                self.disconnected = asyncio.Event()

            async def is_disconnected(self):
                return self.disconnected.is_set()

        broker.client = WaitingBodyClient(10, None)
        owned_request = DisconnectRequest()
        sibling_request = DisconnectRequest()
        owned_proxy = asyncio.create_task(broker.proxy(
            "lease-1", {"messages": [{"role": "user", "content": "owned request"}], "max_tokens": 10}, owned_request,
        ))
        sibling_proxy = asyncio.create_task(broker.proxy(
            "lease-2", {"messages": [{"role": "user", "content": "sibling request"}], "max_tokens": 10}, sibling_request,
        ))
        owned_response, sibling_response = await asyncio.gather(owned_proxy, sibling_proxy)

        async def drain(response):
            async for _ in response.body_iterator:
                pass

        owned_stream = asyncio.create_task(drain(owned_response))
        sibling_stream = asyncio.create_task(drain(sibling_response))
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in body_started.values())), timeout=3)
        owned_request.disconnected.set()

        with self.assertRaises(asyncio.CancelledError):
            await owned_stream

        self.assertEqual(body_cancelled, ["owned request"])
        self.assertIn("owned request", upstream_closed)
        self.assertNotIn("sibling request", upstream_closed)
        self.assertFalse(sibling_stream.done())
        self.assertTrue(any(call["lease_id"] == "lease-2" for call in broker.calls.values()))
        self.assertFalse(any(call["lease_id"] == "lease-1" for call in broker.calls.values()))
        self.assertEqual(len(broker.inference_reservations), 1)
        self.assertEqual(next(iter(broker.inference_reservations.values()))["lease_id"], "lease-2")
        own_event = broker.db.execute("SELECT event,payload FROM events WHERE lease_id='lease-1'").fetchone()
        self.assertEqual(own_event["event"], "INFERENCE_CLIENT_DISCONNECTED")
        self.assertEqual(json.loads(own_event["payload"])["phase"], "upstream_body")

        sibling_body_release.set()
        await sibling_stream
        self.assertIn("sibling request", upstream_closed)
        self.assertEqual(broker.inference_reservations, {})
        self.assertEqual((await broker.release("lease-1"))["state"], "released")

    async def test_completed_upstream_response_wins_disconnect_race(self):
        broker = self.make_broker()
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "vllm"}}}
        self.add_lease(broker)

        class DisconnectedRequest:
            async def is_disconnected(self):
                return True

        broker.client = StreamClient(10, StreamResponse(200, [b'{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":1}}']))
        response = await broker.proxy(
            "lease-1", {"messages": [{"role": "user", "content": "hello"}]}, DisconnectedRequest(),
        )
        async for _ in response.body_iterator:
            pass

        self.assertEqual(broker.inference_reservations, {})
        event_count = broker.db.execute(
            "SELECT COUNT(*) AS count FROM events WHERE lease_id='lease-1' AND event='INFERENCE_CLIENT_DISCONNECTED'"
        ).fetchone()["count"]
        self.assertEqual(event_count, 0)

    async def test_disconnect_watcher_failure_cancels_only_its_send(self):
        broker = self.make_broker()
        send_started = {"owned": asyncio.Event(), "sibling": asyncio.Event()}
        sibling_release = asyncio.Event()
        cancelled = []

        class WaitingClient(StreamClient):
            async def send(self, request, stream):
                send_started[request].set()
                try:
                    if request == "sibling":
                        await sibling_release.wait()
                        return StreamResponse(200, [b"done"])
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.append(request)
                    raise

        class FailingWatchRequest:
            async def is_disconnected(self):
                raise RuntimeError("disconnect monitor failed")

        class ConnectedRequest:
            async def is_disconnected(self):
                await asyncio.Event().wait()

        broker.client = WaitingClient(10, None)
        owned_task = asyncio.create_task(broker.send_until_client_disconnect_or_headers(
            "lease-owned", "call-owned", FailingWatchRequest(), "owned",
        ))
        sibling_task = asyncio.create_task(broker.send_until_client_disconnect_or_headers(
            "lease-sibling", "call-sibling", ConnectedRequest(), "sibling",
        ))
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in send_started.values())), timeout=3)

        with self.assertRaisesRegex(RuntimeError, "disconnect monitor failed"):
            await owned_task

        self.assertEqual(cancelled, ["owned"])
        self.assertFalse(sibling_task.done())
        sibling_release.set()
        sibling_response = await sibling_task
        await sibling_response.aclose()
        self.assertEqual(cancelled, ["owned"])

    async def test_openai_engine_disconnect_through_http_middleware_cancels_blocked_body(self):
        broker = self.make_broker()
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "openai", "max_context_tokens": 128, "max_concurrency": 2}}}
        self.add_lease(broker)
        broker.route = AsyncMock(return_value={"base_url": "http://127.0.0.1:8000", "backend": "openai"})
        broker.model = AsyncMock(return_value={"name": "qwen3.8-27b", "backend": "openai"})
        broker.kv_capacity_tokens = AsyncMock(return_value=512)
        body_started = asyncio.Event()
        body_cancelled = asyncio.Event()
        upstream_closed = asyncio.Event()
        upstream_send_started = asyncio.Event()
        body_helper_started = asyncio.Event()

        class BlockingBodyStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                body_started.set()
                try:
                    await asyncio.Event().wait()
                    yield b'{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1}}'
                except asyncio.CancelledError:
                    body_cancelled.set()
                    raise

            async def aclose(self):
                upstream_closed.set()

        class WaitingBodyTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                if request.url.path.endswith("/tokenize"):
                    return httpx.Response(200, json={"count": 5}, request=request)
                upstream_send_started.set()
                return httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    stream=BlockingBodyStream(),
                    request=request,
                )

        broker.client = httpx.AsyncClient(transport=WaitingBodyTransport())
        original_body_stream = broker.stream_until_client_disconnect

        async def observed_body_stream(*args):
            body_helper_started.set()
            async for chunk in original_body_stream(*args):
                yield chunk

        broker.stream_until_client_disconnect = observed_body_stream
        request_body = json.dumps({"messages": [{"role": "user", "content": "question"}], "max_tokens": 10}).encode()
        path = b"/v1/leases/lease-1/chat/completions"
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path.decode(),
            "raw_path": path,
            "query_string": b"",
            "root_path": "",
            "headers": [(b"host", b"127.0.0.1"), (b"content-type", b"application/json"), (b"content-length", str(len(request_body)).encode())],
            "client": ("127.0.0.1", 54321),
            "server": ("127.0.0.1", 8096),
            "state": {},
            "extensions": {},
        }
        disconnect = asyncio.Event()
        headers_sent = asyncio.Event()
        response_messages = []
        request_sent = False

        async def receive():
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": request_body, "more_body": False}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            response_messages.append(message)
            if message["type"] == "http.response.start":
                headers_sent.set()

        previous_broker = broker_module.broker
        broker_module.broker = broker
        server_task = asyncio.create_task(broker_module.app(scope, receive, send))
        try:
            await asyncio.wait_for(headers_sent.wait(), timeout=3)
            await asyncio.wait_for(body_started.wait(), timeout=3)
            disconnect.set()
            await asyncio.wait_for(server_task, timeout=3)
        except BaseException:
            if server_task.done():
                await server_task
            else:
                call_task = next(iter(broker.calls), None)
                task_coro = call_task.get_coro() if call_task is not None else None
                await_chain = []
                while task_coro is not None:
                    frame = getattr(task_coro, "cr_frame", None) or getattr(task_coro, "gi_frame", None)
                    if frame is not None:
                        await_chain.append((frame.f_code.co_name, frame.f_lineno))
                    task_coro = getattr(task_coro, "cr_await", None) or getattr(task_coro, "gi_yieldfrom", None)
                diagnostic = {"broker_calls": broker.calls, "response_messages": response_messages,
                                      "inference_reservations": broker.inference_reservations,
                                      "events": [dict(row) for row in broker.db.execute("SELECT * FROM events").fetchall()],
                                      "upstream_send_started": upstream_send_started.is_set(),
                                      "body_helper_started": body_helper_started.is_set(), "body_started": body_started.is_set(),
                                      "call_task_await_chain": await_chain,
                                      "tasks": [(task.get_name(), [(frame.f_code.co_name, frame.f_lineno) for frame in task.get_stack()]) for task in asyncio.all_tasks()]}
                raise AssertionError(diagnostic)
            raise
        finally:
            if not server_task.done():
                server_task.cancel()
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(asyncio.shield(server_task), timeout=1)
            await broker.client.aclose()
            broker_module.broker = previous_broker

        self.assertTrue(body_cancelled.is_set())
        self.assertTrue(upstream_closed.is_set())
        self.assertEqual(response_messages[0]["status"], 200)
        event = broker.db.execute("SELECT event,payload FROM events WHERE lease_id='lease-1'").fetchone()
        self.assertEqual(event["event"], "INFERENCE_CLIENT_DISCONNECTED")
        self.assertEqual(json.loads(event["payload"])["phase"], "upstream_body")
        self.assertEqual(broker.inference_reservations, {})
        self.assertFalse(broker.calls)

    async def test_asgi_middleware_allows_loopback_and_tailscale_and_rejects_other_clients(self):
        async def run(host, path):
            raw_path = path.encode()
            scope = {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": path,
                "raw_path": raw_path,
                "query_string": b"",
                "root_path": "",
                "headers": [(b"host", b"127.0.0.1")],
                "client": (host, 54321),
                "server": ("127.0.0.1", 8096),
                "state": {},
                "extensions": {},
            }
            messages = []
            sent = False

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": b"", "more_body": False}
                await asyncio.Event().wait()
                return {"type": "http.disconnect"}

            async def send(message):
                messages.append(message)

            await broker_module.app(scope, receive, send)
            return messages

        saved = broker_module.LAN_NETWORKS
        try:
            broker_module.LAN_NETWORKS = ()
            local_messages = await run("127.0.0.1", "/healthz")
            tailscale_messages = await run("100.101.102.103", "/healthz")
            remote_messages = await run("192.0.2.10", "/healthz")
            lan_messages = await run("192.168.1.20", "/healthz")
            broker_module.LAN_NETWORKS = (broker_module.ipaddress.ip_network("192.168.1.0/24"),)
            allowed_lan_messages = await run("192.168.1.20", "/healthz")
            other_lan_messages = await run("192.168.2.20", "/healthz")
        finally:
            broker_module.LAN_NETWORKS = saved
        self.assertEqual(local_messages[0]["status"], 200)
        self.assertEqual(tailscale_messages[0]["status"], 200)
        self.assertEqual(remote_messages[0]["status"], 403)
        self.assertEqual(lan_messages[0]["status"], 403)
        self.assertEqual(allowed_lan_messages[0]["status"], 200)
        self.assertEqual(other_lan_messages[0]["status"], 403)


class GPUCollectorDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.broker = DirectRuntimeTests().make_broker()

    def tearDown(self):
        self.broker.db.close()

    def run_stub(self, apps, pmon="", managed="", smi_returncode=0, smi_stderr=""):
        from types import SimpleNamespace

        def run(argv, timeout):
            if argv[0].endswith("docker"):
                return SimpleNamespace(returncode=0, stdout=managed, stderr="")
            if argv[1] == "pmon":
                return SimpleNamespace(returncode=0, stdout=pmon, stderr="")
            return SimpleNamespace(returncode=smi_returncode, stdout=apps, stderr=smi_stderr)

        return run

    def test_no_compute_processes_means_zero_external_memory(self):
        from unittest.mock import patch
        with patch.object(broker_module.children, "run", self.run_stub("")):
            sample = self.broker.external_gpu()
        self.assertTrue(sample["available"])
        self.assertEqual(sample["external_memory_bytes"], 0)
        self.assertEqual(sample["process_memory"], [])
        self.assertEqual(sample["active_engines"], [])
        self.assertFalse(sample["external_busy"])

    def test_collector_errors_preserve_type_and_do_not_grant_capacity(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        cases = [
            (self.run_stub("", smi_returncode=9, smi_stderr="no devices"), "nvidia_smi_nonzero"),
            (broker_module.subprocess.TimeoutExpired("nvidia-smi", 6), "TimeoutExpired"),
            (FileNotFoundError("nvidia-smi"), "FileNotFoundError"),
            (SimpleNamespace(returncode=1, stdout="", stderr="permission denied"), "RuntimeError"),
        ]
        for result, expected in cases:
            with self.subTest(expected=expected):
                kwargs = {"side_effect": result} if callable(result) or isinstance(result, Exception) else {"return_value": result}
                with patch.object(broker_module.children, "run", **kwargs):
                    sample = self.broker.external_gpu()
                self.assertFalse(sample["available"])
                self.assertNotIn("external_memory_bytes", sample)
                self.assertEqual(sample["error_code"], expected)

    def test_failed_collection_remains_unknown_and_survives_recovery(self):
        from unittest.mock import patch
        with patch.object(broker_module.children, "run", self.run_stub("", smi_returncode=9, smi_stderr="no devices")):
            sample = self.broker.external_gpu()
        self.assertFalse(sample["available"])
        self.broker.record_external_sample({**sample, "collector_duration_ms": 1250})
        error = self.broker.capacity_error("telemetry_unavailable", {"operation": "agent_start"}, {"external_vram": "unknown"}, "external_vram_telemetry", True, [])
        self.assertEqual(error.status_code, 409)
        self.assertEqual(error.detail["available"]["external_vram"], "unknown")
        probe = error.detail["available"]["external_probe"]
        self.assertEqual(probe["error_code"], "nvidia_smi_nonzero")
        self.assertEqual(probe["sample_revision"], 1)
        self.assertEqual(probe["collector_duration_ms"], 1250)
        self.broker.record_external_sample({"available": True, "external_memory_bytes": 0})
        row = self.broker.db.execute("SELECT payload FROM events WHERE event='EXTERNAL_GPU_TELEMETRY_UNAVAILABLE'").fetchone()
        self.assertEqual(json.loads(row["payload"])["probe"], probe)

    def test_unknown_process_memory_stays_reserved_and_managed_container_is_excluded(self):
        from unittest.mock import patch
        managed_id = "a" * 64
        apps = "4001, /usr/bin/other, 128\n4002, engine-serve, 22000\n4003, /usr/bin/small, 8\n4004, /usr/bin/unknown, [N/A]\n"
        with patch.object(broker_module.children, "run", self.run_stub(apps, managed=managed_id + "\n")), \
                patch.object(Broker, "process_container_id", staticmethod(lambda pid: managed_id if pid == 4002 else None)), \
                patch.object(Broker, "process_name", staticmethod(lambda pid, reported: Path(reported).name)):
            sample = self.broker.external_gpu()
        self.assertTrue(sample["available"])
        self.assertEqual(sorted(item["pid"] for item in sample["process_memory"]), [4001, 4004])
        self.assertEqual(sample["external_memory_bytes"], 128 * 1024 ** 2 + 64 * 1024 ** 2)

    def test_engine_activity_ignores_managed_containers(self):
        from unittest.mock import patch
        managed_id = "b" * 64
        pmon = "# gpu pid type sm mem enc dec jpg ofa command\n# Idx # C/G % % % % % % name\n    0    5000   C+G      2      0     15      -      -      -    sunshine\n    0    5001     C     90     40      -      -      -      -    engine-serve\n    0    5002     G      -      -      -      -      -      -    Xwayland\n"
        with patch.object(broker_module.children, "run", self.run_stub("", pmon=pmon, managed=managed_id + "\n")), \
                patch.object(Broker, "process_container_id", staticmethod(lambda pid: managed_id if pid == 5001 else None)), \
                patch.object(Broker, "process_name", staticmethod(lambda pid, reported: reported)):
            sample = self.broker.external_gpu()
        self.assertEqual([item["pid"] for item in sample["active_engines"]], [5000])
        self.assertTrue(sample["external_busy"])

    def test_container_id_is_read_from_cgroup(self):
        from unittest.mock import patch
        identifier = "c" * 64
        with patch.object(broker_module.Path, "read_text", return_value=f"0::/system.slice/docker-{identifier}.scope\n"):
            self.assertEqual(Broker.process_container_id(1234), identifier)
        with patch.object(broker_module.Path, "read_text", return_value="0::/user.slice/user-1000.slice/session-2.scope\n"):
            self.assertIsNone(Broker.process_container_id(1234))


if __name__ == "__main__":
    unittest.main()
