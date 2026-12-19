import time
import asyncio
import signal
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from app import HTTPException
from test_broker_direct_runtime import DirectRuntimeTests


class BrokerLifecycleTests(IsolatedAsyncioTestCase):
    def make_broker(self):
        broker = DirectRuntimeTests().make_broker()
        broker.config["container_runtime"] = {"distribution": "native", "managed_label": "io.codex.gpu-broker.managed", "models": {"qwen3.8-27b": {"container_name": "gpu-broker-qwen", "image": "qwen38-27b-rtx3090:prod", "host_port": 8900}}}
        broker.config["codex_model_names"] = ["qwen3.8-27b"]
        broker.config["managed_models"] = ["qwen3.8-27b"]
        return broker

    def insert_job(self, broker, state="running"):
        broker.db.execute("INSERT INTO agent_jobs(id,owner,workspace,state,created,updated,context_length,task_summary) VALUES(?,?,?,?,?,?,?,?)", ("job-1", "Codex", "/home/test/repo", state, 1, 1, 2048, "small change"))

    async def test_model_can_opt_out_of_idle_unload_with_a_negative_timeout(self):
        broker = self.make_broker()
        model = broker.container_spec("qwen3.8-27b")
        broker.last_model_activity = time.monotonic() - 7200
        broker.config["model_idle_unload_seconds"] = 3600
        broker.sample_external = AsyncMock()
        broker.monitor_backend_recovery = AsyncMock()
        broker.evaluate_external_pressure = AsyncMock()
        broker.unload_model = AsyncMock()
        for seconds, expected in ((-1, 0), (None, 1), (0, 1)):
            model["idle_unload_seconds"] = seconds
            broker.unload_model.reset_mock()
            with patch("app.asyncio.sleep", side_effect=asyncio.CancelledError):
                with self.assertRaises(asyncio.CancelledError):
                    await broker.monitor_external()
            self.assertEqual(broker.unload_model.await_count, expected)

    async def test_unload_enters_draining_and_waits_for_active_job(self):
        broker = self.make_broker()
        self.insert_job(broker)
        broker.model = AsyncMock(return_value={"name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1})
        broker.set_replicas = AsyncMock()
        broker.wait_model = AsyncMock()
        result = await broker.unload_model(False, timeout=0)
        self.assertEqual(result["state"], "busy")
        self.assertFalse(broker.draining)
        broker.set_replicas.assert_not_awaited()
        broker.db.execute("UPDATE agent_jobs SET state='completed' WHERE id='job-1'")
        result = await broker.unload_model(False, timeout=0)
        self.assertTrue(result["unloaded"])
        broker.set_replicas.assert_awaited_once()
        self.assertFalse(broker.draining)

    async def test_broker_restart_marks_live_jobs_interrupted_without_removing_warm_model(self):
        broker = self.make_broker()
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?)", ("lease-1", "Codex", "agent", "qwen3.8-27b", 1, 2048, 9999999999, "active", 1, 1))
        self.insert_job(broker)
        broker.docker = type("Docker", (), {"info": AsyncMock(return_value={}), "stop_and_remove": AsyncMock()})()
        broker.model = AsyncMock(return_value={"name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1})
        broker.wait_model = AsyncMock()
        result = await broker.start()
        self.assertIsNone(result)
        self.assertEqual(broker.lease("lease-1")["state"], "interrupted")
        self.assertEqual(broker.agent_job("job-1")["state"], "interrupted")
        self.assertEqual(broker.model_state, "loading")
        await broker.startup_probe_task
        broker.docker.stop_and_remove.assert_not_awaited()

    async def test_graceful_close_preserves_batch_items_for_retry(self):
        broker = self.make_broker()
        broker.db.executescript("""
            CREATE TABLE inference_batches(id TEXT PRIMARY KEY,state TEXT,updated REAL);
            CREATE TABLE inference_batch_items(batch_id TEXT,item_id TEXT,state TEXT,error TEXT,updated REAL);
        """)
        broker.db.execute("INSERT INTO inference_batches VALUES('active','running',1)")
        broker.db.execute("INSERT INTO inference_batch_items VALUES('active','done','succeeded',NULL,1)")
        broker.db.execute("INSERT INTO inference_batch_items VALUES('active','pending','running',NULL,1)")
        broker.db.execute("INSERT INTO inference_batches VALUES('user-cancelled','cancelled',1)")
        broker.db.execute("INSERT INTO inference_batch_items VALUES('user-cancelled','item','cancelled',NULL,1)")
        connection = broker.db
        broker.db = MagicMock(wraps=connection)
        broker.db.close = MagicMock()
        broker.client = None
        broker.model = AsyncMock(return_value={"replicas": 0})
        started = asyncio.Event()

        async def running_batch():
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                connection.execute("UPDATE inference_batch_items SET state='cancelled' WHERE batch_id='active' AND item_id='pending'")
                connection.execute("UPDATE inference_batches SET state='cancelled' WHERE id='active'")
                raise

        task = asyncio.create_task(running_batch())
        await started.wait()
        try:
            with patch("app.batch_manager", SimpleNamespace(tasks={"active": task})):
                await broker.close()
            self.assertEqual(connection.execute("SELECT state FROM inference_batches WHERE id='active'").fetchone()[0], "interrupted")
            self.assertEqual([tuple(row) for row in connection.execute("SELECT item_id,state FROM inference_batch_items WHERE batch_id='active' ORDER BY item_id")], [("done", "succeeded"), ("pending", "interrupted")])
            self.assertEqual(connection.execute("SELECT state FROM inference_batch_items WHERE batch_id='user-cancelled'").fetchone()[0], "cancelled")
        finally:
            connection.close()

    async def test_restart_reconciles_healthy_warm_container_without_lease(self):
        from app import Broker
        broker = self.make_broker()
        broker.model = Broker.model.__get__(broker)
        container = {"Id": "container-1", "State": {"Status": "running", "Running": True}}
        broker.docker = type("Docker", (), {"info": AsyncMock(return_value={}), "inspect": AsyncMock(return_value=container)})()
        health = MagicMock(status_code=200)
        models = MagicMock()
        models.json.return_value = {"data": [{"id": "qwen3.8-27b"}]}
        client = type("Client", (), {"get": AsyncMock(side_effect=[health, models])})()
        with patch("app.httpx.AsyncClient", return_value=client):
            await broker.start()
            self.assertEqual(broker.model_state, "loading")
            await asyncio.wait_for(broker.startup_probe_task, timeout=5)
        self.assertEqual(broker.model_state, "ready")
        self.assertEqual((await broker.model("qwen3.8-27b"))["ready_replicas"], 1)

    async def test_unload_preserves_idle_direct_lease(self):
        broker = self.make_broker()
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?)", ("lease-1", "Codex", "agent", "qwen3.8-27b", 1, 2048, 9999999999, "active", 1, 1))
        broker.set_replicas = AsyncMock()
        result = await broker.unload_model(False, timeout=0)
        self.assertEqual(result["state"], "busy")
        self.assertEqual(result["active_leases"], ["lease-1"])
        self.assertFalse(broker.draining)
        broker.set_replicas.assert_not_awaited()

    async def test_running_container_is_not_ready_until_api_probe(self):
        from app import Broker
        broker = self.make_broker()
        broker.model_ready = False
        broker.model = Broker.model.__get__(broker)
        container = {"Id": "container-1", "State": {"Status": "running", "Running": True}}
        broker.docker = type("Docker", (), {"inspect": AsyncMock(return_value=container)})()
        self.assertEqual((await broker.model("qwen3.8-27b"))["ready_replicas"], 0)
        health = MagicMock(status_code=200)
        models = MagicMock()
        models.json.return_value = {"data": [{"id": "qwen3.8-27b"}]}
        broker.client = type("Client", (), {"get": AsyncMock(side_effect=[health, models])})()
        await broker.wait_model("qwen3.8-27b", True, timeout=1)
        self.assertEqual((await broker.model("qwen3.8-27b"))["ready_replicas"], 1)
        container["Id"] = "container-2"
        self.assertEqual((await broker.model("qwen3.8-27b"))["ready_replicas"], 0)

    def offloaded_broker(self, container):
        from app import Broker
        broker = self.make_broker()
        broker.config["runtime_backend"] = "docker"
        broker.container_spec("qwen3.8-27b").update(backend="llamacpp", max_context_tokens=2048, max_concurrency=4)
        broker.model_ready = False
        broker.backend_recovery_after = 0.0
        broker.backend_recovery_attempt = 0
        broker.backend_recovery_lock = asyncio.Lock()
        broker.model_start_lock = asyncio.Lock()
        broker.external_pressure_active = False
        broker.model = Broker.model.__get__(broker)
        broker.docker = type("Docker", (), {"inspect": AsyncMock(return_value=container), "stop_and_remove": AsyncMock()})()
        broker.wait_gpu_release = AsyncMock()
        broker.model_gpu_pids = MagicMock(return_value=set())
        broker.kv_capacity_tokens = AsyncMock(side_effect=HTTPException(503, {"code": "qengine_weights_offloaded", "card": 0, "field": "host_backed_mb", "mb": 600.0, "retryable": True}))
        health = MagicMock(status_code=200)
        models = MagicMock()
        models.json.return_value = {"data": [{"id": "qwen3.8-27b"}]}
        broker.client = type("Client", (), {"get": AsyncMock(side_effect=lambda url, **kwargs: health if url.endswith("/health") else models)})()
        return broker

    async def test_start_with_offloaded_weights_stops_the_engine_for_a_clean_restart(self):
        container = {"Id": "container-1", "State": {"Status": "running", "Running": True}}
        broker = self.offloaded_broker(container)
        await broker.model("qwen3.8-27b")
        with self.assertRaises(HTTPException) as raised:
            await broker.wait_model("qwen3.8-27b", True, timeout=30)
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(raised.exception.detail["code"], "model_weights_offloaded")
        self.assertTrue(raised.exception.detail["retryable"])
        self.assertEqual(raised.exception.detail["available"], {"card": 0, "field": "host_backed_mb", "mb": 600.0})
        broker.docker.stop_and_remove.assert_awaited_once()
        broker.wait_gpu_release.assert_awaited_once_with("qwen3.8-27b")
        self.assertEqual(broker.model_state, "recovering")
        self.assertFalse(broker.model_ready)

    def insert_demand(self, broker):
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?)", ("lease-1", "Codex", "agent", "qwen3.8-27b", 1, 2048, time.time() + 600, "active", 1, 1))

    async def test_recovery_adopts_a_running_engine_that_became_ready_without_a_waiter(self):
        container = {"Id": "container-2", "State": {"Status": "running", "Running": True}, "Config": {"Labels": {"io.codex.gpu-broker.managed": "true"}}}
        broker = self.offloaded_broker(container)
        broker.kv_capacity_tokens = AsyncMock(return_value=1290240)
        broker.ready_container_id = "container-1"
        self.insert_demand(broker)
        self.assertEqual((await broker.model("qwen3.8-27b"))["ready_replicas"], 0)
        await broker.monitor_backend_recovery()
        self.assertEqual(broker.model_state, "ready")
        self.assertEqual(broker.backend_recovery_state, "ready")
        self.assertEqual((await broker.model("qwen3.8-27b"))["ready_replicas"], 1)
        broker.docker.stop_and_remove.assert_not_awaited()

    async def test_recovery_restarts_a_running_engine_whose_weights_were_offloaded(self):
        container = {"Id": "container-2", "State": {"Status": "running", "Running": True}, "Config": {"Labels": {"io.codex.gpu-broker.managed": "true"}}}
        broker = self.offloaded_broker(container)
        self.insert_demand(broker)
        await broker.model("qwen3.8-27b")
        await broker.monitor_backend_recovery()
        broker.docker.stop_and_remove.assert_awaited_once()
        self.assertEqual(broker.model_state, "recovering")
        broker.docker.inspect = AsyncMock(return_value=None)
        broker.set_replicas = AsyncMock()
        broker.wait_model = AsyncMock()
        await broker.monitor_backend_recovery()
        self.assertEqual([call.args[1] for call in broker.set_replicas.await_args_list], [1])
        self.assertEqual(broker.model_state, "ready")

    async def test_offload_restarts_stop_at_the_limit_and_never_stop_a_replaced_container(self):
        container = {"Id": "container-1", "State": {"Status": "running", "Running": True}}
        broker = self.offloaded_broker(container)
        broker.config["offload_restart_max_attempts"] = 2
        for _ in range(2):
            with self.assertRaises(HTTPException) as raised:
                await broker.probe_model_ready("qwen3.8-27b", container)
            self.assertEqual(raised.exception.detail["code"], "model_weights_offloaded")
            self.assertTrue(raised.exception.detail["retryable"])
        self.assertEqual(broker.docker.stop_and_remove.await_count, 2)
        with self.assertRaises(HTTPException) as raised:
            await broker.probe_model_ready("qwen3.8-27b", container)
        self.assertFalse(raised.exception.detail["retryable"])
        self.assertEqual((broker.docker.stop_and_remove.await_count, broker.model_state), (2, "error"))
        broker.offload_restarts = 0
        with self.assertRaises(HTTPException) as raised:
            await broker.probe_model_ready("qwen3.8-27b", {"Id": "container-0"})
        self.assertEqual(raised.exception.detail["code"], "model_restarting")
        self.assertEqual(broker.docker.stop_and_remove.await_count, 2)

    async def test_offload_restart_of_an_adopted_engine_waits_for_its_processes_to_leave_the_cards(self):
        container = {"Id": "container-1", "State": {"Status": "running", "Running": True}}
        broker = self.offloaded_broker(container)
        broker.runtime_gpu_baseline = {}
        broker.model_gpu_pids = MagicMock(side_effect=[{123}, {123, 9}, {9}])
        with self.assertRaises(HTTPException) as raised:
            await broker.probe_model_ready("qwen3.8-27b", container)
        self.assertEqual(raised.exception.detail["code"], "model_weights_offloaded")
        self.assertEqual([call.args[1] for call in broker.model_gpu_pids.call_args_list], [True, False, False])
        broker.model_gpu_pids = MagicMock(side_effect=lambda gpus, managed: {123})
        broker.config["gpu_release_timeout_seconds"] = 0
        with self.assertRaises(HTTPException) as raised:
            await broker.probe_model_ready("qwen3.8-27b", container)
        self.assertEqual(raised.exception.detail["code"], "gpu_memory_not_released")
        self.assertTrue(raised.exception.detail["retryable"])

    async def test_warm_model_reconcile_holds_the_model_start_lock(self):
        broker = self.make_broker()
        broker.model_start_lock = asyncio.Lock()
        held = []
        async def wait_model(name, ready, timeout=None):
            held.append(broker.model_start_lock.locked())
        broker.wait_model = wait_model
        await broker.reconcile_warm_model("qwen3.8-27b")
        self.assertEqual(held, [True])

    async def test_recovery_leaves_a_starting_engine_to_its_waiter(self):
        container = {"Id": "container-2", "State": {"Status": "running", "Running": True}}
        broker = self.offloaded_broker(container)
        self.insert_demand(broker)
        await broker.model("qwen3.8-27b")
        async with broker.model_start_lock:
            await broker.monitor_backend_recovery()
        broker.kv_capacity_tokens.assert_not_awaited()
        broker.docker.stop_and_remove.assert_not_awaited()
        self.assertEqual(broker.model_state, "recovering")

    async def test_failed_start_removes_only_its_managed_container(self):
        from app import LeaseRequest
        broker = self.make_broker()
        broker.model = AsyncMock(return_value={"name": "qwen3.8-27b", "replicas": 0, "ready_replicas": 0, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=4"]})
        broker.check_model_capacity = MagicMock()
        broker.set_replicas = AsyncMock()
        broker.wait_model = AsyncMock(side_effect=[HTTPException(504, {"code": "model_start_timeout"}), None])
        broker.docker = type("Docker", (), {"inspect": AsyncMock(return_value={"Config": {"Labels": {"io.codex.gpu-broker.managed": "true"}}})})()
        with self.assertRaises(HTTPException):
            await broker.acquire(LeaseRequest(owner="Codex", kind="agent", model_name="qwen3.8-27b", context_length=2048))
        self.assertEqual([call.args[1] for call in broker.set_replicas.await_args_list], [1, 0])
        self.assertEqual(broker.active_leases(), [])

    async def test_failed_probe_preserves_preexisting_running_container(self):
        from app import LeaseRequest
        broker = self.make_broker()
        broker.model = AsyncMock(return_value={"name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 0, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=4"]})
        broker.set_replicas = AsyncMock()
        broker.wait_model = AsyncMock(side_effect=HTTPException(504, {"code": "model_start_timeout"}))
        broker.docker = type("Docker", (), {"inspect": AsyncMock(return_value={"Config": {"Labels": {"io.codex.gpu-broker.managed": "true"}}})})()
        with self.assertRaises(HTTPException):
            await broker.acquire(LeaseRequest(owner="Codex", kind="agent", model_name="qwen3.8-27b", context_length=2048))
        broker.set_replicas.assert_not_awaited()
        self.assertEqual(broker.active_leases(), [])

    async def test_orphan_cleanup_requires_matching_agent_command_line(self):
        broker = self.make_broker()
        with patch("app.Path.read_bytes") as read, patch("app.os.getpgid", return_value=1234), patch("app.os.getpgrp", return_value=1), patch("app.os.killpg") as killpg:
            read.return_value = b"python\0unrelated.py"
            self.assertFalse(broker.stop_orphan_agent_process(1234, "job-1"))
            killpg.assert_not_called()
            read.return_value = b"node\0/opt/opencode\0run\0--format\0json\0--title\0job-1\0--model\0local-broker/qwen3.8-27b"
            self.assertTrue(broker.stop_orphan_agent_process(1234, "job-1"))
            killpg.assert_called_once_with(1234, signal.SIGKILL)
            killpg.reset_mock()
            read.return_value = b"bash\0-c\0pytest\0codex-broker-check\0job-1"
            self.assertTrue(broker.stop_orphan_agent_process(1234, "job-1"))
            killpg.reset_mock()
            read.return_value = b"bash\0-c\0pytest\0codex-broker-check\0job-2"
            self.assertFalse(broker.stop_orphan_agent_process(1234, "job-1"))
            killpg.assert_not_called()

    async def test_capacity_error_has_stable_structured_fields(self):
        broker = self.make_broker()
        error = broker.capacity_error("max_num_seqs", {"sequences": 1}, {"active": 4}, "max_num_seqs", True, [{"action": "wait"}])
        self.assertEqual(set(error.detail), {"code", "reason", "requested", "available", "limiting_factor", "retryable", "alternatives"})

    async def test_direct_lease_honors_requested_agent_count_with_engine_limit(self):
        from app import LeaseRequest
        broker = self.make_broker()
        lease = await broker.acquire(LeaseRequest(owner="Codex", kind="agent", model_name="qwen3.8-27b", requested_agents=3, context_length=2048))
        self.assertEqual(lease["requested_agents"], 3)
        self.assertEqual(broker.lease(lease["lease_id"])["requested_agents"], 3)
        event = broker.db.execute("SELECT payload FROM events WHERE lease_id=? AND event='LEASE_REQUESTED'", (lease["lease_id"],)).fetchone()
        self.assertIn('"requested_agents": 3', event["payload"])
        with self.assertRaises(HTTPException) as caught:
            await broker.acquire(LeaseRequest(owner="Codex", kind="agent", model_name="qwen3.8-27b", requested_agents=5, context_length=2048))
        self.assertEqual(caught.exception.detail["code"], "sequence_limit_exceeded")
        self.assertEqual(len(broker.active_leases()), 1)

    async def test_external_pressure_never_preempts_running_agents(self):
        broker = self.make_broker()
        self.insert_job(broker)
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?)", ("lease-1", "Codex", "agent", "qwen3.8-27b", 1, 2048, 9999999999, "active", 1, 1))
        broker.agent_tasks = {"job-1": object()}
        broker.agent_processes = {"job-1": object()}
        broker.observe_external = AsyncMock(return_value={"available": True, "external_memory_bytes": 8 * 1024 ** 3})
        broker.gpu_memory_snapshot = AsyncMock(return_value={"name": "RTX 3090", "total_bytes": 24 * 1024 ** 3, "used_bytes": 23 * 1024 ** 3})
        from app import Broker
        await Broker.evaluate_external_pressure(broker)
        self.assertTrue(broker.external_pressure_active)
        self.assertEqual(broker.agent_job("job-1")["state"], "running")
        self.assertIn("job-1", broker.agent_tasks)
        self.assertIn("job-1", broker.agent_processes)

    async def test_external_pressure_blocks_admission_while_model_is_warm_and_idle(self):
        broker = self.make_broker()
        broker.observe_external = AsyncMock(return_value={"available": True, "external_memory_bytes": 8 * 1024 ** 3})
        broker.gpu_memory_snapshot = AsyncMock(return_value={"name": "RTX 3090", "total_bytes": 24 * 1024 ** 3, "used_bytes": 23 * 1024 ** 3})
        from app import Broker
        await Broker.evaluate_external_pressure(broker)
        self.assertTrue(broker.external_pressure_active)
        self.assertEqual(broker.external_pressure_leases, set())

    async def test_agent_admission_is_rejected_during_graceful_unload(self):
        broker = self.make_broker()
        broker.draining = True
        from app import LeaseRequest
        with self.assertRaises(HTTPException) as caught:
            await broker.acquire(LeaseRequest(owner="Codex", kind="agent", model_name="qwen3.8-27b", context_length=2048))
        self.assertEqual(caught.exception.detail["code"], "service_draining")

    async def test_cancel_stops_only_selected_agent_and_releases_its_state(self):
        broker = self.make_broker()
        self.insert_job(broker)
        stopped = asyncio.Event()

        async def worker():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                broker.update_agent_job("job-1", state="cancelled", progress="cancelled")
                stopped.set()
                raise

        task = asyncio.create_task(worker())
        await asyncio.sleep(0)
        broker.agent_tasks = {"job-1": task}
        broker.terminate_agent_process = AsyncMock()
        result = await broker.cancel_agent("job-1")
        self.assertTrue(stopped.is_set())
        self.assertEqual(result["state"], "cancelled")
        self.assertEqual(broker.agent_job("job-1")["state"], "cancelled")

    async def test_cancel_interrupts_selected_agent_inference(self):
        broker = self.make_broker()
        self.insert_job(broker)
        broker.db.execute("UPDATE agent_jobs SET lease_id='lease-1' WHERE id='job-1'")
        interrupted = asyncio.Event()

        async def inference():
            try:
                await asyncio.Event().wait()
            finally:
                broker.calls.pop(asyncio.current_task(), None)
                interrupted.set()

        request_task = asyncio.create_task(inference())
        await asyncio.sleep(0)
        broker.calls[request_task] = {"lease_id": "lease-1", "call_id": "call-1"}

        async def agent():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                broker.update_agent_job("job-1", state="cancelled")
                raise

        agent_task = asyncio.create_task(agent())
        await asyncio.sleep(0)
        broker.agent_tasks["job-1"] = agent_task
        broker.terminate_agent_process = AsyncMock()
        result = await broker.cancel_agent("job-1")
        self.assertTrue(interrupted.is_set())
        self.assertTrue(request_task.done())
        self.assertFalse(broker.calls)
        self.assertEqual(result["state"], "cancelled")

    async def test_public_states_match_job_contract(self):
        broker = self.make_broker()
        expected = {"queued": "waiting_capacity", "acquiring": "waiting_capacity", "starting": "running", "running": "running", "cancel_requested": "cancelling", "completed": "succeeded", "failed": "failed", "cancelled": "cancelled", "interrupted": "interrupted"}
        self.assertEqual({state: broker.public_job_state(state) for state in expected}, expected)

    async def test_retry_logic_does_not_retry_model_start_failures(self):
        from app import retryable_acquisition_error
        self.assertFalse(retryable_acquisition_error(HTTPException(503, {"code": "model_start_failed", "retryable": False})))
        self.assertTrue(retryable_acquisition_error(HTTPException(409, {"code": "insufficient_vram", "retryable": True})))


if __name__ == "__main__":
    import unittest
    unittest.main()


class CloudAgentAccountingTests(IsolatedAsyncioTestCase):
    make_broker = BrokerLifecycleTests.make_broker

    async def test_cloud_jobs_do_not_block_unload(self):
        broker = self.make_broker()
        broker.db.execute("INSERT INTO agent_jobs(id,owner,workspace,state,created,updated,context_length,task_summary) VALUES(?,?,?,?,?,?,?,?)", ("cloud-1", "Codex cloud", "/home/test/repo", "running", 1, 1, 2048, "[cloud] task"))
        broker.cloud_tasks["cloud-1"] = MagicMock()
        broker.model = AsyncMock(return_value={"name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1})
        broker.set_replicas = AsyncMock()
        broker.wait_model = AsyncMock()
        result = await broker.unload_model(False, timeout=0)
        self.assertTrue(result["unloaded"])
        self.assertEqual(broker._active_job_ids(), [])
        self.assertEqual(broker.agent_tasks, {})

    async def test_cloud_key_requires_active_matching_entry(self):
        import json
        import tempfile
        from pathlib import Path
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "providers.json"
            cloud = {"provider": "lithosai", "credentials_file": str(path)}
            path.write_text(json.dumps([{"integrationID": "lithosai", "active": False, "value": {"key": "old"}}, {"integrationID": "other", "active": True, "value": {"key": "x"}}]))
            with self.assertRaises(HTTPException):
                broker.cloud_api_key(cloud)
            path.write_text(json.dumps([{"integrationID": "lithosai", "active": True, "value": {"key": "good"}}]))
            self.assertEqual(broker.cloud_api_key(cloud), "good")
            path.unlink()
            with self.assertRaises(HTTPException):
                broker.cloud_api_key(cloud)

    async def test_cloud_start_requires_configuration(self):
        broker = self.make_broker()
        broker.config.pop("cloud_agents", None)
        with self.assertRaises(HTTPException):
            await broker.start_cloud_agent("Codex cloud", "task", "/home/test")


class QuietShutdownTests(IsolatedAsyncioTestCase):
    def make_broker(self):
        broker = BrokerLifecycleTests().make_broker()
        broker.client = None
        broker.db = MagicMock()
        return broker

    async def test_shutdown_keeps_model_loaded_by_default(self):
        broker = self.make_broker()
        broker.model = AsyncMock(return_value={"replicas": 1})
        broker.set_replicas = AsyncMock()
        await broker.close()
        broker.set_replicas.assert_not_called()

    async def test_shutdown_can_unload_when_configured(self):
        broker = self.make_broker()
        broker.config["unload_model_on_shutdown"] = True
        broker.model = AsyncMock(return_value={"replicas": 1})
        broker.set_replicas = AsyncMock()
        await broker.close()
        broker.set_replicas.assert_awaited_once()


class RestartBusyTests(IsolatedAsyncioTestCase):
    def test_busy_reasons(self):
        from cli import busy_reasons as busy
        self.assertEqual(busy({"agents": [], "inference": {"active_requests": 0}, "admission": {"active_batches": []}}), [])
        self.assertEqual(len(busy({"agents": [{"status": "running"}, {"status": "completed"}], "inference": {"active_requests": 2}, "admission": {"active_batches": ["b"]}})), 3)

    def test_busy_reasons_ignore_agents_that_survive_a_restart(self):
        from cli import busy_reasons as busy
        survive = {"active_requests": 3, "agent_requests": 3, "agents_survive_restart": True}
        self.assertEqual(busy({"agents": [{"status": "running", "owner": "Codex"}, {"status": "queued", "owner": "Codex"}], "inference": survive, "admission": {"active_batches": []}}), [])
        self.assertEqual(busy({"agents": [{"status": "running", "owner": "Codex cloud"}], "inference": {**survive, "active_requests": 4}, "admission": {"active_batches": []}}), ["1 agent(s) running", "1 model request(s) in flight"])
        self.assertEqual(len(busy({"agents": [{"status": "running", "owner": "Codex"}], "inference": {**survive, "agents_survive_restart": False}, "admission": {"active_batches": []}})), 2)


class AgentUnitTests(IsolatedAsyncioTestCase):
    def make_broker(self):
        return BrokerLifecycleTests().make_broker()

    def insert_adoptable(self, broker, directory):
        import json
        spec = {"lease_id": "lease-1", "label": "Qwen", "worktree_path": str(directory / "wt"), "branch": "codex-agent-job-1", "model_name": "qwen3.8-27b", "context_length": 2048, "reasoning_level": "medium", "temperature": None, "output_limit": 512, "shared_lease_id": None, "test_command": None, "repo_root": "/home/test/repo", "started_at": 1.0}
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?)", ("lease-1", "Codex", "agent", "qwen3.8-27b", 1, 2048, 9999999999, "active", 1, 1))
        broker.db.execute("INSERT INTO agent_jobs(id,owner,workspace,lease_id,state,created,updated,context_length,task_summary,unit,spec) VALUES(?,?,?,?,?,?,?,?,?,?,?)", ("job-1", "Codex", "/home/test/repo", "lease-1", "running", 1, 1, 2048, "t", "gpu-agent-job-1", json.dumps(spec)))
        return spec

    def prepare_start(self, broker):
        broker.docker = type("Docker", (), {"info": AsyncMock(return_value={}), "stop_and_remove": AsyncMock()})()
        broker.model = AsyncMock(return_value={"name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1})
        broker.wait_model = AsyncMock()

    async def test_restart_adopts_a_live_agent_unit_and_keeps_its_lease(self):
        import tempfile
        from pathlib import Path
        import agent_units
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            spec = self.insert_adoptable(broker, Path(directory))
            self.prepare_start(broker)
            broker.run_agent = AsyncMock()
            handle = type("Handle", (), {"exit_code": lambda self: None, "active": AsyncMock(return_value=True)})()
            with patch.object(agent_units, "attach_unit", return_value=handle):
                await broker.start()
            await broker.startup_probe_task
            await asyncio.gather(*broker.agent_tasks.values())
            self.assertEqual(broker.lease("lease-1")["state"], "active")
            self.assertGreater(broker.lease("lease-1")["expires"], time.time() + 600)
            self.assertEqual(broker.agent_job("job-1")["state"], "running")
            broker.run_agent.assert_awaited_once()
            self.assertEqual(broker.run_agent.await_args.kwargs["adopt"], spec)

    async def test_restart_interrupts_an_agent_whose_unit_is_gone(self):
        import tempfile
        from pathlib import Path
        import agent_units
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            self.insert_adoptable(broker, Path(directory))
            self.prepare_start(broker)
            broker.run_agent = AsyncMock()
            handle = type("Handle", (), {"exit_code": lambda self: None, "active": AsyncMock(return_value=False)})()
            with patch.object(agent_units, "attach_unit", return_value=handle):
                await broker.start()
            await broker.startup_probe_task
            self.assertEqual(broker.lease("lease-1")["state"], "interrupted")
            self.assertEqual(broker.agent_job("job-1")["state"], "interrupted")
            broker.run_agent.assert_not_awaited()

    def insert_waiting(self, broker, job_id, request, lease_id=None, created=2):
        import json
        if lease_id:
            broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?)", (lease_id, "Codex", "agent", "qwen3.8-27b", 1, 2048, 9999999999, "active", 1, 1))
        broker.db.execute("INSERT INTO agent_jobs(id,owner,workspace,lease_id,state,created,updated,context_length,task_summary,request) VALUES(?,?,?,?,?,?,?,?,?,?)", (job_id, "Codex", "/home/test/repo", lease_id, "starting" if lease_id else "queued", created, created, 2048, "t", json.dumps(request) if request else None))

    def waiting_request(self, **changes):
        return {"model": None, "context_length": None, "context_mode": None, "model_name": "qwen3.8-27b", "planned_context_length": 2048, "planned_context_mode": "fixed", "task_prompt": "do it", "files": ["a.txt"], "test_command": None, "reasoning_level": "medium", "temperature": None, "base_ref": "abc123", **changes}

    async def test_restart_requeues_agents_that_had_not_started_and_clears_their_worktree(self):
        import subprocess
        import tempfile
        from pathlib import Path
        import agent_units
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            repo.mkdir()
            run = lambda *args: subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
            run("init", "-q")
            run("config", "user.email", "a@b")
            run("config", "user.name", "a")
            (repo / "a.txt").write_text("one\n")
            run("add", "-A")
            run("commit", "-qm", "base")
            broker.config["agent_worktree_root"] = str(root / "worktrees")
            broker.config["pi_agent_root"] = str(root / "pi")
            run("worktree", "add", "-q", "-b", "codex-agent-job-2", str(root / "worktrees" / "job-2"))
            (root / "pi" / "job-2").mkdir(parents=True)
            broker.container_spec("qwen3.8-27b").update({"backend_parameters": ["--max-model-len=8192", "--max-num-seqs=4"], "max_concurrency": 4})
            broker.config["agent_default_context_tokens"] = 2048
            self.insert_waiting(broker, "job-2", self.waiting_request(), lease_id="lease-2")
            broker.db.execute("UPDATE agent_jobs SET workspace=? WHERE id='job-2'", (str(repo),))
            self.insert_waiting(broker, "job-3", None, created=3)
            self.prepare_start(broker)
            broker.run_agent = AsyncMock()
            handle = type("Handle", (), {"exit_code": lambda self: None, "active": AsyncMock(return_value=False)})()
            with patch.object(agent_units, "attach_unit", return_value=handle):
                await broker.start()
            await broker.startup_probe_task
            await asyncio.gather(*broker.agent_tasks.values())
            job = broker.agent_job("job-2")
            self.assertEqual((job["state"], job["lease_id"], job["worktree_path"]), ("queued", None, None))
            self.assertEqual(broker.lease("lease-2")["state"], "interrupted")
            self.assertEqual(broker.agent_job("job-3")["state"], "interrupted")
            broker.run_agent.assert_awaited_once()
            args = broker.run_agent.await_args
            self.assertEqual(args.args, ("job-2", "do it", str(repo), "qwen3.8-27b", 2048, ["a.txt"], None, "medium", "fixed", None, None))
            self.assertEqual(args.kwargs, {"base_ref": "abc123"})
            self.assertFalse((root / "worktrees" / "job-2").exists())
            self.assertFalse((root / "pi" / "job-2").exists())
            branches = subprocess.run(["git", "-C", str(repo), "branch", "--list", "codex-agent-job-2"], capture_output=True, text=True).stdout
            self.assertEqual(branches.strip(), "")

    async def test_restart_requeues_an_agent_whose_unit_was_recorded_but_never_started(self):
        import agent_units
        broker = self.make_broker()
        broker.container_spec("qwen3.8-27b").update({"backend_parameters": ["--max-model-len=8192", "--max-num-seqs=4"], "max_concurrency": 4})
        broker.config["agent_default_context_tokens"] = 2048
        self.insert_waiting(broker, "job-2", self.waiting_request(), lease_id="lease-2")
        broker.db.execute("UPDATE agent_jobs SET unit='gpu-agent-job-2',spec='{}' WHERE id='job-2'")
        self.prepare_start(broker)
        broker.run_agent = AsyncMock()
        handle = type("Handle", (), {"exit_code": lambda self: None, "active": AsyncMock(return_value=False)})()
        with patch.object(agent_units, "attach_unit", return_value=handle):
            await broker.start()
        await broker.startup_probe_task
        await asyncio.gather(*broker.agent_tasks.values())
        job = broker.agent_job("job-2")
        self.assertEqual((job["state"], job["unit"], job["spec"]), ("queued", None, None))
        broker.run_agent.assert_awaited_once()

    async def test_failed_agent_keeps_a_traceback_only_for_an_unexpected_error(self):
        import tempfile
        from pathlib import Path
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            broker.config["agent_report_root"] = str(Path(directory) / "reports")
            self.insert_waiting(broker, "job-2", self.waiting_request())
            self.insert_waiting(broker, "job-3", self.waiting_request(), created=3)
            async def boom(*args, **kwargs):
                raise RuntimeError("boom")
            broker.acquire = boom
            await broker.run_agent("job-2", "do it", "/home/test/repo", "qwen3.8-27b", 2048, [], None, "medium")
            error = broker.agent_job("job-2")["error"]
            self.assertIn("boom", error)
            self.assertIn("Traceback", error)
            broker.acquire = AsyncMock(side_effect=HTTPException(409, {"code": "context_limit_exceeded", "retryable": False}))
            await broker.run_agent("job-3", "do it", "/home/test/repo", "qwen3.8-27b", 2048, [], None, "medium")
            error = broker.agent_job("job-3")["error"]
            self.assertIn("context_limit_exceeded", error)
            self.assertNotIn("Traceback", error)

    async def test_restart_does_not_requeue_an_agent_whose_unit_is_running(self):
        import agent_units
        broker = self.make_broker()
        self.insert_waiting(broker, "job-2", self.waiting_request(), lease_id="lease-2")
        self.prepare_start(broker)
        broker.run_agent = AsyncMock()
        handle = type("Handle", (), {"exit_code": lambda self: None, "active": AsyncMock(return_value=True)})()
        with patch.object(agent_units, "attach_unit", return_value=handle):
            await broker.start()
        await broker.startup_probe_task
        self.assertEqual(broker.agent_job("job-2")["state"], "interrupted")
        broker.run_agent.assert_not_awaited()

    async def test_requeued_agent_follows_a_model_change_or_fails_when_its_model_is_gone(self):
        import json
        import agent_units
        broker = self.make_broker()
        broker.container_spec("qwen3.8-27b").update({"backend_parameters": ["--max-model-len=8192", "--max-num-seqs=4"], "max_concurrency": 4})
        broker.config["agent_default_context_tokens"] = 4096
        broker.config["agent_report_root"] = "/nonexistent/reports"
        self.insert_waiting(broker, "job-2", self.waiting_request(model_name="old-model", planned_context_length=65536))
        self.insert_waiting(broker, "job-3", self.waiting_request(model="old-model", model_name="old-model"), created=3)
        self.prepare_start(broker)
        broker.run_agent = AsyncMock()
        handle = type("Handle", (), {"exit_code": lambda self: None, "active": AsyncMock(return_value=False)})()
        with patch.object(agent_units, "attach_unit", return_value=handle):
            await broker.start()
        await broker.startup_probe_task
        await asyncio.gather(*broker.agent_tasks.values())
        broker.run_agent.assert_awaited_once()
        args = broker.run_agent.await_args.args
        self.assertEqual((args[0], args[3], args[4], args[8]), ("job-2", "qwen3.8-27b", 4096, "fixed"))
        self.assertEqual(broker.agent_job("job-2")["context_length"], 4096)
        failed = broker.agent_job("job-3")
        self.assertEqual(failed["state"], "failed")
        self.assertIn("no longer fits", failed["error"])
        self.assertIn("old-model", json.dumps(failed["error"]))

    async def test_restart_moves_a_running_agent_to_the_model_that_replaced_its_own(self):
        import json
        import tempfile
        from pathlib import Path
        import agent_units
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            spec = self.insert_adoptable(broker, Path(directory))
            broker.db.execute("UPDATE agent_jobs SET spec=? WHERE id='job-1'", (json.dumps({**spec, "context_length": 8192}),))
            broker.config["container_runtime"]["models"]["new-model"] = {"container_name": "gpu-broker-new", "image": "new:prod", "host_port": 8901, "max_context_tokens": 4096}
            broker.config["codex_model_names"] = ["new-model"]
            broker.config["managed_models"] = ["new-model"]
            self.prepare_start(broker)
            broker.run_agent = AsyncMock()
            handle = type("Handle", (), {"exit_code": lambda self: None, "active": AsyncMock(return_value=True)})()
            with patch.object(agent_units, "attach_unit", return_value=handle):
                await broker.start()
            await broker.startup_probe_task
            await asyncio.gather(*broker.agent_tasks.values())
            adopted = broker.run_agent.await_args.kwargs["adopt"]
            self.assertEqual((adopted["model_name"], adopted["context_length"]), ("new-model", 4096))
            self.assertEqual(broker.lease("lease-1")["model_name"], "new-model")
            self.assertEqual(json.loads(broker.agent_job("job-1")["spec"])["model_name"], "new-model")
            self.assertEqual((broker.lease("lease-1")["context_length"], broker.agent_job("job-1")["context_length"]), (2048, 2048))
            self.assertTrue(broker.lease_accepts_model("lease-1", "new-model", "qwen3.8-27b"))
            self.assertTrue(broker.lease_accepts_model("lease-1", "new-model", "new-model"))
            self.assertFalse(broker.lease_accepts_model("lease-1", "new-model", "other-model"))
            self.assertFalse(broker.lease_accepts_model("lease-2", "new-model", "qwen3.8-27b"))

    async def test_shutdown_keeps_a_waiting_agent_queued_without_a_report(self):
        import json
        import tempfile
        from pathlib import Path
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            broker.config["agent_report_root"] = str(Path(directory) / "reports")
            broker.config["agent_runtime"] = "systemd"
            self.insert_waiting(broker, "job-2", self.waiting_request())
            self.insert_waiting(broker, "job-3", None, created=3)
            async def wait_forever(*args, **kwargs):
                await asyncio.sleep(3600)
            broker.acquire = wait_forever
            tasks = [asyncio.create_task(broker.run_agent(job, "do it", "/home/test/repo", "qwen3.8-27b", 2048, [], None, "medium")) for job in ("job-2", "job-3")]
            for _ in range(20):
                await asyncio.sleep(0)
            broker.shutting_down = True
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.assertEqual(broker.agent_job("job-2")["state"], "queued")
            self.assertEqual(broker.agent_job("job-3")["state"], "cancelled")
            self.assertFalse((Path(directory) / "reports" / "job-2.json").exists())
            self.assertTrue((Path(directory) / "reports" / "job-3.json").exists())

    async def test_adopted_agent_that_already_exited_is_finished(self):
        import json
        import subprocess
        import tempfile
        from pathlib import Path
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            repo.mkdir()
            run = lambda *args: subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
            run("init", "-q")
            run("config", "user.email", "a@b")
            run("config", "user.name", "a")
            (repo / "a.txt").write_text("one\n")
            run("add", "-A")
            run("commit", "-qm", "base")
            run("worktree", "add", "-q", "-b", "codex-agent-job-1", str(root / "wt"))
            spec = self.insert_adoptable(broker, root)
            broker.config["agent_unit_root"] = str(root / "units")
            broker.config["agent_report_root"] = str(root / "reports")
            unit_dir = root / "units" / "job-1"
            unit_dir.mkdir(parents=True)
            (unit_dir / "out").write_text(json.dumps({"type": "text", "part": {"text": "all done"}}) + "\n" + json.dumps({"type": "step_finish", "part": {"reason": "stop"}}) + "\n")
            (unit_dir / "err").write_text("")
            (unit_dir / "exit").write_text("0\n")
            broker.renew = AsyncMock()
            broker.release = AsyncMock()
            await broker.run_agent("job-1", "", str(repo), "qwen3.8-27b", 2048, [], None, "medium", adopt={**spec, "repo_root": str(repo)})
            job = broker.agent_job("job-1")
            self.assertEqual(job["state"], "completed")
            self.assertEqual(job["result"], "all done")
            self.assertTrue((root / "reports" / "job-1.json").exists())
            broker.release.assert_awaited_once()

    async def test_shutdown_while_a_finished_agent_waits_for_its_test_keeps_it_for_adoption(self):
        import json
        import subprocess
        import tempfile
        from pathlib import Path
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            repo.mkdir()
            run = lambda *args: subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
            run("init", "-q")
            run("config", "user.email", "a@b")
            run("config", "user.name", "a")
            (repo / "a.txt").write_text("one\n")
            run("add", "-A")
            run("commit", "-qm", "base")
            run("worktree", "add", "-q", "-b", "codex-agent-job-1", str(root / "wt"))
            spec = self.insert_adoptable(broker, root)
            broker.config["agent_unit_root"] = str(root / "units")
            broker.config["agent_report_root"] = str(root / "reports")
            unit_dir = root / "units" / "job-1"
            unit_dir.mkdir(parents=True)
            (unit_dir / "out").write_text(json.dumps({"type": "text", "part": {"text": "all done"}}) + "\n" + json.dumps({"type": "step_finish", "part": {"reason": "stop"}}) + "\n")
            (unit_dir / "err").write_text("")
            (unit_dir / "exit").write_text("0\n")
            broker.renew = AsyncMock()
            broker.release = AsyncMock()
            broker.__dict__["_test_slots"] = asyncio.Semaphore(1)
            await broker.test_slots.acquire()
            task = asyncio.create_task(broker.run_agent("job-1", "", str(repo), "qwen3.8-27b", 2048, [], None, "medium", adopt={**spec, "repo_root": str(repo), "test_command": "true"}))
            for _ in range(200):
                await asyncio.sleep(0.01)
                if broker.test_slots._waiters:
                    break
            self.assertTrue(broker.test_slots._waiters)
            broker.shutting_down = True
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            job = broker.agent_job("job-1")
            self.assertEqual((job["state"], job["unit"]), ("running", "gpu-agent-job-1"))
            self.assertFalse((root / "reports" / "job-1.json").exists())
            self.assertTrue((root / "wt").is_dir())
            broker.release.assert_awaited_once()
            broker.db.execute("UPDATE leases SET state='released' WHERE id='lease-1'")
            broker.test_slots.release()
            broker.shutting_down = False
            await broker.run_agent("job-1", "", str(repo), "qwen3.8-27b", 2048, [], None, "medium", adopt={**spec, "repo_root": str(repo), "test_command": "true"})
            job = broker.agent_job("job-1")
            self.assertEqual(job["state"], "completed")
            self.assertIn("Final test: passed", job["result"])
            self.assertTrue((root / "reports" / "job-1.json").exists())

    async def finish_adopted_agent(self, inflight=0, shared=None, seat_key="lease-1"):
        import json
        import subprocess
        import tempfile
        from pathlib import Path
        broker = self.make_broker()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo = root / "repo"
            repo.mkdir()
            run = lambda *args: subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
            run("init", "-q")
            run("config", "user.email", "a@b")
            run("config", "user.name", "a")
            (repo / "a.txt").write_text("one\n")
            run("add", "-A")
            run("commit", "-qm", "base")
            run("worktree", "add", "-q", "-b", "codex-agent-job-1", str(root / "wt"))
            spec = self.insert_adoptable(broker, root)
            spec["shared_lease_id"] = shared
            broker.config["agent_unit_root"] = str(root / "units")
            broker.config["agent_report_root"] = str(root / "reports")
            unit_dir = root / "units" / "job-1"
            unit_dir.mkdir(parents=True)
            (unit_dir / "out").write_text(json.dumps({"type": "text", "part": {"text": "all done"}}) + "\n" + json.dumps({"type": "step_finish", "part": {"reason": "stop"}}) + "\n")
            (unit_dir / "err").write_text("")
            (unit_dir / "exit").write_text("0\n")
            broker.renew = AsyncMock()
            broker.release = AsyncMock()
            broker.notify_session_end = MagicMock()
            broker.seats[seat_key] = {"inflight": inflight, "last": 0, "since": 0, "model": "qwen3.8-27b", "lease_id": "lease-1"}
            await broker.run_agent("job-1", "", str(repo), "qwen3.8-27b", 2048, [], None, "medium", adopt={**spec, "repo_root": str(repo)})
            self.assertEqual(broker.agent_job("job-1")["state"], "completed")
        return broker

    async def test_finished_agent_drops_its_seat_and_tells_the_engine(self):
        broker = await self.finish_adopted_agent()
        self.assertNotIn("lease-1", broker.seats)
        broker.notify_session_end.assert_called_once_with("qwen3.8-27b", "lease-1")

    async def test_finished_agent_with_a_request_in_flight_keeps_its_seat(self):
        broker = await self.finish_adopted_agent(inflight=1)
        self.assertIn("lease-1", broker.seats)
        broker.notify_session_end.assert_not_called()

    async def test_finished_agent_in_a_shared_lane_keeps_the_lane_seat(self):
        broker = await self.finish_adopted_agent(shared="group-1")
        self.assertIn("lease-1", broker.seats)
        broker.notify_session_end.assert_not_called()

    async def test_shutdown_leaves_a_running_unit_alone(self):
        import agent_units
        broker = self.make_broker()
        broker.shutting_down = True
        process = agent_units.UnitProcess("gpu-agent-x", "/nonexistent")
        process.terminate = AsyncMock()
        await broker.terminate_agent_process(process)
        process.terminate.assert_not_awaited()
        broker.shutting_down = False
        await broker.terminate_agent_process(process)
        process.terminate.assert_awaited_once()


class LimitsTests(IsolatedAsyncioTestCase):
    def make_broker(self):
        return BrokerLifecycleTests().make_broker()

    def usage(self, free):
        from collections import namedtuple
        return namedtuple("Usage", "total used free")(1000, 1000 - free, free)

    def test_disk_floor_defaults_to_twenty_gib_and_is_configurable(self):
        import tempfile
        from unittest.mock import patch
        broker = self.make_broker()
        broker.config.pop("system_disk_min_free_bytes", None)
        with tempfile.TemporaryDirectory() as tmp:
            with patch("app.shutil.disk_usage", return_value=self.usage(10 * 1073741824)):
                with self.assertRaises(HTTPException) as caught:
                    broker.check_agent_storage(tmp, dirty=False)
                self.assertEqual(caught.exception.detail["code"], "insufficient_workspace_disk")
                self.assertEqual(caught.exception.detail["requested"]["minimum_bytes"], 20 * 1073741824)
                broker.config["system_disk_min_free_bytes"] = 5 * 1073741824
                broker.check_agent_storage(tmp, dirty=False)

    def test_dirty_worktree_cap_refuses_with_oldest_listed(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        broker = self.make_broker()
        broker.config["agent_dirty_worktrees_max"] = 2
        broker.config.pop("system_disk_min_free_bytes", None)
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(2):
                directory = Path(tmp) / f"agent-{index}"
                directory.mkdir()
                (directory / "f").write_text("x" * 100)
                os.utime(directory, (1000 + index, 1000 + index))
            with patch("app.shutil.disk_usage", return_value=self.usage(100 * 1073741824)):
                with self.assertRaises(HTTPException) as caught:
                    broker.check_agent_storage(tmp)
                detail = caught.exception.detail
                self.assertEqual(detail["code"], "dirty_worktree_limit")
                self.assertTrue(detail["available"]["oldest"][0]["path"].endswith("agent-0"))
                broker.config["agent_dirty_worktrees_max"] = 3
                broker.check_agent_storage(tmp)

    async def test_model_load_refused_when_ram_is_short(self):
        from unittest.mock import patch
        broker = self.make_broker()
        broker.container_spec = lambda name: {"min_available_ram_gb": 20}
        with patch.object(type(broker), "_mem_available_gb", staticmethod(lambda: 5.0)):
            with self.assertRaises(HTTPException) as caught:
                await broker.set_replicas({"name": "qwen3.8-27b"}, 1)
        self.assertEqual(caught.exception.detail["code"], "model_ram_unavailable")
        self.assertTrue(caught.exception.detail["retryable"])

    async def test_model_load_refused_when_the_machine_does_not_meet_its_requirements(self):
        from unittest.mock import patch
        broker = self.make_broker()
        broker.container_spec = lambda name: {}
        broker.config["container_runtime"]["models"]["qwen3.8-27b"]["requires"] = {"gpus": 2, "min_vram_mb_per_gpu": 40000}
        small = {"gpus": [{"index": 0, "name": "small", "memory_mb": 12288}], "ram": {"total_gb": 32}, "cpu": {"threads": 8}, "disks": []}
        broker.model_gpus = lambda name: [0]
        with patch.object(type(broker), "probe_machine", lambda self: small):
            with self.assertRaises(HTTPException) as caught:
                await broker.set_replicas({"name": "qwen3.8-27b"}, 1)
        detail = caught.exception.detail
        self.assertEqual(detail["code"], "model_requirements_unmet")
        self.assertFalse(detail["retryable"])
        self.assertEqual(len(detail["problems"]), 2)

    def test_auto_gpu_indices_come_from_the_probe(self):
        from unittest.mock import patch
        import inventory
        import app as app_module
        detected = [{"index": 0, "name": "A", "memory_mb": 12288}, {"index": 1, "name": "B", "memory_mb": 49152}, {"index": 2, "name": "B", "memory_mb": 49152}]
        with patch.object(inventory, "probe_gpus", lambda: detected):
            indices, found = app_module.resolve_gpu_indices("auto")
        self.assertEqual(indices, [0, 1, 2])
        broker = self.make_broker()
        broker.detected_gpus = found
        self.assertEqual(broker.card_total_mb(1), 49152)
        self.assertEqual(app_module.resolve_gpu_indices([0])[0], [0])
        with patch.object(inventory, "probe_gpus", lambda: []):
            with self.assertRaises(ValueError):
                app_module.resolve_gpu_indices("auto")

    def test_drained_cards_count_as_conflicts_for_new_work_only(self):
        broker = self.make_broker()
        broker.drain_cards = {0: {"owner": "gpuq now job x", "state": "draining"}}
        broker.reserved_cards = lambda include_releasing=True: {}
        broker.model_gpus = lambda name: [0, 1]
        conflicts = broker.model_reservation_conflicts("qwen3.8-27b")
        self.assertEqual(list(conflicts), [0])
        self.assertTrue(broker.model_admission_blocked("qwen3.8-27b"))
        broker.drain_cards = {}
        self.assertEqual(broker.model_reservation_conflicts("qwen3.8-27b"), {})

    async def test_test_slots_limit_concurrent_final_tests(self):
        broker = self.make_broker()
        self.assertEqual(broker.test_slots._value, 2)
        self.assertIs(broker.test_slots, broker.test_slots)
        other = self.make_broker()
        other.config["agent_test_concurrency"] = 1
        self.assertEqual(other.test_slots._value, 1)


class UnitEnvTests(IsolatedAsyncioTestCase):
    async def test_unit_gets_full_env_from_a_private_file_not_the_command_line(self):
        import os
        import stat
        import tempfile
        from pathlib import Path
        import agent_units
        seen = []

        async def fake_run(command, timeout=30, env=None, cwd=None):
            seen.append(command)
            return 0, "", ""

        with tempfile.TemporaryDirectory() as root, patch.object(agent_units, "run_command", fake_run):
            await agent_units.launch_unit("a1", root, ["opencode", "run"], root, {"OPENCODE_CONFIG_CONTENT": '{"secret": "x y"}', "GITHUB_TOKEN": "t0k", "PATH": "/usr/bin"}, 60)
            env_file = Path(root) / "a1" / "env.sh"
            text = env_file.read_text()
            self.assertIn("export GITHUB_TOKEN=t0k", text)
            self.assertIn("OPENCODE_CONFIG_CONTENT=", text)
            self.assertEqual(stat.S_IMODE(os.stat(env_file).st_mode), 0o600)
            launched = " ".join(seen[0])
            self.assertNotIn("secret", launched)
            self.assertNotIn("t0k", launched)
            self.assertIn("source", (Path(root) / "a1" / "run.sh").read_text())
