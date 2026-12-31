import asyncio
import json
import time
import unittest
from unittest import mock
from unittest.mock import AsyncMock

import app as broker_module
import test_broker_direct_runtime as base
from app import HTTPException, LeaseRequest


QWEN = "qwen3.8-27b"
INK = "single-card-model"


class CardReservationTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self, loaded=None):
        broker = base.DirectRuntimeTests.make_broker(None)
        broker.gpu_indices = [0, 1]
        broker.config["managed_models"] = [QWEN, INK]
        broker.config["codex_model_names"] = [QWEN, INK]
        broker.config["container_runtime"] = {"models": {QWEN: {"backend": "openai", "max_context_tokens": 2048, "max_concurrency": 4}, INK: {"backend": "vllm", "gpu_indices": [1]}}}
        self.loaded = dict(loaded or {QWEN: 0, INK: 0})
        self.stopped = []

        async def model(name):
            count = self.loaded.get(name, 0)
            return {"id": name, "name": name, "replicas": count, "ready_replicas": count, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=4"]}

        async def set_replicas(model, replicas):
            if not replicas:
                self.stopped.append(model["name"])
            self.loaded[model["name"]] = replicas

        broker.model = model
        broker.set_replicas = set_replicas
        broker.wait_model = AsyncMock()
        broker.sample_external = AsyncMock()
        broker.require_artifacts = AsyncMock()
        broker.ensure_recent_pressure = AsyncMock()
        broker.measure_capacity = AsyncMock(return_value={"capacity_estimate": [{"external_reserve_satisfied": True, "available_llm_budget_bytes": 10 ** 12, "external_process_bytes": 0}], "windows_gpu": {"available": True}})
        return broker

    def add_lease(self, broker, model_name, lease_id="lease-1"):
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?)", (lease_id, "Codex", "agent", model_name, 1, 128, 9999999999, "active", 1, 1))

    def lease_request(self, model_name):
        return LeaseRequest(owner="Codex", kind="agent", model_name=model_name, context_length=2048)

    async def test_single_card_reserve_while_single_card_model_serves_on_the_other_card(self):
        broker = self.make_broker({QWEN: 0, INK: 1})
        self.add_lease(broker, INK)
        reservation = await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        self.assertEqual(reservation["state"], "active")
        self.assertEqual(reservation["gpus"], [0])
        self.assertFalse(broker.draining)
        self.assertEqual(self.stopped, [])
        self.assertEqual(broker.lease("lease-1")["state"], "active")
        lease = await broker.acquire(self.lease_request(INK))
        self.assertEqual(lease["model"], INK)
        with self.assertRaises(HTTPException) as caught:
            await broker.acquire(self.lease_request(QWEN))
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(caught.exception.detail["code"], "service_draining")
        self.assertTrue(caught.exception.detail["retryable"])
        self.assertEqual(caught.exception.detail["available"]["reserved_gpus"][0]["gpu"], 0)
        self.assertEqual(caught.exception.detail["available"]["reserved_gpus"][0]["owner"], "studio")

    async def test_single_card_model_work_blocks_its_card_but_not_the_other(self):
        broker = self.make_broker({QWEN: 0, INK: 1})
        self.add_lease(broker, INK)
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("studio", 900, gpus=[1])
        self.assertEqual(caught.exception.detail["code"], "gpu_admission_busy")
        self.assertEqual(caught.exception.detail["active_leases"], ["lease-1"])
        with self.assertRaises(HTTPException):
            await broker.reserve_photo_gpu("studio", 900)
        self.assertEqual(self.loaded[INK], 1)
        self.assertEqual(broker.db.execute("SELECT COUNT(*) FROM photo_gpu_reservations WHERE state IN ('starting','active')").fetchone()[0], 0)

    async def test_now_reservation_waits_for_llm_work_and_drains_new_admissions(self):
        broker = self.make_broker({QWEN: 0, INK: 1})
        broker.config["now_reservation_wait_seconds"] = 5
        self.add_lease(broker, INK)
        task = asyncio.create_task(broker.reserve_photo_gpu("studio", 900, gpus=[1], reservation_class="now"))
        await asyncio.sleep(0.3)
        self.assertFalse(task.done())
        self.assertIn(1, broker.model_reservation_conflicts(INK))
        broker.db.execute("UPDATE leases SET state='released'")
        reservation = await asyncio.wait_for(task, 4)
        self.assertEqual(reservation["gpus"], [1])
        self.assertEqual(reservation["reservation_class"], "now")
        row = broker.db.execute("SELECT reservation_class FROM photo_gpu_reservations WHERE id=?", (reservation["reservation_id"],)).fetchone()
        self.assertEqual(row[0], "now")
        self.assertNotIn("reservation_waiter", str(getattr(broker, "drain_cards", {})))

    async def test_now_reservation_gives_up_after_the_limit_and_clears_the_drain(self):
        broker = self.make_broker({QWEN: 0, INK: 1})
        broker.config["now_reservation_wait_seconds"] = 0.5
        self.add_lease(broker, INK)
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("studio", 900, gpus=[1], reservation_class="now")
        self.assertEqual(caught.exception.detail["code"], "gpu_admission_busy")
        self.assertIn("waited_seconds", caught.exception.detail)
        self.assertEqual(getattr(broker, "drain_cards", {}), {})

    async def test_now_reservation_is_not_blocked_by_an_agent_still_waiting_for_a_lease(self):
        broker = self.make_broker({QWEN: 0, INK: 1})
        broker.db.execute("INSERT INTO agent_jobs(id,owner,workspace,state,created,updated) VALUES(?,?,?,?,?,?)", ("job-1", "Codex", "/tmp", "queued", 1, 1))
        broker.agent_models = {"job-1": INK}
        reservation = await asyncio.wait_for(broker.reserve_photo_gpu("studio", 900, gpus=[1], reservation_class="now"), 3)
        self.assertEqual(reservation["gpus"], [1])

    async def test_two_waiting_now_reservations_keep_separate_drains(self):
        broker = self.make_broker({QWEN: 0, INK: 1})
        broker.config["now_reservation_wait_seconds"] = 3
        self.add_lease(broker, INK)
        first = asyncio.create_task(broker.reserve_photo_gpu("gpuq", 900, reservation_id="a" * 32, gpus=[1], reservation_class="now"))
        await asyncio.sleep(0.2)
        markers = dict(broker.drain_cards)
        self.assertEqual(markers[1]["reservation_waiter"], "a" * 32)
        broker.db.execute("UPDATE leases SET state='released'")
        await asyncio.wait_for(first, 3)
        self.assertEqual(broker.drain_cards, {})

    async def test_normal_reservation_still_fails_at_once(self):
        broker = self.make_broker({QWEN: 0, INK: 1})
        self.add_lease(broker, INK)
        with self.assertRaises(HTTPException):
            await asyncio.wait_for(broker.reserve_photo_gpu("studio", 900, gpus=[1]), 0.5)

    async def test_queued_single_card_model_agent_blocks_card_one_only(self):
        broker = self.make_broker()
        broker.db.execute("INSERT INTO agent_jobs(id,owner,workspace,state,created,updated) VALUES(?,?,?,?,?,?)", ("job-1", "Codex", "/tmp", "queued", 1, 1))
        broker.agent_models = {"job-1": INK}
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("studio", 900, gpus=[1])
        self.assertEqual(caught.exception.detail["active_jobs"], ["job-1"])
        reservation = await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        self.assertEqual(reservation["gpus"], [0])

    async def test_reserving_a_card_unloads_only_models_on_it(self):
        broker = self.make_broker({QWEN: 1, INK: 0})
        reservation = await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        self.assertEqual(self.stopped, [QWEN])
        self.assertEqual(reservation["gpus"], [0])
        await broker.release_photo_gpu(reservation["reservation_id"])
        broker2 = self.make_broker({QWEN: 0, INK: 1})
        await broker2.reserve_photo_gpu("studio", 900, gpus=[0])
        self.assertEqual(self.stopped, [])
        self.assertEqual(self.loaded[INK], 1)

    async def test_overlapping_request_is_refused_with_holder(self):
        broker = self.make_broker()
        first = await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("trellis", 900, gpus=[0])
        detail = caught.exception.detail
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(detail["code"], "gpu_admission_busy")
        self.assertEqual(detail["held_gpus"], [{"gpu": 0, "reservation_id": first["reservation_id"], "owner": "studio", "state": "active", "expires_at": first["expires_at"]}])
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("legacy", 900)
        self.assertEqual(caught.exception.detail["code"], "gpu_admission_busy")
        self.assertFalse(broker.draining)

    async def test_partial_request_during_full_reservation_names_the_holder(self):
        broker = self.make_broker()
        full = await broker.reserve_photo_gpu("studio", 900)
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("trellis", 900, gpus=[1])
        self.assertEqual(caught.exception.detail["service_state"], "draining")
        self.assertEqual(caught.exception.detail["held_gpus"][0]["reservation_id"], full["reservation_id"])

    async def test_two_disjoint_reservations_block_both_models(self):
        broker = self.make_broker()
        first = await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        second = await broker.reserve_photo_gpu("trellis", 900, gpus=[1])
        self.assertFalse(broker.draining)
        cards = broker.reserved_cards()
        self.assertEqual(cards[0]["reservation_id"], first["reservation_id"])
        self.assertEqual(cards[1]["reservation_id"], second["reservation_id"])
        for name in (QWEN, INK):
            with self.assertRaises(HTTPException) as caught:
                await broker.acquire(self.lease_request(name))
            self.assertEqual(caught.exception.detail["code"], "service_draining")
        await broker.release_photo_gpu(second["reservation_id"])
        lease = await broker.acquire(self.lease_request(INK))
        self.assertEqual(lease["model"], INK)

    async def test_partial_release_then_full_release(self):
        broker = self.make_broker()
        reservation = await broker.reserve_photo_gpu("studio", 900)
        rid = reservation["reservation_id"]
        self.assertTrue(broker.draining)
        changed = broker.capacity_changed
        result = await broker.release_photo_gpu_cards(rid, [1], owner="studio")
        self.assertEqual(result["gpus"], [0])
        self.assertEqual(result["released_gpus"], [1])
        self.assertEqual(result["state"], "active")
        self.assertTrue(changed.is_set())
        self.assertFalse(broker.draining)
        self.assertIsNone(broker.drain_owner)
        self.assertEqual(sorted(broker.reserved_cards()), [0])
        lease = await broker.acquire(self.lease_request(INK))
        await broker.release(lease["lease_id"])
        with self.assertRaises(HTTPException):
            await broker.acquire(self.lease_request(QWEN))
        renewed = await broker.renew_photo_gpu(rid, 1200)
        self.assertEqual(renewed["gpus"], [0])
        with self.assertRaises(HTTPException) as caught:
            await broker.release_photo_gpu_cards(rid, [1])
        self.assertEqual(caught.exception.status_code, 422)
        with self.assertRaises(HTTPException) as caught:
            await broker.release_photo_gpu_cards(rid, [0], owner="someone")
        self.assertEqual(caught.exception.detail["code"], "photo_gpu_reservation_owner_mismatch")
        changed = broker.capacity_changed
        final = await broker.release_photo_gpu_cards(rid, [0])
        self.assertEqual(final["state"], "released")
        self.assertEqual(final["gpus"], [])
        self.assertTrue(changed.is_set())
        self.assertEqual(broker.reserved_cards(), {})
        lease = await broker.acquire(self.lease_request(QWEN))
        self.assertEqual(lease["model"], QWEN)

    async def test_released_cards_stay_blocked_until_unload_finishes(self):
        broker = self.make_broker()
        entered = asyncio.Event()
        finish = asyncio.Event()

        async def unload(gpus=None):
            entered.set()
            await finish.wait()

        broker._unload_model_for_photo = unload
        rid = "d" * 32
        reserve_task = asyncio.create_task(broker.reserve_photo_gpu("studio", 900, rid, gpus=[1]))
        await asyncio.wait_for(entered.wait(), 1)
        release_task = asyncio.create_task(broker.release_photo_gpu(rid))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertFalse(release_task.done())
        self.assertEqual(broker.reserved_cards()[1]["state"], "releasing")
        self.assertTrue(broker.model_admission_blocked(INK))
        finish.set()
        with self.assertRaises(HTTPException):
            await reserve_task
        await asyncio.wait_for(release_task, 1)
        self.assertFalse(broker.model_admission_blocked(INK))

    async def test_explicit_all_cards_takes_the_legacy_path(self):
        broker = self.make_broker()
        broker._ensure_card_schema()
        broker._unload_model_for_photo = AsyncMock(return_value={"unloaded": True})
        reservation = await broker.reserve_photo_gpu("studio", 900, gpus=[1, 0])
        self.assertEqual(reservation["gpus"], [0, 1])
        self.assertTrue(broker.draining)
        self.assertEqual(broker.drain_owner, reservation["reservation_id"])
        broker._unload_model_for_photo.assert_awaited_once_with()
        self.assertIsNone(broker.db.execute("SELECT gpus FROM photo_gpu_reservations").fetchone()["gpus"])
        await broker.release_photo_gpu(reservation["reservation_id"])
        self.assertFalse(broker.draining)

    async def test_expiry_of_one_of_two_reservations(self):
        broker = self.make_broker()
        first = await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        second = await broker.reserve_photo_gpu("trellis", 900, gpus=[1])
        changed = broker.capacity_changed
        broker.db.execute("UPDATE photo_gpu_reservations SET expires=? WHERE id=?", (time.time() - 1, first["reservation_id"]))
        broker._expire_photo_reservation()
        self.assertTrue(changed.is_set())
        states = dict(broker.db.execute("SELECT id,state FROM photo_gpu_reservations").fetchall())
        self.assertEqual(states[first["reservation_id"]], "expired")
        self.assertEqual(states[second["reservation_id"]], "active")
        self.assertEqual(sorted(broker.reserved_cards()), [1])
        with self.assertRaises(HTTPException):
            await broker.renew_photo_gpu(first["reservation_id"])
        renewed = await broker.renew_photo_gpu(second["reservation_id"])
        self.assertEqual(renewed["gpus"], [1])
        self.assertFalse(broker.draining)

    async def test_idempotent_retry_returns_the_same_reservation(self):
        broker = self.make_broker({QWEN: 1, INK: 0})
        rid = "e" * 32
        first = await broker.reserve_photo_gpu("studio", 900, rid, gpus=[0])
        second = await broker.reserve_photo_gpu("studio", 900, rid, gpus=[0])
        third = await broker.reserve_photo_gpu("studio", 900, rid)
        self.assertEqual(first["reservation_id"], second["reservation_id"])
        self.assertEqual(second["gpus"], [0])
        self.assertEqual(third["gpus"], [0])
        self.assertEqual(self.stopped, [QWEN])
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("other", 900, rid, gpus=[0])
        self.assertEqual(caught.exception.detail["code"], "photo_gpu_reservation_owner_mismatch")

    async def test_partial_ram_wait_holds_cards_and_resumes(self):
        broker = self.make_broker()
        broker.photo_ram_poll_seconds = 0.01
        broker._mem_available_gb = lambda: 4.0
        broker._top_memory_processes = lambda limit=5: []
        rid = "f" * 32
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("studio", 900, rid, 36, 0, gpus=[1])
        self.assertEqual(caught.exception.detail["code"], "photo_gpu_ram_unavailable")
        self.assertEqual(broker.reserved_cards()[1]["state"], "starting")
        self.assertTrue(broker.current_photo_reservation([1])["held"])
        self.assertFalse(broker.current_photo_reservation([0])["held"])
        broker._mem_available_gb = lambda: 40.0
        reservation = await broker.reserve_photo_gpu("studio", 900, rid, 36, 60, gpus=[1])
        self.assertEqual(reservation["state"], "active")
        self.assertEqual(reservation["gpus"], [1])

    async def test_current_with_and_without_gpus(self):
        broker = self.make_broker()
        broker._mem_available_gb = lambda: 50.0
        idle = broker.current_gpu_reservations()
        self.assertFalse(idle["held"])
        self.assertEqual(idle["cards"], {"0": None, "1": None})
        reservation = await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        everything = broker.current_gpu_reservations()
        self.assertTrue(everything["held"])
        self.assertEqual(everything["owner"], "studio")
        self.assertEqual(everything["reservations"], [{"id": reservation["reservation_id"], "owner": "studio", "state": "active", "gpus": [0], "expires_at": reservation["expires_at"]}])
        self.assertEqual(everything["cards"]["0"]["reservation_id"], reservation["reservation_id"])
        self.assertIsNone(everything["cards"]["1"])
        self.assertFalse(broker.current_gpu_reservations([1])["held"])
        self.assertTrue(broker.current_gpu_reservations([0, 1])["held"])
        with mock.patch.object(broker_module, "broker", broker):
            self.assertFalse((await broker_module.photo_gpu_reservation_current("1"))["held"])
            self.assertTrue((await broker_module.photo_gpu_reservation_current("0,1"))["held"])
            self.assertTrue((await broker_module.photo_gpu_reservation_current(None))["held"])
            with self.assertRaises(HTTPException) as caught:
                await broker_module.photo_gpu_reservation_current("7")
            self.assertEqual(caught.exception.status_code, 422)
            with self.assertRaises(HTTPException):
                await broker_module.photo_gpu_reservation_current("x")

    async def test_invalid_gpu_lists_are_rejected(self):
        broker = self.make_broker()
        for gpus in ([], [0, 0], [2], [True], ["0"]):
            with self.assertRaises(HTTPException) as caught:
                await broker.reserve_photo_gpu("studio", 900, gpus=gpus)
            self.assertEqual(caught.exception.status_code, 422)
        with self.assertRaises(Exception):
            broker_module.PhotoReservationRequest(owner="studio", gpus=[])
        self.assertEqual(broker_module.PhotoReservationRequest(owner="studio").gpus, None)

    async def test_legacy_rows_read_as_all_cards_and_schema_migrates(self):
        broker = self.make_broker()
        now = time.time()
        broker.db.execute("INSERT INTO photo_gpu_reservations(id,owner,expires,state,created,updated) VALUES(?,?,?,?,?,?)", ("old", "studio", now + 60, "active", now, now))
        self.assertEqual(broker._active_photo_reservation()["gpus"], [0, 1])
        self.assertEqual(sorted(broker.reserved_cards()), [0, 1])
        broker.db.execute("UPDATE photo_gpu_reservations SET state='released'")
        await broker.reserve_photo_gpu("a", 900, gpus=[0])
        await broker.reserve_photo_gpu("b", 900, gpus=[1])
        columns = {row["name"] for row in broker.db.execute("PRAGMA table_info(photo_gpu_reservations)")}
        self.assertIn("gpus", columns)
        indexes = [row["name"] for row in broker.db.execute("PRAGMA index_list(photo_gpu_reservations)")]
        self.assertNotIn("active_photo_gpu_reservation", indexes)
        self.assertEqual(broker.db.execute("SELECT COUNT(*) FROM photo_gpu_reservations WHERE state='active'").fetchone()[0], 2)

    async def test_runtime_maintenance_refuses_while_a_card_is_reserved(self):
        broker = self.make_broker()
        await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        with self.assertRaises(HTTPException) as caught:
            await broker.acquire_runtime_maintenance("ops", "1" * 32)
        self.assertEqual(caught.exception.detail["code"], "runtime_maintenance_busy")

    async def test_unload_proceeds_during_partial_reservation(self):
        broker = self.make_broker()
        await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        broker.unload_all_models = AsyncMock()
        result = await broker.unload_model(False, 0)
        self.assertNotIn("photo_gpu_reservation", result)
        self.assertNotEqual(broker.drain_owner, "unload")

    async def test_unload_refuses_during_full_reservation(self):
        broker = self.make_broker()
        await broker.reserve_photo_gpu("studio", 900)
        result = await broker.unload_model(False, 0)
        self.assertFalse(result["unloaded"])

    async def test_agent_start_checks_model_cards(self):
        broker = self.make_broker()
        await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        with self.assertRaises(HTTPException) as caught:
            await broker.start_agent("Codex", "task", "/tmp")
        self.assertEqual(caught.exception.detail["code"], "service_draining")
        with self.assertRaises(HTTPException) as caught:
            await broker.start_agent("Codex", "task", "/tmp", model=INK)
        self.assertEqual(caught.exception.status_code, 422)
        self.assertIn("Workspace", str(caught.exception.detail))
        with self.assertRaises(HTTPException) as caught:
            await broker.start_agent("Codex", "task", "/tmp", model="gpt")
        self.assertEqual(caught.exception.detail["code"], "model_unavailable")
        with self.assertRaises(HTTPException) as caught:
            await broker.start_agents("Codex", [{"task": "a"}, {"task": "b"}], "/tmp", model=QWEN)
        self.assertEqual(caught.exception.detail["code"], "service_draining")

    async def test_card_states_show_holder_and_model(self):
        broker = self.make_broker({QWEN: 0, INK: 1})
        reservation = await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        cards = broker.card_states([await broker.model(QWEN), await broker.model(INK)])
        self.assertEqual(cards[0]["gpu"], 0)
        self.assertEqual(cards[0]["reserved_by"]["reservation_id"], reservation["reservation_id"])
        self.assertIsNone(cards[0]["model"])
        self.assertIsNone(cards[1]["reserved_by"])
        self.assertEqual(cards[1]["model"], INK)
        self.assertTrue(cards[1]["model_ready"])


class BatchModelTests(unittest.IsolatedAsyncioTestCase):
    def make(self):
        import test_batch
        from batch import BatchManager
        from types import SimpleNamespace

        broker = test_batch.RunningBroker()
        broker.config["codex_model_names"] = ["test-model", "other-model"]
        broker.models = []
        original = broker.acquire

        async def acquire(spec):
            broker.models.append(spec.model_name)
            return await original(spec)

        broker.acquire = acquire
        return broker, BatchManager(broker, SimpleNamespace)

    async def test_items_run_grouped_by_model(self):
        broker, manager = self.make()
        try:
            items = [{"item_id": "a", "prompt": "A"}, {"item_id": "b", "prompt": "B", "model": "other-model"}, {"item_id": "c", "prompt": "C", "model": "test-model"}]
            batch = await manager.submit("Codex", items)
            self.assertEqual(manager.batch_models(batch["batch_id"]), ["other-model", "test-model"])
            await manager.tasks[batch["batch_id"]]
            result = manager.snapshot(batch["batch_id"])
            self.assertEqual(result["state"], "succeeded")
            self.assertEqual(broker.models, ["test-model", "other-model"])
            self.assertEqual(broker.released, ["1", "2"])
            self.assertEqual([item["model"] for item in result["items"]], ["test-model", "other-model", "test-model"])
            self.assertEqual({call[1]["model"] for call in broker.proxy_calls}, {"test-model", "other-model"})
        finally:
            broker.db.close()

    async def test_unknown_item_model_is_rejected_and_blocked_model_refused(self):
        broker, manager = self.make()
        try:
            with self.assertRaises(HTTPException) as caught:
                await manager.submit("Codex", [{"item_id": "a", "prompt": "A", "model": "gpt"}])
            self.assertEqual(caught.exception.status_code, 422)
            broker.model_reservation_conflicts = lambda name: {1: {}} if name == "other-model" else {}
            with self.assertRaises(HTTPException) as caught:
                await manager.submit("Codex", [{"item_id": "a", "prompt": "A", "model": "other-model"}])
            self.assertEqual(caught.exception.detail["code"], "service_draining")
            batch = await manager.submit("Codex", [{"item_id": "a", "prompt": "A"}])
            await manager.tasks[batch["batch_id"]]
            self.assertEqual(manager.snapshot(batch["batch_id"])["state"], "succeeded")
        finally:
            broker.db.close()


class McpWiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_reservation_tools_are_registered_and_forward(self):
        names = {tool.name for tool in broker_module.mcp._tool_manager.list_tools()}
        self.assertTrue({"gpu_reserve", "gpu_reservation_renew", "gpu_release"} <= names)
        fake = mock.Mock()
        fake.reserve_photo_gpu = AsyncMock(return_value={"reservation_id": "r"})
        fake.renew_photo_gpu = AsyncMock(return_value={"state": "active"})
        fake.release_photo_gpu_cards = AsyncMock(return_value={"state": "released"})
        with mock.patch.object(broker_module, "broker", fake):
            await broker_module.gpu_reserve("studio", [0], 600, "a" * 32)
            fake.reserve_photo_gpu.assert_awaited_once_with("studio", 600, "a" * 32, gpus=[0], reservation_class="normal")
            await broker_module.gpu_reservation_renew("a" * 32, 300)
            fake.renew_photo_gpu.assert_awaited_once_with("a" * 32, 300)
            await broker_module.gpu_release("a" * 32, [1], "studio")
            fake.release_photo_gpu_cards.assert_awaited_once_with("a" * 32, [1], "studio")
            with self.assertRaises(HTTPException):
                await broker_module.gpu_reserve("studio", None, 5)
            with self.assertRaises(HTTPException):
                await broker_module.gpu_reserve("studio", None, 600, "bad")

    def test_http_aliases_are_routed(self):
        routes = {(route.path, method) for route in broker_module.app.routes for method in getattr(route, "methods", ())}
        for prefix in ("/v1/photo-gpu-reservations", "/v1/gpu-reservations"):
            self.assertIn((prefix, "POST"), routes)
            self.assertIn((prefix + "/current", "GET"), routes)
            self.assertIn((prefix + "/{reservation_id}/renew", "POST"), routes)
            self.assertIn((prefix + "/{reservation_id}/release", "POST"), routes)
            self.assertIn((prefix + "/{reservation_id}", "DELETE"), routes)

    async def test_http_partial_release_forwards_cards(self):
        fake = mock.Mock()
        fake.release_photo_gpu_cards = AsyncMock(return_value={"state": "active"})
        with mock.patch.object(broker_module, "broker", fake):
            await broker_module.photo_gpu_reservation_partial_release("a" * 32, broker_module.PhotoReservationPartialRelease(gpus=[1], owner="studio"))
            fake.release_photo_gpu_cards.assert_awaited_with("a" * 32, [1], "studio")
            await broker_module.photo_gpu_reservation_partial_release("a" * 32, None)
            fake.release_photo_gpu_cards.assert_awaited_with("a" * 32, None, None)

    async def test_http_request_parsing(self):
        import httpx
        broker = CardReservationTests.make_broker(CardReservationTests(), None)
        broker._mem_available_gb = lambda: 50.0
        transport = httpx.ASGITransport(app=broker_module.app)
        with mock.patch.object(broker_module, "broker", broker):
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                self.assertEqual((await client.post("/v1/gpu-reservations", json={"owner": "studio", "gpus": []})).status_code, 422)
                self.assertEqual((await client.post("/v1/gpu-reservations", json={"owner": "studio", "gpus": [5]})).status_code, 422)
                created = await client.post("/v1/gpu-reservations", json={"owner": "studio", "gpus": [1]})
                self.assertEqual(created.status_code, 200)
                rid = created.json()["reservation_id"]
                current = (await client.get("/v1/photo-gpu-reservations/current", params={"gpus": "1"})).json()
                self.assertTrue(current["held"])
                self.assertEqual(current["cards"]["1"]["reservation_id"], rid)
                self.assertFalse((await client.get("/v1/gpu-reservations/current?gpus=0")).json()["held"])
                released = await client.post(f"/v1/gpu-reservations/{rid}/release")
                self.assertEqual(released.json()["state"], "released")
                self.assertFalse((await client.get("/v1/gpu-reservations/current")).json()["held"])

    async def test_agent_tools_forward_model(self):
        fake = mock.Mock()
        fake.start_agent = AsyncMock(return_value={})
        fake.start_agents = AsyncMock(return_value={})
        with mock.patch.object(broker_module, "broker", fake):
            await broker_module.gpu_agent_start("task", "/tmp", task_summary="Test: Review code", model=INK)
            self.assertEqual(fake.start_agent.await_args.kwargs["model"], INK)
            self.assertEqual(fake.start_agent.await_args.kwargs["task_summary"], "Test: Review code")
            tasks = [{"task": "a", "task_summary": "Test: Review queue"}, {"task": "b", "task_summary": "Test: Read report"}]
            await broker_module.gpu_agents_start(tasks, "/tmp", model=INK)
            self.assertEqual(fake.start_agents.await_args.args[1], tasks)
            self.assertEqual(fake.start_agents.await_args.args[-1], INK)

    def test_instructions_describe_both_models_and_reservations(self):
        text = broker_module.MCP_INSTRUCTIONS
        for phrase in ("gpu_reserve", "gpu_release"):
            self.assertIn(phrase, text)
        self.assertIn("model", json.dumps(broker_module.gpu_batch_submit.__doc__))


if __name__ == "__main__":
    unittest.main()


class BackgroundReservationTests(unittest.IsolatedAsyncioTestCase):
    make_broker = CardReservationTests.make_broker
    lease_request = CardReservationTests.lease_request
    add_lease = CardReservationTests.add_lease

    async def test_normal_reservation_marks_background_holder_and_takes_cards_after_grace(self):
        broker = self.make_broker({QWEN: 0, INK: 0})
        broker.config["background_reservation_grace_seconds"] = 60
        held = await broker.reserve_photo_gpu("trainer", 900, gpus=[1], reservation_class="background")
        self.assertEqual(held["preemptible"]["grace_seconds"], 60)
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("studio", 900, gpus=[1])
        self.assertEqual(caught.exception.detail["preempting"][0]["reservation_id"], held["reservation_id"])
        with self.assertRaises(HTTPException) as renewed:
            await broker.renew_photo_gpu(held["reservation_id"], 900)
        self.assertEqual(renewed.exception.status_code, 409)
        self.assertEqual(renewed.exception.detail["code"], "reservation_preempted")
        self.assertEqual(renewed.exception.detail["requested_by"], "studio")
        broker.db.execute("UPDATE photo_gpu_reservations SET preempt_at=? WHERE id=?", (time.time() - 1, held["reservation_id"]))
        reservation = await broker.reserve_photo_gpu("studio", 900, gpus=[1])
        self.assertEqual(reservation["state"], "active")
        state = broker.db.execute("SELECT state FROM photo_gpu_reservations WHERE id=?", (held["reservation_id"],)).fetchone()[0]
        self.assertEqual(state, "preempted")
        with self.assertRaises(HTTPException) as late:
            await broker.renew_photo_gpu(held["reservation_id"], 900)
        self.assertEqual(late.exception.detail["code"], "reservation_preempted")

    async def test_holder_may_release_during_grace(self):
        broker = self.make_broker({QWEN: 0, INK: 0})
        held = await broker.reserve_photo_gpu("trainer", 900, gpus=[1], reservation_class="background")
        with self.assertRaises(HTTPException):
            await broker.reserve_photo_gpu("studio", 900, gpus=[1])
        await broker.release_photo_gpu(held["reservation_id"])
        reservation = await broker.reserve_photo_gpu("studio", 900, gpus=[1])
        self.assertEqual(reservation["gpus"], [1])

    async def test_background_does_not_preempt_background(self):
        broker = self.make_broker({QWEN: 0, INK: 0})
        held = await broker.reserve_photo_gpu("trainer", 900, gpus=[1], reservation_class="background")
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("other", 900, gpus=[1], reservation_class="background")
        self.assertNotIn("preempting", caught.exception.detail)
        renewed = await broker.renew_photo_gpu(held["reservation_id"], 900)
        self.assertEqual(renewed["state"], "active")

    async def test_normal_reservation_is_not_preempted(self):
        broker = self.make_broker({QWEN: 0, INK: 0})
        held = await broker.reserve_photo_gpu("studio", 900, gpus=[1])
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("other", 900, gpus=[1])
        self.assertNotIn("preempting", caught.exception.detail)
        self.assertEqual((await broker.renew_photo_gpu(held["reservation_id"], 900))["state"], "active")

    async def test_llm_demand_marks_background_holder(self):
        broker = self.make_broker({QWEN: 0, INK: 0})
        held = await broker.reserve_photo_gpu("trainer", 900, gpus=[1], reservation_class="background")
        with self.assertRaises(HTTPException):
            await broker.acquire(self.lease_request(INK))
        row = broker.db.execute("SELECT preempted_by FROM photo_gpu_reservations WHERE id=?", (held["reservation_id"],)).fetchone()
        self.assertEqual(row[0], f"llm:{INK}")

    async def test_now_reservation_waits_through_the_grace(self):
        broker = self.make_broker({QWEN: 0, INK: 0})
        broker.config["background_reservation_grace_seconds"] = 0.5
        broker.config["now_reservation_wait_seconds"] = 0.1
        held = await broker.reserve_photo_gpu("trainer", 900, gpus=[1], reservation_class="background")
        reservation = await asyncio.wait_for(broker.reserve_photo_gpu("urgent", 900, gpus=[1], reservation_class="now"), 40)
        self.assertEqual(reservation["gpus"], [1])
        state = broker.db.execute("SELECT state FROM photo_gpu_reservations WHERE id=?", (held["reservation_id"],)).fetchone()[0]
        self.assertEqual(state, "preempted")

    async def test_background_is_left_alone_when_another_holder_still_blocks(self):
        broker = self.make_broker({QWEN: 0, INK: 0})
        await broker.reserve_photo_gpu("studio", 900, gpus=[0])
        held = await broker.reserve_photo_gpu("trainer", 900, gpus=[1], reservation_class="background")
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("other", 900, gpus=[0, 1])
        self.assertNotIn("preempting", caught.exception.detail)
        self.assertEqual((await broker.renew_photo_gpu(held["reservation_id"], 900))["state"], "active")

    async def test_background_is_left_alone_while_llm_work_blocks_a_normal_request(self):
        broker = self.make_broker({QWEN: 0, INK: 0})
        held = await broker.reserve_photo_gpu("trainer", 900, gpus=[1], reservation_class="background")
        self.add_lease(broker, QWEN)
        self.assertEqual(broker._yield_background("normal", [0, 1], "other"), [])
        self.assertEqual((await broker.renew_photo_gpu(held["reservation_id"], 900))["state"], "active")
