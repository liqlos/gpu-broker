import unittest
import unittest.mock
from unittest.mock import AsyncMock, MagicMock

import app
from app import HTTPException
import test_broker_direct_runtime as base
from test_broker_direct_runtime import TokenClient

K = 1024
BODY = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1000, "tools": [{"type": "function", "function": {"name": "bash"}}]}


class LedgerTests(unittest.IsolatedAsyncioTestCase):
    def make(self, pool=1290240, seats=32, max_len=1048576, prompt=500):
        broker = base.DirectRuntimeTests.make_broker(None)
        broker.config["context_ledger"] = True
        broker.config["conversation_seats"] = seats
        broker.config["inference_capacity_wait_seconds"] = 0
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "vllm", "max_context_tokens": max_len, "max_concurrency": seats}}}
        broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1, "backend_parameters": [f"--max-model-len={max_len}", f"--max-num-seqs={seats}"]})
        broker.kv_capacity_tokens = AsyncMock(return_value=pool)
        broker.kv_capacity_by_model = {"qwen3.8-27b": pool}
        broker.client = TokenClient(prompt)
        broker.notify_session_end = MagicMock()
        return broker

    def lease(self, broker, lease_id, window=None):
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated,context_mode) VALUES(?,?,?,?,?,?,?,?,?,?,?)", (lease_id, "Codex", "agent", "qwen3.8-27b", 1, window, 9999999999, "active", 1, 1, "fixed" if window else "remaining"))
        return lease_id

    async def call(self, broker, lease_id, seat=None, window=None, body=None):
        counted = {} if window is None else {"seat_window": window}
        call_id = (await broker.reserve_inference(lease_id, dict(body or BODY), "chat/completions", counted=counted, seat_key=seat))[0]
        broker.release_inference_reservation(call_id)
        return counted

    async def refused(self, broker, lease_id, seat=None, window=None, body=None, leave=True):
        counted = {} if window is None else {"seat_window": window}
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_inference(lease_id, dict(body or BODY), "chat/completions", counted=counted, seat_key=seat)
        if leave:
            broker.seat_queue.pop(counted.get("seat_ticket"), None)
        return caught.exception

    async def test_a_300k_window_is_held_until_its_release_and_then_returns_to_the_pool(self):
        broker = self.make(pool=400 * K)
        await self.call(broker, self.lease(broker, "big", 300 * K))
        self.assertEqual(broker.ledger_committed(), 300 * K)
        exc = await self.refused(broker, self.lease(broker, "other", 200 * K))
        self.assertEqual(exc.status_code, 409)
        self.assertEqual(exc.detail["limiting_factor"], "context_pool")
        self.assertTrue(exc.detail["retryable"])
        broker.seat_drop("big")
        self.assertEqual(broker.ledger_committed(), 0)
        await self.call(broker, "other")
        self.assertEqual(broker.seats["other"]["window"], 200 * K)

    async def test_thirty_32k_sessions_fit_one_pool_and_the_31st_large_one_waits(self):
        broker = self.make(pool=30 * 32 * K + 16 * K, seats=32)
        for index in range(30):
            await self.call(broker, self.lease(broker, f"s{index}", 32 * K))
        self.assertEqual(len(broker.seats), 30)
        self.assertEqual(broker.ledger_committed(), 30 * 32 * K)
        exc = await self.refused(broker, self.lease(broker, "wide", 64 * K), leave=False)
        self.assertEqual(exc.detail["limiting_factor"], "context_pool")
        exc = await self.refused(broker, self.lease(broker, "narrow", 16 * K))
        self.assertEqual(exc.detail["limiting_factor"], "conversation_seats")
        broker.seat_queue.clear()
        await self.call(broker, "narrow")
        self.assertEqual(broker.ledger_committed(), broker.kv_capacity_by_model["qwen3.8-27b"])

    async def test_a_request_past_its_own_window_is_a_context_error_even_with_a_free_pool(self):
        broker = self.make(prompt=40 * K)
        exc = await self.refused(broker, self.lease(broker, "small", 32 * K))
        self.assertEqual(exc.status_code, 400)
        self.assertEqual(exc.detail["code"], "context_length_exceeded")
        self.assertEqual(exc.detail["available"]["lease_context_tokens"], 32 * K)

    async def test_requests_inside_a_held_window_do_not_count_against_the_pool_again(self):
        broker = self.make(pool=100 * K, prompt=90 * K)
        lease_id = self.lease(broker, "full", 100 * K)
        for _ in range(3):
            await self.call(broker, lease_id)
        self.assertEqual(broker.ledger_committed(), 100 * K)

    async def test_a_window_larger_than_the_pool_is_refused_for_good(self):
        broker = self.make(pool=100 * K)
        exc = await self.refused(broker, self.lease(broker, "huge", 200 * K))
        self.assertEqual(exc.detail["code"], "context_window_unavailable")
        self.assertFalse(exc.detail["retryable"])

    async def test_direct_sessions_choose_their_window_or_get_the_equal_share(self):
        broker = self.make(pool=1290240, seats=32)
        direct = self.lease(broker, "direct")
        await self.call(broker, direct, seat="session:a")
        self.assertEqual(broker.seats["session:a"]["window"], 1290240 // 32 // 512 * 512)
        await self.call(broker, direct, seat="session:b", window=100000)
        self.assertEqual(broker.seats["session:b"]["window"], 100000)
        self.assertEqual(broker.seats["session:b"]["committed"], 100352)

    async def test_an_agent_seat_is_not_reclaimed_while_idle_and_its_window_stays_committed(self):
        broker = self.make(pool=400 * K, seats=4)
        broker.config["conversation_idle_seconds"] = 0
        broker.config["conversation_idle_busy_seconds"] = 0
        broker.config["agent_seat_poll_seconds"] = 0.01
        lease_id = self.lease(broker, "agent", 300 * K)
        await broker.wait_agent_seat("job", lease_id, "qwen3.8-27b", 900, 300 * K)
        self.assertTrue(broker.seats["agent"]["pinned"])
        exc = await self.refused(broker, self.lease(broker, "direct"), seat="session:x", window=200 * K)
        self.assertEqual(exc.detail["limiting_factor"], "context_pool")
        self.assertIn("agent", broker.seats)
        self.assertEqual(broker.ledger_committed(), 300 * K)
        broker.seat_drop("agent")
        await self.call(broker, "direct", seat="session:x", window=200 * K)

    async def test_idle_sessions_give_their_window_back_when_someone_waits(self):
        broker = self.make(pool=100 * K, seats=4)
        broker.config["conversation_idle_busy_seconds"] = 0
        await self.call(broker, self.lease(broker, "a", 80 * K))
        exc = await self.refused(broker, self.lease(broker, "b", 80 * K), leave=False)
        self.assertEqual(exc.detail["limiting_factor"], "context_pool")
        await self.call(broker, "b")
        self.assertNotIn("a", broker.seats)
        self.assertEqual(broker.ledger_committed(), 80 * K)

    async def test_status_shows_committed_available_and_every_holder(self):
        broker = self.make(pool=400 * K)
        await self.call(broker, self.lease(broker, "a", 100 * K))
        snapshot = broker.context_grant_snapshot("qwen3.8-27b", 400 * K)
        self.assertEqual(snapshot["committed_grant_tokens"], 100 * K)
        self.assertEqual(snapshot["available_guaranteed_tokens"], 300 * K)
        self.assertEqual(snapshot["holders"][0]["window_tokens"], 100 * K)
        self.assertEqual(broker.seat_summary()["committed_context_tokens"], 100 * K)

    async def test_ledger_off_keeps_the_shared_pool(self):
        broker = self.make(pool=400 * K)
        broker.config["context_ledger"] = False
        await self.call(broker, self.lease(broker, "a", 300 * K))
        await self.call(broker, self.lease(broker, "b", 300 * K))
        self.assertNotIn("window", broker.seats["a"])


class WindowRouteTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.saved = app.broker
        app.broker = LedgerTests.make(None, pool=1290240, seats=32)
        app.broker.config["model_aliases"] = {"local": "qwen3.8-27b"}

    def tearDown(self):
        app.broker = self.saved

    def test_models_list_the_default_window_and_the_largest_one(self):
        entry = app.models_listing(None)["data"][0]
        self.assertEqual(entry["id"], "local")
        self.assertEqual(entry["context_length"], 1290240 // 32 // 512 * 512)
        self.assertEqual(entry["max_model_len"], entry["context_length"])
        self.assertEqual(entry["max_context_length"], 1048576)

    async def test_clients_learn_about_images_and_get_a_clear_refusal(self):
        spec = app.broker.config["container_runtime"]["models"]["qwen3.8-27b"]
        picture = {"model": "local", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]}
        for vision, expected in ((True, ["text", "image"]), (False, ["text"])):
            spec["vision"] = vision
            self.assertEqual(app.models_listing(None)["data"][0]["input_modalities"], expected)
        with self.assertRaises(app.HTTPException) as raised:
            await app.chat_completions_with_window(picture, None, None)
        self.assertEqual((raised.exception.status_code, raised.exception.detail["code"]), (400, "image_input_not_supported"))
        spec["vision"] = True
        app.broker.require_supported_input("qwen3.8-27b", picture)

    def test_instructions_name_the_alias_target_while_another_model_is_loaded(self):
        app.broker.config["codex_model_names"] = ["next", "qwen3.8-27b"]
        app.broker.active_model = "qwen3.8-27b"
        self.assertEqual(app.hardware_facts()["model"], "next")

    async def test_a_window_path_reports_that_window_to_the_client(self):
        entry = (await app.window_models("100000"))["data"][0]
        self.assertEqual((entry["context_length"], entry["max_model_len"]), (100000, 100000))

    def test_window_values_are_validated(self):
        class Request:
            headers = {"x-context-window": "65536"}
        self.assertEqual(app.requested_window(Request()), 65536)
        self.assertIsNone(app.requested_window(None))
        for bad in ("100k", "1000"):
            with self.assertRaises(HTTPException):
                app.requested_window(None, bad)


class InstructionTests(unittest.TestCase):
    def test_clients_are_told_how_to_pick_a_window_only_when_the_ledger_is_on(self):
        hardware = dict(app.HARDWARE)
        on = app._mcp_instructions(hardware | {"ledger": True})
        off = app._mcp_instructions(hardware | {"ledger": False})
        self.assertIn("X-Context-Window", on)
        self.assertIn("/ctx/N/v1", on)
        self.assertNotIn("X-Context-Window", off)
        self.assertIn("one shared pool", off)


class LedgerReviewTests(LedgerTests):
    def shared_lease(self, broker, lease_id, sequences=8):
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated,context_mode) VALUES(?,?,?,?,?,?,?,?,?,?,?)", (lease_id, "Codex", "agent", "qwen3.8-27b", sequences, None, 9999999999, "active", 1, 1, "share_remaining"))
        return lease_id

    async def test_a_window_the_pool_holds_only_before_page_rounding_is_refused_for_good(self):
        broker = self.make(pool=100000, seats=4)
        exc = await self.refused(broker, self.lease(broker, "big", 100000), leave=False)
        self.assertEqual(exc.detail["code"], "context_window_unavailable")
        self.assertFalse(exc.detail["retryable"])
        self.assertEqual(exc.detail["available"]["max_context_tokens"], 99840)
        self.assertEqual(broker.seat_queue, {})
        await self.call(broker, self.lease(broker, "small", 8 * K))
        await self.call(broker, self.lease(broker, "largest", 99840 - 8 * K))

    async def test_an_agent_asking_for_the_whole_pool_is_refused_instead_of_waiting_forever(self):
        import asyncio
        broker = self.make(pool=100000, seats=4)
        broker.config["agent_seat_poll_seconds"] = 0.01
        broker.update_agent_job = MagicMock()
        broker.renew = AsyncMock()
        lease_id = self.lease(broker, "agent", 100000)
        with self.assertRaises(HTTPException) as caught:
            await asyncio.wait_for(broker.wait_agent_seat("job", lease_id, "qwen3.8-27b", 900, 100000), 1)
        self.assertEqual(caught.exception.detail["code"], "context_window_unavailable")

    async def test_every_seat_can_hold_the_default_agent_window_at_once(self):
        broker = self.make(pool=1000000, seats=32)
        share = broker.default_agent_context("qwen3.8-27b")
        self.assertEqual(share % 512, 0)
        for index in range(32):
            await self.call(broker, self.lease(broker, f"a{index}", share))
        self.assertLessEqual(broker.ledger_committed(), 1000000)

    async def test_one_shot_requests_without_tools_hold_exactly_their_size_and_give_it_back(self):
        broker = self.make(pool=320 * K, seats=8, prompt=30 * K)
        body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 8000}
        lease_id = self.shared_lease(broker, "batch")
        calls = []
        for index in range(6):
            calls.append((await broker.reserve_inference(lease_id, dict(body), "chat/completions", counted={}, seat_key=f"batch:{index}"))[0])
        exact = broker.ledger_round(30 * K + 8000)
        self.assertEqual(broker.ledger_committed(), 6 * exact)
        exc = await self.refused(broker, self.lease(broker, "other", 280 * K))
        self.assertEqual(exc.detail["limiting_factor"], "context_pool")
        for call_id in calls:
            broker.release_inference_reservation(call_id)
        self.assertEqual(broker.ledger_committed(), 0)
        await self.call(broker, "other")

    async def test_parallel_requests_in_one_session_wait_when_their_window_is_full(self):
        broker = self.make(pool=1290240, seats=32, prompt=40 * K)
        lease_id = self.shared_lease(broker, "direct")
        body = dict(BODY, max_tokens=8 * K)
        first = (await broker.reserve_inference(lease_id, dict(body), "chat/completions", counted={"seat_window": 64 * K}, seat_key="session:p"))[0]
        exc = await self.refused(broker, lease_id, seat="session:p", body=body)
        self.assertEqual(exc.status_code, 409)
        self.assertEqual(exc.detail["limiting_factor"], "seat_window_busy")
        self.assertTrue(exc.detail["retryable"])
        broker.release_inference_reservation(first)
        await self.call(broker, lease_id, seat="session:p", body=body)

    async def test_two_first_requests_of_one_session_share_the_window_the_first_one_took(self):
        import asyncio
        broker = self.make(pool=1290240, seats=32, prompt=60 * K)
        first, second = self.lease(broker, "la"), self.lease(broker, "lb")
        body = dict(BODY, max_tokens=100 * K)
        early, late = {"seat_window": 64 * K}, {"seat_window": 200 * K}
        await broker.lock.acquire()
        tasks = [asyncio.create_task(broker.reserve_inference(lease_id, dict(body), "chat/completions", counted=counted, seat_key="session:z")) for lease_id, counted in ((first, early), (second, late))]
        for _ in range(20):
            await asyncio.sleep(0)
        broker.lock.release()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        self.assertEqual(broker.seats["session:z"]["window"], 64 * K)
        self.assertEqual(broker.ledger_committed(), 64 * K)
        self.assertEqual(early["window"], 64 * K)
        self.assertEqual(late["window"], 64 * K)
        self.assertIsInstance(results[1], HTTPException)
        self.assertEqual(results[1].detail["limiting_factor"], "seat_window_busy")

    async def test_an_agent_seat_taken_by_its_first_request_is_pinned(self):
        broker = self.make(pool=400 * K, seats=4)
        broker.agent_leases = {"job": "adopted"}
        await self.call(broker, self.lease(broker, "adopted", 300 * K))
        self.assertTrue(broker.seats["adopted"].get("pinned"))
        broker.config["conversation_idle_busy_seconds"] = 0
        await self.refused(broker, self.lease(broker, "other", 300 * K), leave=False)
        self.assertIn("adopted", broker.seats)

    async def test_windows_held_on_another_model_do_not_count(self):
        import time
        broker = self.make(pool=400 * K, seats=8)
        broker.seats["session:other"] = {"inflight": 0, "last": time.monotonic(), "since": time.monotonic(), "model": "another-model", "lease_id": "x", "window": 300 * K, "committed": 300 * K, "pinned": True}
        await self.call(broker, self.lease(broker, "mine", 200 * K))
        self.assertEqual(broker.ledger_committed("qwen3.8-27b"), 200 * K)
        self.assertEqual([item["seat"] for item in broker.context_grant_snapshot("qwen3.8-27b", 400 * K)["holders"]], ["mine"])

    async def test_remaining_mode_takes_the_largest_window_the_pool_holds(self):
        broker = self.make(pool=200 * K, seats=4, max_len=256 * K)
        broker.require_agent_runner = MagicMock()
        broker.config["managed_models"] = ["qwen3.8-27b"]
        broker.resolve_agent_model = MagicMock(return_value="qwen3.8-27b")
        broker._llm_wants = MagicMock()
        broker.model_reservation_conflicts = MagicMock(return_value=False)
        with self.assertRaises(HTTPException) as caught:
            await broker.start_agent("Codex", "task", "/nonexistent", None, context_mode="remaining")
        detail = caught.exception.detail if isinstance(caught.exception.detail, dict) else {}
        self.assertNotIn(detail.get("code"), ("context_window_unavailable", "context_limit_exceeded"))


class LedgerOffHeaderTests(unittest.TestCase):
    def test_the_window_header_is_ignored_when_the_ledger_is_off(self):
        class Request:
            headers = {"x-context-window": "128k"}
        broker = base.DirectRuntimeTests.make_broker(None)
        broker.config["context_ledger"] = False
        with unittest.mock.patch.object(app, "broker", broker):
            self.assertIsNone(app.requested_window(Request()))


if __name__ == "__main__":
    unittest.main()
