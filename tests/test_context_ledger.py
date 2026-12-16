import unittest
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


if __name__ == "__main__":
    unittest.main()
