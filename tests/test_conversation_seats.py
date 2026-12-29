import asyncio
import time
import unittest
from unittest.mock import AsyncMock, MagicMock

from app import HTTPException, session_key
import test_broker_direct_runtime as base
from test_broker_direct_runtime import StreamResponse, TokenClient, TokenResponse

TOOLS = [{"type": "function", "function": {"name": "bash"}}]
BODY = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1, "tools": TOOLS}
IDLE = 900


class SequenceClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = 0

    async def post(self, *args, **kwargs):
        return TokenResponse(10)

    def build_request(self, *args, **kwargs):
        return "request"

    async def send(self, *args, **kwargs):
        self.sent += 1
        return self.responses.pop(0)


class HeaderRequest:
    def __init__(self):
        self.headers = {}


class HeaderClient(SequenceClient):
    def __init__(self, responses):
        super().__init__(responses)
        self.requests = []

    def build_request(self, *args, **kwargs):
        self.requests.append(HeaderRequest())
        return self.requests[-1]


class SeatTests(unittest.IsolatedAsyncioTestCase):
    def make(self, seats=5, wait=30):
        broker = base.DirectRuntimeTests.make_broker(None)
        broker.config["conversation_seats"] = seats
        broker.config["inference_capacity_wait_seconds"] = wait
        broker.config["agent_max_queue_wait_seconds"] = wait
        broker.config["agent_default_context_tokens"] = 1000
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "vllm"}}}
        broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=8"]})
        broker.kv_capacity_tokens = AsyncMock(return_value=100000)
        broker.client = TokenClient(10)
        broker.notify_session_end = MagicMock()
        for index in range(8):
            base.DirectRuntimeTests.add_lease(None, broker, f"lease-{index}")
        return broker

    async def pause(self, broker, lease_id, counted=None):
        call_id = (await broker.reserve_inference(lease_id, dict(BODY), "chat/completions", counted=counted))[0]
        broker.release_inference_reservation(call_id)

    async def fill(self, broker, n=5):
        for index in range(n):
            await self.pause(broker, f"lease-{index}")
        self.assertEqual(len(broker.seats), n)

    async def test_switch_releases_only_idle_unpinned_seats_of_evicted_model(self):
        broker = self.make()
        await self.fill(broker, 3)
        model = broker.seats["lease-0"]["model"]
        broker.seats["lease-1"]["pinned"] = True
        broker.seats["lease-2"]["inflight"] = 1
        broker.active_leases = MagicMock(return_value=[])
        broker.configured_models = MagicMock(return_value=[model, "other"])
        broker.model = AsyncMock(return_value={"replicas": 0})
        await broker.evict_other_models("other")
        self.assertNotIn("lease-0", broker.seats)
        self.assertIn("lease-1", broker.seats)
        self.assertIn("lease-2", broker.seats)

    async def blocked(self, broker, lease_id, counted):
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_inference(lease_id, dict(BODY), "chat/completions", counted=counted)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(caught.exception.detail["limiting_factor"], "conversation_seats")
        self.assertTrue(caught.exception.detail["retryable"])

    async def test_single_slot_hands_off_idle_chat_to_agent_without_reclaiming_busy_or_pinned_seats(self):
        broker = self.make(seats=1)
        await self.fill(broker, 1)
        seat = broker.seats["lease-0"]
        model = seat["model"]
        broker.container_spec(model)["backend"] = "openai"
        seat["inflight"] = 1
        self.assertTrue(broker.seat_blocked("child", "ticket", 1, time.monotonic(), model=model))
        seat["inflight"] = 0
        seat["pinned"] = True
        self.assertTrue(broker.seat_blocked("child", "ticket", 1, time.monotonic(), model=model))
        seat["pinned"] = False
        self.assertFalse(broker.seat_blocked("child", "ticket", 1, time.monotonic(), model=model))
        self.assertNotIn("lease-0", broker.seats)

    async def test_an_agent_starts_only_once_it_holds_a_seat(self):
        broker = self.make(seats=2)
        broker.config["agent_seat_poll_seconds"] = 0.01
        broker.update_agent_job = MagicMock()
        broker.renew = AsyncMock()
        await self.fill(broker, 2)
        waiter = asyncio.create_task(broker.wait_agent_seat("agent-5", "lease-5", "qwen3.8-27b", 300))
        await asyncio.sleep(0.1)
        self.assertFalse(waiter.done())
        self.assertEqual(broker.seat_state("lease-5"), "queued")
        self.assertEqual(broker.update_agent_job.call_args_list[0].kwargs, {"state": "queued", "progress": "waiting for an LLM seat (0 ahead, 2 of 2 in use)"})
        broker.seat_drop("lease-0")
        await asyncio.wait_for(waiter, 2)
        self.assertEqual(broker.seat_state("lease-5"), "active")
        self.assertEqual(broker.seats["lease-5"]["inflight"], 0)
        self.assertEqual(broker.update_agent_job.call_args_list[-1].kwargs["state"], "starting")
        await self.pause(broker, "lease-5", counted={})

    async def test_an_agent_with_a_free_seat_starts_at_once(self):
        broker = self.make(seats=2)
        broker.update_agent_job = MagicMock()
        await broker.wait_agent_seat("agent-0", "lease-0", "qwen3.8-27b", 300)
        self.assertEqual(broker.seat_state("lease-0"), "active")
        broker.update_agent_job.assert_not_called()

    async def test_sixth_conversation_waits_while_five_are_paused(self):
        broker = self.make()
        await self.fill(broker)
        await self.blocked(broker, "lease-5", {})
        await self.pause(broker, "lease-2")
        self.assertNotIn("lease-5", broker.seats)
        broker.notify_session_end.assert_not_called()

    async def test_sixth_is_admitted_when_a_lease_ends(self):
        broker = self.make()
        await self.fill(broker)
        counted = {}
        await self.blocked(broker, "lease-5", counted)
        broker.seat_drop("lease-3")
        broker.notify_session_end.assert_called_once_with("qwen3.8-27b", "lease-3")
        await self.pause(broker, "lease-5", counted)
        self.assertIn("lease-5", broker.seats)
        self.assertEqual(len(broker.seats), 5)
        self.assertEqual(len(broker.seat_queue), 0)

    async def test_sixth_is_admitted_when_a_lease_idles_fifteen_minutes(self):
        broker = self.make()
        broker.config["conversation_idle_busy_seconds"] = IDLE
        await self.fill(broker)
        counted = {}
        await self.blocked(broker, "lease-5", counted)
        broker.seats["lease-1"]["last"] -= IDLE - 1
        await self.blocked(broker, "lease-5", counted)
        broker.seats["lease-1"]["last"] -= 2
        await self.pause(broker, "lease-5", counted)
        self.assertNotIn("lease-1", broker.seats)
        self.assertIn("lease-5", broker.seats)
        broker.notify_session_end.assert_called_once_with("qwen3.8-27b", "lease-1")

    async def test_a_lease_with_a_running_request_is_never_reclaimed(self):
        broker = self.make()
        await self.fill(broker, 4)
        call_id = (await broker.reserve_inference("lease-4", dict(BODY), "chat/completions"))[0]
        for seat in broker.seats.values():
            seat["last"] -= 10 * IDLE
        broker.seats["lease-4"]["last"] -= 10 * IDLE
        await self.pause(broker, "lease-5")
        self.assertIn("lease-4", broker.seats)
        self.assertEqual(broker.seats["lease-4"]["inflight"], 1)
        broker.release_inference_reservation(call_id)
        self.assertEqual(broker.seats["lease-4"]["inflight"], 0)

    async def test_waiters_are_admitted_in_arrival_order(self):
        broker = self.make()
        await self.fill(broker)
        first, second = {}, {}
        await self.blocked(broker, "lease-5", first)
        await self.blocked(broker, "lease-6", second)
        broker.seat_drop("lease-0")
        await self.blocked(broker, "lease-6", second)
        await self.pause(broker, "lease-5", first)
        await self.blocked(broker, "lease-6", second)
        broker.seat_drop("lease-1")
        await self.pause(broker, "lease-6", second)
        self.assertEqual(set(broker.seats), {"lease-2", "lease-3", "lease-4", "lease-5", "lease-6"})

    async def test_a_waiter_that_gives_up_does_not_block_the_queue(self):
        broker = self.make()
        await self.fill(broker)
        first, second = {}, {}
        await self.blocked(broker, "lease-5", first)
        await self.blocked(broker, "lease-6", second)
        broker.seat_queue.pop(first["seat_ticket"])
        broker.seat_drop("lease-0")
        await self.pause(broker, "lease-6", second)
        self.assertIn("lease-6", broker.seats)

    async def test_session_key_shares_one_seat_across_requests_of_a_conversation(self):
        broker = self.make()
        await self.fill(broker, 4)
        body = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "first"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "second"}]}
        again = {"messages": body["messages"][:2]}
        other = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "different"}]}
        self.assertEqual(session_key(None, body), session_key(None, again))
        self.assertNotEqual(session_key(None, body), session_key(None, other))
        key = session_key(None, body)
        for lease_id in ("lease-5", "lease-6"):
            call_id = (await broker.reserve_inference(lease_id, dict(BODY), "chat/completions", seat_key=key))[0]
            broker.release_inference_reservation(call_id)
        self.assertEqual(len(broker.seats), 5)
        self.assertIn(key, broker.seats)

    async def test_remaining_lease_window_is_capped_at_the_default_agent_context(self):
        broker = self.make()
        broker.db.execute("UPDATE leases SET context_mode='remaining', context_length=2048 WHERE id='lease-0'")
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_inference("lease-0", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1500}, "chat/completions")
        self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(caught.exception.detail["limiting_factor"], "lease_context")
        self.assertEqual(caught.exception.detail["available"]["lease_context_tokens"], 1000)
        broker.db.execute("UPDATE leases SET context_mode='fixed' WHERE id='lease-0'")
        call_id = (await broker.reserve_inference("lease-0", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1500}, "chat/completions"))[0]
        broker.release_inference_reservation(call_id)

    async def test_engine_503_goes_back_to_the_wait_queue_and_is_retried(self):
        broker = self.make()
        busy = b'{"error": {"message": "engine_busy_protected: x", "type": "server_error", "code": "engine_busy_protected"}}'
        client = SequenceClient([StreamResponse(503, [busy], {"retry-after": "1"}), StreamResponse(503, [busy], {"retry-after": "1"}), StreamResponse(200, [b'{"id": "1", "choices": []}'], {"content-type": "application/json"})])
        broker.client = client
        started = time.monotonic()
        response = await broker.proxy("lease-0", {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}, None)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(client.sent, 3)
        self.assertGreaterEqual(time.monotonic() - started, 1.5)
        async for _ in response.body_iterator:
            pass
        self.assertEqual(broker.inference_reservations, {})
        self.assertEqual(broker.seats["lease-0"]["inflight"], 0)

    def test_seat_state_and_queue_position_follow_the_session(self):
        broker = self.make(seats=1)
        now = 0.0
        self.assertFalse(broker.seat_blocked("a", "seat:a", 1, now))
        broker.seat_take("a", "seat:a", "m", "a", now)
        self.assertTrue(broker.seat_blocked("b", "seat:b", 1, now))
        self.assertTrue(broker.seat_blocked("c", "seat:c", 1, now))
        self.assertTrue(broker.seat_blocked("b", "seat:b", 1, now + 1))
        self.assertEqual(list(broker.seat_queue), ["seat:b", "seat:c"])
        self.assertEqual((broker.seat_state("a"), broker.seat_state("b"), broker.seat_state("x")), ("active", "queued", "none"))
        self.assertEqual(broker.seat_summary()["in_use"], 1)
        self.assertEqual(broker.seat_summary()["queued"], 2)

    async def test_with_a_queue_an_idle_seat_is_reclaimed_sooner_and_its_owner_returns_first(self):
        broker = self.make()
        broker.config["conversation_idle_busy_seconds"] = 180
        await self.fill(broker)
        counted = {}
        await self.blocked(broker, "lease-5", counted)
        broker.seats["lease-1"]["last"] -= 181
        await self.pause(broker, "lease-5", counted)
        self.assertNotIn("lease-1", broker.seats)
        self.assertIn("lease-5", broker.seats)
        now = 0.0
        self.assertTrue(broker.seat_blocked("x", "seat:x", 5, now))
        self.assertTrue(broker.seat_blocked("lease-1", "seat:lease-1", 5, now))
        self.assertEqual(next(iter(broker.seat_queue)), "seat:lease-1")

    def test_owner_ticket_goes_to_the_front(self):
        broker = self.make(seats=1)
        broker.seat_take("a", "seat:a", "m", "a", 0.0)
        broker.seat_blocked("b", "seat:b", 1, 0.0)
        broker.seat_blocked("o", "seat:o", 1, 0.0, front=True)
        self.assertEqual(list(broker.seat_queue), ["seat:o", "seat:b"])

    def test_max_num_seqs_wait_uses_the_queue_limit(self):
        self.assertIn("max_num_seqs", __import__("app").QUEUE_LIMITS)

    async def test_engine_503_past_the_wait_limit_is_a_409(self):
        broker = self.make(wait=1.2)
        busy = b'{"error": {"code": "engine_busy_protected"}}'
        client = SequenceClient([StreamResponse(503, [busy], {"retry-after": "1"}) for _ in range(10)])
        broker.client = client
        with self.assertRaises(HTTPException) as caught:
            await broker.proxy("lease-0", {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}, None)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(caught.exception.detail["code"], "engine_busy_protected")
        self.assertEqual(broker.inference_reservations, {})

    async def test_every_proxied_request_carries_the_session_header(self):
        broker = self.make()
        ok = lambda: StreamResponse(200, [b'{"id": "1", "choices": []}'], {"content-type": "application/json"})
        client = HeaderClient([ok(), ok()])
        broker.client = client
        for kwargs in ({}, {"seat_key": "session:abc"}):
            response = await broker.proxy("lease-0", {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}, None, **kwargs)
            async for _ in response.body_iterator:
                pass
        self.assertEqual([r.headers.get("X-QE-Session") for r in client.requests], ["lease-0", "session:abc"])

    async def test_a_new_session_without_tools_gives_its_seat_back_and_tells_the_engine(self):
        broker = self.make()
        call_id = (await broker.reserve_inference("lease-0", {"messages": [{"role": "user", "content": "title"}], "max_tokens": 1}, "chat/completions", seat_key="session:one-shot"))[0]
        self.assertIn("session:one-shot", broker.seats)
        broker.release_inference_reservation(call_id)
        self.assertNotIn("session:one-shot", broker.seats)
        broker.notify_session_end.assert_called_once_with("qwen3.8-27b", "session:one-shot")

    async def test_a_known_session_without_tools_keeps_its_seat_and_tool_requests_keep_theirs(self):
        broker = self.make()
        await self.pause(broker, "lease-0")
        call_id = (await broker.reserve_inference("lease-0", {"messages": [{"role": "user", "content": "side"}], "max_tokens": 1}, "chat/completions"))[0]
        broker.release_inference_reservation(call_id)
        self.assertIn("lease-0", broker.seats)
        broker.notify_session_end.assert_not_called()

    async def test_session_header_priority_and_large_prompts_stay_apart(self):
        class Req:
            headers = {"x-opencode-session": "random", "x-session-affinity": "stable"}

        self.assertEqual(session_key(Req, {}), "session:stable")
        Req.headers = {"x-opencode-session": "random", "x-session-id": "sid"}
        self.assertEqual(session_key(Req, {}), "session:sid")
        big = "p" * 50000
        a = {"messages": [{"role": "system", "content": big}, {"role": "user", "content": "first A"}]}
        b = {"messages": [{"role": "system", "content": big}, {"role": "user", "content": "first B"}]}
        c = {"messages": [{"role": "system", "content": big + "x"}, {"role": "user", "content": "first A"}]}
        self.assertEqual(len({session_key(None, a), session_key(None, b), session_key(None, c)}), 3)
        self.assertEqual(session_key(None, a), session_key(None, dict(a, messages=a["messages"] + [{"role": "assistant", "content": "r"}])))

    async def test_an_error_first_frame_after_the_peek_is_requeued_not_forwarded(self):
        broker = self.make()
        busy = b'data: {"error": {"message": "engine_busy_protected: x", "type": "server_error", "code": "engine_busy_protected"}}\n\ndata: [DONE]\n\n'
        ok = [b': keep-alive\n\n', b'data: {"id": "1", "choices": []}\n\n', b'data: [DONE]\n\n']
        client = SequenceClient([StreamResponse(200, [busy], {"content-type": "text/event-stream"}), StreamResponse(200, ok, {"content-type": "text/event-stream"})])
        broker.client = client
        started = time.monotonic()
        response = await broker.proxy("lease-0", {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS, "stream": True}, None)
        got = b"".join([chunk async for chunk in response.body_iterator])
        self.assertEqual(client.sent, 2)
        self.assertNotIn(b"engine_busy", got)
        self.assertIn(b'"id": "1"', got)
        self.assertIn(b": keep-alive", got)
        self.assertEqual(broker.inference_reservations, {})
        self.assertGreaterEqual(time.monotonic() - started, 0.9)

    async def test_a_normal_first_frame_is_forwarded_whole(self):
        broker = self.make()
        chunks = [b'event: message_start\ndata: {"type": "message_start"}\n\n', b'data: {"x": 1}\n\n']
        broker.client = SequenceClient([StreamResponse(200, chunks, {"content-type": "text/event-stream"})])
        response = await broker.proxy("lease-0", {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS, "stream": True}, None)
        got = b"".join([chunk async for chunk in response.body_iterator])
        self.assertEqual(got, b"".join(chunks))

    async def test_other_503_is_passed_through(self):
        broker = self.make()
        broker.client = SequenceClient([StreamResponse(503, [b'{"error": {"code": "something_else"}}'])])
        response = await broker.proxy("lease-0", {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}, None)
        self.assertEqual(response.status_code, 503)

    async def test_sixth_proxy_call_waits_then_runs_when_a_seat_frees(self):
        broker = self.make()
        await self.fill(broker)
        ok = StreamResponse(200, [b'{"id": "1", "choices": []}'], {"content-type": "application/json"})
        broker.client = SequenceClient([ok])
        task = asyncio.ensure_future(broker.proxy("lease-5", {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}, None))
        await asyncio.sleep(0.3)
        self.assertFalse(task.done())
        self.assertEqual(len(broker.seat_queue), 1)
        broker.seat_drop("lease-4")
        response = await asyncio.wait_for(task, 10)
        self.assertEqual(response.status_code, 200)
        self.assertIn("lease-5", broker.seats)
        self.assertEqual(len(broker.seat_queue), 0)

    async def test_waiting_past_the_limit_ends_with_a_409_and_leaves_the_queue(self):
        broker = self.make(wait=0.5)
        await self.fill(broker)
        with self.assertRaises(HTTPException) as caught:
            await broker.proxy("lease-5", {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}, None)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(caught.exception.detail["limiting_factor"], "conversation_seats")
        self.assertEqual(len(broker.seat_queue), 0)


if __name__ == "__main__":
    unittest.main()


class AdmissionReserveTests(unittest.IsolatedAsyncioTestCase):
    def make(self, kv=100000, window=100000):
        broker = SeatTests.make(None)
        broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1, "backend_parameters": [f"--max-model-len={window}", "--max-num-seqs=8"]})
        broker.kv_capacity_tokens = AsyncMock(return_value=kv)
        broker.db.execute("UPDATE leases SET context_length=?", (window,))
        return broker

    async def reserve(self, broker, max_tokens, lease="lease-0"):
        body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": max_tokens}
        return body, await broker.reserve_inference(lease, body, "chat/completions")

    async def test_a_large_request_reserves_the_admission_figure(self):
        broker = self.make()
        body, (call_id, prompt, output, total) = await self.reserve(broker, 32768)
        self.assertEqual(total, prompt + 8192)
        self.assertEqual(broker.inference_reservations[call_id]["reserved_tokens"], prompt + 8192)
        self.assertEqual(output, 32768)
        self.assertEqual(body["max_tokens"], 32768)

    async def test_the_admission_figure_is_configurable_and_never_raises_a_small_request(self):
        broker = self.make()
        broker.config["admission_output_tokens"] = 1000
        self.assertEqual((await self.reserve(broker, 32768))[1][3], 10 + 1000)
        self.assertEqual((await self.reserve(broker, 50, "lease-1"))[1][3], 10 + 50)

    async def test_kv_pool_admission_uses_the_smaller_reserve(self):
        broker = self.make(kv=2 * (10 + 8192))
        await self.reserve(broker, 32768)
        await self.reserve(broker, 32768, "lease-1")
        broker = self.make(kv=2 * (10 + 8192) - 1)
        await self.reserve(broker, 32768)
        with self.assertRaises(HTTPException) as caught:
            await self.reserve(broker, 32768, "lease-1")
        self.assertEqual(caught.exception.detail["limiting_factor"], "measured_kv_capacity")

    async def test_the_window_clamp_and_context_check_are_unchanged(self):
        broker = self.make(kv=100000, window=20000)
        body, (_, prompt, output, total) = await self.reserve(broker, 32768)
        self.assertEqual(output, 20000 - prompt)
        self.assertEqual(total, prompt + 8192)
        broker = self.make(kv=100000, window=12)
        with self.assertRaises(HTTPException) as caught:
            await self.reserve(broker, 32768)
        self.assertEqual(caught.exception.detail["code"], "context_length_exceeded")


class SeatBusyTests(unittest.IsolatedAsyncioTestCase):
    def make(self):
        broker = SeatTests.make(None)
        broker.model_gpus = lambda name: [0, 1]
        broker.configured_models = lambda: ["qwen3.8-27b"]
        broker._expire_photo_reservation = lambda: None
        broker.active_leases = lambda: []
        return broker

    async def test_a_recent_seat_without_a_request_counts_as_busy(self):
        broker = self.make()
        call_id = (await broker.reserve_inference("lease-0", dict(BODY), "chat/completions"))[0]
        broker.release_inference_reservation(call_id)
        self.assertEqual(broker.calls, {})
        self.assertEqual(broker._photo_reservation_busy()["active_seats"], ["lease-0"])
        self.assertEqual(broker._photo_reservation_busy([0, 1])["active_seats"], ["lease-0"])

    async def test_the_seat_stops_counting_after_the_conversation_idle_time(self):
        broker = self.make()
        call_id = (await broker.reserve_inference("lease-0", dict(BODY), "chat/completions"))[0]
        broker.release_inference_reservation(call_id)
        broker.seats["lease-0"]["last"] -= IDLE - 5
        self.assertIsNotNone(broker._photo_reservation_busy())
        broker.seats["lease-0"]["last"] -= 10
        self.assertIsNone(broker._photo_reservation_busy())

    async def test_now_class_checks_ignore_seats(self):
        broker = self.make()
        call_id = (await broker.reserve_inference("lease-0", dict(BODY), "chat/completions"))[0]
        broker.release_inference_reservation(call_id)
        self.assertIsNone(broker._photo_reservation_busy(include_waiting=False))
        self.assertIsNone(broker._photo_reservation_busy([0, 1], include_waiting=False))


class AgentWindowTests(unittest.IsolatedAsyncioTestCase):
    POOL = 1048576
    HANDOUT = int(POOL * 0.95)
    WINDOW = HANDOUT // 5

    def make(self):
        broker = SeatTests.make(None)
        broker.config.pop("agent_default_context_tokens")
        broker.config["container_runtime"] = {"models": {"qwen3.8-27b": {"backend": "vllm", "max_concurrency": 5, "max_context_tokens": self.HANDOUT}}}
        broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1, "backend_parameters": [f"--max-model-len={self.HANDOUT}", "--max-num-seqs=5"]})
        broker.kv_capacity_tokens = AsyncMock(return_value=self.HANDOUT)
        broker.kv_capacity_by_model = {"qwen3.8-27b": self.HANDOUT}
        broker.db.execute("UPDATE leases SET context_length=?, context_mode='remaining'", (self.HANDOUT,))
        return broker

    async def prompt_of(self, broker, prompt_tokens):
        broker.client = TokenClient(10)
        call_id, probe, _, _ = await broker.reserve_inference("lease-0", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1}, "chat/completions")
        broker.release_inference_reservation(call_id)
        broker.client = TokenClient(prompt_tokens - (probe - 10))
        return {"messages": [{"role": "user", "content": "x"}], "max_tokens": 4096}

    async def test_the_default_window_is_one_seat_share_of_the_handout(self):
        broker = self.make()
        self.assertEqual(broker.default_agent_context("qwen3.8-27b"), self.WINDOW)
        self.assertEqual(self.WINDOW, 199229)

    async def test_a_prompt_that_fills_the_window_minus_the_reply_is_accepted(self):
        broker = self.make()
        body = await self.prompt_of(broker, self.WINDOW - 4096)
        _, prompt, output, _ = await broker.reserve_inference("lease-1", body, "chat/completions")
        self.assertEqual((prompt, output), (self.WINDOW - 4096, 4096))

    async def test_one_more_prompt_token_is_refused_with_context_length_exceeded(self):
        broker = self.make()
        body = await self.prompt_of(broker, self.WINDOW - 4095)
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_inference("lease-1", body, "chat/completions")
        self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(caught.exception.detail["code"], "context_length_exceeded")
        self.assertEqual(caught.exception.detail["available"]["context_tokens"], self.WINDOW)

    async def test_the_opencode_config_and_the_enforced_limit_agree(self):
        from opencode_agent import agent_config
        broker = self.make()
        told = broker.default_agent_context("qwen3.8-27b", self.HANDOUT)
        config = agent_config("http://x/v1", "local", told, 16384, False)
        advertised = config["provider"]["local-broker"]["models"]["local"]["limit"]["context"]
        body = await self.prompt_of(broker, advertised - 4096)
        await broker.reserve_inference("lease-1", body, "chat/completions")
        body = await self.prompt_of(broker, advertised - 4095)
        with self.assertRaises(HTTPException):
            await broker.reserve_inference("lease-2", body, "chat/completions")
