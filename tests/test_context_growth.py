import asyncio
import itertools
import json
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from pathlib import Path

import pi_agent
from app import HTTPException
from test_broker_direct_runtime import TokenClient
import test_context_ledger as ledger
from test_context_ledger import BODY, K

POOL = 1290240


class GrowthTests(unittest.IsolatedAsyncioTestCase):
    make = ledger.LedgerTests.make
    lease = ledger.LedgerTests.lease
    call = ledger.LedgerTests.call
    refused = ledger.LedgerTests.refused

    def grow_broker(self, pool=POOL, prompt=10 * K, **knobs):
        broker = self.make(pool=pool, prompt=prompt)
        broker.config["context_growth"] = True
        broker.config["agent_runner"] = "pi"
        broker.config["agent_guarantee_tokens"] = 128 * K
        broker.config.update(knobs)
        return broker

    def agent(self, broker, name, ceiling=None, estimate=10 * K, pool=POOL):
        lease_id = self.lease(broker, name, ceiling)
        broker.agent_leases[f"job-{name}"] = lease_id
        broker.agent_growth[lease_id] = broker.growth_profile(ceiling, broker.ledger_largest(1048576, pool), estimate)
        return lease_id

    async def turn(self, broker, lease_id, prompt):
        broker.client = TokenClient(prompt)
        return await self.call(broker, lease_id)

    async def turn_refused(self, broker, lease_id, prompt, leave=True):
        broker.client = TokenClient(prompt)
        return await self.refused(broker, lease_id, leave=leave)

    async def test_resident_slots_follow_live_windows_and_reopen_after_release(self):
        name = "qwen3.8-27b"
        broker = self.grow_broker(agent_guarantee_tokens=160 * K)
        broker.container_spec(name).update(resident_only=True, max_concurrency=8)
        def slots():
            return broker.context_grant_snapshot(name, POOL)["additional_agent_slots"]
        self.assertEqual(slots(), 7)
        agents = [self.agent(broker, str(i)) for i in range(7)]
        for key in agents[:5]:
            await self.turn(broker, key, 10 * K)
        self.assertEqual(slots(), 2)
        await self.turn(broker, agents[0], 300 * K)
        self.assertEqual(slots(), 1)
        await self.turn(broker, agents[6], 10 * K)
        self.assertEqual(slots(), 0)
        await self.turn_refused(broker, agents[5], 10 * K)
        broker.seat_drop(agents[0])
        self.assertEqual(slots(), 2)
        await self.turn(broker, agents[5], 10 * K)
        self.assertEqual(slots(), 1)

    async def test_seat_overhead_is_charged_per_seat_and_frees_with_it(self):
        name = "qwen3.8-27b"
        pool = 976 * K
        broker = self.grow_broker(pool=pool, agent_guarantee_tokens=160 * K, agent_min_context_tokens=96 * K)
        broker.container_spec(name).update(exact_context_pool=True, seat_overhead_tokens=16 * K, max_concurrency=16)
        def slots():
            grants = broker.context_grant_snapshot(name, pool)
            return grants["additional_agent_slots"], grants["additional_compact_agent_slots"]
        self.assertEqual(slots(), (5, 8))
        agents = [self.agent(broker, str(i), pool=pool) for i in range(6)]
        for key in agents[:5]:
            await self.turn(broker, key, 10 * K)
        self.assertEqual(slots(), (0, 0))
        self.assertEqual(broker.ledger_guaranteed(name), 5 * 176 * K)
        await self.turn_refused(broker, agents[5], 10 * K)
        broker.seat_drop(agents[0])
        await self.turn(broker, agents[5], 10 * K)
        self.assertEqual(slots(), (0, 0))

    async def test_a_lone_agent_grows_to_its_ceiling_beside_its_overhead(self):
        name = "qwen3.8-27b"
        pool = 976 * K
        broker = self.grow_broker(pool=pool, agent_guarantee_tokens=160 * K)
        broker.container_spec(name).update(exact_context_pool=True, seat_overhead_tokens=16 * K, max_concurrency=16)
        key = self.agent(broker, "solo", pool=pool)
        for prompt in (10 * K, 70 * K, 130 * K, 200 * K, 260 * K, 330 * K, 360 * K):
            await self.turn(broker, key, prompt)
        self.assertEqual(broker.seats[key]["window"], 400 * K)
        self.assertEqual(broker.ledger_committed(name), 416 * K)

    async def test_the_largest_window_leaves_room_for_its_own_overhead(self):
        name = "qwen3.8-27b"
        pool = 300 * K
        broker = self.grow_broker(pool=pool)
        broker.container_spec(name).update(exact_context_pool=True, seat_overhead_tokens=16 * K, max_concurrency=16)
        self.assertEqual(broker.public_context_windows(name)["largest"], 284 * K)
        with self.assertRaises(HTTPException):
            broker.agent_context_plan(name, {"max-model-len": 1024 * K, "max-num-seqs": 16}, 290 * K, "fixed")

    async def test_growing_group_queues_more_jobs_than_hardware_seats_without_reserving_ceilings(self):
        broker = self.grow_broker(conversation_seats=2)
        broker.container_spec("qwen3.8-27b").update(resident_only=True, max_concurrency=2)
        broker.require_agent_runner = AsyncMock(return_value="pi")
        broker.start_agent = AsyncMock(side_effect=[{"agent_id": str(i), "state": "queued"} for i in range(4)])
        broker.release_shared_lease_after_agents = AsyncMock()
        tasks = [{"task": str(i)} for i in range(4)]
        result = await broker.start_agents("Codex", tasks)
        self.assertEqual(len(result["agents"]), 4)
        self.assertEqual(len(broker.active_leases("agent")), 4)
        self.assertEqual(result["committed_context_tokens"], 0)
        self.assertEqual(broker.seats, {})
        broker.max_agent_leases = 6
        with self.assertRaises(HTTPException) as caught:
            await broker.start_agents("Codex", tasks)
        self.assertEqual(caught.exception.detail["code"], "agent_queue_full")
        self.assertEqual(len(broker.active_leases("agent")), 4)

    async def test_mixed_agent_ceilings_reuse_the_same_pool_without_reducing_normal_guarantees(self):
        name = "qwen3.8-27b"
        pool = 1408 * K
        broker = self.grow_broker(pool=pool, agent_guarantee_tokens=160 * K, agent_min_context_tokens=96 * K)
        broker.container_spec(name).update(resident_only=True, max_concurrency=16)
        def openings():
            info = broker.context_grant_snapshot(name, pool)
            return info["additional_agent_slots"], info["additional_compact_agent_slots"], info["additional_request_slots"]
        self.assertEqual(openings(), (8, 14, 16))
        normal = self.agent(broker, "normal", pool=pool)
        await self.turn(broker, normal, 5 * K)
        self.assertEqual(broker.seats[normal]["guarantee"], 160 * K)
        self.assertEqual(openings(), (7, 12, 15))
        for i in range(12):
            short = self.agent(broker, f"short{i}", ceiling=(64 if i == 0 else 96) * K, pool=pool)
            await self.turn(broker, short, 5 * K)
            self.assertEqual(broker.seats[short]["ceiling"], 96 * K)
        self.assertEqual(openings(), (0, 0, 3))
        await self.turn_refused(broker, self.agent(broker, "waiting", ceiling=96 * K, pool=pool), 5 * K)
        broker.seat_drop(normal)
        self.assertEqual(openings(), (1, 2, 4))
        await self.turn(broker, "waiting", 5 * K)
        self.assertEqual(openings(), (0, 1, 3))

    async def test_resident_partial_wave_starts_three_waits_one_and_refills(self):
        name = "qwen3.8-27b"
        broker = self.grow_broker(agent_guarantee_tokens=160 * K, agent_seat_poll_seconds=60)
        broker.container_spec(name).update(resident_only=True, max_concurrency=16)
        for key, window in (("a", 204800), ("b", 204288), ("c", 163840)):
            await self.call(broker, self.lease(broker, key, window))
        def snapshot():
            return broker.context_grant_snapshot(name, POOL)
        self.assertEqual(snapshot()["agent_admission_tokens"], 651776)
        self.assertEqual(snapshot()["additional_agent_slots"], 3)
        self.assertEqual(snapshot()["additional_request_slots"], 13)
        waiting = asyncio.Event()
        broker.update_agent_job = MagicMock(side_effect=lambda *args, **kwargs: waiting.set())
        jobs = [self.agent(broker, str(i)) for i in range(4)]
        tasks = [asyncio.create_task(broker.wait_agent_seat("job-" + key, key, name, 300, growth=broker.agent_growth[key])) for key in jobs]
        await asyncio.wait_for(waiting.wait(), 1)
        self.assertEqual(sum(key in broker.seats for key in jobs), 3)
        self.assertEqual(snapshot()["additional_agent_slots"], 0)
        self.assertEqual(snapshot()["additional_request_slots"], 10)
        self.assertEqual(snapshot()["agents_waiting"], 1)
        self.assertEqual(snapshot()["waiting"][0]["admission_tokens"], 163840)
        self.assertEqual(snapshot()["waiting"][0]["shortfall_tokens"], 3584)
        broker.seat_drop("b")
        await asyncio.wait_for(asyncio.gather(*tasks), 1)
        self.assertEqual(snapshot()["agents_running"], 4)
        self.assertEqual(snapshot()["agents_waiting"], 0)

    async def test_cancelled_agent_releases_its_queue_position_before_ticket_expiry(self):
        name = "qwen3.8-27b"
        broker = self.grow_broker(agent_seat_poll_seconds=60)
        broker.container_spec(name).update(resident_only=True, max_concurrency=1)
        await self.turn(broker, self.agent(broker, "first"), 10 * K)
        waiting = asyncio.Event()
        broker.update_agent_job = MagicMock(side_effect=lambda *args, **kwargs: waiting.set())
        key = self.agent(broker, "cancel")
        task = asyncio.create_task(broker.wait_agent_seat("job-cancel", key, name, 300, growth=broker.agent_growth[key]))
        await asyncio.wait_for(waiting.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await broker.release(key)
        broker.seat_drop("first")
        await self.turn(broker, self.agent(broker, "next"), 10 * K)
        self.assertEqual(list(broker.seats), ["next"])
        self.assertFalse(broker.seat_queue)

    async def test_resident_batch_backfills_a_gap_until_the_larger_request_ages(self):
        name = "qwen3.8-27b"
        broker = self.grow_broker(pool=64 * K, prompt=K, agent_guarantee_tokens=32 * K, batch_reserve_tokens=0)
        broker.container_spec(name).update(resident_only=True, max_concurrency=16)
        await self.call(broker, self.lease(broker, "held", 57 * K))
        def snapshot():
            return broker.context_grant_snapshot(name, 64 * K)
        def body(n):
            return {"messages": BODY["messages"], "max_tokens": n}
        await self.refused(broker, self.lease(broker, "large"), body=body(10 * K), leave=False)
        self.assertEqual(snapshot()["additional_request_slots"], 3)
        call = await broker.reserve_inference(self.lease(broker, "small"), body(2 * K + 1), "chat/completions", counted={})
        self.assertEqual(snapshot()["request_admission_tokens"], 3584)
        self.assertEqual(snapshot()["additional_request_slots"], 1)
        broker.release_inference_reservation(call[0])
        self.assertEqual(snapshot()["additional_request_slots"], 3)
        next(iter(broker.seat_queue.values()))["since"] -= 121
        await self.refused(broker, "small", body=body(2 * K))
        broker.seat_drop("held")
        await self.call(broker, "large", body=body(10 * K))

    async def test_resident_agent_session_and_batch_interleavings(self):
        model = "qwen3.8-27b"
        pool = 400 * K
        broker = self.grow_broker(pool=pool, agent_guarantee_tokens=160 * K)
        broker.container_spec(model).update(resident_only=True, max_concurrency=4)
        agent = self.agent(broker, "agent", pool=pool)
        session = self.lease(broker, "session", 135 * K)
        batch = self.lease(broker, "batch")
        events = ("start", "grow", "compact", "finish", "connect", "disconnect", "submit", "complete")
        for order in itertools.permutations(events):
            if not (order.index("start") < order.index("grow") < order.index("compact") < order.index("finish")
                    and order.index("connect") < order.index("disconnect") and order.index("submit") < order.index("complete")):
                continue
            call = None
            for i, action in enumerate(order):
                trace = " -> ".join(order[:i + 1])
                if action == "start":
                    await self.turn(broker, agent, 10 * K)
                elif action == "grow":
                    if session in broker.seats or batch in broker.seats:
                        refusal = await self.turn_refused(broker, agent, 220 * K)
                        self.assertEqual(refusal.status_code, 400, trace)
                    else:
                        await self.turn(broker, agent, 220 * K)
                elif action == "compact":
                    await self.turn(broker, agent, 10 * K)
                elif action == "finish":
                    broker.seat_drop(agent)
                elif action == "connect":
                    if agent in broker.seats and broker.seats[agent]["window"] + 135 * K > pool:
                        refusal = await self.turn_refused(broker, session, 10 * K)
                        self.assertEqual(refusal.status_code, 409, trace)
                    else:
                        await self.turn(broker, session, 10 * K)
                elif action == "disconnect":
                    broker.seat_drop(session)
                elif action == "submit":
                    body = {"messages": BODY["messages"], "max_tokens": 50 * K}
                    call = await broker.reserve_inference(batch, body, "chat/completions", counted={"prompt_tokens": 20 * K + 1})
                elif action == "complete":
                    broker.release_inference_reservation(call[0])
                grants = broker.context_grant_snapshot(model, pool)
                fixed = 135 * K if session in broker.seats else 0
                live = 70 * K + 512 if batch in broker.seats else 0
                if agent in broker.seats:
                    fixed += max(160 * K, broker.seats[agent]["window"])
                self.assertLessEqual(fixed + live, pool, trace)
                for count in range(1, 5):
                    fits = len(broker.seats) + count <= 4
                    self.assertEqual(grants["additional_agent_slots"] >= count,
                                     fits and fixed + count * 160 * K + max(live, 64 * K) <= pool, trace)
                    self.assertEqual(grants["additional_request_slots"] >= count,
                                     fits and fixed + live + count * 2048 <= pool, trace)
            self.assertFalse(broker.seats or broker.inference_reservations, trace)

    async def test_resident_limit_counts_actual_start_and_engine_seats(self):
        name = "qwen3.8-27b"
        broker = self.grow_broker(agent_guarantee_tokens=64 * K)
        broker.container_spec(name).update(resident_only=True, max_concurrency=3)
        for i in range(3):
            await self.turn(broker, self.agent(broker, str(i)), 10 * K)
        self.assertEqual(broker.context_grant_snapshot(name, POOL)["additional_agent_slots"], 0)
        await self.turn_refused(broker, self.agent(broker, "fourth"), 10 * K)
        broker.seat_drop(next(iter(broker.seats)))
        self.assertTrue(broker.seat_blocked("large", "large", 3, time.monotonic(), tokens=1100*K, pool=POOL, model=name, budget=64*K, growing=True))

    async def test_resident_growth_preserves_other_windows_and_the_batch_reserve(self):
        name = "qwen3.8-27b"
        broker = self.grow_broker(agent_guarantee_tokens=160 * K)
        broker.container_spec(name).update(resident_only=True, max_concurrency=8)
        agents = [self.agent(broker, str(i)) for i in range(7)]
        for key in agents:
            await self.turn(broker, key, 10 * K)
        for prompt in (120, 180, 220):
            await self.turn(broker, agents[0], prompt * K)
        self.assertLessEqual(broker.seats[agents[0]]["window"], POOL - (6 * 160 + 64) * K)
        broker.client = TokenClient(1024)
        for lease in (self.owner_lease(broker, "owner"), self.lease(broker, "direct")):
            await self.refused(broker, lease, window=80 * K)
        await self.refused(broker, "direct", body={"messages": BODY["messages"], "max_tokens": 70 * K})
        await self.call(broker, "direct", body={"messages": BODY["messages"], "max_tokens": 63 * K})
        for key in agents[1:]:
            await self.turn(broker, key, 150 * K)
        self.assertLessEqual(broker.ledger_committed(), POOL - 64 * K)
        self.assertFalse(any(seat.get("target") for seat in broker.seats.values()))
        broker.seat_drop(agents[-1])
        await self.turn(broker, agents[0], 270 * K)
        self.assertGreater(broker.seats[agents[0]]["window"], 270 * K)

    async def test_resident_queue_wakes_on_release_and_rechecks_placement(self):
        name = "qwen3.8-27b"
        broker = self.grow_broker(agent_seat_poll_seconds=60)
        broker.container_spec(name).update(resident_only=True, max_concurrency=1)
        first = self.agent(broker, "first")
        second = self.agent(broker, "second")
        await self.turn(broker, first, 10 * K)
        queued = asyncio.Event()
        broker.update_agent_job = MagicMock(side_effect=lambda *args, **kwargs: queued.set())
        task = asyncio.create_task(broker.wait_agent_seat("job-second", second, name, 300, growth=broker.agent_growth[second]))
        await asyncio.wait_for(queued.wait(), 1)
        self.assertNotIn(second, broker.seats)
        broker.kv_capacity_tokens.side_effect = HTTPException(503, {"code": "qengine_resident_limits_mismatch", "retryable": False})
        broker.seat_drop(first)
        with self.assertRaises(HTTPException):
            await asyncio.wait_for(task, 1)
        self.assertNotIn(second, broker.seats)
        self.assertFalse(broker.seat_queue)

    async def test_resident_queue_uses_a_smaller_opening_without_starving_a_large_start(self):
        name = "qwen3.8-27b"
        broker = self.grow_broker(agent_guarantee_tokens=160 * K)
        broker.container_spec(name).update(resident_only=True, max_concurrency=8)
        for key in ("a", "b"):
            await self.call(broker, self.lease(broker, key, 500 * K))
        large = self.agent(broker, "large", estimate=170 * K)
        blocked = await self.turn_refused(broker, large, 170 * K, leave=False)
        self.assertEqual(blocked.detail["limiting_factor"], "context_guarantee")
        small = self.agent(broker, "small")
        await self.turn(broker, small, 10 * K)
        broker.seat_drop(small)
        next(iter(broker.seat_queue.values()))["since"] -= 121
        await self.turn_refused(broker, small, 10 * K)
        broker.seat_drop("a")
        await self.turn(broker, large, 170 * K)
        self.assertEqual(broker.seats[large]["used"], 170 * K)

    async def test_resident_http_status_reports_live_slots_and_stops_on_missing_evidence(self):
        name = "qwen3.8-27b"
        broker = self.grow_broker(agent_guarantee_tokens=160 * K)
        broker.container_spec(name).update(resident_only=True, max_concurrency=8, container_name="model")
        del broker.status
        broker.gpu_memory_snapshot = AsyncMock(return_value=None)
        broker.artifact_report = AsyncMock(return_value={})
        broker.docker = SimpleNamespace(inspect=AsyncMock(return_value={"Id": "c1", "State": {"Status": "running"}}))
        broker.model_ready = True
        broker.ready_container_id = "c1"
        await self.turn(broker, self.agent(broker, "first"), 10 * K)
        broker.model_cache = {name: (time.monotonic(), {"Id": "c1", "State": {"Status": "running"}})}
        await broker.status()
        await broker.shared.settle()
        grants = (await broker.status())["context_grants"]
        self.assertEqual(grants["physical_kv_tokens"], POOL)
        self.assertEqual(grants["additional_agent_slots"], 6)
        broker.kv_capacity_tokens.side_effect = HTTPException(503, {"code": "qengine_weights_offloaded"})
        broker.shared.forget(("kv", name))
        await broker.status()
        await broker.shared.settle()
        status = await broker.status()
        self.assertEqual(status["backend_load_error"]["code"], "qengine_weights_offloaded")
        self.assertEqual(status["context_grants"]["additional_agent_slots"], 0)

    async def test_the_hard_guarantee_admits_nine_agents_and_queues_the_tenth(self):
        broker = self.grow_broker()
        for index in range(9):
            await self.turn(broker, self.agent(broker, f"a{index}"), 10 * K)
        self.assertEqual(len(broker.seats), 9)
        self.assertEqual(broker.ledger_guaranteed(), 9 * 128 * K)
        exc = await self.turn_refused(broker, self.agent(broker, "a9"), 10 * K)
        self.assertEqual(exc.status_code, 409)
        self.assertEqual(exc.detail["limiting_factor"], "context_guarantee")
        self.assertEqual(broker.ledger_committed(), 9 * 74 * K)

    async def test_a_direct_tool_session_grows_from_a_small_guarantee(self):
        broker = self.grow_broker(session_default_context_tokens=199680)
        lease_id = self.lease(broker, "owner")
        counted = await self.turn(broker, lease_id, 10 * K)
        seat = broker.seats[lease_id]
        self.assertEqual((seat["window"], seat["guarantee"], seat["ceiling"]), (74 * K, 64 * K, 195 * K))
        self.assertEqual(counted["window"], 74 * K)
        self.assertFalse(seat.get("pinned"))
        await self.turn(broker, lease_id, 120 * K)
        self.assertEqual(seat["window"], 184 * K)
        await self.turn(broker, lease_id, 160 * K)
        self.assertEqual(seat["window"], 195 * K)
        exc = await self.turn_refused(broker, lease_id, 196 * K)
        self.assertEqual(exc.status_code, 400)
        self.assertEqual(exc.detail["code"], "context_length_exceeded")

    async def test_a_model_can_set_its_own_session_window(self):
        broker = self.grow_broker(session_default_context_tokens=199680)
        lease_id = self.lease(broker, "owner")
        model = broker.lease(lease_id)["model_name"]
        broker.container_spec(model)["session_default_context_tokens"] = 256 * K
        self.assertEqual(broker.session_default_window({"max-model-len": 1024 * K, "max-num-seqs": 1}, 1024 * K, model), 256 * K)
        await self.turn(broker, lease_id, 10 * K)
        self.assertEqual(broker.seats[lease_id]["ceiling"], 256 * K)

    async def test_seven_default_agents_run_beside_a_direct_tool_session(self):
        broker = self.grow_broker(session_default_context_tokens=199680)
        del broker.config["agent_guarantee_tokens"]
        await self.turn(broker, self.lease(broker, "owner"), 10 * K)
        for index in range(7):
            await self.turn(broker, self.agent(broker, f"a{index}"), 10 * K)
        self.assertEqual(broker.ledger_guaranteed(), 64 * K + 7 * 160 * K)
        exc = await self.turn_refused(broker, self.agent(broker, "a7"), 10 * K)
        self.assertEqual(exc.detail["limiting_factor"], "context_guarantee")
        self.assertEqual(sum(1 for key, seat in broker.seats.items() if seat.get("guarantee") and key in set(broker.agent_leases.values())), 7)

    async def test_the_default_guarantee_admits_seven_agents(self):
        broker = self.grow_broker()
        del broker.config["agent_guarantee_tokens"]
        for index in range(7):
            await self.turn(broker, self.agent(broker, f"a{index}"), 10 * K)
        self.assertEqual(broker.ledger_guaranteed(), 7 * 160 * K)
        exc = await self.turn_refused(broker, self.agent(broker, "a7"), 10 * K)
        self.assertEqual(exc.detail["limiting_factor"], "context_guarantee")

    async def test_an_agent_is_admitted_with_its_start_window_not_its_ceiling(self):
        broker = self.grow_broker()
        lease_id = self.agent(broker, "a", ceiling=400 * K)
        counted = await self.turn(broker, lease_id, 10 * K)
        seat = broker.seats[lease_id]
        self.assertEqual(seat["window"], 74 * K)
        self.assertEqual(seat["guarantee"], 128 * K)
        self.assertEqual(seat["ceiling"], 400 * K)
        self.assertEqual(counted["window"], 74 * K)

    async def test_a_ceiling_below_the_guarantee_is_raised_to_the_guarantee(self):
        broker = self.grow_broker()
        lease_id = self.agent(broker, "a", ceiling=64 * K)
        await self.turn(broker, lease_id, 10 * K)
        self.assertEqual(broker.seats[lease_id]["ceiling"], 128 * K)

    async def test_the_window_grows_with_the_context_and_stops_at_the_ceiling(self):
        broker = self.grow_broker()
        lease_id = self.agent(broker, "a", ceiling=300 * K)
        await self.turn(broker, lease_id, 10 * K)
        counted = await self.turn(broker, lease_id, 20 * K)
        self.assertEqual(broker.seats[lease_id]["window"], 138 * K)
        self.assertEqual(counted["context_headers"], {"X-Context-Window": str(138 * K)})
        await self.turn(broker, lease_id, 80 * K)
        self.assertEqual(broker.seats[lease_id]["window"], 202 * K)
        await self.turn(broker, lease_id, 150 * K)
        self.assertEqual(broker.seats[lease_id]["window"], 266 * K)
        await self.turn(broker, lease_id, 220 * K)
        self.assertEqual(broker.seats[lease_id]["window"], 300 * K)
        exc = await self.turn_refused(broker, lease_id, 300 * K)
        self.assertEqual(exc.status_code, 400)
        self.assertIn(f"maximum context length is {300 * K} tokens", exc.detail["error"]["message"])
        self.assertEqual(exc.headers, {"X-Context-Window": str(300 * K)})

    async def test_a_large_tool_output_grows_the_window_in_one_step(self):
        broker = self.grow_broker()
        lease_id = self.agent(broker, "a")
        await self.turn(broker, lease_id, 10 * K)
        await self.turn(broker, lease_id, 200 * K)
        self.assertEqual(broker.seats[lease_id]["window"], 264 * K)

    async def test_growth_above_the_guarantee_keeps_a_start_window_free(self):
        broker = self.grow_broker(pool=400 * K)
        lease_id = self.agent(broker, "a", pool=400 * K)
        await self.turn(broker, lease_id, 10 * K)
        await self.turn(broker, lease_id, 150 * K)
        self.assertEqual(broker.seats[lease_id]["window"], 214 * K)
        await self.turn(broker, lease_id, 200 * K)
        self.assertEqual(broker.seats[lease_id]["window"], 278 * K)
        await self.turn(broker, lease_id, 250 * K)
        self.assertEqual(broker.seats[lease_id]["window"], 278 * K)
        self.assertGreaterEqual(400 * K - broker.ledger_committed(), 80 * K)

    async def test_only_an_admissible_head_short_of_room_freezes_growth(self):
        broker = self.grow_broker(pool=600 * K)
        first = self.agent(broker, "a", pool=600 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 300 * K)
        self.assertEqual(broker.seats[first]["window"], 364 * K)
        broker.seats[first]["inflight"] = 1
        second = self.agent(broker, "b", pool=600 * K)
        await self.turn(broker, second, 10 * K)
        head = self.agent(broker, "c", pool=600 * K, estimate=100 * K)
        exc = await self.turn_refused(broker, head, 100 * K, leave=False)
        self.assertEqual(exc.detail["limiting_factor"], "context_pool")
        self.assertTrue(broker.growth_frozen("qwen3.8-27b", 600 * K, 32))
        await self.turn(broker, second, 60 * K)
        self.assertEqual(broker.seats[second]["window"], 128 * K)
        await self.turn(broker, second, 80 * K)
        self.assertEqual(broker.seats[second]["window"], 128 * K)

    async def test_a_head_beyond_the_guarantee_budget_does_not_freeze_growth(self):
        broker = self.grow_broker(pool=400 * K)
        lease_id = self.agent(broker, "a", pool=400 * K)
        await self.turn(broker, lease_id, 10 * K)
        other = self.agent(broker, "b", pool=400 * K)
        await self.turn(broker, other, 10 * K)
        late = self.agent(broker, "c", pool=400 * K)
        exc = await self.turn_refused(broker, late, 10 * K, leave=False)
        self.assertEqual(exc.detail["limiting_factor"], "context_guarantee")
        self.assertFalse(broker.growth_frozen("qwen3.8-27b", 400 * K, 32))

    async def test_room_for_the_head_comes_from_trimming_idle_headroom_but_never_below_the_guarantee(self):
        broker = self.grow_broker(pool=650 * K)
        first = self.agent(broker, "a", pool=650 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 290 * K)
        self.assertEqual(broker.seats[first]["window"], 354 * K)
        broker.seats[first]["used"] = 40 * K
        small = self.agent(broker, "b", pool=650 * K)
        await self.turn(broker, small, 10 * K)
        broker.seats[small]["used"] = 10 * K
        head = self.agent(broker, "c", pool=650 * K)
        broker.client = TokenClient(200 * K)
        await self.call(broker, head)
        self.assertEqual(broker.seats[first]["window"], 128 * K)
        self.assertEqual(broker.seats[small]["window"], 74 * K)
        self.assertEqual(broker.seats[head]["window"], 264 * K)

    async def test_a_session_above_its_guarantee_gets_a_target_and_meets_it_by_compacting(self):
        broker = self.grow_broker(pool=700 * K)
        first = self.agent(broker, "a", pool=700 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 300 * K)
        self.assertEqual(broker.seats[first]["window"], 364 * K)
        broker.seats[first]["inflight"] = 1
        head = self.agent(broker, "b", pool=700 * K)
        exc = await self.turn_refused(broker, head, 300 * K, leave=False)
        self.assertEqual(exc.detail["limiting_factor"], "context_pool")
        target = broker.seats[first]["target"]
        self.assertGreaterEqual(target, 128 * K)
        self.assertLessEqual(target, 364 * K - 64 * K)
        broker.seats[first]["inflight"] = 0
        exc = await self.turn_refused(broker, first, 300 * K)
        self.assertEqual(exc.status_code, 400)
        self.assertIn(f"maximum context length is {target} tokens", exc.detail["error"]["message"])
        self.assertEqual(exc.headers["X-Context-Target"], str(target))
        await self.turn(broker, first, 40 * K)
        self.assertEqual(broker.seats[first]["window"], 104 * K)
        self.assertIsNone(broker.seats[first]["target"])
        self.assertEqual(broker.seats[first]["reclaims"], 1)
        await self.turn(broker, head, 300 * K)
        self.assertIn(head, broker.seats)

    async def test_a_prompt_above_the_default_ceiling_raises_the_ceiling_but_not_an_explicit_one(self):
        broker = self.grow_broker(pool=900 * K)
        lease_id = self.lease(broker, "a", None)
        broker.agent_leases["job-a"] = lease_id
        broker.agent_growth[lease_id] = broker.growth_profile(None, 900 * K, 10 * K, 900 * K) | {"ceiling": 160 * K}
        await self.turn(broker, lease_id, 200 * K)
        self.assertEqual(broker.seats[lease_id]["ceiling"], 232 * K)
        self.assertEqual(broker.seats[lease_id]["window"], 232 * K)
        explicit = self.agent(broker, "b", ceiling=160 * K, pool=900 * K)
        exc = await self.turn_refused(broker, explicit, 200 * K)
        self.assertEqual(exc.status_code, 400)

    async def test_an_idle_holder_above_its_guarantee_is_struck_at_once_without_a_target(self):
        broker = self.grow_broker(pool=700 * K)
        first = self.agent(broker, "a", pool=700 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 300 * K)
        broker.seats[first]["last"] -= 200
        head = self.agent(broker, "b", pool=700 * K)
        await self.turn(broker, head, 300 * K)
        self.assertIn(head, broker.seats)
        self.assertIsNone(broker.seats[first]["target"])
        self.assertLess(broker.seats[first]["window"], 364 * K)
        self.assertEqual(broker.seats[first]["reclaims"], 1)

    async def test_a_second_400_for_the_same_target_abandons_it(self):
        broker = self.grow_broker(pool=700 * K)
        first = self.agent(broker, "a", pool=700 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 300 * K)
        broker.seats[first]["inflight"] = 1
        head = self.agent(broker, "b", pool=700 * K)
        await self.turn_refused(broker, head, 300 * K, leave=False)
        self.assertIsNotNone(broker.seats[first]["target"])
        broker.seats[first]["inflight"] = 0
        exc = await self.turn_refused(broker, first, 300 * K)
        self.assertEqual(exc.status_code, 400)
        await self.turn_refused(broker, head, 300 * K, leave=False)
        exc = await self.turn(broker, first, 300 * K)
        self.assertIsNone(broker.seats[first]["target"])
        self.assertEqual(broker.seats[first]["reclaims"], 1)

    async def test_status_shows_running_waiting_compactions_and_big_session_warning(self):
        broker = self.grow_broker(pool=300 * K)
        first = self.agent(broker, "a", pool=300 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn_refused(broker, self.agent(broker, "b", pool=300 * K), 10 * K, leave=False)
        snapshot = broker.context_grant_snapshot("qwen3.8-27b", 300 * K)
        self.assertEqual(snapshot["agents_running"], 1)
        self.assertEqual(snapshot["agents_waiting"], 1)
        self.assertEqual(snapshot["forced_compactions_15m"], 0)
        self.assertEqual(snapshot["warnings"], [])
        broker.note_compaction(time.monotonic())
        self.assertEqual(broker.context_grant_snapshot("qwen3.8-27b", 300 * K)["forced_compactions_15m"], 1)
        self.lease(broker, "big", 120 * K)
        broker.client = TokenClient(10 * K)
        await self.call(broker, "big", seat="big", body={"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {"name": "f"}}], "max_tokens": 1000})
        self.assertTrue(broker.context_grant_snapshot("qwen3.8-27b", 300 * K)["warnings"])

    async def test_an_agent_is_refused_at_once_when_the_pool_is_too_small_for_any_guarantee(self):
        broker = self.grow_broker(pool=65 * K)
        broker.model = AsyncMock(return_value={})
        broker.backend_limits = MagicMock(return_value={"max-model-len": 1048576})
        broker.kv_capacity_tokens = AsyncMock(return_value=65 * K)
        with self.assertRaises(RuntimeError):
            await broker.agent_growth_profile("qwen3.8-27b", None, 10 * K)

    async def test_no_target_is_set_when_the_freed_room_would_not_be_enough(self):
        broker = self.grow_broker(pool=700 * K)
        first = self.agent(broker, "a", pool=700 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 300 * K)
        broker.seats[first]["inflight"] = 1
        broker.reclaim_room("qwen3.8-27b", 400 * K, time.monotonic())
        self.assertIsNone(broker.seats[first]["target"])

    async def test_a_session_reclaimed_three_times_is_protected(self):
        broker = self.grow_broker(pool=700 * K)
        first = self.agent(broker, "a", pool=700 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 300 * K)
        broker.seats[first].update(inflight=1, reclaims=3)
        broker.reclaim_room("qwen3.8-27b", 100 * K, time.monotonic())
        self.assertIsNone(broker.seats[first]["target"])
        broker.seats[first].update(reclaims=1, reclaimed_at=time.monotonic())
        broker.reclaim_room("qwen3.8-27b", 100 * K, time.monotonic())
        self.assertIsNone(broker.seats[first]["target"])

    async def test_a_window_shrinks_back_after_the_agent_compacts(self):
        broker = self.grow_broker()
        lease_id = self.agent(broker, "a")
        await self.turn(broker, lease_id, 10 * K)
        await self.turn(broker, lease_id, 200 * K)
        self.assertEqual(broker.seats[lease_id]["window"], 264 * K)
        await self.turn(broker, lease_id, 30 * K)
        self.assertEqual(broker.seats[lease_id]["window"], 94 * K)

    async def test_growth_inside_the_guarantee_waits_then_compacts_after_the_deadline(self):
        broker = self.grow_broker(pool=400 * K)
        first = self.agent(broker, "a", pool=400 * K)
        await self.turn(broker, first, 10 * K)
        second = self.agent(broker, "b", pool=400 * K)
        await self.turn(broker, second, 10 * K)
        broker.seats[first]["inflight"] = 1
        filler = "fill"
        broker.seats[filler] = {"inflight": 1, "last": time.monotonic(), "since": time.monotonic(), "model": "qwen3.8-27b", "lease_id": "x", "window": 400 * K - 148 * K, "committed": 400 * K - 148 * K}
        exc = await self.turn_refused(broker, second, 100 * K)
        self.assertEqual(exc.status_code, 409)
        self.assertEqual(exc.detail["limiting_factor"], "guarantee_growth")
        broker.seats[second]["waiting_since"] -= 31
        exc = await self.turn_refused(broker, second, 100 * K)
        self.assertEqual(exc.status_code, 400)
        self.assertEqual(broker.seats[second]["guarantee_misses"], 1)

    async def test_agent_windows_survive_a_broker_restart(self):
        broker = self.grow_broker()
        lease_id = self.agent(broker, "a")
        await self.turn(broker, lease_id, 10 * K)
        await self.turn(broker, lease_id, 200 * K)
        restarted = self.grow_broker()
        restarted.db = broker.db
        restarted.restore_seats({lease_id})
        seat = restarted.seats[lease_id]
        self.assertEqual(seat["window"], 264 * K)
        self.assertEqual(seat["guarantee"], 128 * K)
        self.assertTrue(seat["pinned"])
        self.assertEqual(restarted.agent_growth[lease_id]["ceiling"], 400 * K)
        restarted.restore_seats(set())
        self.assertEqual(restarted.db.execute("SELECT COUNT(*) FROM seat_windows").fetchone()[0], 0)

    async def test_a_dropped_seat_is_forgotten(self):
        broker = self.grow_broker()
        lease_id = self.agent(broker, "a")
        await self.turn(broker, lease_id, 10 * K)
        broker.seat_drop(lease_id)
        self.assertEqual(broker.db.execute("SELECT COUNT(*) FROM seat_windows").fetchone()[0], 0)

    def owner_lease(self, broker, name):
        broker.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated,context_mode) VALUES(?,?,?,?,?,?,?,?,?,?,?)", (name, "OpenCode owner", "agent", "qwen3.8-27b", 1, None, 9999999999, "active", 1, 1, "remaining"))
        return name

    async def test_the_owner_is_admitted_on_room_even_when_nine_agents_hold_every_guarantee(self):
        broker = self.grow_broker()
        for index in range(9):
            await self.turn(broker, self.agent(broker, f"a{index}"), 10 * K)
        owner = self.owner_lease(broker, "owner")
        broker.client = TokenClient(10 * K)
        await self.call(broker, owner, seat="session:owner", window=256 * K)
        self.assertEqual(broker.seats["session:owner"]["window"], 256 * K)
        self.assertGreater(broker.ledger_guaranteed(), POOL - 64 * K)
        exc = await self.turn_refused(broker, self.agent(broker, "late"), 10 * K)
        self.assertEqual(exc.detail["limiting_factor"], "context_guarantee")

    async def test_an_owner_short_of_room_freezes_growth_and_gets_room_from_targets(self):
        broker = self.grow_broker(pool=700 * K)
        first = self.agent(broker, "a", pool=700 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 300 * K)
        broker.seats[first]["inflight"] = 1
        owner = self.owner_lease(broker, "owner")
        broker.client = TokenClient(10 * K)
        counted = {"seat_window": 400 * K}
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_inference(owner, dict(BODY), "chat/completions", counted=counted, seat_key="session:owner")
        self.assertEqual(caught.exception.detail["limiting_factor"], "context_pool")
        self.assertIsNotNone(broker.seats[first]["target"])
        self.assertTrue(broker.growth_frozen("qwen3.8-27b", 700 * K, 32))

    async def test_a_waiting_batch_item_neither_freezes_growth_nor_takes_room_from_agents(self):
        broker = self.grow_broker(pool=500 * K)
        first = self.agent(broker, "a", pool=500 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 300 * K)
        self.assertEqual(broker.seats[first]["window"], 364 * K)
        broker.seats[first]["inflight"] = 1
        self.lease(broker, "batch", None)
        broker.client = TokenClient(200 * K)
        counted = {}
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_inference("batch", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1000}, "chat/completions", counted=counted, seat_key="item")
        self.assertEqual(caught.exception.detail["limiting_factor"], "context_pool")
        self.assertTrue(next(iter(broker.seat_queue.values()))["oneshot"])
        self.assertIsNone(broker.seats[first]["target"])
        self.assertFalse(broker.growth_frozen("qwen3.8-27b", 500 * K, 32))

    async def test_a_restored_growing_seat_stays_fixed_once_the_flag_is_off(self):
        broker = self.grow_broker()
        lease_id = self.agent(broker, "a")
        await self.turn(broker, lease_id, 10 * K)
        broker.config["context_growth"] = False
        broker.client = TokenClient(60 * K)
        await self.call(broker, lease_id)
        self.assertEqual(broker.seats[lease_id]["window"], 74 * K)

    async def test_a_batch_item_passes_an_agent_that_waits_for_a_guarantee(self):
        broker = self.grow_broker(pool=300 * K)
        await self.turn(broker, self.agent(broker, "a", pool=300 * K), 10 * K)
        exc = await self.turn_refused(broker, self.agent(broker, "b", pool=300 * K), 10 * K, leave=False)
        self.assertEqual(exc.detail["limiting_factor"], "context_guarantee")
        self.lease(broker, "batch", None)
        broker.client = TokenClient(10 * K)
        await self.call(broker, "batch", seat="item", body={"messages": [{"role": "user", "content": "x"}], "max_tokens": 1000})
        self.assertNotIn("item", broker.seats)

    async def test_a_session_with_tools_passes_an_agent_that_waits_for_a_guarantee(self):
        broker = self.grow_broker(pool=300 * K)
        await self.turn(broker, self.agent(broker, "a", pool=300 * K), 10 * K)
        exc = await self.turn_refused(broker, self.agent(broker, "b", pool=300 * K), 10 * K, leave=False)
        self.assertEqual(exc.detail["limiting_factor"], "context_guarantee")
        self.lease(broker, "chat", 32 * K)
        broker.client = TokenClient(10 * K)
        await self.call(broker, "chat", seat="talk", body={"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {"name": "f"}}], "max_tokens": 1000})
        self.assertIn("talk", broker.seats)

    async def test_sessions_beyond_the_reserve_stop_passing_an_agent_after_two_minutes(self):
        broker = self.grow_broker(pool=300 * K)
        await self.turn(broker, self.agent(broker, "a", pool=300 * K), 10 * K)
        await self.turn_refused(broker, self.agent(broker, "b", pool=300 * K), 10 * K, leave=False)
        for item in broker.seat_queue.values():
            item["since"] -= 121
        tools = [{"type": "function", "function": {"name": "f"}}]
        self.lease(broker, "chat", 100 * K)
        broker.client = TokenClient(10 * K)
        exc = await self.refused(broker, "chat", seat="talk", body={"messages": [{"role": "user", "content": "x"}], "tools": tools, "max_tokens": 1000})
        self.assertEqual(exc.detail["limiting_factor"], "conversation_seats")
        self.lease(broker, "batch", None)
        await self.call(broker, "batch", seat="item", body={"messages": [{"role": "user", "content": "x"}], "max_tokens": 1000})

    async def test_batch_items_inside_the_reserve_do_not_cost_agents_their_guarantee(self):
        broker = self.grow_broker(pool=330 * K)
        broker.client = TokenClient(10 * K)
        body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1000}
        for item in ("i1", "i2", "i3"):
            self.lease(broker, item, None)
            await broker.reserve_inference(item, dict(body), "chat/completions", counted={}, seat_key=item)
        await self.turn(broker, self.agent(broker, "a", pool=330 * K), 10 * K)
        await self.turn(broker, self.agent(broker, "b", pool=330 * K), 10 * K)
        held, batches = broker.ledger_split("qwen3.8-27b")
        self.assertEqual(held, 256 * K)
        self.assertGreater(batches, 30 * K)

    async def test_with_the_owner_in_session_a_batch_item_still_passes_a_long_guarantee_wait(self):
        broker = self.grow_broker()
        self.lease(broker, "owner", 256 * K)
        broker.db.execute("UPDATE leases SET owner='OpenCode owner' WHERE id='owner'")
        broker.client = TokenClient(10 * K)
        await self.call(broker, "owner", seat="owner", body={"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function", "function": {"name": "f"}}], "max_tokens": 1000})
        for index in range(7):
            await self.turn(broker, self.agent(broker, f"a{index}"), 10 * K)
        exc = await self.turn_refused(broker, self.agent(broker, "a7"), 10 * K, leave=False)
        self.assertEqual(exc.detail["limiting_factor"], "context_guarantee")
        for item in broker.seat_queue.values():
            item["since"] -= 600
        self.lease(broker, "batch", None)
        broker.client = TokenClient(10 * K)
        await self.call(broker, "batch", seat="item", body={"messages": [{"role": "user", "content": "x"}], "max_tokens": 1000})

    async def test_proactive_reclaim_keeps_its_targets(self):
        broker = self.grow_broker(pool=700 * K)
        first = self.agent(broker, "a", pool=700 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 300 * K)
        broker.seats[first]["inflight"] = 1
        filler = self.agent(broker, "f", pool=700 * K)
        await self.turn(broker, filler, 180 * K)
        broker.seats[filler]["inflight"] = 1
        second = self.agent(broker, "b", pool=700 * K)
        await self.turn(broker, second, 10 * K)
        await self.turn(broker, second, 60 * K)
        targets = [k for k, seat in broker.seats.items() if seat.get("target") is not None]
        self.assertTrue(targets)
        await self.turn(broker, second, 61 * K)
        self.assertEqual(targets, [k for k, seat in broker.seats.items() if seat.get("target") is not None])

    async def test_a_target_is_cancelled_once_nobody_waits_for_room(self):
        broker = self.grow_broker(pool=700 * K)
        first = self.agent(broker, "a", pool=700 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 300 * K)
        broker.seats[first]["inflight"] = 1
        exc = await self.turn_refused(broker, self.agent(broker, "b", pool=700 * K), 300 * K, leave=False)
        self.assertEqual(exc.detail["limiting_factor"], "context_pool")
        self.assertIsNotNone(broker.seats[first]["target"])
        broker.seat_queue.clear()
        broker.seat_purge(time.monotonic())
        self.assertIsNone(broker.seats[first]["target"])

    async def test_a_target_is_cancelled_when_only_guarantee_blocked_agents_wait(self):
        broker = self.grow_broker(pool=700 * K)
        first = self.agent(broker, "a", pool=700 * K)
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 300 * K)
        broker.seats[first]["inflight"] = 1
        await self.turn_refused(broker, self.agent(broker, "b", pool=700 * K), 300 * K, leave=False)
        self.assertIsNotNone(broker.seats[first]["target"])
        broker.seats[first]["target_hits"] = 1
        broker.seat_queue.clear()
        broker.seat_queue["seat:z"] = {"key": "z", "seen": time.monotonic(), "rank": 2, "window": 74 * K, "model": "qwen3.8-27b", "budget": 600 * K, "growing": True, "oneshot": False, "since": time.monotonic(), "pool": 700 * K}
        broker.seat_purge(time.monotonic())
        self.assertIsNone(broker.seats[first]["target"])
        self.assertEqual(broker.seats[first]["target_hits"], 0)

    async def test_a_held_seat_with_the_default_ceiling_raises_it_for_a_big_prompt(self):
        broker = self.grow_broker(pool=900 * K)
        first = self.agent(broker, "a", ceiling=409600, pool=900 * K)
        self.assertFalse(broker.agent_growth[first]["explicit"])
        await self.turn(broker, first, 10 * K)
        await self.turn(broker, first, 390 * K)
        self.assertEqual(broker.seats[first]["ceiling"], 422 * K)

    def test_a_small_pool_lowers_the_guarantee_so_one_agent_still_fits(self):
        broker = self.grow_broker(pool=160 * K)
        profile = broker.growth_profile(None, 160 * K, 10 * K, 160 * K)
        self.assertEqual(profile["guarantee"], 96 * K)
        self.assertFalse(broker.guarantee_short(profile["guarantee"], 160 * K, "qwen3.8-27b", True))

    async def test_the_first_request_of_a_seat_made_on_the_fly_carries_the_window(self):
        broker = self.grow_broker()
        lease_id = self.agent(broker, "a")
        counted = await self.turn(broker, lease_id, 10 * K)
        self.assertEqual(counted["context_headers"], {"X-Context-Window": str(74 * K)})

    async def test_opencode_agents_keep_fixed_windows_even_with_the_flag(self):
        broker = self.grow_broker()
        broker.config["agent_runner"] = "opencode"
        self.assertFalse(broker.growth_on())
        self.assertEqual(broker.default_agent_context("qwen3.8-27b"), broker.ledger_floor(POOL // 32))

    async def test_without_the_flag_agents_keep_fixed_windows(self):
        broker = self.make(prompt=10 * K)
        lease_id = self.lease(broker, "a", 200 * K)
        broker.agent_leases["job"] = lease_id
        await self.call(broker, lease_id)
        self.assertEqual(broker.seats[lease_id]["window"], 200 * K)
        self.assertNotIn("guarantee", broker.seats[lease_id])
        self.assertEqual(broker.default_agent_context("qwen3.8-27b"), broker.ledger_floor(POOL // 32))


class GrowthTextTests(unittest.TestCase):
    def test_compact_context_must_cover_headroom_and_stay_within_the_normal_guarantee(self):
        import config_loader
        for size, valid in ((0, False), ("98304", False), (65535, False), (98304, True), (163841, False)):
            issues = config_loader.validate({"agent_min_context_tokens": size})
            self.assertEqual(any("agent_min_context_tokens" in issue for issue in issues), not valid)

    def test_growth_instructions_name_the_ceiling_and_no_agent_count(self):
        import app
        hardware = {"machine": "m", "model": "x", "label": "x", "backend": "b", "where": "all cards", "seats": 32, "context": 1048576, "agent_window": 409600, "ledger": True, "growth": True, "guarantee": 131072, "start_extra": 65536}
        text = app._mcp_instructions(hardware)
        self.assertIn("context_length is only that ceiling (default 409600)", text)
        self.assertIn("do not plan around an agent count", text)
        self.assertIn("only where the project's instructions or the user ask for them", text)
        self.assertNotIn("holds a seat's share", text)
        hardware["growth"] = False
        self.assertIn("holds a seat's share", app._mcp_instructions(hardware))
        for ledger in (True, False):
            hardware["ledger"] = ledger
            self.assertIn("Use local coding agents only where the project's instructions or the user ask for them", app._mcp_instructions(hardware))

    def test_config_check_flags_a_model_window_below_the_guarantee(self):
        import config_loader
        config = {"context_ledger": True, "context_growth": True, "agent_runner": "pi", "managed_models": ["m"], "container_runtime": {"models": {"m": {"max_context_tokens": 39936}}}}
        self.assertFalse(any("below agent_guarantee_tokens" in line for line in config_loader.validate(config)))
        self.assertTrue(any("below agent_guarantee_tokens 163840" in line for line in config_loader.growth_warnings(config)))
        config["context_growth"] = False
        self.assertEqual(config_loader.growth_warnings(config), [])

    def test_pi_settings_with_the_ledger_off_match_the_old_compaction(self):
        from opencode_agent import compaction_buffer
        settings = pi_agent.agent_settings(39936, 9984, None, None)
        self.assertEqual(settings["compaction"]["reserveTokens"], compaction_buffer(39936, 9984))
        self.assertEqual(settings["compaction"]["keepRecentTokens"], pi_agent.KEEP_RECENT_TOKENS)

    def test_levels_drop_the_window_column_when_windows_grow(self):
        import guidance
        data = {"status": "s", "levels": {"rule": {"title": "t", "reasoning_level": "low", "context_length": 98304}}}
        self.assertNotIn("98304", guidance.levels_text(data, True))
        self.assertIn("98304", guidance.levels_text(data))
        self.assertNotIn("98304", guidance.markdown(data, True))


class PiGrowthConfigTests(unittest.TestCase):
    def test_a_growing_agent_gets_a_32k_reserve_its_start_window_and_the_extension(self):
        with tempfile.TemporaryDirectory() as root:
            agent_dir = pi_agent.write_agent_dir(Path(root) / "agent", [], "http://x/v1", "m", 74 * K, 32 * K, reserve_tokens=32 * K)
            settings = json.loads((agent_dir / "settings.json").read_text())
            models = json.loads((agent_dir / "models.json").read_text())
            self.assertEqual(settings["compaction"]["reserveTokens"], 32 * K)
            self.assertEqual(models["providers"][pi_agent.PROVIDER]["models"][0]["contextWindow"], 74 * K)
            self.assertEqual((agent_dir / pi_agent.EXTENSION_NAME).read_text(), pi_agent.EXTENSION_SOURCE.read_text())
            args = pi_agent.agent_args("pi", agent_dir, "m", "p", "go", False, extension=agent_dir / pi_agent.EXTENSION_NAME)
            self.assertEqual(args[args.index("--extension") + 1], str(agent_dir / pi_agent.EXTENSION_NAME))

    def test_a_fixed_agent_gets_no_extension(self):
        with tempfile.TemporaryDirectory() as root:
            agent_dir = pi_agent.write_agent_dir(Path(root) / "agent", [], "http://x/v1", "m", 200 * K, 32 * K)
            self.assertFalse((agent_dir / pi_agent.EXTENSION_NAME).exists())
            self.assertNotIn("--extension", pi_agent.agent_args("pi", agent_dir, "m", "p", "go", False))

    def test_the_prompt_estimate_counts_texts_and_files(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "AGENTS.md"
            path.write_text("x" * 3000)
            self.assertEqual(pi_agent.prompt_estimate("a" * 300, "b" * 300, [path, Path(root) / "missing"]), pi_agent.BASE_PROMPT_TOKENS + 1200)


if __name__ == "__main__":
    unittest.main()
