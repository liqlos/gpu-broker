import asyncio
import random
import time
import unittest
from unittest.mock import AsyncMock, MagicMock

from app import HTTPException
import test_conversation_seats as seats_module
from test_conversation_seats import BODY


class AdversarialSeatTests(unittest.IsolatedAsyncioTestCase):
    make = seats_module.SeatTests.make
    pause = seats_module.SeatTests.pause
    fill = seats_module.SeatTests.fill
    blocked = seats_module.SeatTests.blocked

    async def test_zombie_ticket_does_not_shorten_idle_reclaim(self):
        broker = self.make()
        await self.fill(broker)
        zombie = {}
        await self.blocked(broker, "lease-5", zombie)
        now = time.monotonic()
        stale = float(broker.config.get("seat_ticket_stale_seconds", 20))
        broker.seat_queue["seat:lease-5"]["seen"] = now - stale - 1
        for seat in broker.seats.values():
            seat["last"] = now - 300
        broker.seat_purge(now)
        self.assertEqual(len(broker.seats), 5)
        self.assertEqual(len(broker.seat_queue), 0)

    async def test_owner_waiters_are_admitted_in_arrival_order(self):
        broker = self.make()
        await self.fill(broker)
        broker.seat_blocked("owner-a", "seat:owner-a", 5, time.monotonic(), front=True)
        broker.seat_blocked("owner-b", "seat:owner-b", 5, time.monotonic(), front=True)
        self.assertEqual(list(broker.seat_queue), ["seat:owner-a", "seat:owner-b"])

    async def test_returning_seat_keeps_owner_order_ahead_of_it(self):
        broker = self.make()
        now = time.monotonic()
        broker.seat_blocked("x", "seat:x", 0, now)
        broker.seat_returning["r"] = now
        broker.seat_blocked("o1", "seat:o1", 0, now, front=True)
        broker.seat_blocked("o2", "seat:o2", 0, now, front=True)
        broker.seat_blocked("r", "seat:r", 0, now)
        order = list(broker.seat_queue)
        self.assertEqual(order[:3], ["seat:o1", "seat:o2", "seat:r"])

    async def test_disconnected_client_unblocks_the_next_waiter(self):
        broker = self.make(wait=3600)
        await self.fill(broker)
        request = MagicMock(headers={})
        request.is_disconnected = AsyncMock(return_value=True)
        with self.assertRaises(HTTPException) as caught:
            await broker.proxy("lease-5", dict(BODY), request)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertFalse(broker.seat_queue)
        self.assertFalse(broker.seat_waiters)

    async def test_second_request_of_a_session_keeps_the_place_when_the_first_leaves(self):
        broker = self.make(wait=3600)
        await self.fill(broker)
        first = asyncio.ensure_future(broker.proxy("lease-5", dict(BODY), None))
        await asyncio.sleep(0.1)
        other = asyncio.ensure_future(broker.proxy("lease-6", dict(BODY), None))
        await asyncio.sleep(0.1)
        second = asyncio.ensure_future(broker.proxy("lease-5", dict(BODY), None))
        await asyncio.sleep(0.1)
        self.assertEqual(list(broker.seat_queue), ["seat:lease-5", "seat:lease-6"])
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        self.assertEqual(list(broker.seat_queue), ["seat:lease-5", "seat:lease-6"])
        second.cancel()
        await asyncio.gather(second, return_exceptions=True)
        self.assertEqual(list(broker.seat_queue), ["seat:lease-6"])
        other.cancel()
        await asyncio.gather(other, return_exceptions=True)
        self.assertEqual(len(broker.seat_queue), 0)
        self.assertEqual(broker.seat_waiters, {})

    async def test_queued_direct_lease_is_not_expired_while_waiting(self):
        broker = self.make(wait=3600)
        await self.fill(broker)
        broker.db.execute("UPDATE leases SET expires=? WHERE id=?", (time.time() + 1, "lease-6"))
        task = asyncio.ensure_future(broker.proxy("lease-6", dict(BODY), None))
        await asyncio.sleep(0.3)
        await asyncio.sleep(1.2)
        broker.config["lease_expiry_timeout_seconds"] = 0.2
        await broker.expire_leases()
        await asyncio.sleep(0.05)
        cancelled = task.done()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertFalse(cancelled)
        self.assertEqual(broker.lease("lease-6")["state"], "active")


    async def test_a_stream_that_never_starts_does_not_leak_its_seat(self):
        broker = self.make()
        ok = [b'data: {"id": "1", "choices": []}\n\n', b'data: [DONE]\n\n']
        broker.client = seats_module.SequenceClient([seats_module.StreamResponse(200, ok, {"content-type": "text/event-stream"})])
        response = await asyncio.ensure_future(broker.proxy("lease-0", dict(BODY, stream=True), None))
        self.assertEqual(broker.seats["lease-0"]["inflight"], 1)
        self.assertEqual(len(broker.inference_reservations), 1)
        broker.seat_purge(time.monotonic() + 100)
        self.assertEqual(len(broker.inference_reservations), 1)
        broker.seat_purge(time.monotonic() + 1000)
        self.assertEqual(broker.inference_reservations, {})
        self.assertEqual(broker.seats["lease-0"]["inflight"], 0)
        del response

    async def test_a_running_stream_is_not_reaped(self):
        broker = self.make()
        ok = [b'data: {"id": "1", "choices": []}\n\n', b'data: [DONE]\n\n']
        broker.client = seats_module.SequenceClient([seats_module.StreamResponse(200, ok, {"content-type": "text/event-stream"})])
        response = await broker.proxy("lease-0", dict(BODY, stream=True), None)
        iterator = response.body_iterator.__aiter__()
        await iterator.__anext__()
        broker.seat_purge(time.monotonic() + 10000)
        self.assertEqual(len(broker.inference_reservations), 1)
        async for _ in iterator:
            pass
        self.assertEqual(broker.inference_reservations, {})


    def test_random_simulation_against_reference_invariants(self):
        for seed in range(150):
            rng = random.Random(seed)
            broker = self.make_bare()
            cap = rng.randint(1, 4)
            stale = 20.0
            broker.config["seat_ticket_stale_seconds"] = stale
            broker.config["conversation_idle_seconds"] = 900
            broker.config["conversation_idle_busy_seconds"] = 180
            clock = 1000.0
            clients = {}
            arrival = 0
            admitted_order = []
            stalled_since = None
            for step in range(1500):
                clock += rng.random() * 4
                roll = rng.random()
                if roll < 0.12 and len(clients) < 14:
                    key = f"k{rng.randint(0, 11)}"
                    if key not in clients:
                        arrival += 1
                        clients[key] = {"state": "wait", "arrival": arrival, "front": rng.random() < 0.1, "next": clock, "work": 0}
                for key, client in list(clients.items()):
                    if client["state"] == "wait" and clock >= client["next"]:
                        if rng.random() < 0.04:
                            client["state"] = "gone"
                            client["gone_at"] = clock
                            continue
                        blocked = broker.seat_blocked(key, f"seat:{key}", cap, clock, front=client["front"])
                        client["next"] = clock + rng.random() * 5
                        if not blocked:
                            waiting = [(other["arrival"], other_key) for other_key, other in clients.items() if other["state"] == "wait" and other_key != key and other_key in {item["key"] for item in broker.seat_queue.values()} and not other["front"] and other["arrival"] < client["arrival"] and key not in broker.seats]
                            ranks = broker.seat_queue.get(f"seat:{key}", {}).get("rank", 2)
                            if not client["front"] and ranks == 2:
                                earlier = [w for w in waiting if broker.seat_queue[f"seat:{w[1]}"]["rank"] == 2]
                                self.assertEqual(earlier, [], f"seed {seed}: {key} jumped the queue")
                            broker.seat_take(key, f"seat:{key}", "m", key, clock)
                            client["state"] = "run"
                            client["done"] = clock + rng.random() * 30
                            admitted_order.append(key)
                    elif client["state"] == "run" and clock >= client["done"]:
                        broker.seat_finished(key)
                        client["state"] = rng.choice(["think", "end"])
                        client["resume"] = clock + rng.random() * 400
                    elif client["state"] == "think" and clock >= client["resume"]:
                        if rng.random() < 0.5 and key in broker.seats:
                            broker.seat_take(key, f"seat:{key}", "m", key, clock)
                            client["state"] = "run"
                            client["done"] = clock + rng.random() * 30
                        else:
                            client["state"] = "wait"
                            client["next"] = clock
                    elif client["state"] == "end":
                        if rng.random() < 0.5:
                            broker.seat_drop(key)
                        del clients[key]
                    elif client["state"] == "gone" and clock - client["gone_at"] > 60:
                        del clients[key]
                broker.seat_purge(clock)
                self.assertLessEqual(len(broker.seats), cap, f"seed {seed}")
                for ticket, item in broker.seat_queue.items():
                    self.assertLessEqual(clock - item["seen"], stale, f"seed {seed}: stale ticket kept")
                live = [k for k, c in clients.items() if c["state"] == "wait" and k not in broker.seats]
                if live and len(broker.seats) < cap:
                    stalled_since = stalled_since if stalled_since is not None and stalled_count == len(admitted_order) else clock
                    stalled_count = len(admitted_order)
                    self.assertLess(clock - stalled_since, 60, f"seed {seed}: free seat, live waiters, no admission")
                else:
                    stalled_since = None
                    stalled_count = len(admitted_order)
                for key, seat in broker.seats.items():
                    owner = clients.get(key)
                    running = 1 if owner and owner["state"] == "run" else 0
                    self.assertEqual(seat["inflight"], running, f"seed {seed}: seat {key} inflight drift")
            self.assertLessEqual(len(broker.seat_returning), 400)

    def make_bare(self):
        broker = self.make()
        return broker


if __name__ == "__main__":
    unittest.main()
