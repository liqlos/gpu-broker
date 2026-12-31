import asyncio
import json
import sqlite3
import unittest
from types import SimpleNamespace

from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from batch import BatchManager
from reasoning import apply_reasoning_level


class FakeBroker:
    def __init__(self):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.db.row_factory = sqlite3.Row

    def ledger_on(self):
        return False


class FakeResponse:
    def __init__(self, status_code=200, finish_reason="stop"):
        self.status_code = status_code
        self.finish_reason = finish_reason

    def json(self):
        return {"choices": [{"message": {"content": "done"}, "finish_reason": self.finish_reason}], "usage": {"completion_tokens": 1}}


class FakeClient:
    def __init__(self):
        self.calls = 0

    async def post(self, url, json, timeout):
        self.calls += 1
        return FakeResponse()


class FlakyClient(FakeClient):
    def __init__(self):
        super().__init__()
        self.failed = False

    async def post(self, url, json, timeout):
        self.calls += 1
        if json["messages"][0]["content"] == "Prompt 0" and not self.failed:
            self.failed = True
            return FakeResponse(503)
        return FakeResponse()


class TruncateOnceClient(FakeClient):
    async def post(self, url, json, timeout):
        self.calls += 1
        return FakeResponse(finish_reason="length" if self.calls == 1 else "stop")


class BlockingClient(FakeClient):
    def __init__(self):
        super().__init__()
        self.started = asyncio.Event()
        self.gate = asyncio.Event()

    async def post(self, url, json, timeout):
        self.calls += 1
        if self.calls >= 4:
            self.started.set()
        await self.gate.wait()
        return FakeResponse()


class OneSlowClient(FakeClient):
    def __init__(self):
        super().__init__()
        self.gate = asyncio.Event()
        self.all_started = asyncio.Event()

    async def post(self, url, json, timeout):
        self.calls += 1
        if self.calls == 8:
            self.all_started.set()
        if json["messages"][0]["content"] == "Prompt 0":
            await self.gate.wait()
        return FakeResponse()


class RunningBroker(FakeBroker):
    def __init__(self):
        super().__init__()
        self.config = {"codex_model_names": ["test-model"], "public_url": "http://127.0.0.1:8096"}
        self.client = FakeClient()
        self.acquired = []
        self.released = []
        self.renewed = []
        self.proxy_calls = []

    async def usable_model(self, name):
        return {"name": name}

    def backend_limits(self, model):
        return {"max-num-seqs": 4}

    def container_spec(self, name):
        return {"environment": {"MAX_LEN": "8192"}}

    async def acquire(self, spec):
        lease_id = str(len(self.acquired) + 1)
        self.acquired.append((lease_id, spec.requested_agents))
        return {"lease_id": lease_id}

    async def release(self, lease_id):
        self.released.append(lease_id)

    async def renew(self, lease_id, seconds):
        self.renewed.append((lease_id, seconds))

    async def proxy(self, lease_id, body, request):
        request_body = body.copy()
        reasoning_level = request_body.pop("reasoning_level", None)
        if reasoning_level:
            apply_reasoning_level(request_body, reasoning_level)
        self.proxy_calls.append((lease_id, request_body.copy()))
        response = await self.client.post("upstream", json=request_body, timeout=300)
        if response.status_code >= 400:
            return JSONResponse(response.json(), status_code=response.status_code)

        async def chunks():
            yield json.dumps(response.json()).encode("utf-8")

        return StreamingResponse(chunks(), status_code=response.status_code, media_type="application/json")


class CapacityBroker(RunningBroker):
    def __init__(self, limiting_factor, code="inference_capacity_exceeded"):
        super().__init__()
        self.limiting_factor = limiting_factor
        self.code = code
        self.capacity_changed = asyncio.Event()
        self.gate = asyncio.Event()
        self.rejected = asyncio.Event()
        self.active = 1
        self.capacity_rejections = 0

    async def proxy(self, lease_id, body, request):
        if self.active >= 4:
            self.capacity_rejections += 1
            self.rejected.set()
            raise HTTPException(409, {"code": self.code, "retryable": True, "limiting_factor": self.limiting_factor, "requested": {"total_tokens": 64}, "available": {"kv_capacity_tokens": 1024}})
        self.active += 1
        try:
            await self.gate.wait()
            return await super().proxy(lease_id, body, request)
        finally:
            self.active -= 1
            self.capacity_changed.set()


class ImpossibleCapacityBroker(RunningBroker):
    def __init__(self):
        super().__init__()
        self.calls = 0

    async def proxy(self, lease_id, body, request):
        self.calls += 1
        raise HTTPException(409, {"code": "inference_capacity_exceeded", "retryable": True, "limiting_factor": "measured_kv_capacity", "requested": {"total_tokens": 2048}, "available": {"kv_capacity_tokens": 1024}})


class BatchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.broker = FakeBroker()
        self.manager = BatchManager(self.broker, None)
        self.gate = asyncio.Event()

        async def paused_run(_):
            await self.gate.wait()

        self.manager.run = paused_run

    async def asyncTearDown(self):
        self.gate.set()
        if self.manager.tasks:
            await asyncio.gather(*list(self.manager.tasks.values()), return_exceptions=True)
        self.broker.db.close()

    async def test_idempotency_and_conflict(self):
        items = [{"item_id": "a", "prompt": "Answer A", "max_tokens": 32}]
        first = await self.manager.submit("Codex", items, "same")
        repeated = await self.manager.submit("Codex", items, "same")
        self.assertEqual(first["batch_id"], repeated["batch_id"])
        with self.assertRaises(HTTPException) as raised:
            await self.manager.submit("Codex", [{"item_id": "a", "prompt": "Answer B"}], "same")
        self.assertEqual(raised.exception.status_code, 409)

    async def test_recover_and_retry_interrupted_items(self):
        batch = await self.manager.submit("Codex", [{"item_id": "a", "prompt": "A"}, {"item_id": "b", "prompt": "B"}], "recovery")
        self.broker.db.execute("UPDATE inference_batch_items SET state='running' WHERE batch_id=? AND item_id='a'", (batch["batch_id"],))
        await self.manager.recover()
        snapshot = self.manager.snapshot(batch["batch_id"])
        self.assertEqual(snapshot["state"], "interrupted")
        self.assertEqual([item["state"] for item in snapshot["items"]], ["interrupted", "interrupted"])
        with self.assertRaises(HTTPException) as raised:
            await self.manager.retry_failed(batch["batch_id"])
        self.assertEqual(raised.exception.status_code, 409)
        self.manager.tasks[batch["batch_id"]].cancel()
        await asyncio.gather(self.manager.tasks[batch["batch_id"]], return_exceptions=True)
        self.manager.tasks.pop(batch["batch_id"], None)
        retried = await self.manager.retry_failed(batch["batch_id"])
        self.assertEqual(retried["state"], "running")
        self.assertEqual([item["state"] for item in retried["items"]], ["queued", "queued"])

    async def test_invalid_items(self):
        with self.assertRaises(HTTPException):
            await self.manager.submit("Codex", [{"item_id": "a", "prompt": "A"}, {"item_id": "a", "prompt": "B"}])
        with self.assertRaises(HTTPException):
            await self.manager.submit("Codex", [{"item_id": "a", "prompt": "A", "max_tokens": 0}])
        with self.assertRaises(HTTPException):
            await self.manager.submit("Codex", [{"item_id": "a", "prompt": "A", "reasoning_level": "maximum"}])
        with self.assertRaises(HTTPException):
            await self.manager.submit("Codex", [{"item_id": "a", "prompt": "A", "max_tokens": 32769}])
        for value in (-0.1, 2.5, "hot", True):
            with self.assertRaises(HTTPException):
                await self.manager.submit("Codex", [{"item_id": "a", "prompt": "A", "temperature": value}])

    async def test_reasoning_level_is_saved_per_item(self):
        batch = await self.manager.submit("Codex", [{"item_id": "a", "prompt": "A", "reasoning_level": "low"}, {"item_id": "b", "prompt": "B", "reasoning_level": "xhigh"}, {"item_id": "c", "prompt": "C", "reasoning_level": "high"}])
        self.assertEqual([item["reasoning_level"] for item in batch["items"]], ["low", "xhigh", "xhigh"])


class BatchLeaseReuseTests(unittest.IsolatedAsyncioTestCase):
    async def test_batch_uses_reasoning_aware_default_output_budget(self):
        broker = RunningBroker()
        broker.config["default_inference_output_tokens"] = 16384
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": "a", "prompt": "Explain a medium code change"}])
            await manager.tasks[batch["batch_id"]]
            body = broker.proxy_calls[0][1]
            self.assertEqual(body["max_tokens"], 16384)
            self.assertEqual(body["thinking_token_budget"], 6144)
            self.assertEqual(batch["items"][0]["max_tokens"], 16384)
        finally:
            broker.db.close()

    async def test_batch_item_temperature_reaches_request(self):
        broker = RunningBroker()
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": "a", "prompt": "A", "temperature": 0}, {"item_id": "b", "prompt": "B"}])
            await manager.tasks[batch["batch_id"]]
            bodies = {call[1]["messages"][0]["content"]: call[1] for call in broker.proxy_calls}
            self.assertEqual(bodies["A"]["temperature"], 0.0)
            self.assertNotIn("temperature", bodies["B"])
        finally:
            broker.db.close()

    async def test_truncated_batch_item_is_incomplete_and_retry_increases_budget(self):
        broker = RunningBroker()
        broker.client = TruncateOnceClient()
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": "a", "prompt": "Give a detailed answer", "max_tokens": 8192}])
            await manager.tasks[batch["batch_id"]]
            result = manager.snapshot(batch["batch_id"])
            self.assertEqual(result["state"], "completed_with_errors")
            self.assertEqual(result["items"][0]["state"], "failed")
            self.assertEqual(result["items"][0]["result"]["finish_reason"], "length")
            self.assertEqual(result["items"][0]["error"]["code"], "output_truncated")
            await manager.retry_failed(batch["batch_id"])
            await manager.tasks[batch["batch_id"]]
            result = manager.snapshot(batch["batch_id"])
            self.assertEqual(result["state"], "succeeded")
            self.assertEqual(result["items"][0]["state"], "succeeded")
            self.assertEqual(result["items"][0]["max_tokens"], 16384)
            self.assertEqual(broker.proxy_calls[0][1]["max_tokens"], 8192)
            self.assertEqual(broker.proxy_calls[1][1]["max_tokens"], 16384)
        finally:
            broker.db.close()

    async def test_batch_fails_impossible_kv_request_without_waiting(self):
        broker = ImpossibleCapacityBroker()
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": "a", "prompt": "A"}])
            await asyncio.wait_for(manager.tasks[batch["batch_id"]], 1)
            item = manager.snapshot(batch["batch_id"])["items"][0]
            self.assertEqual(item["state"], "failed")
            self.assertEqual(broker.calls, 1)
        finally:
            broker.db.close()

    async def test_batch_waits_for_agent_sequence_capacity(self):
        await self.check_batch_waits_for_capacity("max_num_seqs")

    async def test_batch_waits_for_agent_kv_capacity(self):
        await self.check_batch_waits_for_capacity("measured_kv_capacity")

    async def test_batch_waits_for_external_pressure(self):
        await self.check_batch_waits_for_capacity("llm_vram_budget", "insufficient_vram")

    async def check_batch_waits_for_capacity(self, limiting_factor, code="inference_capacity_exceeded"):
        broker = CapacityBroker(limiting_factor, code)
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": str(index), "prompt": f"Prompt {index}"} for index in range(4)])
            await asyncio.wait_for(broker.rejected.wait(), 2)
            self.assertEqual(manager.snapshot(batch["batch_id"])["state"], "running")
            broker.gate.set()
            await asyncio.wait_for(manager.tasks[batch["batch_id"]], 3)
            result = manager.snapshot(batch["batch_id"])
            self.assertEqual(result["state"], "succeeded")
            self.assertEqual([item["attempts"] for item in result["items"]], [1] * 4)
            self.assertEqual(broker.client.calls, 4)
            self.assertGreater(broker.capacity_rejections, 0)
        finally:
            broker.gate.set()
            broker.db.close()

    async def test_short_item_can_reach_resident_admission_behind_a_full_wave_of_waiters(self):
        broker = RunningBroker()
        broker.ledger_on = lambda: True
        broker.container_spec = lambda name: {"resident_only": True}
        broker.seats = {}
        small = asyncio.Event()
        finish = asyncio.Event()
        async def proxy(lease_id, body, request, seat_key):
            if body["max_tokens"] > 128:
                await finish.wait()
            else:
                broker.seats[seat_key] = {}
                small.set()
                await finish.wait()
            return await RunningBroker.proxy(broker, lease_id, body, request)
        broker.proxy = proxy
        manager = BatchManager(broker, SimpleNamespace)
        try:
            items = [{"item_id": str(i), "prompt": "Test", "max_tokens": n} for i, n in enumerate([2048] * 4 + [128])]
            batch = await manager.submit("Codex", items)
            task = manager.tasks[batch["batch_id"]]
            try:
                await asyncio.wait_for(small.wait(), 1)
                states = [item["state"] for item in manager.snapshot(batch["batch_id"])["items"]]
                self.assertEqual(states, ["queued"] * 4 + ["running"])
            finally:
                finish.set()
                await task
            self.assertEqual(broker.acquired, [("1", 4)])
            self.assertEqual(manager.snapshot(batch["batch_id"])["state"], "succeeded")
        finally:
            broker.db.close()

    async def test_free_lane_takes_next_queued_item(self):
        broker = RunningBroker()
        broker.client = OneSlowClient()
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": str(index), "prompt": f"Prompt {index}"} for index in range(8)])
            await asyncio.wait_for(broker.client.all_started.wait(), 2)
            broker.client.gate.set()
            await manager.tasks[batch["batch_id"]]
            self.assertEqual(manager.snapshot(batch["batch_id"])["state"], "succeeded")
        finally:
            broker.client.gate.set()
            broker.db.close()

    async def test_reuses_one_lease_for_parallel_batch(self):
        broker = RunningBroker()
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": str(index), "prompt": f"Prompt {index}"} for index in range(20)])
            await manager.tasks[batch["batch_id"]]
            result = manager.snapshot(batch["batch_id"])
            self.assertEqual(result["state"], "succeeded")
            self.assertEqual(broker.acquired, [("1", 4)])
            self.assertEqual(broker.released, ["1"])
            self.assertEqual(len(broker.renewed), 0)
            self.assertEqual(broker.client.calls, 20)
            self.assertEqual(len(broker.proxy_calls), 20)
            self.assertTrue(all(call[0] == "1" for call in broker.proxy_calls))
            self.assertTrue(all(item["attempts"] == 1 for item in result["items"]))
        finally:
            broker.db.close()

    async def test_failed_item_can_retry_after_other_items_finish(self):
        broker = RunningBroker()
        broker.client = FlakyClient()
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": str(index), "prompt": f"Prompt {index}"} for index in range(8)])
            await manager.tasks[batch["batch_id"]]
            result = manager.snapshot(batch["batch_id"])
            self.assertEqual(result["state"], "completed_with_errors")
            self.assertEqual([item["item_id"] for item in result["items"] if item["state"] == "failed"], ["0"])
            await manager.retry_failed(batch["batch_id"])
            await manager.tasks[batch["batch_id"]]
            result = manager.snapshot(batch["batch_id"])
            self.assertEqual(result["state"], "succeeded")
            self.assertEqual(result["items"][0]["attempts"], 2)
            self.assertEqual(broker.acquired, [("1", 4), ("2", 1)])
            self.assertEqual(broker.released, ["1", "2"])
        finally:
            broker.db.close()

    async def test_cancelled_batch_releases_shared_lease(self):
        broker = RunningBroker()
        broker.client = BlockingClient()
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": str(index), "prompt": f"Prompt {index}"} for index in range(8)])
            await asyncio.wait_for(broker.client.started.wait(), 2)
            task = manager.tasks[batch["batch_id"]]
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.assertEqual(manager.snapshot(batch["batch_id"])["state"], "cancelled")
            self.assertEqual(broker.acquired, [("1", 4)])
            self.assertEqual(broker.released, ["1"])
        finally:
            broker.db.close()

    async def test_heartbeat_failure_stops_batch_and_releases_lease(self):
        broker = RunningBroker()
        broker.client = BlockingClient()
        manager = BatchManager(broker, SimpleNamespace)
        fail_heartbeat = asyncio.Event()

        async def failing_heartbeat(_):
            await fail_heartbeat.wait()
            raise RuntimeError("lease renewal failed")

        manager.lease_heartbeat = failing_heartbeat
        try:
            batch = await manager.submit("Codex", [{"item_id": str(index), "prompt": f"Prompt {index}"} for index in range(8)])
            await asyncio.wait_for(broker.client.started.wait(), 2)
            fail_heartbeat.set()
            await asyncio.wait_for(manager.tasks[batch["batch_id"]], 2)
            result = manager.snapshot(batch["batch_id"])
            self.assertEqual(result["state"], "completed_with_errors")
            self.assertTrue(any(item["error"] and "lease renewal failed" in item["error"] for item in result["items"]))
            self.assertEqual(broker.released, ["1"])
            self.assertTrue(all(item["state"] in ("failed", "cancelled") for item in result["items"]))
        finally:
            broker.client.gate.set()
            broker.db.close()


class NoUsageResponse(FakeResponse):
    def json(self):
        return {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}


class NoUsageClient(FakeClient):
    async def post(self, url, json, timeout):
        self.calls += 1
        return NoUsageResponse()


class TimedClient(FakeClient):
    async def post(self, url, json, timeout):
        await asyncio.sleep(0.03)
        return await super().post(url, json, timeout)


class BatchTimingTests(unittest.IsolatedAsyncioTestCase):
    async def test_successful_item_records_request_timing(self):
        broker = RunningBroker()
        broker.client = TimedClient()
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": "a", "prompt": "A"}])
            await manager.tasks[batch["batch_id"]]
            item = manager.snapshot(batch["batch_id"])["items"][0]
            self.assertEqual(item["state"], "succeeded")
            self.assertGreater(item["result"]["elapsed_seconds"], 0)
            self.assertEqual(item["result"]["output_tokens_per_second"], 1 / item["result"]["elapsed_seconds"])
            self.assertEqual(item["result"]["usage"], {"completion_tokens": 1})
        finally:
            broker.db.close()

    async def test_missing_usage_yields_zero_throughput(self):
        broker = RunningBroker()
        broker.client = NoUsageClient()
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": "a", "prompt": "A"}])
            await manager.tasks[batch["batch_id"]]
            item = manager.snapshot(batch["batch_id"])["items"][0]
            self.assertEqual(item["state"], "succeeded")
            self.assertIsNone(item["result"]["usage"])
            self.assertEqual(item["result"]["output_tokens_per_second"], 0)
        finally:
            broker.db.close()

    async def test_old_persisted_results_remain_readable(self):
        broker = RunningBroker()
        manager = BatchManager(broker, SimpleNamespace)
        try:
            batch = await manager.submit("Codex", [{"item_id": "a", "prompt": "A"}])
            await manager.tasks[batch["batch_id"]]
            broker.db.execute("UPDATE inference_batch_items SET result=? WHERE batch_id=? AND item_id='a'", (json.dumps({"content": "old", "finish_reason": "stop", "usage": None}), batch["batch_id"]))
            item = manager.snapshot(batch["batch_id"])["items"][0]
            self.assertEqual(item["result"], {"content": "old", "finish_reason": "stop", "usage": None})
        finally:
            broker.db.close()


def main():
    unittest.main()


if __name__ == "__main__":
    main()
