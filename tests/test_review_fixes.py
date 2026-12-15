import asyncio
import types
import unittest
from unittest.mock import AsyncMock, MagicMock

from fastapi import HTTPException

import test_broker_direct_runtime as base


def fake_upstream(count_after_close=None):
    state = types.SimpleNamespace(name="ACTIVE")
    node = types.SimpleNamespace(_state=state, _request_count=1, closed=0)

    async def response_closed():
        node.closed += 1

    node._response_closed = response_closed
    chain = types.SimpleNamespace(_connection=node)
    chain = types.SimpleNamespace(_stream=chain)
    chain = types.SimpleNamespace(_httpcore_stream=chain)
    chain = types.SimpleNamespace(_stream=chain)
    chain = types.SimpleNamespace(stream=chain)

    async def aclose():
        if count_after_close is not None:
            node._request_count = count_after_close

    chain.aclose = aclose
    return chain, node


class ReleaseUpstreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_connection_left_active_by_the_close_is_finished(self):
        upstream, node = fake_upstream()
        broker_cls = base.DirectRuntimeTests.make_broker(None).__class__
        await broker_cls.release_upstream(upstream)
        self.assertEqual(node.closed, 1)

    async def test_a_connection_taken_by_another_request_is_left_alone(self):
        upstream, node = fake_upstream(count_after_close=2)
        broker_cls = base.DirectRuntimeTests.make_broker(None).__class__
        await broker_cls.release_upstream(upstream)
        self.assertEqual(node.closed, 0)


class FinishedCallsTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_running_calls_keep_their_lease_alive(self):
        broker = base.DirectRuntimeTests.make_broker(None)
        done = asyncio.ensure_future(asyncio.sleep(0))
        await done
        running = asyncio.ensure_future(asyncio.sleep(30))
        broker.calls = {done: {"lease_id": "finished-lease"}, running: {"lease_id": "running-lease"}}
        broker.keep_lease_alive = MagicMock()
        try:
            await broker.expire_leases()
        finally:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
        kept = {c.args[0] for c in broker.keep_lease_alive.call_args_list}
        self.assertEqual(kept, {"running-lease"})


class PermanentCapacityErrorTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_request_that_can_never_fit_is_refused_at_once(self):
        broker = base.DirectRuntimeTests.make_broker(None)
        broker.config.update({"conversation_seats": 5, "agent_default_context_tokens": 1000, "container_runtime": {"models": {"qwen3.8-27b": {"backend": "vllm"}}}})
        broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=8"]})
        broker.kv_capacity_tokens = AsyncMock(return_value=100000)
        base.DirectRuntimeTests.add_lease(None, broker, "lease-0")
        with self.assertRaises(HTTPException) as caught:
            await asyncio.wait_for(broker.proxy("lease-0", {"messages": [{"role": "user", "content": "x"}], "n": 2}, None, seat_key="session:s"), 5)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertIs(caught.exception.detail["retryable"], False)


if __name__ == "__main__":
    unittest.main()
