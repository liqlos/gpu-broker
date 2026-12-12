import asyncio
import types
import unittest

import test_broker_direct_runtime as base


class FakeRequest:
    def __init__(self):
        self.state = types.SimpleNamespace(codex_client_disconnect_event=asyncio.Event())
        self.queue = asyncio.Queue()

    async def receive(self):
        return await self.queue.get()

    async def is_disconnected(self):
        return self.state.codex_client_disconnect_event.is_set()


class DisconnectMonitorTests(unittest.IsolatedAsyncioTestCase):
    def make(self):
        return base.DirectRuntimeTests.make_broker(None)

    async def test_a_later_attempt_does_not_reuse_a_monitor_closed_after_a_refusal(self):
        broker = self.make()
        request = FakeRequest()
        first = asyncio.ensure_future(broker.wait_for_client_disconnect(request))
        await asyncio.sleep(0.05)
        await broker.close_client_disconnect_monitor(request)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        second = asyncio.ensure_future(broker.wait_for_client_disconnect(request))
        await asyncio.sleep(0.05)
        self.assertFalse(second.done())
        request.queue.put_nowait({"type": "http.disconnect"})
        self.assertTrue(await asyncio.wait_for(second, 2))

    async def test_a_waiter_survives_the_monitor_being_closed_under_it(self):
        broker = self.make()
        request = FakeRequest()
        waiter = asyncio.ensure_future(broker.wait_for_client_disconnect(request))
        await asyncio.sleep(0.05)
        await broker.close_client_disconnect_monitor(request)
        await asyncio.sleep(0.05)
        self.assertFalse(waiter.done())
        request.queue.put_nowait({"type": "http.disconnect"})
        self.assertTrue(await asyncio.wait_for(waiter, 2))


if __name__ == "__main__":
    unittest.main()
