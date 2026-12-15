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


class UpstreamClosedTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, how):
        import httpx
        from unittest.mock import AsyncMock, MagicMock
        closed = asyncio.Event()

        async def handle(reader, writer):
            head = await reader.readuntil(b"\r\n\r\n")
            if b"chat/completions" not in head.split(b"\r\n")[0]:
                size = int([line.split(b":")[1] for line in head.split(b"\r\n") if line.lower().startswith(b"content-length")][0])
                await reader.readexactly(size)
                writer.write(b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 12\r\nConnection: close\r\n\r\n{"count":10}')
                await writer.drain()
                writer.close()
                return
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
            try:
                for i in range(200):
                    data = b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
                    writer.write(b"%x\r\n" % len(data) + data + b"\r\n")
                    await writer.drain()
                    await asyncio.sleep(0.05)
            except (ConnectionError, OSError):
                pass
            closed.set()
            writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        broker = base.DirectRuntimeTests.make_broker(None)
        broker.config.update({"conversation_seats": 5, "agent_default_context_tokens": 1000, "container_runtime": {"models": {"qwen3.8-27b": {"backend": "vllm"}}}, "stream_busy_peek_seconds": 0.2})
        broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=8"]})
        broker.kv_capacity_tokens = AsyncMock(return_value=100000)
        broker.notify_session_end = MagicMock()
        broker.route = AsyncMock(return_value={"base_url": f"http://127.0.0.1:{port}"})
        base.DirectRuntimeTests.add_lease(None, broker, "lease-0")
        broker.client = httpx.AsyncClient(timeout=httpx.Timeout(60, connect=5), trust_env=False)
        request = FakeRequest()
        try:
            response = await broker.proxy("lease-0", {"messages": [{"role": "user", "content": "x"}], "stream": True}, request, seat_key="session:s")
            it = response.body_iterator.__aiter__()
            await it.__anext__()
            if how == "disconnect":
                request.state.codex_client_disconnect_event.set()

                async def drain():
                    async for _ in it:
                        pass
                task = asyncio.ensure_future(drain())
                await asyncio.wait({task}, timeout=2)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            elif how == "scope":
                import anyio

                async def drain_scoped():
                    with anyio.CancelScope() as scope:
                        asyncio.get_running_loop().call_later(0.1, scope.cancel)
                        async for _ in it:
                            pass
                await asyncio.wait_for(drain_scoped(), 3)
            else:
                task = asyncio.ensure_future(it.__anext__())
                await asyncio.sleep(0.01)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await asyncio.wait_for(closed.wait(), 3)
        finally:
            await broker.client.aclose()
            server.close()

    async def test_upstream_is_closed_when_the_client_disconnects_mid_stream(self):
        await self.run_case("disconnect")

    async def test_upstream_is_closed_when_a_level_triggered_scope_cancels_the_stream(self):
        await self.run_case("scope")

    async def test_upstream_is_closed_when_the_stream_task_is_cancelled(self):
        await self.run_case("cancel")


if __name__ == "__main__":
    unittest.main()
