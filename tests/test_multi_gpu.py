import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from app import Broker


class FakeProcess:
    def __init__(self, output):
        self.output = output
        self.returncode = 0

    async def communicate(self):
        return self.output.encode(), b""


class MultiGpuTests(IsolatedAsyncioTestCase):
    def make_broker(self, indices):
        broker = Broker.__new__(Broker)
        broker.gpu_indices = list(indices)
        broker.gpu_index = broker.gpu_indices[0]
        broker.gpu_selector = ",".join(map(str, broker.gpu_indices))
        broker.runtime_gpu_error = None
        return broker

    async def snapshot(self, broker, output):
        calls = []

        async def create(*args, **kwargs):
            calls.append(args)
            return FakeProcess(output)

        with patch.object(asyncio, "create_subprocess_exec", create):
            result = await broker.gpu_memory_snapshot()
        return result, calls

    async def test_two_gpus_are_summed(self):
        broker = self.make_broker([0, 1])
        result, calls = await self.snapshot(broker, "NVIDIA GeForce RTX 3090, 24576, 294\nNVIDIA GeForce RTX 3090, 24576, 193\n")
        self.assertEqual(calls[0][1:3], ("-i", "0,1"))
        self.assertEqual(result["total_bytes"], 2 * 24576 * 1024 * 1024)
        self.assertEqual(result["used_bytes"], (294 + 193) * 1024 * 1024)
        self.assertEqual(result["name"], "NVIDIA GeForce RTX 3090 + NVIDIA GeForce RTX 3090")

    async def test_missing_gpu_row_is_an_error(self):
        broker = self.make_broker([0, 1])
        result, _ = await self.snapshot(broker, "NVIDIA GeForce RTX 3090, 24576, 294\n")
        self.assertIsNone(result)
        self.assertIn("Expected 2 GPU rows", broker.runtime_gpu_error)

    async def test_single_gpu_is_unchanged(self):
        broker = self.make_broker([0])
        result, calls = await self.snapshot(broker, "NVIDIA GeForce RTX 3090, 24576, 294\n")
        self.assertEqual(calls[0][1:3], ("-i", "0"))
        self.assertEqual(result["name"], "NVIDIA GeForce RTX 3090")
        self.assertEqual(result["free_bytes"], (24576 - 294) * 1024 * 1024)

    async def test_min_free_is_tracked_per_card(self):
        broker = self.make_broker([0, 1])
        await self.snapshot(broker, "NVIDIA GeForce RTX 3090, 24576, 294\nNVIDIA GeForce RTX 3090, 24576, 20000\n")
        self.assertEqual(broker.gpu_min_free_bytes, (24576 - 20000) * 1024 * 1024)

    def test_per_card_check_rejects_a_crowded_card(self):
        broker = self.make_broker([0, 1])
        broker.gpu_min_free_bytes = 10 * 1000**3
        broker.container_spec = lambda name: {"vram_claim_bytes": 42 * 1000**3}
        capacity = {"windows_gpu": {"available": True}, "capacity_estimate": [{"available_llm_budget_bytes": 46 * 1000**3, "external_process_bytes": 0}]}
        with self.assertRaises(Exception) as ctx:
            broker.check_model_capacity({"name": "m"}, capacity)
        self.assertIn("insufficient_vram", str(ctx.exception.detail))
        broker.gpu_min_free_bytes = 22 * 1000**3
        broker.check_model_capacity({"name": "m"}, capacity)
