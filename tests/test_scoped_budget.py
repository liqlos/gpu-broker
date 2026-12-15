import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock

from fastapi import HTTPException

from app import Broker
import test_broker_direct_runtime


SPEC = {
    "backend": "vllm",
    "container_name": "gpu-broker-single",
    "image": "vllm/vllm-openai@sha256:x",
    "host_port": 18033,
    "container_port": 8000,
    "served_model_id": "single-card-model",
    "gpu_indices": [1],
    "max_context_tokens": 131072,
    "max_concurrency": 4,
    "backend_parameters": ["--max-model-len=131072", "--max-num-seqs=4"],
    "command": ["/model"],
}


class SingleCardBackendTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self):
        broker = test_broker_direct_runtime.DirectRuntimeTests().make_broker()
        broker.config["container_runtime"] = {"managed_label": "io.codex.gpu-broker.managed", "models": {"single-card-model": dict(SPEC)}}
        broker.gpu_indices = [0, 1]
        broker.docker = MagicMock()
        broker.kv_capacity_by_instance = {}
        broker.model_cache = {}
        broker.runtime_gpu_baseline = {}
        return broker

    def test_limits_come_from_backend_parameters(self):
        broker = self.make_broker()
        limits = Broker.backend_limits(broker, {"name": "single-card-model", "backend_parameters": SPEC["backend_parameters"]})
        self.assertEqual(limits, {"max-model-len": 131072, "max-num-seqs": 4})

    async def test_model_runs_on_its_own_card_only(self):
        broker = self.make_broker()
        started = {}

        async def start_spec(name, specification, label):
            started.update(specification)
            return {"State": {"Status": "running"}}

        broker.docker.start_spec = start_spec
        broker.require_artifacts = AsyncMock()
        broker.gpu_memory_snapshot = AsyncMock(return_value=None)
        broker.observe_external = AsyncMock(return_value={"available": False})
        broker.model = AsyncMock(return_value={"name": "single-card-model"})
        await Broker.set_replicas(broker, {"name": "single-card-model"}, 1)
        self.assertEqual(started["gpu_device"], 1)

class SingleCardCapacityTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self):
        broker = SingleCardBackendTests().make_broker()
        broker.config["container_runtime"]["models"]["single-card-model"]["vram_claim_bytes"] = 23500000000
        return broker

    def status_with_budget(self, available):
        return {"windows_gpu": {"available": True}, "capacity_estimate": [{"available_llm_budget_bytes": available, "external_process_bytes": 0}]}

    def test_single_card_model_checks_its_own_card(self):
        broker = self.make_broker()
        broker.gpu_free_by_index = {0: 22000000000, 1: 24000000000}
        broker.gpu_min_free_bytes = 22000000000
        Broker.check_model_capacity(broker, {"name": "single-card-model"}, self.status_with_budget(50000000000))

    def test_single_card_model_rejects_when_its_card_is_busy(self):
        broker = self.make_broker()
        broker.gpu_free_by_index = {0: 24000000000, 1: 15000000000}
        broker.gpu_min_free_bytes = 15000000000
        with self.assertRaises(HTTPException) as caught:
            Broker.check_model_capacity(broker, {"name": "single-card-model"}, self.status_with_budget(50000000000))
        self.assertEqual(caught.exception.detail["code"], "insufficient_vram")

class GpuScopeTests(unittest.TestCase):
    def make_broker(self):
        broker = SingleCardBackendTests().make_broker()
        broker.config["container_runtime"]["models"]["qwen3.8-27b"] = {"backend": "openai"}
        return broker

    def test_scope_follows_active_model(self):
        broker = self.make_broker()
        broker.active_model = None
        self.assertEqual(Broker.scope_gpus(broker), [0, 1])
        broker.active_model = "single-card-model"
        self.assertEqual(Broker.scope_gpus(broker), [1])
        broker.active_model = "qwen3.8-27b"
        self.assertEqual(Broker.scope_gpus(broker), [0, 1])

    def test_override_wins_over_active_model(self):
        broker = self.make_broker()
        broker.active_model = "qwen3.8-27b"
        broker.scope_override = [1]
        self.assertEqual(Broker.scope_gpus(broker), [1])

    def test_model_gpus_defaults_to_broker_cards(self):
        broker = self.make_broker()
        self.assertEqual(Broker.model_gpus(broker, "qwen3.8-27b"), [0, 1])
        self.assertEqual(Broker.model_gpus(broker, "single-card-model"), [1])


class AcquireWaitingTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self, outcomes):
        broker = SingleCardBackendTests().make_broker()
        broker.capacity_changed = asyncio.Event()
        calls = {"n": 0}

        async def acquire(spec):
            outcome = outcomes[min(calls["n"], len(outcomes) - 1)]
            calls["n"] += 1
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        broker.acquire = acquire
        return broker, calls

    def busy(self, retryable=True):
        return HTTPException(409, {"code": "model_loading", "retryable": retryable})

    async def test_waits_through_retryable_errors(self):
        broker, calls = self.make_broker([self.busy(), self.busy(), {"lease_id": "l1"}])
        result = await Broker.acquire_waiting(broker, object(), timeout=30)
        self.assertEqual(result, {"lease_id": "l1"})
        self.assertEqual(calls["n"], 3)

    async def test_non_retryable_error_is_raised_at_once(self):
        broker, calls = self.make_broker([self.busy(False)])
        with self.assertRaises(HTTPException):
            await Broker.acquire_waiting(broker, object(), timeout=30)
        self.assertEqual(calls["n"], 1)

    async def test_gives_up_after_timeout(self):
        broker, calls = self.make_broker([self.busy()])
        with self.assertRaises(HTTPException):
            await Broker.acquire_waiting(broker, object(), timeout=0.6)
        self.assertGreaterEqual(calls["n"], 1)

