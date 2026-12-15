import asyncio
import sqlite3
import unittest
from unittest.mock import AsyncMock

from app import Broker


class ModelCacheTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self):
        broker = Broker.__new__(Broker)
        broker.config = {"container_runtime": {"models": {"model": {"container_name": "container", "host_port": 8000, "backend_parameters": []}}}}
        broker.docker = AsyncMock()
        broker.docker_available = True
        broker.runtime_error = None
        broker.model_ready = True
        broker.ready_container_id = "first"
        broker.model_cache = {}
        broker.model_cache_ttl_seconds = 10.0
        broker.kv_capacity_by_instance = {}
        broker.db = sqlite3.connect(":memory:", isolation_level=None)
        broker.db.row_factory = sqlite3.Row
        broker.db.execute("CREATE TABLE model_kv_cache(container_id TEXT PRIMARY KEY,model_name TEXT,capacity_tokens INTEGER,measured REAL)")
        return broker

    async def test_model_inspect_is_cached_and_refresh_detects_replacement(self):
        broker = self.make_broker()
        broker.docker.inspect.side_effect = [
            {"Id": "first", "State": {"Status": "running"}},
            {"Id": "second", "State": {"Status": "running"}},
        ]
        first = await broker.model("model")
        cached = await broker.model("model")
        self.assertEqual(first["ready_replicas"], 1)
        self.assertEqual(cached["ready_replicas"], 1)
        self.assertEqual(broker.docker.inspect.await_count, 1)
        broker.kv_capacity_by_instance["first"] = 100
        broker.model_cache_ttl_seconds = 0
        replaced = await broker.model("model")
        self.assertEqual(replaced["ready_replicas"], 0)
        self.assertEqual(broker.kv_capacity_by_instance, {})
        self.assertEqual(broker.docker.inspect.await_count, 2)

    async def test_kv_measurement_is_cached_by_container_id(self):
        broker = self.make_broker()
        broker.docker.logs.return_value = "GPU KV cache size: 12,345 tokens"
        model = {"name": "model", "container": {"Id": "first"}}
        self.assertEqual(await broker.kv_capacity_tokens(model), int(12345 * 0.95))
        self.assertEqual(await broker.kv_capacity_tokens(model), int(12345 * 0.95))
        self.assertEqual(broker.docker.logs.await_count, 1)
        broker.kv_capacity_by_instance.clear()
        self.assertEqual(await broker.kv_capacity_tokens(model), int(12345 * 0.95))
        self.assertEqual(broker.docker.logs.await_count, 1)


if __name__ == "__main__":
    unittest.main()
