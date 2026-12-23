import datetime
import gzip
import json
import os
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

import usage_log as ul
import test_broker_direct_runtime as base
from test_broker_direct_runtime import StreamResponse, TokenClient
from unittest.mock import AsyncMock, MagicMock
import engines
import metrics
from types import SimpleNamespace
from unittest.mock import patch


def sse(*objs):
    return b"".join(b"data: " + json.dumps(o).encode() + b"\n\n" for o in objs) + b"data: [DONE]\n\n"


class ScannerTests(unittest.TestCase):
    def test_stream_usage_and_finish(self):
        data = sse({"choices": [{"delta": {"content": "a"}, "finish_reason": None}]}, {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 100, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 80}, "completion_tokens_details": {"reasoning_tokens": 5}}})
        scanner = ul.ResponseScanner()
        for i in range(0, len(data), 7):
            scanner.feed(data[i:i + 7], now=1.0)
        scanner.close()
        self.assertEqual((scanner.prompt_tokens, scanner.cached_tokens, scanner.completion_tokens, scanner.reasoning_tokens, scanner.finish_reason), (100, 80, 20, 5, "tool_calls"))
        self.assertEqual(scanner.first_chunk, 1.0)

    def test_plain_json_and_error(self):
        scanner = ul.ResponseScanner()
        scanner.feed(json.dumps({"choices": [{"finish_reason": "length"}], "usage": {"prompt_tokens": 5, "completion_tokens": 7}}).encode())
        scanner.close()
        self.assertEqual((scanner.finish_reason, scanner.completion_tokens, scanner.cached_tokens), ("length", 7, None))
        err = ul.ResponseScanner()
        err.feed(sse({"error": {"code": "backend_interrupted", "message": "x"}}))
        err.close()
        self.assertEqual(err.error_code, "backend_interrupted")

    def test_ordinary_error_content_is_not_an_error(self):
        data = sse(
            {"choices": [{"delta": {"content": "error"}}]},
            {"choices": [{"delta": {"content": " more"}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 100, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 80}, "completion_tokens_details": {"reasoning_tokens": 5}}},
        )
        scanner = ul.ResponseScanner()
        for i in range(0, len(data), 7):
            scanner.feed(data[i:i + 7], now=1.0)
        scanner.close()
        self.assertIsNone(scanner.error_code)
        self.assertEqual(scanner.finish_reason, "tool_calls")
        self.assertEqual((scanner.prompt_tokens, scanner.cached_tokens, scanner.completion_tokens, scanner.reasoning_tokens), (100, 80, 20, 5))
        self.assertEqual(scanner.first_chunk, 1.0)
        rec = ul.build_request_record({"start": 0.0, "sent": 0.5, "stream": True, "status": 200, "model": "m", "client": "agent"}, scanner, end=3.0)
        self.assertEqual((rec["finish_reason"], rec["error_code"]), ("tool_calls", None))

    def test_genuine_stream_errors_keep_their_codes(self):
        cases = [
            (sse({"error": {"code": "backend_interrupted", "message": "detail"}}), "backend_interrupted"),
            (sse({"type": "error", "code": "rate_limit_exceeded", "message": "detail"}), "rate_limit_exceeded"),
            (sse({"type": "response.failed", "response": {"id": "resp_1", "error": {"code": "server_error", "message": "detail"}}}), "server_error"),
            (sse({"type": "error", "error": {"type": "overloaded_error", "code": "engine_busy"}}), "engine_busy"),
            (sse({"type": "error", "code": 503, "message": "detail"}), "503"),
            (sse({"error": {"code": 429, "message": "detail"}}), "429"),
        ]
        for data, code in cases:
            scanner = ul.ResponseScanner()
            scanner.feed(data)
            scanner.close()
            self.assertEqual(scanner.error_code, code)

    def test_null_and_nested_error_fields_are_not_errors(self):
        data = sse(
            {"error": None, "choices": [{"delta": {"content": "ok"}}]},
            {"choices": [{"delta": {"tool_calls": [{"function": {"name": "f", "arguments": '{"error": true}'}}]}}]},
            {"type": "tool_result", "tool": {"error": None}},
            {"error": "plain message"},
            {"error": 42},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
        )
        scanner = ul.ResponseScanner()
        for i in range(0, len(data), 11):
            scanner.feed(data[i:i + 11], now=1.0)
        scanner.close()
        self.assertIsNone(scanner.error_code)
        self.assertEqual(scanner.finish_reason, "stop")
        self.assertEqual((scanner.prompt_tokens, scanner.completion_tokens), (5, 2))

    def test_message_only_error_does_not_leak_content(self):
        scanner = ul.ResponseScanner()
        scanner.feed(sse({"error": {"message": "SECRET-DETAIL"}}))
        scanner.close()
        self.assertEqual(scanner.error_code, "error")
        scanner2 = ul.ResponseScanner()
        scanner2.feed(sse({"type": "error", "message": "SECRET-DETAIL"}))
        scanner2.close()
        self.assertEqual(scanner2.error_code, "error")
        for payload in [
            {"error": {"code": {"detail": "SECRET-DETAIL"}, "message": "SECRET-DETAIL"}},
            {"error": {"code": ["SECRET-DETAIL"], "message": "SECRET-DETAIL"}},
            {"error": {"code": "rate limit exceeded", "message": "SECRET-DETAIL"}},
            {"error": {"code": True, "message": "SECRET-DETAIL"}},
            {"error": {"code": "y" * 129, "message": "SECRET-DETAIL"}},
            {"type": "error", "code": {"detail": "SECRET-DETAIL"}, "message": "SECRET-DETAIL"},
            {"type": "error", "error": {"code": "engine busy", "message": "SECRET-DETAIL"}},
        ]:
            scanner3 = ul.ResponseScanner()
            scanner3.feed(sse(payload))
            scanner3.close()
            self.assertEqual(scanner3.error_code, "error")
            rec = ul.build_request_record({"start": 0.0, "sent": 1.0, "stream": True, "status": 200}, scanner3, end=3.0)
            self.assertNotIn("SECRET-DETAIL", json.dumps(rec))
        rec = ul.build_request_record({"start": 0.0, "sent": 1.0, "stream": True, "status": 200}, scanner, end=3.0)
        self.assertNotIn("SECRET-DETAIL", json.dumps(rec))
        self.assertEqual((rec["finish_reason"], rec["error_code"]), ("error", "error"))

    def test_invalid_lines_are_tolerated(self):
        scanner = ul.ResponseScanner()
        scanner.feed(b"event: ping\n\n")
        scanner.feed(b": keep-alive\n\n")
        scanner.feed(b"data: {not json\n\n")
        scanner.feed(b'data: {"error": {"code": "x"\n\n')
        scanner.feed(b"data: [DONE]\n\n")
        scanner.close()
        self.assertIsNone(scanner.error_code)
        self.assertIsNone(scanner.finish_reason)


class RecordTests(unittest.TestCase):
    def ctx(self, **extra):
        return {"start": 0.0, "sent": 1.0, "model": "m", "client": "agent", "session": ul.session_hash("session:abc"), "lease_id": "L", "api": "chat/completions", "stream": True, "queue_wait": 0.5, "retries": 2, "status": 200, "prompt_tokens": 90, "max_requested": 8192, "max_granted": 4096, "window": 199229, **extra}

    def test_record_fields(self):
        scanner = ul.ResponseScanner()
        scanner.feed(sse({"choices": [{"finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}), now=2.0)
        scanner.close()
        rec = ul.build_request_record(self.ctx(), scanner, end=7.0)
        self.assertEqual(rec["prompt_tokens"], 100)
        self.assertEqual(rec["ttft_s"], 1.0)
        self.assertEqual(rec["total_s"], 7.0)
        self.assertEqual(rec["decode_tps"], 10.0)
        self.assertEqual((rec["finish_reason"], rec["engine_503_retries"], rec["queue_wait_s"], rec["max_tokens_granted"]), ("stop", 2, 0.5, 4096))
        self.assertNotIn("abc", json.dumps(rec))

    def test_error_and_override(self):
        rec = ul.build_request_record(self.ctx(status=409, error_code="inference_capacity_exceeded", stream=False), None, end=3.0)
        self.assertEqual((rec["finish_reason"], rec["error_code"], rec["prompt_tokens"], rec["ttft_s"]), ("error", "inference_capacity_exceeded", 90, None))
        rec = ul.build_request_record(self.ctx(finish_override="client_gone"), ul.ResponseScanner(), end=3.0)
        self.assertEqual(rec["finish_reason"], "client_gone")

    def test_engine_snapshot_compact(self):
        stats = {"session": {"requests": 3, "cached_tokens": 10, "prompt_tokens": 20, "uptime_s": 5}, "returns": {"bash:pytest": {"n": 4, "median_s": 2.0}}, "engine": {"slots": [{"pos": 1}], "pool_tokens": 1000, "evictions": 2, "disk_archives": 1}, "host_memory": {"mem_available": 7}, "history": [1, 2, 3]}
        rec = ul.engine_snapshot_record("m", stats, {"kv_pool_tokens": 1000}, now=1.0)
        self.assertEqual(rec["kv_pool_tokens"], 1000)
        self.assertEqual((rec["returns_kinds"], rec["returns_samples"], rec["mem_available"]), (1, 4, 7))
        self.assertEqual(rec["stats"]["engine.evictions"], 2)
        self.assertNotIn("session.uptime_s", rec["stats"])


class StorageTests(unittest.TestCase):
    def test_write_summarise_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = ul.UsageLog(tmp)
            now = time.time()
            for i in range(10):
                sink.emit("requests", {"ts": now, "client": "agent", "prompt_tokens": 100, "cached_tokens": 50, "completion_tokens": 10, "queue_wait_s": i, "ttft_s": 1.0, "decode_tps": 40.0, "engine_503_retries": 1 if i == 0 else 0, "finish_reason": "stop", "status": 200})
            sink.emit("requests", {"ts": now, "client": "direct", "prompt_tokens": 10, "status": 409, "error_code": "x", "finish_reason": "error"})
            sink.emit("seats", {"ts": now, "event": "reclaimed", "held_s": 100})
            sink.emit("seats", {"ts": now, "event": "acquired"})
            sink.flush()
            today = datetime.date.today()
            data = ul.summarise(tmp, today, today)
            self.assertEqual(data["requests"], 11)
            self.assertEqual(data["prompt_tokens"], 1010)
            self.assertAlmostEqual(data["cache_hit_share"], 0.5)
            self.assertEqual((data["engine_503_retries"], data["errors"], data["seat_reclaims"]), (1, {"x": 1}, 1))
            self.assertEqual(data["queue_wait_s"]["p50"], 4.5)
            self.assertIn("requests 11", ul.format_summary(data))

    def test_maintain_gzip_expire_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            now = time.time()
            day = lambda n: ul.day_of(now - n * 86400)
            for n in (0, 1, 2, 40):
                (d / f"requests-{day(n)}.jsonl").write_text(json.dumps({"ts": now - n * 86400, "prompt_tokens": 1}) + "\n" * 1)
            sink = ul.UsageLog(tmp)
            sink.maintain(now)
            names = sorted(p.name for p in d.iterdir())
            self.assertNotIn(f"requests-{day(40)}.jsonl", names)
            self.assertIn(f"requests-{day(0)}.jsonl", names)
            self.assertIn(f"requests-{day(1)}.jsonl.gz", names)
            end = datetime.date.today()
            self.assertEqual(ul.summarise(tmp, end - datetime.timedelta(days=2), end)["requests"], 3)
            sink.cap_bytes = 1
            sink.maintain(now)
            self.assertEqual(sorted(p.name for p in d.iterdir()), [f"requests-{day(0)}.jsonl"])

    def test_maintain_counts_a_merged_archive_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            now = time.time()
            yesterday = ul.day_of(now - 86400)
            gz = d / f"requests-{yesterday}.jsonl.gz"
            with gzip.open(gz, "wb") as sink:
                sink.write(os.urandom(3000))
            (d / f"requests-{yesterday}.jsonl").write_text(json.dumps({"ts": now - 86400}) + "\n")
            sink = ul.UsageLog(tmp)
            real = Path.iterdir
            with unittest.mock.patch.object(Path, "iterdir", lambda self: iter(sorted(real(self), key=lambda x: not x.name.endswith(".gz")))):
                sink.cap_bytes = gz.stat().st_size * 3 // 2
                sink.maintain(now)
            self.assertTrue(gz.exists())

    def test_write_failure_logged_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "file"
            blocker.write_text("x")
            sink = ul.UsageLog(blocker / "sub")
            with self.assertLogs("usage_log", level="ERROR") as logs:
                for _ in range(3):
                    sink.emit("requests", {"ts": time.time()})
                sink.flush()
            self.assertEqual(len(logs.records), 1)


class ProxyIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_proxy_writes_one_request_record_and_seat_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            broker = base.DirectRuntimeTests.make_broker(None)
            broker.config.update({"usage_log_dir": tmp, "conversation_seats": 5, "agent_default_context_tokens": 1000, "container_runtime": {"models": {"qwen3.8-27b": {"backend": "vllm"}}}})
            broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=8"]})
            broker.kv_capacity_tokens = AsyncMock(return_value=100000)
            broker.notify_session_end = MagicMock()
            base.DirectRuntimeTests.add_lease(None, broker, "lease-0")
            chunks = [sse({"choices": [{"delta": {"content": "hi"}}]}), sse({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 6}}})]
            broker.client = base.StreamClient(10, StreamResponse(200, chunks))
            response = await broker.proxy("lease-0", {"messages": [{"role": "user", "content": "SECRET-TEXT"}], "stream": True}, None, seat_key="session:SECRET-TEXT")
            async for _ in response.body_iterator:
                pass
            self.assertEqual([(span.tokens, span.streamed) for span in broker.speed.spans.values()], [(4, 2)])
            broker.usage_log.flush()
            today = datetime.date.today()
            rows = list(ul.read_records(tmp, "requests", today, today))
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual((row["client"], row["prompt_tokens"], row["cached_tokens"], row["completion_tokens"], row["finish_reason"], row["status"]), ("batch", 10, 6, 4, "stop", 200))
            self.assertNotIn("SECRET-TEXT", json.dumps(row))
            seats = list(ul.read_records(tmp, "seats", today, today))
            self.assertEqual([item["event"] for item in seats], ["acquired", "released"])


class NewEngine(engines.Engine):
    name = "brand-new"


class SpeedWiringTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self, backend):
        broker = base.DirectRuntimeTests.make_broker(None)
        broker.config.update({"container_runtime": {"models": {"qwen3.8-27b": {"backend": backend, "max_context_tokens": 2048, "max_concurrency": 8, "container_name": "engine"}}}})
        broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=8"]})
        broker.kv_capacity_tokens = AsyncMock(return_value=100000)
        broker.notify_session_end = MagicMock()
        base.DirectRuntimeTests.add_lease(None, broker, "lease-0")
        broker.agent_leases = {"a" * 32: "lease-0"}
        chunks = [sse({"choices": [{"delta": {"content": "hi"}}]}), sse({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 400}})]
        broker.client = base.StreamClient(10, StreamResponse(200, chunks))
        return broker

    async def reply(self, broker):
        response = await broker.proxy("lease-0", {"messages": [{"role": "user", "content": "x"}], "stream": True}, None)
        async for _ in response.body_iterator:
            pass

    async def test_a_new_engine_shows_agent_speed_without_any_speed_code(self):
        with patch.dict(engines.ENGINES, {"brand-new": NewEngine()}):
            broker = self.make_broker("brand-new")
            broker.metrics = metrics.MetricsStore(broker.db)
            broker.active_model, broker.model_ready = "qwen3.8-27b", True
            broker.docker = SimpleNamespace(run=AsyncMock(return_value=""))
            await broker.sample_metrics_once()
            await self.reply(broker)
            await broker.sample_metrics_once()
        _, _, rate, agent_rates = broker.widget_sample
        self.assertGreater(rate, 0)
        self.assertGreater(agent_rates["a" * 32], 0)

    async def test_only_llamacpp_receives_the_agent_mark(self):
        for backend in ("llamacpp", "vllm", "qengine"):
            broker = self.make_broker(backend)
            sent = []
            build = broker.client.build_request
            broker.client.build_request = lambda *args, **kwargs: sent.append(kwargs["json"]) or build(*args, **kwargs)
            with patch.object(engines.ENGINES[backend], "count_prompt_tokens", AsyncMock(return_value=10)), patch.object(engines.ENGINES[backend], "kv_capacity", AsyncMock(return_value=100000)):
                await self.reply(broker)
            self.assertEqual(sent[-1].get("_broker_agent_id"), "a" * 32 if backend == "llamacpp" else None, backend)


class EngineDownTests(unittest.IsolatedAsyncioTestCase):
    async def test_connect_error_before_headers_is_503_with_retry_after_and_frees_state(self):
        import httpx
        from fastapi import HTTPException
        with tempfile.TemporaryDirectory() as tmp:
            broker = base.DirectRuntimeTests.make_broker(None)
            broker.config.update({"usage_log_dir": tmp, "conversation_seats": 5, "agent_default_context_tokens": 1000, "container_runtime": {"models": {"qwen3.8-27b": {"backend": "vllm"}}}})
            broker.model = AsyncMock(return_value={"id": "qwen3.8-27b", "name": "qwen3.8-27b", "replicas": 1, "ready_replicas": 1, "backend_parameters": ["--max-model-len=2048", "--max-num-seqs=8"]})
            broker.kv_capacity_tokens = AsyncMock(return_value=100000)
            broker.notify_session_end = MagicMock()
            base.DirectRuntimeTests.add_lease(None, broker, "lease-0")
            client = base.StreamClient(10, None)

            async def refuse(*args, **kwargs):
                raise httpx.ConnectError("All connection attempts failed")

            client.send = refuse
            broker.client = client
            with self.assertRaises(HTTPException) as caught:
                await broker.proxy("lease-0", {"messages": [{"role": "user", "content": "x"}], "stream": True}, None, seat_key="session:s")
            broker.usage_log.flush()
            self.assertEqual(caught.exception.status_code, 503)
            self.assertEqual(caught.exception.headers["Retry-After"], "5")
            self.assertEqual(caught.exception.detail["reason"], "backend_unavailable")
            self.assertEqual(broker.inference_reservations, {})
            self.assertEqual(broker.calls, {})


if __name__ == "__main__":
    unittest.main()


class LateRecordTests(unittest.TestCase):
    def test_a_late_record_for_a_compressed_day_does_not_overwrite_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            now = time.time()
            yesterday = ul.day_of(now - 86400)
            with gzip.open(directory / f"requests-{yesterday}.jsonl.gz", "wt") as handle:
                handle.write('{"n":1}\n')
            (directory / f"requests-{yesterday}.jsonl").write_text('{"n":2}\n')
            log = ul.UsageLog(directory)
            log.maintain(now)
            self.assertFalse((directory / f"requests-{yesterday}.jsonl").exists())
            with gzip.open(directory / f"requests-{yesterday}.jsonl.gz", "rt") as handle:
                self.assertEqual([json.loads(line)["n"] for line in handle], [1, 2])
