import unittest
from unittest.mock import AsyncMock, MagicMock

from fastapi import HTTPException

from engines import ENGINES, engine_for, engine_named


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class EngineTests(unittest.IsolatedAsyncioTestCase):
    def test_known_engines_and_default(self):
        self.assertEqual(sorted(ENGINES), ["llamacpp", "openai", "qengine", "vllm"])
        self.assertEqual(engine_for({}).name, "vllm")
        self.assertEqual(engine_named(None).name, "vllm")
        self.assertEqual(engine_for({"backend": "openai"}).name, "openai")

    def test_unknown_engine_is_a_configuration_error(self):
        with self.assertRaises(HTTPException) as raised:
            engine_for({"backend": "nosuch"})
        self.assertEqual(raised.exception.detail["code"], "unknown_engine")

    def test_openai_engine_uses_declared_limits(self):
        spec = {"backend": "openai", "max_context_tokens": 1000, "max_concurrency": 3}
        self.assertEqual(engine_for(spec).limits(spec), {"max-model-len": 1000, "max-num-seqs": 3})

    async def test_openai_engine_capacity_is_ceiling_or_pool(self):
        broker = MagicMock()
        broker.config = {}
        spec = {"backend": "openai", "max_context_tokens": 1000, "max_concurrency": 3}
        engine = engine_for(spec)
        self.assertEqual(await engine.kv_capacity(broker, {"name": "m"}, spec), 3000)
        spec["kv_pool_tokens"] = 2000
        self.assertEqual(await engine.kv_capacity(broker, {"name": "m"}, spec), 1900)

    def test_vllm_limits_come_from_backend_parameters(self):
        model = {"backend_parameters": ["--max-model-len=4096", "--max-num-seqs=8", "--other=1"]}
        self.assertEqual(engine_for({}).limits({}, model), {"max-model-len": 4096, "max-num-seqs": 8})

    async def test_openai_engine_counts_tokens_through_tokenizer(self):
        broker = MagicMock()
        broker.client.post = AsyncMock(return_value=Response({"count": 10}))
        route = {"base_url": "http://x"}
        lease = {"model_name": "m"}
        count = await engine_for({"backend": "openai"}).count_prompt_tokens(broker, route, lease, {"messages": [{"role": "user", "content": "hi"}]}, "chat/completions")
        self.assertEqual(count, 74)
        self.assertEqual(broker.client.post.await_args.args[0], "http://x/tokenize")

    async def test_tokenizer_failure_is_retryable_503(self):
        broker = MagicMock()
        broker.client.post = AsyncMock(return_value=Response({}))
        with self.assertRaises(HTTPException) as raised:
            await engine_for({"backend": "openai"}).count_prompt_tokens(broker, {"base_url": "http://x"}, {"model_name": "m"}, {"messages": [{"role": "user", "content": "hi"}]}, "chat/completions")
        self.assertEqual(raised.exception.status_code, 503)

    async def test_backend_out_of_memory_is_retried_before_503(self):
        import httpx
        from unittest.mock import patch
        request = httpx.Request("POST", "http://x/v1/messages/count_tokens")
        oom = httpx.Response(400, text='{"error":"image input: CUDA out of memory"}', request=request)
        ok = httpx.Response(200, json={"input_tokens": 10}, request=request)
        broker = MagicMock()
        broker.client.post = AsyncMock(side_effect=[oom, oom, ok])
        with patch("engines.asyncio.sleep", AsyncMock()) as sleep:
            count = await engine_for({"backend": "qengine"}).count_prompt_tokens(broker, {"base_url": "http://x"}, {"model_name": "m"}, {"messages": [{"role": "user", "content": "hi"}]}, "chat/completions")
        self.assertEqual(count, 74)
        self.assertEqual(sleep.await_count, 2)
        broker.client.post = AsyncMock(return_value=oom)
        with patch("engines.asyncio.sleep", AsyncMock()), self.assertRaises(HTTPException) as raised:
            await engine_for({"backend": "qengine"}).count_prompt_tokens(broker, {"base_url": "http://x"}, {"model_name": "m"}, {"messages": [{"role": "user", "content": "hi"}]}, "chat/completions")
        self.assertEqual(raised.exception.detail["reason"], "backend_out_of_memory")
        self.assertEqual(broker.client.post.await_count, 7)

    async def test_other_backend_errors_are_not_retried(self):
        import httpx
        from unittest.mock import patch
        request = httpx.Request("POST", "http://x/v1/messages/count_tokens")
        bad = httpx.Response(400, text='{"error":"bad request: log says out of memory"}', request=request)
        broker = MagicMock()
        broker.client.post = AsyncMock(return_value=bad)
        with patch("engines.asyncio.sleep", AsyncMock()) as sleep, self.assertRaises(HTTPException):
            await engine_for({"backend": "qengine"}).count_prompt_tokens(broker, {"base_url": "http://x"}, {"model_name": "m"}, {"messages": [{"role": "user", "content": "hi"}]}, "chat/completions")
        self.assertEqual(broker.client.post.await_count, 1)
        self.assertEqual(sleep.await_count, 0)

    async def test_qengine_count_already_includes_images(self):
        broker = MagicMock()
        broker.client.post = AsyncMock(return_value=Response({"input_tokens": 3000}))
        broker.container_spec.return_value = {"image_tokens": 1024}
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 4000}}
        body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "look"}, image]}]}
        count = await engine_for({"backend": "qengine"}).count_prompt_tokens(broker, {"base_url": "http://x"}, {"model_name": "m"}, body, "chat/completions")
        self.assertEqual(count, 3064)

    async def test_qengine_counts_tokens_through_anthropic_endpoint(self):
        broker = MagicMock()
        broker.client.post = AsyncMock(return_value=Response({"input_tokens": 10}))
        body = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]}, {"role": "tool", "tool_call_id": "1", "content": "ok"}], "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}], "reasoning_effort": "low"}
        count = await engine_for({"backend": "qengine"}).count_prompt_tokens(broker, {"base_url": "http://x"}, {"model_name": "m"}, body, "chat/completions")
        self.assertEqual(count, 74)
        url, payload = broker.client.post.await_args.args[0], broker.client.post.await_args.kwargs["json"]
        self.assertEqual(url, "http://x/v1/messages/count_tokens")
        self.assertEqual(payload["messages"][1]["content"], [{"type": "tool_use", "id": "1", "name": "f", "input": {"a": 1}}])
        self.assertEqual(payload["messages"][2]["content"][0]["type"], "tool_result")
        self.assertEqual(payload["tools"][0]["name"], "f")
        self.assertEqual(payload["reasoning_effort"], "low")

    async def test_exact_pool_needs_a_measured_pool_but_no_residency(self):
        broker = MagicMock(config={}, kv_capacity_by_instance={}, kv_capacity_by_model={})
        broker.route = AsyncMock(return_value={"base_url": "http://x"})
        model = dict(id="m", max_model_len=10000, max_num_seqs=4, kv_pool_tokens=0, kv_cache="vram")
        broker.client.get = AsyncMock(side_effect=lambda url, **kw: Response({"data": [model]}))
        spec = dict(backend="qengine", exact_context_pool=True, kv_pool_reserve_fraction=0.0, max_context_tokens=10000, max_concurrency=4)
        with self.assertRaises(HTTPException):
            await engine_for(spec).kv_capacity(broker, {"name": "m"}, spec)
        model["kv_pool_tokens"] = 30000
        self.assertEqual(await engine_for(spec).kv_capacity(broker, {"name": "m"}, spec), 30000)

    async def test_resident_qengine_checks_both_cards_and_engine_layout(self):
        broker = MagicMock(config={}, kv_capacity_by_instance={}, kv_capacity_by_model={})
        broker.route = AsyncMock(return_value={"base_url": "http://x"})
        cards = [dict(card=i, static_cold_mb=0, host_backed_mb=0, fx_given_back_mb=0) for i in range(2)]
        model = dict(id="m", max_model_len=10000, max_num_seqs=4, kv_pool_tokens=30000, kv_cache="vram")
        stats = {"parallel": {"vram": cards}}
        broker.client.get = AsyncMock(side_effect=lambda url, **kw: Response(stats if url == "stats" else {"data": [model]}))
        spec = dict(backend="qengine", resident_only=True, stats_url="stats", requires={"gpus": 2}, max_context_tokens=10000, max_concurrency=4)
        async def capacity():
            return await engine_for(spec).kv_capacity(broker, {"name": "m"}, spec)
        for key, value in (("kv_cache", "ram"), ("max_num_seqs", 32), ("kv_pool_tokens", 0)):
            old = model[key]
            model[key] = value
            with self.assertRaises(HTTPException):
                await capacity()
            model[key] = old
        for bad in (cards[:1], cards[:1]*2, [cards[0], {"card": 1}]):
            stats["parallel"]["vram"] = bad
            with self.assertRaises(HTTPException):
                await capacity()
        stats["parallel"]["vram"] = cards
        self.assertEqual(await capacity(), 28500)
        model["kv_pool_tokens_now"] = 20000
        self.assertEqual(await capacity(), 19000)
        model["kv_pool_tokens_now"] = 0
        with self.assertRaises(HTTPException):
            await capacity()
        del model["kv_pool_tokens_now"]
        self.assertEqual(await capacity(), 28500)
        for card in cards:
            for field in ("host_backed_mb", "static_cold_mb", "fx_given_back_mb"):
                card[field] = 1
                with self.assertRaises(HTTPException) as ctx:
                    await capacity()
                self.assertEqual(ctx.exception.detail["code"], "qengine_weights_offloaded")
                card[field] = 0
        self.assertEqual(await capacity(), 28500)

    async def test_qengine_capacity_is_pool_minus_reserve_and_cached(self):
        broker = MagicMock()
        broker.config = {}
        broker.kv_capacity_by_instance = {}
        broker.kv_capacity_by_model = {}
        broker.route = AsyncMock(return_value={"base_url": "http://x"})
        broker.client.get = AsyncMock(return_value=Response({"data": [{"id": "m", "max_model_len": 500000, "max_num_seqs": 4, "kv_pool_tokens": 1000000}]}))
        spec = {"backend": "qengine", "served_model_id": "m", "max_context_tokens": 1048576, "max_concurrency": 4}
        engine = engine_for(spec)
        self.assertEqual(await engine.kv_capacity(broker, {"name": "m"}, spec), 950000)
        self.assertEqual(await engine.kv_capacity(broker, {"name": "m"}, spec), 950000)
        self.assertEqual(broker.client.get.await_count, 1)
        self.assertEqual(broker.kv_capacity_by_model["m"], 950000)

    def test_flags(self):
        self.assertFalse(engine_for({"backend": "llamacpp"}).responses_api)
        self.assertTrue(engine_for({"backend": "llamacpp"}).single_completion)
        self.assertTrue(engine_for({}).responses_api)

    def test_reasoning_dispatch(self):
        body = engine_for({"backend": "llamacpp"}).apply_reasoning({}, "off", "chat/completions")
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        body = engine_for({"backend": "openai"}).apply_reasoning({"x": 1}, "xhigh", "chat/completions")
        self.assertEqual(body, {"x": 1})


if __name__ == "__main__":
    unittest.main()


class QEngineImageCountTests(unittest.TestCase):
    def test_count_body_keeps_image_parts_in_user_and_tool_messages(self):
        from engines import qengine_count_body
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        messages = [
            {"role": "user", "content": "look"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "ok"}, image]},
            {"role": "user", "content": [{"type": "text", "text": "x"}, image]},
        ]
        payload = qengine_count_body({"messages": messages})
        self.assertEqual(payload["messages"][2]["content"][0]["content"][1], image)
        self.assertEqual(payload["messages"][3]["content"][1], image)

    def test_failed_count_is_logged_with_backend_reply(self):
        from engines import log_tokenizer_failure
        with self.assertLogs("broker.tokenizer", "WARNING") as logs:
            log_tokenizer_failure(ValueError("boom"), {"messages": [{"content": "data:image/png;base64," + "A" * 200}]})
        self.assertIn("<elided>", logs.output[0])

    def test_backend_out_of_memory_is_named(self):
        import httpx
        from engines import tokenizer_unavailable
        response = httpx.Response(400, text='{"error":"image input: CUDA out of memory. Tried to allocate 76.00 MiB"}', request=httpx.Request("POST", "http://x"))
        error = httpx.HTTPStatusError("400", request=response.request, response=response)
        self.assertEqual(tokenizer_unavailable(error).detail["reason"], "backend_out_of_memory")
        self.assertEqual(tokenizer_unavailable(ValueError("x")).detail["reason"], "tokenizer_unavailable")
        self.assertEqual(tokenizer_unavailable(ValueError("x")).headers["Retry-After"], "5")
        self.assertEqual(tokenizer_unavailable(error).headers["Retry-After"], "5")

    def test_image_support_comes_from_the_model_file(self):
        cases = [
            ({"backend": "qengine", "command": ["--vision", "1"]}, True),
            ({"backend": "qengine", "command": ["--vision=1"]}, True),
            ({"backend": "qengine", "command": ["--vision", "0"]}, False),
            ({"backend": "qengine", "command": []}, None),
            ({"backend": "llamacpp", "command": ["--mmproj", "/m.gguf"]}, True),
            ({"backend": "llamacpp"}, False),
            ({"backend": "vllm", "command": ["--language-model-only"]}, False),
            ({"backend": "vllm"}, None),
            ({"backend": "openai"}, None),
            ({"backend": "openai", "vision": True}, True),
            ({"backend": "qengine", "command": ["--vision", "1"], "vision": False}, False),
        ]
        for spec, expected in cases:
            self.assertIs(engine_for(spec).sees_images(spec), expected, spec)
