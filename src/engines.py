import asyncio
import base64
import json
import logging
import math
import random
import re
import time

import httpx
from fastapi import HTTPException

from reasoning import apply_llamacpp_reasoning, apply_reasoning_level
from metrics import Counters, counter_total


def count_image_parts(messages):
    return len(image_parts(messages))


def image_parts(messages):
    parts = []
    for message in messages if isinstance(messages, list) else []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            parts.extend(part for part in content if isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image"))
    return parts


def png_size(part):
    url = part.get("image_url")
    url = url.get("url") if isinstance(url, dict) else url
    if not isinstance(url, str) or not url.startswith("data:image/png;base64,"):
        return None
    try:
        head = base64.b64decode(url[22:54])
    except (ValueError, TypeError):
        return None
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def image_tokens(messages, fallback, patch=32, max_pixels=4 * 1024 * 1024):
    total = 0
    for part in image_parts(messages):
        size = png_size(part)
        if not size or not all(size):
            total += fallback
            continue
        width, height = size
        scale = min(1.0, math.sqrt(max_pixels / (width * height)))
        total += math.ceil(width * scale / patch) * math.ceil(height * scale / patch) + 2
    return total


def llamacpp_template_body(body):
    messages = []
    for message in body.get("messages") or []:
        if isinstance(message, dict) and isinstance(message.get("content"), list):
            parts = [part for part in message["content"] if not (isinstance(part, dict) and part.get("type") in ("image_url", "input_image"))]
            message = {**message, "content": parts}
        messages.append(message)
    result = {"messages": messages}
    for key in ("tools", "chat_template_kwargs"):
        if body.get(key):
            result[key] = body[key]
    return result


QENGINE_COUNT_FIELDS = ("chat_template_kwargs", "enable_thinking", "reasoning_effort", "reasoning", "thinking_budget", "thinking_token_budget", "max_thinking_tokens", "custom_params")


def qengine_count_body(body):
    messages = []
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if isinstance(content, list):
            parts = [part for part in content if isinstance(part, dict)]
            content = "".join(str(part.get("text", "")) for part in parts) if all(part.get("type") == "text" for part in parts) else parts
        elif not isinstance(content, str):
            content = ""
        if role == "assistant":
            blocks = []
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                blocks.append({"type": "thinking", "thinking": reasoning})
            if isinstance(content, list):
                blocks.extend(part for part in content if part.get("type") == "text")
            elif content:
                blocks.append({"type": "text", "text": content})
            for call in message.get("tool_calls") or []:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict):
                    continue
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments or "{}")
                    except ValueError:
                        arguments = {}
                blocks.append({"type": "tool_use", "id": call.get("id"), "name": function.get("name"), "input": arguments if isinstance(arguments, dict) else {}})
            messages.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": message.get("tool_call_id"), "content": content}]})
        else:
            messages.append({"role": role, "content": content})
    result = {"messages": messages}
    tools = []
    for tool in body.get("tools") or []:
        function = tool.get("function") if isinstance(tool, dict) and isinstance(tool.get("function"), dict) else tool
        if isinstance(function, dict) and function.get("name"):
            tools.append({"name": function["name"], "description": function.get("description", ""), "input_schema": function.get("parameters", {})})
    if tools:
        result["tools"] = tools
    for key in QENGINE_COUNT_FIELDS:
        if key in body:
            result[key] = body[key]
    return result


def require_messages(body):
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise HTTPException(422, "Chat inference requires a nonempty messages list for exact token accounting")
    return messages


def log_tokenizer_failure(exc, payload):
    detail = ""
    response = getattr(exc, "response", None)
    if response is not None:
        detail = response.text[:500]
    text = re.sub(r"base64,[A-Za-z0-9+/=]{64,}", "base64,<elided>", json.dumps(payload, default=str))
    logging.getLogger("broker.tokenizer").warning("tokenizer failure %r %s payload=%s", exc, detail, text[-3000:])


def backend_out_of_memory(response):
    return response is not None and getattr(response, "status_code", 200) >= 400 and "cuda out of memory" in (getattr(response, "text", "") or "").lower()


def tokenizer_unavailable(exc):
    response = getattr(exc, "response", None)
    if backend_out_of_memory(response):
        return HTTPException(503, {"reason": "backend_out_of_memory", "message": response.text[:300], "requested": {}, "available": {}, "limiting_factor": "backend_vram", "retryable": True, "alternatives": [{"action": "retry"}]}, headers={"Retry-After": "5"})
    if isinstance(exc, (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError)):
        return HTTPException(503, {"code": "backend_unreachable", "reason": "backend_unreachable", "message": f"the model server refused or dropped the connection ({type(exc).__name__}): it is down or restarting, see its log", "requested": {}, "available": {}, "limiting_factor": "backend_process", "retryable": True, "alternatives": [{"action": "retry_after_backend_restarts"}]}, headers={"Retry-After": "15"})
    return HTTPException(503, {"reason": "tokenizer_unavailable", "requested": {}, "available": {}, "limiting_factor": "backend_tokenizer", "retryable": True, "alternatives": [{"action": "retry"}]}, headers={"Retry-After": "5"})


def exact_context_pool(spec):
    return bool((spec or {}).get("resident_only") or (spec or {}).get("exact_context_pool"))


def reserve_fraction(broker, spec):
    return min(0.9, max(0.0, float(spec.get("kv_pool_reserve_fraction", broker.config.get("kv_pool_reserve_fraction", 0.05)))))


class Engine:
    name = "openai"
    fixed_limits = True
    responses_api = False
    single_completion = False
    fixed_agent_context = True
    tokenize_path = None
    token_margin = 64
    count_images = False
    slots_path = None
    token_counter = None

    def metrics_url(self, spec, base_url):
        return base_url + "/metrics"

    async def read_counters(self, broker, model_name, spec):
        if not self.token_counter:
            return None
        route = await broker.route(model_name)
        response = await broker.client.get(self.metrics_url(spec, route["base_url"]), timeout=2)
        response.raise_for_status()
        total = counter_total(response.text, self.token_counter)
        if total is None:
            return None
        source = (route["base_url"], response.headers.get("Process-Start-Time-Unix"))
        return Counters(source, total, self.agent_totals(response.text))

    def agent_totals(self, text):
        return None

    def sees_images(self, spec):
        value = spec.get("vision")
        return value if isinstance(value, bool) else self.command_vision([str(item) for item in spec.get("command") or []])

    def command_vision(self, command):
        return None

    def tag_agent(self, body, agent_id):
        return None

    def limits(self, spec, model=None, broker=None):
        return {"max-model-len": int(spec["max_context_tokens"]), "max-num-seqs": int(spec["max_concurrency"])}

    def public_context(self, broker, spec):
        return spec.get("max_context_tokens")

    async def kv_capacity(self, broker, model, spec):
        ceiling = int(spec["max_context_tokens"]) * int(spec.get("max_concurrency", 1))
        pool = spec.get("kv_pool_tokens")
        if pool:
            return min(ceiling, int(int(pool) * (1 - reserve_fraction(broker, spec))))
        return ceiling

    def tokenize_request(self, route, lease, body, api):
        path = self.tokenize_path or "/tokenize"
        return route["base_url"] + path, {"model": lease["model_name"], "messages": require_messages(body), **({"tools": body["tools"]} if body.get("tools") else {})}

    async def token_count(self, broker, route, result):
        if "tokens" in result and isinstance(result["tokens"], list):
            return len(result["tokens"])
        return int(result.get("count", result.get("input_tokens")))

    oom_retry_delays = (2, 4, 8, 15, 30, 30)

    async def count_prompt_tokens(self, broker, route, lease, body, api):
        url, payload = self.tokenize_request(route, lease, body, api)
        try:
            for delay in (*self.oom_retry_delays, None):
                response = await broker.client.post(url, json=payload, timeout=30)
                if delay is None or not backend_out_of_memory(response):
                    break
                logging.getLogger("broker.tokenizer").warning("backend out of memory while counting tokens; retrying in %ss", delay)
                await asyncio.sleep(delay * random.uniform(0.75, 1.25))
            response.raise_for_status()
            count = await self.token_count(broker, route, response.json())
            count += self.token_margin
            if self.count_images:
                count += image_tokens(body.get("messages"), int(broker.container_spec(lease["model_name"]).get("image_tokens", 1024)))
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            log_tokenizer_failure(exc, payload)
            raise tokenizer_unavailable(exc) from exc
        return count

    def apply_reasoning(self, body, level, api, output_limited=False):
        apply_reasoning_level(body, level, api)
        if output_limited and body.get("thinking_token_budget"):
            body["thinking_token_budget"] = min(body["thinking_token_budget"], 12288)


class OpenAIEngine(Engine):
    name = "openai"

    def apply_reasoning(self, body, level, api, output_limited=False):
        return body


class LlamaCppEngine(Engine):
    name = "llamacpp"
    single_completion = True
    slots_path = "/slots"
    token_counter = "llamacpp:tokens_generated_total"
    count_images = True

    def command_vision(self, command):
        return any(item == "--mmproj" or item.startswith("--mmproj=") for item in command)

    def agent_totals(self, text):
        if "# TYPE llamacpp:broker_agent_tokens_total counter" not in text:
            return None
        return {agent: int(count) for agent, count in re.findall(
            r'^llamacpp:broker_agent_tokens_total\{agent="([0-9a-f]{32})"\} ([0-9]+)$', text, re.M,
        )}

    def tag_agent(self, body, agent_id):
        body["_broker_agent_id"] = agent_id

    def public_context(self, broker, spec):
        context = spec.get("max_context_tokens")
        if context is None:
            return None
        pool = int(spec.get("kv_pool_tokens") or context)
        return min(int(context), int(pool * (1 - reserve_fraction(broker, spec))))

    def tokenize_request(self, route, lease, body, api):
        require_messages(body)
        return route["base_url"] + "/apply-template", llamacpp_template_body(body)

    async def count_prompt_tokens(self, broker, route, lease, body, api):
        if api == "responses":
            raise HTTPException(501, {"code": "responses_not_supported", "message": "This backend serves /v1/chat/completions only; use the lease chat completions URL"})
        url, payload = self.tokenize_request(route, lease, body, api)
        try:
            response = await broker.client.post(url, json=payload, timeout=30)
            response.raise_for_status()
            prompt = response.json()["prompt"]
            response = await broker.client.post(route["base_url"] + "/tokenize", json={"content": prompt, "add_special": False, "parse_special": True}, timeout=30)
            response.raise_for_status()
            count = len(response.json()["tokens"]) + self.token_margin
            count += image_tokens(body.get("messages"), int(broker.container_spec(lease["model_name"]).get("image_tokens", 1024)))
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise tokenizer_unavailable(exc) from exc
        return count

    def apply_reasoning(self, body, level, api, output_limited=False):
        return apply_llamacpp_reasoning(body, level)


class VllmEngine(Engine):
    name = "vllm"
    fixed_limits = False
    responses_api = True
    fixed_agent_context = False
    token_margin = 0
    token_counter = "vllm:generation_tokens_total"

    def command_vision(self, command):
        return False if "--language-model-only" in command else None

    def limits(self, spec, model=None, broker=None):
        limits = {}
        for parameter in (model or {}).get("backend_parameters") or spec.get("backend_parameters") or []:
            match = re.fullmatch(r"--(max-num-seqs|max-model-len)=(\d+)", str(parameter))
            if match:
                limits[match.group(1)] = int(match.group(2))
        return limits

    async def kv_capacity(self, broker, model, spec):
        container_id = (model.get("container") or {}).get("Id")
        if container_id and container_id in broker.kv_capacity_by_instance:
            return broker.kv_capacity_by_instance[container_id]
        if container_id:
            row = broker.db.execute("SELECT capacity_tokens FROM model_kv_cache WHERE container_id=?", (container_id,)).fetchone()
            if row:
                broker.kv_capacity_by_instance[container_id] = int(row["capacity_tokens"])
                return broker.kv_capacity_by_instance[container_id]
        logs = await broker.docker.logs(spec["container_name"], tail=10000)
        match = re.search(r"GPU KV cache size:\s*([\d,]+) tokens", logs)
        if not match:
            raise HTTPException(503, {"code": "kv_measurement_unavailable", "requested": {"model": model["name"]}, "available": {}, "limiting_factor": "vllm_logs", "retryable": True, "alternatives": [{"action": "retry"}]})
        measured = int(match.group(1).replace(",", ""))
        capacity = int(measured * (1 - reserve_fraction(broker, spec)))
        broker.__dict__.setdefault("kv_capacity_by_model", {})[model["name"]] = capacity
        if container_id:
            broker.kv_capacity_by_instance[container_id] = capacity
            broker.db.execute("INSERT OR REPLACE INTO model_kv_cache(container_id,model_name,capacity_tokens,measured) VALUES(?,?,?,?)", (container_id, model["name"], capacity, time.time()))
        return capacity

    def tokenize_request(self, route, lease, body, api):
        if api == "responses":
            input_value = body.get("input")
            if not isinstance(input_value, (str, list)):
                raise HTTPException(422, "Responses API input must be text or a structured input list for exact token accounting")
            return route["base_url"] + "/tokenize", {"model": lease["model_name"], "prompt": input_value, "add_generation_prompt": True}
        payload = {"model": lease["model_name"], "messages": require_messages(body), "add_generation_prompt": True}
        for key in ("tools", "continue_final_message", "chat_template", "chat_template_kwargs"):
            if key in body:
                payload[key] = body[key]
        return route["base_url"] + "/tokenize", payload


class QEngineEngine(Engine):
    name = "qengine"
    single_completion = True
    count_images = False
    fixed_agent_context = False
    token_counter = "qengine_generated_tokens_total"

    def command_vision(self, command):
        for index, item in enumerate(command):
            if item == "--vision" or item.startswith("--vision="):
                value = item.partition("=")[2] or "".join(command[index + 1:index + 2])
                return value == "1"
        return None

    def metrics_url(self, spec, base_url):
        stats_url = spec.get("stats_url")
        return (stats_url.rsplit("/", 2)[0] if stats_url else base_url) + "/metrics"

    def public_context(self, broker, spec):
        return spec.get("max_context_tokens")

    async def kv_capacity(self, broker, model, spec):
        key = (model.get("container") or {}).get("Id") or model["name"]
        cached = broker.kv_capacity_by_instance.get(key)
        if spec.get("resident_only"):
            await self.check_residency(broker, spec)
        elif cached:
            return cached
        route = await broker.route(model["name"])
        served_id = spec.get("served_model_id", model["name"])
        try:
            response = await broker.client.get(route["base_url"] + "/v1/models", timeout=5)
            response.raise_for_status()
            entry = next(item for item in response.json().get("data") or [] if item.get("id") == served_id)
            max_context = int(entry["max_model_len"])
            max_concurrency = int(entry.get("max_num_seqs") or spec["max_concurrency"])
            pool = int(entry.get("kv_pool_tokens_now", entry.get("kv_pool_tokens") or 0))
        except (httpx.HTTPError, StopIteration, KeyError, TypeError, ValueError) as exc:
            raise HTTPException(503, {"code": "kv_measurement_unavailable", "requested": {"model": model["name"]}, "available": {}, "limiting_factor": "qengine_models_api", "retryable": True, "alternatives": [{"action": "retry"}]}) from exc
        if spec.get("resident_only") and (entry.get("kv_cache") != "vram" or pool < 1 or entry.get("max_num_seqs") != int(spec["max_concurrency"])):
            raise HTTPException(503, {"code": "qengine_resident_limits_mismatch", "retryable": False})
        if max_context < 1 or max_concurrency < 1 or (exact_context_pool(spec) and pool < 1):
            raise HTTPException(503, {"code": "kv_measurement_invalid", "requested": {"model": model["name"]}, "available": {"model": entry}, "limiting_factor": "qengine_models_api", "retryable": False, "alternatives": []})
        capacity = min(max_context, int(spec["max_context_tokens"])) * min(max_concurrency, int(spec["max_concurrency"]))
        if pool > 0:
            capacity = min(capacity, int(pool * (1 - reserve_fraction(broker, spec))))
        broker.kv_capacity_by_instance[key] = capacity
        broker.kv_capacity_by_model[model["name"]] = capacity
        return capacity

    async def check_residency(self, broker, spec):
        try:
            response = await broker.client.get(spec["stats_url"], timeout=2)
            response.raise_for_status()
            cards = response.json()["parallel"]["vram"]
            count = spec["requires"]["gpus"]
            if not isinstance(cards, list) or len(cards) != count or not count:
                raise ValueError
            if any(type(card["card"]) is not int for card in cards) or sorted(card["card"] for card in cards) != list(range(count)):
                raise ValueError
            for card in cards:
                for field in ("static_cold_mb", "host_backed_mb", "fx_given_back_mb"):
                    value = card[field]
                    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        raise ValueError
                    if value:
                        raise HTTPException(503, {"code": "qengine_weights_offloaded", "card": card["card"], "field": field, "mb": value, "retryable": True})
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise HTTPException(503, {"code": "qengine_residency_unknown", "retryable": True}) from exc

    def tokenize_request(self, route, lease, body, api):
        require_messages(body)
        payload = qengine_count_body(body)
        payload["model"] = lease["model_name"]
        return route["base_url"] + "/v1/messages/count_tokens", payload


ENGINES = {engine.name: engine() for engine in (LlamaCppEngine, VllmEngine, OpenAIEngine, QEngineEngine)}
DEFAULT_ENGINE = "vllm"


def engine_for(spec):
    name = (spec or {}).get("backend", DEFAULT_ENGINE)
    try:
        return ENGINES[name]
    except KeyError:
        raise HTTPException(500, {"code": "unknown_engine", "engine": name, "available": sorted(ENGINES)}) from None


def engine_named(name):
    return engine_for({"backend": name or DEFAULT_ENGINE})
