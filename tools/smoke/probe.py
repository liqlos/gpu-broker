import base64
import concurrent.futures
import json
import os
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib

BASE = sys.argv[1]
NAME = sys.argv[2]
OUT = sys.argv[3]
MODEL = os.environ.get("GPU_SMOKE_MODEL") or "test-model"
RESULTS = []
START = time.time()


def post(path, body, timeout=900):
    data = json.dumps(body).encode()
    request = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        text = error.read().decode("utf8", "replace")
        try:
            return error.code, json.loads(text)
        except ValueError:
            return error.code, {"raw": text[:500]}


def get(path, timeout=30):
    try:
        with urllib.request.urlopen(BASE + path, timeout=timeout) as response:
            raw = response.read()
            try:
                return response.status, json.loads(raw)
            except ValueError:
                return response.status, {"raw": raw[:300].decode("utf8", "replace")}
    except urllib.error.HTTPError as error:
        return error.code, {}
    except Exception as error:
        return 0, {"error": str(error)}


def container_state():
    result = subprocess.run(["docker", "inspect", "-f", "{{.State.Status}} {{.State.ExitCode}}", NAME], capture_output=True, text=True)
    return result.stdout.strip()


def gpu_memory():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return [line.strip() for line in result.stdout.strip().splitlines()]


def record(name, ok, detail):
    RESULTS.append({"test": name, "ok": ok, "detail": detail, "at_s": round(time.time() - START)})
    print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(detail, ensure_ascii=False)[:600], flush=True)


def message(content):
    return {"role": "user", "content": content}


def chat(messages, **extra):
    body = {"model": MODEL, "messages": messages, "stream": False}
    body.update(extra)
    started = time.time()
    status, data = post("/v1/chat/completions", body)
    elapsed = time.time() - started
    return status, data, elapsed


def summarize(status, data, elapsed):
    if status != 200:
        return {"status": status, "error": str(data)[:300], "seconds": round(elapsed, 1)}
    choice = data["choices"][0]
    msg = choice["message"]
    timings = data.get("timings") or {}
    return {
        "status": status,
        "seconds": round(elapsed, 1),
        "finish": choice.get("finish_reason"),
        "content": (msg.get("content") or "")[:160],
        "reasoning_chars": len(msg.get("reasoning_content") or ""),
        "prompt_tokens": data["usage"]["prompt_tokens"],
        "completion_tokens": data["usage"]["completion_tokens"],
        "pp_tps": round(timings.get("prompt_per_second", 0), 1),
        "tg_tps": round(timings.get("predicted_per_second", 0), 1),
        "draft_n": timings.get("draft_n"),
        "draft_accepted": timings.get("draft_n_accepted"),
    }


def wait_ready(limit=300):
    started = time.time()
    while time.time() - started < limit:
        state = container_state()
        if not state.startswith("running"):
            return False, {"container": state}
        status, _ = get("/health")
        if status == 200:
            status, models = get("/v1/models")
            if status == 200:
                return True, {"load_seconds": round(time.time() - started), "gpu_mb": gpu_memory()}
        time.sleep(5)
    return False, {"timeout": True}


def png_data_url():
    width = height = 64
    row = b"\x00" + bytes([220, 20, 20]) * width
    raw = row * height

    def chunk(kind, payload):
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def long_text(target_tokens, needle):
    lines = []
    total = max(1, target_tokens // 14)
    for index in range(total):
        lines.append(f"Record {index}: inventory entry for crate {index * 7 % 9973}, shelf {index % 41}, status nominal.")
        if index == total // 2:
            lines.append(f"Record note: the secret vault code is {needle}.")
    return "\n".join(lines)


def main():
    ready, detail = wait_ready()
    record("load", ready, detail)
    if not ready:
        return 1

    status, props = get("/props")
    record("props", status == 200, {"n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"), "slots": props.get("total_slots"), "modalities": props.get("modalities")})

    status, data, elapsed = chat([message("What is 17*23? Answer with the number only.")], max_tokens=4096)
    summary = summarize(status, data, elapsed)
    record("chat_default_thinking", status == 200 and "391" in summary.get("content", ""), summary)

    status, data, elapsed = chat([message("What is 17*23? Answer with the number only.")], max_tokens=256, temperature=0.7, top_p=0.8, presence_penalty=1.5, chat_template_kwargs={"enable_thinking": False})
    summary = summarize(status, data, elapsed)
    record("chat_thinking_off", status == 200 and "391" in summary.get("content", "") and summary.get("reasoning_chars") == 0, summary)

    for effort in ("low", "high", "xhigh"):
        status, data, elapsed = chat([message("What is 17*23? Answer with the number only.")], max_tokens=4096, reasoning_effort=effort, chat_template_kwargs={"reasoning_effort": effort})
        summary = summarize(status, data, elapsed)
        record("chat_effort_" + effort, status == 200 and "391" in summary.get("content", ""), summary)

    status, data, elapsed = chat([message("What is 17*23? Answer with the number only.")], max_tokens=256, chat_template_kwargs={"reasoning_effort": "off"})
    record("info_old_off_variant_expect_500", True, summarize(status, data, elapsed))

    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    messages = [{"role": "system", "content": "You are a helpful assistant."}, message("What is the weather in Paris?")]
    template_body = {"messages": messages, "tools": tools, "chat_template_kwargs": {"reasoning_effort": "high"}, "reasoning_effort": "high"}
    status_a, applied = post("/apply-template", template_body)
    counted = None
    if status_a == 200:
        status_t, tokens = post("/tokenize", {"content": applied.get("prompt", ""), "add_special": False, "parse_special": True})
        if status_t == 200:
            counted = len(tokens.get("tokens", []))
    status, data, elapsed = chat(messages, tools=tools, max_tokens=64, reasoning_effort="high", chat_template_kwargs={"reasoning_effort": "high"})
    real = data["usage"]["prompt_tokens"] if status == 200 else None
    tool_calls = (data["choices"][0]["message"].get("tool_calls") if status == 200 else None)
    record("token_count_via_apply_template", counted is not None and real is not None and abs(counted - real) <= 2, {"apply_template_status": status_a, "counted": counted, "real_prompt_tokens": real, "tool_call": bool(tool_calls)})

    status, data, elapsed = chat([{"role": "user", "content": [{"type": "text", "text": "What color is this image? One word."}, {"type": "image_url", "image_url": {"url": png_data_url()}}]}], max_tokens=256, temperature=0.7, top_p=0.8, presence_penalty=1.5, chat_template_kwargs={"enable_thinking": False})
    summary = summarize(status, data, elapsed)
    record("vision", status == 200 and "red" in summary.get("content", "").lower(), summary)

    prompt = "Write a Python module that implements an LRU cache class with get, put and a thread-safe wrapper, plus unit tests. Output code only."
    status, data, elapsed = chat([message(prompt)], max_tokens=700, temperature=0, chat_template_kwargs={"enable_thinking": False})
    summary = summarize(status, data, elapsed)
    record("speed_single_code", status == 200, summary)
    status, data, elapsed = chat([message("Explain in detail how a B-tree handles node splits. Be thorough.")], max_tokens=700, temperature=0.7, chat_template_kwargs={"enable_thinking": False})
    record("speed_single_prose", status == 200, summarize(status, data, elapsed))

    def one(index):
        topic = ["the history of the printing press", "how TCP congestion control works", "the causes of the 1929 stock market crash", "how a four-stroke engine works"][index]
        return chat([message(f"Write a detailed essay about {topic}.")], max_tokens=400, temperature=0.7, chat_template_kwargs={"enable_thinking": False})

    for round_index in range(3):
        started = time.time()
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            outputs = list(pool.map(one, range(4)))
        wall = time.time() - started
        summaries = [summarize(*item) for item in outputs]
        total = sum(item.get("completion_tokens", 0) for item in summaries)
        ok = all(item["status"] == 200 for item in summaries) and container_state().startswith("running")
        record(f"concurrent4_round{round_index + 1}", ok, {"wall_s": round(wall, 1), "aggregate_tps": round(total / wall, 1), "per_stream_tg": [item.get("tg_tps") for item in summaries], "accepted": [item.get("draft_accepted") for item in summaries], "draft": [item.get("draft_n") for item in summaries], "gpu_mb": gpu_memory()})
        if not container_state().startswith("running"):
            return 1

    def labelled(index):
        tag = ["ALPHA", "BRAVO", "CHARLIE", "DELTA"][index]
        filler = long_text(3000 + index * 1500, str(900 + index))
        return tag, chat([message(filler + f"\n\nIgnore the records. Reply with exactly the word {tag} and nothing else.")], max_tokens=64, temperature=0, chat_template_kwargs={"enable_thinking": False})

    for round_index in range(3):
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            outputs = list(pool.map(labelled, range(4)))
        replies = [(tag, summarize(*result).get("content", "")) for tag, result in outputs]
        mixed = [(tag, content) for tag, content in replies if tag not in content or any(other in content for other, _ in replies if other != tag)]
        record(f"labelled_streams_round{round_index + 1}", not mixed and all(result[0] == 200 for _, result in outputs), {"replies": replies, "mixed": mixed})

    for size in (32000, 128000):
        text = long_text(size, "48213")
        status, data, elapsed = chat([message(text + "\n\nWhat is the secret vault code? Answer with the number only.")], max_tokens=64, temperature=0, chat_template_kwargs={"enable_thinking": False})
        summary = summarize(status, data, elapsed)
        record(f"long_context_{size // 1000}k", status == 200 and "48213" in summary.get("content", ""), {**summary, "gpu_mb": gpu_memory()})
        status, data, elapsed = chat([message(text + "\n\nSummarize the structure of these records in about 150 words.")], max_tokens=300, temperature=0.7, chat_template_kwargs={"enable_thinking": False})
        record(f"decode_at_depth_{size // 1000}k", status == 200, summarize(status, data, elapsed))

    def long_one(index):
        text = long_text(60000, str(70000 + index))
        return chat([message(text + f"\n\nRecord series {index}. What is the secret vault code? Answer with the number only.")], max_tokens=64, temperature=0, chat_template_kwargs={"enable_thinking": False})

    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        outputs = list(pool.map(long_one, range(4)))
    summaries = [summarize(*item) for item in outputs]
    correct = [str(70000 + index) in item.get("content", "") for index, item in enumerate(summaries)]
    record("concurrent4_long_60k_each", all(item["status"] == 200 for item in summaries) and container_state().startswith("running"), {"wall_s": round(time.time() - started, 1), "correct": correct, "summaries": summaries, "gpu_mb": gpu_memory()})
    return 0


code = 1
try:
    code = main()
except Exception as error:
    record("probe_exception", False, {"error": repr(error)})
record("container_final_state", container_state().startswith("running"), {"state": container_state()})
with open(os.path.join(OUT, "results.json"), "w") as handle:
    json.dump(RESULTS, handle, indent=1, ensure_ascii=False)
lines = [f"# {MODEL} llama.cpp smoke", ""]
for item in RESULTS:
    lines.append(f"- {'PASS' if item['ok'] else 'FAIL'} {item['test']} ({item['at_s']} s): {json.dumps(item['detail'], ensure_ascii=False)[:700]}")
text = "\n".join(lines) + "\n"
with open(os.path.join(OUT, "summary.md"), "w") as handle:
    handle.write(text)
result_file = os.environ.get("GPUQ_RESULT_FILE")
if result_file:
    with open(result_file, "w") as handle:
        handle.write(text)
sys.exit(0 if all(item["ok"] for item in RESULTS) else 1)
