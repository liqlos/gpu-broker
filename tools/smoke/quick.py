import json
import os
import sys
import time
import urllib.request

BASE = sys.argv[1]
MODEL = os.environ.get("GPU_SMOKE_MODEL") or "test-model"


def chat(content, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        data = json.loads(response.read())
    timings = data.get("timings") or {}
    return {"prompt_tokens": data["usage"]["prompt_tokens"], "pp_tps": round(timings.get("prompt_per_second", 0), 1), "tg_tps": round(timings.get("predicted_per_second", 0), 1), "draft": timings.get("draft_n"), "accepted": timings.get("draft_n_accepted")}


print("code", json.dumps(chat("Write a Python module that implements an LRU cache class with get, put and a thread-safe wrapper, plus unit tests. Output code only.", 700)))
lines = "\n".join(f"Record {i}: inventory entry for crate {i * 7 % 9973}, shelf {i % 41}, status nominal." for i in range(2300))
print("long", json.dumps(chat(lines + "\n\nHow many records are there? Number only.", 32)))
