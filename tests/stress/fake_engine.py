import argparse
import asyncio
import json
import random
import re
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

MODEL = "qwen4-35b-a3b-qengine"
TAG = re.compile(r"req:(\S+)")


class Engine:
    def __init__(self, max_seqs, pool):
        self.max_seqs = max_seqs
        self.pool = pool
        self.knobs = {"p_busy": 0.0, "p_no_room": 0.0, "p_late": 0.0, "p_slow_first": 0.0, "token_delay": 0.01, "hold": 0.0, "retry_after": 1}
        self.running = {}
        self.started = []
        self.completed = {}
        self.aborted = []
        self.refused = {"busy": 0, "no_room": 0, "late": 0, "overcap": 0}
        self.finishes = []
        self.max_running = 0
        self.overcap_events = 0
        self.rng = random.Random(1)
        self.seq = 0
        self.t0 = time.monotonic()

    def now(self):
        return round(time.monotonic() - self.t0, 3)


def body_tag(body):
    for message in reversed(body.get("messages") or []):
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        match = TAG.search(content or "") if isinstance(content, str) else None
        if match:
            return match.group(1)
    return None


def build(engine):
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "qengine", "input_modalities": ["text"], "max_model_len": 996147, "max_num_seqs": engine.max_seqs, "max_prompt_tokens": 996000, "max_output_tokens": None, "kv_pool_tokens": engine.pool, "kv_pool_tokens_now": engine.pool, "kv_cache": "ram"}]}

    @app.get("/props")
    async def props():
        return {"total_slots": engine.max_seqs, "default_generation_settings": {"n_ctx": 996147}, "model_alias": MODEL}

    @app.get("/api/stats")
    async def stats():
        return {"running": len(engine.running), "slots": engine.max_seqs, "host": {"finish_pending": 0}, "uptime_s": engine.now()}

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        body = await request.json()
        return {"input_tokens": max(1, len(json.dumps(body.get("messages") or [])) // 4)}

    @app.post("/v1/qe/session/finish")
    async def finish(request: Request):
        body = await request.json()
        key = body.get("session") if isinstance(body, dict) else None
        if not isinstance(key, str) or not key:
            return JSONResponse({"error": {"message": "session is required", "type": "invalid_request_error"}}, status_code=400)
        engine.finishes.append({"session": key, "t": engine.now()})
        return {"session": key, "marked": True}

    @app.post("/_test/knobs")
    async def knobs(request: Request):
        engine.knobs.update(await request.json())
        return engine.knobs

    @app.get("/_test/report")
    async def report():
        return {"started": engine.started, "completed": engine.completed, "aborted": engine.aborted, "refused": engine.refused, "finishes": engine.finishes, "max_running": engine.max_running, "overcap_events": engine.overcap_events, "running": list(engine.running), "max_seqs": engine.max_seqs}

    def busy(code):
        return JSONResponse({"error": {"message": f"{code}: refused", "type": "server_error", "code": code}}, status_code=503, headers={"Retry-After": str(engine.knobs["retry_after"])})

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        session = request.headers.get("x-qe-session")
        tag = body_tag(body) or f"anon{engine.seq}"
        engine.seq += 1
        knobs = engine.knobs
        roll = engine.rng.random()
        if roll < knobs["p_busy"]:
            engine.refused["busy"] += 1
            return busy("engine_busy_protected")
        if roll < knobs["p_busy"] + knobs["p_no_room"]:
            engine.refused["no_room"] += 1
            return busy("engine_no_room")
        if len(engine.running) >= engine.max_seqs:
            engine.refused["overcap"] += 1
            engine.overcap_events += 1
            return busy("engine_no_room")
        late = bool(body.get("stream")) and engine.rng.random() < knobs["p_late"]
        run_id = f"{tag}@{engine.seq}"
        engine.running[run_id] = {"tag": tag, "session": session, "t": engine.now()}
        engine.max_running = max(engine.max_running, len(engine.running))
        engine.started.append({"tag": tag, "session": session, "t": engine.now()})
        n_tokens = int(body.get("max_tokens") or 8) if int(body.get("max_tokens") or 8) < 64 else 12
        n_tokens = max(1, min(n_tokens, 400))
        if "x_tokens" in body:
            n_tokens = int(body["x_tokens"])
        delay = float(body.get("x_delay", knobs["token_delay"]))
        slow_first = engine.rng.random() < knobs["p_slow_first"]

        def done(ok):
            engine.running.pop(run_id, None)
            if ok:
                engine.completed[tag] = engine.completed.get(tag, 0) + 1
            else:
                engine.aborted.append({"tag": tag, "t": engine.now()})

        if not body.get("stream"):
            try:
                await asyncio.sleep(knobs["hold"] + n_tokens * delay)
            except asyncio.CancelledError:
                done(False)
                raise
            done(True)
            return {"id": "cmpl-" + tag, "object": "chat.completion", "model": MODEL, "choices": [{"index": 0, "message": {"role": "assistant", "content": f"ok {tag}"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": n_tokens, "total_tokens": 10 + n_tokens}}

        async def stream():
            ok = False
            try:
                if late:
                    engine.refused["late"] += 1
                    yield ("data: " + json.dumps({"error": {"message": "engine_no_room: late refusal", "type": "server_error", "code": "engine_no_room"}}) + "\n\n").encode()
                    yield b"data: [DONE]\n\n"
                    done(False)
                    engine.aborted.pop()
                    engine.started.pop()
                    return
                if slow_first:
                    await asyncio.sleep(engine.rng.uniform(0.5, 2.0))
                if knobs["hold"]:
                    await asyncio.sleep(knobs["hold"])
                for i in range(n_tokens):
                    if i % 5 == 0 and await request.is_disconnected():
                        return
                    payload = {"id": "cmpl-" + tag, "object": "chat.completion.chunk", "model": MODEL, "choices": [{"index": 0, "delta": {"content": f"{tag}:{i} "}}]}
                    yield ("data: " + json.dumps(payload) + "\n\n").encode()
                    await asyncio.sleep(delay)
                yield ("data: " + json.dumps({"id": "cmpl-" + tag, "object": "chat.completion.chunk", "model": MODEL, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": n_tokens, "total_tokens": 10 + n_tokens}}) + "\n\n").encode()
                yield b"data: [DONE]\n\n"
                ok = True
            finally:
                if not late:
                    done(ok)

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--max-seqs", type=int, default=5)
    parser.add_argument("--pool", type=int, default=4000000)
    args = parser.parse_args()
    engine = Engine(args.max_seqs, args.pool)
    uvicorn.run(build(engine), host="127.0.0.1", port=args.port, log_level="warning", timeout_keep_alive=30)


if __name__ == "__main__":
    main()
