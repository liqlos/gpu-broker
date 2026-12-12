import argparse
import asyncio
import contextlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PY = sys.executable
TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}]

SHORT_OVERRIDES = {
    "conversation_idle_seconds": 40,
    "conversation_idle_busy_seconds": 15,
    "seat_ticket_stale_seconds": 20,
    "inference_capacity_wait_seconds": 60,
    "agent_max_queue_wait_seconds": 150,
    "agent_lease_ttl_seconds": 30,
    "orphan_call_grace_seconds": 30,
    "stream_busy_peek_seconds": 8,
    "stress_lease_ttl": 45,
    "stress_acquire_timeout": 20,
    "lease_expiry_timeout_seconds": 10,
}


class Stack:
    def __init__(self, workdir, broker_port, engine_port, overrides, max_seqs):
        self.workdir = Path(workdir)
        self.broker_port = broker_port
        self.engine_port = engine_port
        self.overrides = overrides
        self.max_seqs = max_seqs
        self.procs = []
        self.base = f"http://127.0.0.1:{broker_port}"
        self.engine = f"http://127.0.0.1:{engine_port}"

    def start(self):
        self.workdir.mkdir(parents=True, exist_ok=True)
        engine_log = open(self.workdir / "engine.log", "w")
        broker_log = open(self.workdir / "broker.log", "w")
        self.procs.append(subprocess.Popen([PY, str(HERE / "fake_engine.py"), "--port", str(self.engine_port), "--max-seqs", str(self.max_seqs)], stdout=engine_log, stderr=subprocess.STDOUT))
        self.procs.append(subprocess.Popen([PY, str(HERE / "broker_main.py"), "--port", str(self.broker_port), "--engine-port", str(self.engine_port), "--workdir", str(self.workdir / "work"), "--overrides", json.dumps(self.overrides)], stdout=broker_log, stderr=subprocess.STDOUT))
        deadline = time.time() + 90
        while time.time() < deadline:
            try:
                if httpx.get(self.base + "/healthz", timeout=2).status_code == 200 and httpx.get(self.engine + "/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        self.stop()
        raise SystemExit("stack did not start; see " + str(self.workdir))

    def stop(self):
        for proc in self.procs:
            proc.send_signal(signal.SIGINT)
        for proc in self.procs:
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()


class Ledger:
    def __init__(self):
        self.attempts = []
        self.errors = []
        self.counts = defaultdict(int)

    def add(self, **fields):
        self.attempts.append(fields)
        self.counts[fields["outcome"]] += 1


async def one_attempt(http, ledger, base, path, headers, rid, attempt, stream, heavy, abandon, cap_s, owner, tools=True):
    tag = f"{rid}.{attempt}"
    body = {"model": "local", "messages": [{"role": "user", "content": f"hello req:{tag}"}], "max_tokens": 16, "stream": stream}
    if tools:
        body["tools"] = TOOLS
    if heavy:
        body["x_tokens"] = heavy[0]
        body["x_delay"] = heavy[1]
    record = {"rid": rid, "tag": tag, "stream": stream, "owner": owner, "t0": time.monotonic(), "outcome": None, "status": None, "code": None}
    async def run():
        if not stream:
            response = await http.post(base + path, json=body, headers=headers)
            record["status"] = response.status_code
            if response.status_code == 200:
                data = response.json()
                text = data["choices"][0]["message"]["content"]
                if text != f"ok {tag}":
                    record["outcome"] = "wrong_content"
                    record["detail"] = text
                else:
                    record["outcome"] = "ok"
            else:
                try:
                    detail = response.json()
                except ValueError:
                    detail = {}
                inner = detail.get("error") if isinstance(detail.get("error"), dict) else detail.get("detail") if isinstance(detail.get("detail"), dict) else detail
                record["code"] = (inner or {}).get("code") if isinstance(inner, dict) else None
                record["outcome"] = "http_error"
            return
        chunks = 0
        async with http.stream("POST", base + path, json=body, headers=headers) as response:
            record["status"] = response.status_code
            if response.status_code != 200:
                raw = await response.aread()
                try:
                    detail = json.loads(raw)
                except ValueError:
                    detail = {}
                inner = detail.get("error") if isinstance(detail.get("error"), dict) else detail.get("detail") if isinstance(detail.get("detail"), dict) else detail
                record["code"] = (inner or {}).get("code") if isinstance(inner, dict) else None
                record["outcome"] = "http_error"
                return
            done = False
            error_code = None
            wrong = False
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    done = True
                    break
                try:
                    obj = json.loads(payload)
                except ValueError:
                    continue
                if isinstance(obj, dict) and isinstance(obj.get("error"), dict):
                    error_code = obj["error"].get("code")
                    continue
                for choice in obj.get("choices") or []:
                    content = (choice.get("delta") or {}).get("content")
                    if content:
                        chunks += 1
                        if not content.startswith(tag + ":"):
                            wrong = True
                if abandon == "mid_stream" and chunks >= 2:
                    record["outcome"] = "abandoned"
                    return
            record["chunks"] = chunks
            if wrong:
                record["outcome"] = "wrong_content"
            elif error_code:
                record["outcome"] = "error_frame"
                record["code"] = error_code
            elif done and chunks > 0:
                record["outcome"] = "ok"
            else:
                record["outcome"] = "truncated"
    try:
        task = asyncio.ensure_future(run())
        limit = abandon_after(abandon, cap_s)
        done, pending = await asyncio.wait({task}, timeout=limit)
        if pending:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            record["outcome"] = "abandoned" if abandon else "client_timeout"
        else:
            task.result()
    except httpx.HTTPError as exc:
        record["outcome"] = "transport_error"
        record["detail"] = type(exc).__name__ + ":" + str(exc)[:120]
    record["t1"] = time.monotonic()
    ledger.add(**record)
    return record


def abandon_after(abandon, cap_s):
    if abandon == "queue":
        return random.uniform(0.3, 9.0)
    return cap_s


async def renew_loop(http, base, lease_id):
    while True:
        await asyncio.sleep(15)
        with contextlib.suppress(httpx.HTTPError):
            await http.post(base + f"/v1/leases/{lease_id}/renew", json={"ttl_seconds": 60})


async def agent(i, stack, http, ledger, deadline, rng, owner, lease_api):
    n = 0
    base = stack.base
    while time.monotonic() < deadline:
        n += 1
        session = f"c{i}-{n}"
        turns = rng.randint(2, 8)
        lease_id = None
        headers = {"x-session-id": session}
        if owner:
            headers["x-broker-seat"] = "owner"
        path = "/v1/chat/completions"
        if lease_api:
            while time.monotonic() < deadline:
                response = await http.post(base + "/v1/leases", json={"owner": f"agent-{i}", "kind": "agent", "model_name": "qwen4-35b-a3b-qengine", "requested_agents": 1, "context_mode": "remaining", "ttl_seconds": 60})
                if response.status_code == 200:
                    lease_id = response.json()["lease_id"]
                    break
                await asyncio.sleep(0.5)
            if lease_id is None:
                return
            path = f"/v1/leases/{lease_id}/chat/completions"
            headers = {}
            renewer = asyncio.ensure_future(renew_loop(http, base, lease_id))
        for turn in range(turns):
            if time.monotonic() >= deadline:
                break
            roll = rng.random()
            abandon = "queue" if roll < 0.07 else "mid_stream" if roll < 0.13 else None
            stream = rng.random() < 0.65
            if abandon == "mid_stream":
                stream = True
            heavy = (rng.randint(30, 120), rng.uniform(0.04, 0.15)) if rng.random() < 0.15 else None
            rid = f"{session}t{turn}"
            for attempt in range(4):
                record = await one_attempt(http, ledger, base, path, headers, rid, attempt, stream, heavy, abandon, 210 if not heavy else 300, owner)
                retryable = record["outcome"] in ("http_error", "error_frame", "truncated", "transport_error") and (record["status"] in (None, 200, 409, 429, 500, 502, 503, 504) or record["outcome"] == "error_frame")
                if record["outcome"] == "ok" or abandon or not retryable:
                    break
                await asyncio.sleep(rng.uniform(0.2, 1.5))
            await asyncio.sleep(rng.choice([0.05, 0.1, 0.3, 1.0, 3.0, 12.0, 25.0, 50.0]) if rng.random() < 0.6 else rng.uniform(0, 0.5))
        if lease_id is not None:
            renewer.cancel()
            with_retry = 0
            while with_retry < 5:
                try:
                    response = await http.delete(base + f"/v1/leases/{lease_id}")
                    if response.status_code in (200, 404):
                        break
                except httpx.HTTPError:
                    pass
                with_retry += 1
                await asyncio.sleep(0.5)
        await asyncio.sleep(rng.uniform(0, 2))


async def poll_state(stack, http, stop, samples):
    while not stop.is_set():
        try:
            state = (await http.get(stack.base + "/_test/state", timeout=5)).json()
            samples.append((time.monotonic(), len(state["seats"]), len(state["queue"]), state["reservations"], state["leases"].get("active", 0)))
        except (httpx.HTTPError, ValueError):
            pass
        await asyncio.sleep(1.0)


async def settle(stack, http, seconds):
    deadline = time.monotonic() + seconds
    state = None
    while time.monotonic() < deadline:
        state = (await http.get(stack.base + "/_test/state", timeout=10)).json()
        if not state["seats"] and not state["queue"] and not state["reservations"] and not state["calls"]:
            await asyncio.sleep(2.0)
            return (await http.get(stack.base + "/_test/state", timeout=10)).json()
        await asyncio.sleep(1.0)
    return state


def verify(ledger, state, engine, report):
    failures = []

    def fail(kind, **info):
        failures.append({"kind": kind, **info})

    log = state["log"]
    for item in log["violations"]:
        fail("broker_invariant", **item)
    completed = engine["completed"]
    seen_ok = set()
    for attempt in ledger.attempts:
        tag = attempt["tag"]
        if attempt["outcome"] == "ok":
            seen_ok.add(tag)
            if completed.get(tag, 0) != 1:
                fail("ok_but_engine_completed", tag=tag, engine=completed.get(tag, 0))
        elif attempt["outcome"] in ("wrong_content", "truncated"):
            fail(attempt["outcome"], tag=tag, detail=attempt.get("detail"))
        elif attempt["outcome"] in ("http_error", "error_frame", "transport_error"):
            if completed.get(tag, 0) > 0:
                fail("error_but_engine_completed", tag=tag, status=attempt["status"], code=attempt["code"])
        elif attempt["outcome"] == "client_timeout":
            fail("client_timeout", tag=tag, waited=round(attempt["t1"] - attempt["t0"], 1))
    for tag, count in completed.items():
        if count > 1:
            fail("answered_twice", tag=tag, count=count)
    attempted = {a["tag"] for a in ledger.attempts}
    for tag in completed:
        if tag not in attempted:
            fail("engine_completed_unknown_request", tag=tag)
    abandoned_done = [a["tag"] for a in ledger.attempts if a["outcome"] == "abandoned" and completed.get(a["tag"])]
    report["abandoned_but_completed"] = len(abandoned_done)
    unresolved = [t for t in completed if t not in seen_ok and not any(a["tag"] == t and a["outcome"] == "abandoned" for a in ledger.attempts)]
    for tag in unresolved:
        fail("response_lost", tag=tag)
    if engine["max_running"] > engine["max_seqs"]:
        fail("engine_over_cap", max_running=engine["max_running"])
    report["engine_overcap_refusals"] = engine["overcap_events"]
    for key in set(log["acquired"]) | set(log["notified"]):
        engine_finishes = sum(1 for f in engine["finishes"] if f["session"] == key)
        if not (log["acquired"].get(key, 0) == log["notified"].get(key, 0) == engine_finishes):
            fail("finish_count", key=key, acquired=log["acquired"].get(key, 0), notified=log["notified"].get(key, 0), engine=engine_finishes)
    if state["seats"] or state["queue"] or state["waiters"] or state["reservations"] or state["calls"] or state["owner_waiting"] or state["background_notes"]:
        fail("leak", seats=state["seats"], queue=state["queue"], waiters=state["waiters"], reservations=state["reservations"], calls=state["calls"], owner_waiting=state["owner_waiting"], notes=state["background_notes"])
    if state["leases"].get("active", 0) or state["leases"].get("starting", 0) or state["leases"].get("expiring", 0):
        fail("lease_leak", leases=state["leases"])
    if engine["running"]:
        fail("engine_still_running", running=engine["running"])
    return failures


def summarize(ledger):
    waits = defaultdict(list)
    for a in ledger.attempts:
        if a["outcome"] == "ok":
            waits["owner" if a["owner"] else "other"].append(a["t1"] - a["t0"])
    out = {}
    for kind, values in waits.items():
        values.sort()
        out[kind] = {"n": len(values), "p50": round(values[len(values) // 2], 2), "p95": round(values[int(len(values) * 0.95)], 2), "max": round(values[-1], 2)}
    return out


async def main_async(args):
    overrides = dict(SHORT_OVERRIDES) if args.profile == "short" else {}
    overrides["conversation_seats"] = args.seats
    if args.max_leases:
        overrides["max_agent_leases"] = args.max_leases
    stack = Stack(args.workdir, args.broker_port, args.engine_port, overrides, args.seats)
    stack.start()
    rng = random.Random(args.seed)
    random.seed(args.seed)
    ledger = Ledger()
    report = {"profile": args.profile, "clients": args.clients, "minutes": args.minutes, "seed": args.seed}
    try:
        limits = httpx.Limits(max_connections=200, max_keepalive_connections=50)
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10), limits=limits, trust_env=False) as http:
            await http.post(stack.engine + "/_test/knobs", json={"p_busy": args.p_busy, "p_no_room": args.p_busy / 2, "p_late": args.p_busy / 2, "p_slow_first": 0.05})
            deadline = time.monotonic() + args.minutes * 60
            stop = asyncio.Event()
            samples = []
            sampler = asyncio.ensure_future(poll_state(stack, http, stop, samples))
            tasks = []
            for i in range(args.clients):
                owner = i < max(1, args.clients // 8)
                lease_api = (not owner) and i % 5 == 4
                tasks.append(asyncio.ensure_future(agent(i, stack, http, ledger, deadline, random.Random(rng.random()), owner, lease_api)))
                await asyncio.sleep(rng.uniform(0, 0.4))
            await asyncio.gather(*tasks)
            stop.set()
            await sampler
            idle_wait = float(overrides.get("conversation_idle_seconds", 900)) + 40
            state = await settle(stack, http, idle_wait + 30)
            engine = (await http.get(stack.engine + "/_test/report")).json()
        report["attempts"] = len(ledger.attempts)
        report["outcomes"] = dict(ledger.counts)
        report["wait_seconds"] = summarize(ledger)
        report["max_seats"] = state["log"]["max_seats"]
        report["max_queue"] = state["log"]["max_queue"]
        report["max_inflight"] = state["log"]["max_inflight"]
        report["engine_max_running"] = engine["max_running"]
        report["engine_refused"] = engine["refused"]
        report["seat_acquisitions"] = sum(state["log"]["acquired"].values())
        report["finishes_received"] = len(engine["finishes"])
        report["failures"] = verify(ledger, state, engine, report)
    finally:
        stack.stop()
    Path(args.workdir, "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=1, default=str))
    kinds = defaultdict(int)
    for item in report["failures"]:
        kinds[item["kind"]] += 1
    print("FAILURES:", dict(kinds) if kinds else "none")
    for item in report["failures"][:15]:
        print("  ", json.dumps(item, default=str)[:400])
    return 1 if report["failures"] else 0


async def long_wait_async(args):
    overrides = {"conversation_seats": args.seats}
    stack = Stack(args.workdir, args.broker_port, args.engine_port, overrides, args.seats)
    stack.start()
    ledger = Ledger()
    report = {"profile": "long_wait", "hold_minutes": args.hold_minutes}
    failures = []
    try:
        limits = httpx.Limits(max_connections=100)
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10), limits=limits, trust_env=False) as http:
            start = time.monotonic()
            hold_until = start + args.hold_minutes * 60
            holders_done = []

            async def holder(i):
                n = 0
                while time.monotonic() < hold_until:
                    record = await one_attempt(http, ledger, stack.base, "/v1/chat/completions", {"x-session-id": f"holder{i}"}, f"h{i}n{n}", 0, True, (12, 20.0), None, 3600, False)
                    n += 1
                    if record["outcome"] != "ok":
                        failures.append({"kind": "holder_failed", "tag": record["tag"], "outcome": record["outcome"], "status": record["status"], "after": round(time.monotonic() - start, 1)})
                        return
                holders_done.append(i)

            waiters = {}

            async def waiter(name, stream, owner, delay):
                await asyncio.sleep(delay)
                headers = {"x-session-id": name}
                if owner:
                    headers["x-broker-seat"] = "owner"
                record = await one_attempt(http, ledger, stack.base, "/v1/chat/completions", headers, name, 0, stream, None, None, 7200, owner)
                record["finished_at"] = round(time.monotonic() - start, 1)
                waiters[name] = record

            tasks = [asyncio.ensure_future(holder(i)) for i in range(args.seats)]
            await asyncio.sleep(5)
            tasks += [asyncio.ensure_future(waiter("w_stream", True, False, 0)), asyncio.ensure_future(waiter("w_plain", False, False, 1)), asyncio.ensure_future(waiter("w_owner", True, True, 2)), asyncio.ensure_future(waiter("w_late", True, False, 3))]
            mid = await asyncio.gather(*tasks, return_exceptions=True)
            for item in mid:
                if isinstance(item, BaseException):
                    failures.append({"kind": "task_exception", "detail": repr(item)})
            state = (await http.get(stack.base + "/_test/state")).json()
            engine = (await http.get(stack.engine + "/_test/report")).json()
        report["waiters"] = {name: {"outcome": r["outcome"], "status": r["status"], "waited_s": round(r["t1"] - r["t0"], 1), "finished_at_s": r["finished_at"]} for name, r in waiters.items()}
        report["takes"] = [t for t in state["log"]["takes"] if t["key"].startswith("session:w_")]
        for name, record in waiters.items():
            if record["outcome"] != "ok":
                failures.append({"kind": "waiter_not_served", "name": name, "outcome": record["outcome"], "status": record["status"], "code": record["code"]})
            elif record["t1"] - record["t0"] < args.hold_minutes * 60 - 10:
                failures.append({"kind": "waiter_served_early", "name": name, "waited": round(record["t1"] - record["t0"], 1)})
        if len(waiters) != 4:
            failures.append({"kind": "waiters_missing", "have": sorted(waiters)})
        first = report["takes"][0]["key"] if report["takes"] else None
        if first != "session:w_owner":
            failures.append({"kind": "owner_not_first", "first": first, "takes": report["takes"]})
        later = [t["key"] for t in report["takes"][1:]]
        if later != ["session:w_stream", "session:w_plain", "session:w_late"]:
            failures.append({"kind": "fifo_broken", "order": later})
        for item in state["log"]["violations"]:
            failures.append({"kind": "broker_invariant", **item})
        if state["queue"] or state["waiters"] or state["reservations"] or state["calls"] or state["owner_waiting"]:
            failures.append({"kind": "leak", "queue": state["queue"], "waiters": state["waiters"], "reservations": state["reservations"], "calls": state["calls"], "owner_waiting": state["owner_waiting"]})
        if len(state["seats"]) > args.seats:
            failures.append({"kind": "seats_over_cap", "seats": len(state["seats"])})
        completed = engine["completed"]
        for attempt in ledger.attempts:
            if attempt["outcome"] == "ok" and completed.get(attempt["tag"], 0) != 1:
                failures.append({"kind": "ok_but_engine_completed", "tag": attempt["tag"], "engine": completed.get(attempt["tag"], 0)})
        for tag, count in completed.items():
            if count > 1:
                failures.append({"kind": "answered_twice", "tag": tag})
        report["attempts"] = len(ledger.attempts)
        report["failures"] = failures
    finally:
        stack.stop()
    Path(args.workdir, "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=1, default=str))
    print("FAILURES:", "none" if not failures else "")
    for item in failures[:15]:
        print("  ", json.dumps(item, default=str)[:400])
    return 1 if failures else 0


async def flight_async(args):
    overrides = dict(SHORT_OVERRIDES)
    overrides["conversation_seats"] = args.seats
    stack = Stack(args.workdir, args.broker_port, args.engine_port, overrides, args.seats)
    stack.start()
    ledger = Ledger()
    failures = []
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10), trust_env=False) as http:
            async def holder(i):
                await one_attempt(http, ledger, stack.base, "/v1/chat/completions", {"x-session-id": f"holder{i}"}, f"h{i}", 0, True, (20, 2.0), None, 600, False)

            async def waiter(stream):
                await asyncio.sleep(3)
                return await one_attempt(http, ledger, stack.base, "/v1/chat/completions", {"x-session-id": f"waiter{int(stream)}"}, f"w{int(stream)}", 0, stream, (40, 1.5), None, 900, False)

            results = await asyncio.gather(*[holder(i) for i in range(args.seats)], waiter(True), waiter(False))
            for record in results[args.seats:]:
                if record["outcome"] != "ok":
                    failures.append({"kind": "long_request_after_wait_cut", "tag": record["tag"], "outcome": record["outcome"], "status": record["status"], "lived": round(record["t1"] - record["t0"], 1)})
    finally:
        stack.stop()
    print("FAILURES:", "none" if not failures else "")
    for item in failures:
        print("  ", json.dumps(item))
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("short", "long_wait", "flight"), default="short")
    parser.add_argument("--hold-minutes", type=float, default=31.0)
    parser.add_argument("--minutes", type=float, default=2.0)
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--seats", type=int, default=5)
    parser.add_argument("--max-leases", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--p-busy", type=float, default=0.1)
    parser.add_argument("--workdir", default=str(Path(os.environ.get("TMPDIR", "/tmp")) / "broker_stress"))
    parser.add_argument("--broker-port", type=int, default=18596)
    parser.add_argument("--engine-port", type=int, default=18590)
    args = parser.parse_args()
    sys.exit(asyncio.run(long_wait_async(args) if args.profile == "long_wait" else flight_async(args) if args.profile == "flight" else main_async(args)))


if __name__ == "__main__":
    main()
