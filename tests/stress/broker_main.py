import argparse
import asyncio
import contextlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def prepare(workdir):
    config = workdir / "config"
    if config.exists():
        shutil.rmtree(config)
    shutil.copytree(ROOT / "config", config)
    text = (config / "broker.toml").read_text()
    (config / "broker.toml").write_text(text.replace('state_dir = "var"', f'state_dir = "{workdir / "state"}"'))
    (workdir / "state").mkdir(parents=True, exist_ok=True)
    os.environ["GPU_BROKER_CONFIG"] = str(config)
    os.environ["GPU_BROKER_DB"] = str(workdir / "state" / "broker.sqlite3")
    sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--engine-port", type=int, required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--overrides", default="{}")
    args = parser.parse_args()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    prepare(workdir)
    import httpx
    import uvicorn
    import app as broker_app
    from fastapi.responses import JSONResponse

    broker = broker_app.broker
    models = broker.config["container_runtime"]["models"]
    name = next(iter(models))
    models[name]["host_port"] = args.engine_port
    models[name].pop("stats_url", None)
    broker.config.update(json.loads(args.overrides))
    broker.max_agent_leases = int(broker.config.get("max_agent_leases", broker.max_agent_leases))
    broker.config["gpu_queue"] = dict(broker.config.get("gpu_queue") or {})

    log = {"violations": [], "acquired": {}, "dropped": {}, "notified": {}, "takes": [], "max_seats": 0, "max_queue": 0, "max_inflight": 0, "samples": 0}
    enq = {}
    counter = {"n": 0}

    def violate(kind, **info):
        if len(log["violations"]) < 200:
            log["violations"].append({"kind": kind, "t": round(time.monotonic(), 3), **info})

    def cap():
        return max(1, int(broker.config.get("conversation_seats") or models[name]["max_concurrency"]))

    def check_queue():
        for ticket in [t for t in enq if t not in broker.seat_queue]:
            del enq[ticket]
        previous = None
        for ticket, item in broker.seat_queue.items():
            if ticket not in enq:
                counter["n"] += 1
                enq[ticket] = (item["rank"], counter["n"])
            entry = (item["rank"], enq[ticket][1])
            if previous is not None and entry < previous:
                violate("queue_order", ticket=ticket, entry=list(entry), previous=list(previous), queue=[[t, i["rank"]] for t, i in broker.seat_queue.items()])
            previous = entry
        log["max_queue"] = max(log["max_queue"], len(broker.seat_queue))

    def check_seats():
        seats = len(broker.seats)
        log["max_seats"] = max(log["max_seats"], seats)
        if seats > cap():
            violate("seats_over_cap", seats=seats, cap=cap())
        inflight = sum(seat["inflight"] for seat in broker.seats.values())
        log["max_inflight"] = max(log["max_inflight"], inflight)
        if inflight > int(models[name]["max_concurrency"]):
            violate("inflight_over_engine", inflight=inflight)
        for key, seat in broker.seats.items():
            if seat["inflight"] < 0:
                violate("negative_inflight", key=key)

    original_blocked = broker.seat_blocked
    original_take = broker.seat_take
    original_drop = broker.seat_drop
    original_notify = broker.notify_session_end

    def seat_blocked(key, ticket, cap_value, now, queue=True, front=False):
        result = original_blocked(key, ticket, cap_value, now, queue=queue, front=front)
        check_queue()
        return result

    def seat_take(key, ticket, model_name, lease_id, now):
        head = next(iter(broker.seat_queue), None)
        if head is not None and head != ticket and ticket in broker.seat_queue:
            violate("took_out_of_turn", ticket=ticket, head=head)
        fresh = original_take(key, ticket, model_name, lease_id, now)
        if fresh:
            log["acquired"][key] = log["acquired"].get(key, 0) + 1
            log["takes"].append({"key": key, "t": round(time.monotonic(), 3), "rank": enq.get(ticket, (None,))[0]})
        check_queue()
        check_seats()
        return fresh

    def seat_drop(key):
        present = key in broker.seats
        original_drop(key)
        if present:
            log["dropped"][key] = log["dropped"].get(key, 0) + 1

    def notify(model_name, key):
        log["notified"][key] = log["notified"].get(key, 0) + 1
        return original_notify(model_name, key)

    original_acquire_waiting = broker.acquire_waiting

    async def acquire_waiting(spec, timeout=900.0):
        if broker.config.get("stress_lease_ttl"):
            spec.ttl_seconds = int(broker.config["stress_lease_ttl"])
        return await original_acquire_waiting(spec, timeout=float(broker.config.get("stress_acquire_timeout") or timeout))

    broker.acquire_waiting = acquire_waiting
    broker.seat_blocked = seat_blocked
    broker.seat_take = seat_take
    broker.seat_drop = seat_drop
    broker.notify_session_end = notify

    async def fake_inspect(container_name):
        return {"Id": "fake-engine-1", "State": {"Status": "running"}}

    async def observe_external():
        return {"available": True, "external_memory_bytes": 0}

    async def noop(*a, **k):
        return None

    async def start():
        broker.shutting_down = False
        broker.client = httpx.AsyncClient(timeout=httpx.Timeout(60, connect=5), trust_env=False)
        broker.docker_available = True
        broker.runtime_error = None
        broker.model_ready = True
        broker.ready_container_id = "fake-engine-1"
        broker.model_state = "ready"
        broker.active_model = name

    async def monitor():
        while True:
            with contextlib.suppress(Exception):
                await broker.expire_leases()
                broker.seat_purge(time.monotonic())
            check_seats()
            check_queue()
            log["samples"] += 1
            await asyncio.sleep(0.2)

    async def idle():
        while True:
            await asyncio.sleep(3600)

    async def close():
        await broker.client.aclose()

    broker.docker.inspect = fake_inspect
    broker.observe_external = observe_external
    broker.ensure_recent_pressure = noop
    broker.evict_other_models = noop
    broker.start = start
    broker.close = close
    broker.monitor_external = monitor
    broker.monitor_metrics = idle
    broker_app.job_queue.start = noop
    broker_app.job_queue.close = noop

    @broker_app.app.get("/_test/state")
    async def state():
        reservations = list(broker.inference_reservations.values())
        leases = {}
        for row in broker.db.execute("SELECT state,COUNT(*) AS n FROM leases GROUP BY state").fetchall():
            leases[row["state"]] = row["n"]
        return JSONResponse({
            "seats": {key: {"inflight": seat["inflight"], "idle": round(time.monotonic() - seat["last"], 1)} for key, seat in broker.seats.items()},
            "queue": [[ticket, item["rank"]] for ticket, item in broker.seat_queue.items()],
            "waiters": dict(broker.seat_waiters),
            "reservations": len(reservations),
            "calls": len(broker.calls),
            "owner_waiting": getattr(broker, "owner_waiting", 0),
            "leases": leases,
            "cap": cap(),
            "log": log,
            "background_notes": len(getattr(broker, "background_notes", ())),
            "inference_reservations": reservations,
        })

    uvicorn.run(broker_app.app, host="127.0.0.1", port=args.port, log_level="warning", timeout_keep_alive=60, lifespan="on")


if __name__ == "__main__":
    main()
