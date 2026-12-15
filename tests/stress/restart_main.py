import argparse
import asyncio
import contextlib
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--engine-port", type=int, required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--source-db", required=True)
    args = parser.parse_args()
    workdir = Path(args.workdir)
    state = workdir / "state"
    state.mkdir(parents=True, exist_ok=True)
    config = workdir / "config"
    if config.exists():
        shutil.rmtree(config)
    shutil.copytree(ROOT / "config", config)
    text = (config / "broker.toml").read_text()
    (config / "broker.toml").write_text(text.replace('state_dir = "var"', f'state_dir = "{state}"'))
    source = sqlite3.connect(f"file:{args.source_db}?mode=ro", uri=True)
    target = sqlite3.connect(state / "broker.sqlite3")
    source.backup(target)
    target.close()
    source.close()
    os.environ["GPU_BROKER_CONFIG"] = str(config)
    os.environ["GPU_BROKER_DB"] = str(state / "broker.sqlite3")
    sys.path.insert(0, str(ROOT / "src"))
    import httpx
    import uvicorn
    import app as broker_app
    import agent_units

    broker = broker_app.broker
    models = broker.config["container_runtime"]["models"]
    name = next(iter(models))
    models[name]["host_port"] = args.engine_port
    models[name].pop("stats_url", None)
    broker.config["agent_unit_root"] = str(workdir / "units")
    broker.config["agent_config_home"] = str(workdir / "config-home")
    broker.config["agent_worktree_root"] = str(workdir / "worktrees")

    class FakeUnit:
        def __init__(self, agent_id):
            self.pid = 1
            self.unit = f"fake-{agent_id}"

        def exit_code(self):
            return None

        async def active(self):
            return True

        async def poll(self):
            return None

        async def stop(self, *a, **k):
            return None

        def __getattr__(self, item):
            async def noop(*a, **k):
                return None
            return noop

    attached = []
    agent_units.attach_unit = lambda agent_id, root: attached.append(agent_id) or FakeUnit(agent_id)
    broker.stop_orphan_agent_process = lambda pid, agent_id: False
    real_run = broker_app.subprocess.run

    def guarded_run(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and any(x in cmd for x in ("worktree", "branch")):
            return real_run(["true"], *a, **k)
        return real_run(cmd, *a, **k)

    broker_app.subprocess.run = guarded_run

    async def fake_inspect(container_name):
        return {"Id": "fake-engine-1", "State": {"Status": "running"}}

    async def noop(*a, **k):
        return None

    async def observe_external():
        return {"available": True, "external_memory_bytes": 0}

    async def idle():
        while True:
            await asyncio.sleep(3600)

    broker.docker.inspect = fake_inspect
    broker.docker.stop_and_remove = noop
    broker.docker.start_spec = noop
    broker.docker.run = noop
    broker.docker.info = noop
    broker.observe_external = observe_external
    broker.ensure_recent_pressure = noop
    broker.evict_other_models = noop
    broker.monitor_metrics = idle
    broker_app.job_queue.start = noop
    broker_app.job_queue.close = noop

    @broker_app.app.get("/_test/restart")
    async def restart_state():
        rows = broker.db.execute("SELECT state,COUNT(*) AS n FROM agent_jobs GROUP BY state").fetchall()
        leases = broker.db.execute("SELECT state,COUNT(*) AS n FROM leases GROUP BY state").fetchall()
        events = broker.db.execute("SELECT COUNT(*) FROM events WHERE kind IN ('adopted','interrupted','orphan_process_stopped')").fetchone()[0] if False else None
        return {"jobs": {r["state"]: r["n"] for r in rows}, "leases": {r["state"]: r["n"] for r in leases}, "attached": len(attached), "agent_tasks": {k: (t.done(), repr(t.exception()) if t.done() and not t.cancelled() and t.exception() else None) for k, t in broker.agent_tasks.items()}, "model_state": broker.model_state, "model_ready": broker.model_ready, "docker_available": broker.docker_available, "runtime_error": broker.runtime_error, "seats": len(broker.seats)}

    uvicorn.run(broker_app.app, host="127.0.0.1", port=args.port, log_level="info", lifespan="on")


if __name__ == "__main__":
    main()
