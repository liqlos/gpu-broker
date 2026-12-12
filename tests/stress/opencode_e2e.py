import argparse
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from stress import Stack  # noqa: E402
from opencode_agent import agent_config  # noqa: E402
from reasoning import default_output_tokens  # noqa: E402

MODEL = "qwen4-35b-a3b-qengine"
os.environ.setdefault("FAKE_ENGINE_POOL", "1048576")
WINDOW = 199229
TASK = "You are a local coding subagent in an isolated Git worktree. Complete only the assigned task. Task: in notes.txt replace the word alpha by beta, run the check script ./check.sh, and report."


def tool(name, **args):
    return {"tool": name, "args": args}


BIG = int(os.environ.get("E2E_BIG", "180000"))


def with_tokens(step, tokens):
    return {**step, "pt": tokens}


SCENARIOS = {
    "plain": {
        "steps": [with_tokens(tool("shell", command="cat notes.txt", description="read"), 6000), with_tokens(tool("shell", command="sed -i s/alpha/beta/ notes.txt && ./check.sh", description="edit"), 7000), with_tokens({"text": "Replaced alpha by beta; check passed."}, 8000)],
        "expect_text": "check passed",
    },
    "compaction": {
        "steps": [with_tokens(tool("shell", command="cat notes.txt", description="read"), 20000), with_tokens(tool("shell", command="ls -la", description="list"), 120000), with_tokens(tool("shell", command="git status --short", description="status"), BIG), with_tokens(tool("shell", command="sed -i s/alpha/beta/ notes.txt && ./check.sh", description="edit"), 30000), with_tokens({"text": "Replaced alpha by beta after compaction; check passed."}, 31000)],
        "expect_text": "after compaction",
        "expect_summary": 1,
    },
    "overflow400": {
        "steps": [with_tokens(tool("shell", command="cat notes.txt", description="read"), 20000), with_tokens(tool("shell", command="ls -la", description="list"), 40000), with_tokens(tool("shell", command="git status --short", description="status"), 41000), with_tokens(tool("shell", command="sed -i s/alpha/beta/ notes.txt && ./check.sh", description="edit"), 30000), with_tokens({"text": "Replaced alpha by beta after overflow; check passed."}, 31000)],
        "count_after_requests": 2,
        "count_tokens": 197000,
        "clear_count_on_summary": True,
        "expect_text": "after overflow",
    },
    "zone_ok": {
        "steps": [with_tokens(tool("shell", command="cat notes.txt", description="read"), 20000), with_tokens(tool("shell", command="ls", description="list"), 100000), with_tokens(tool("shell", command="git status", description="s"), 170000), with_tokens(tool("shell", command="sed -i s/alpha/beta/ notes.txt && ./check.sh", description="edit"), 180000), with_tokens({"text": "Replaced alpha by beta zone ok; check passed."}, 181000), with_tokens({"text": "Replaced alpha by beta zone ok; check passed."}, 31000)],
        "auto_count": True,
        "expect_text": "zone ok",
        "expect_summary": 1,
    },
    "zone_fatal": {
        "steps": [with_tokens(tool("shell", command="cat notes.txt", description="read"), 20000), with_tokens(tool("shell", command="ls", description="list"), 100000), with_tokens(tool("shell", command="git status", description="s"), 172000), with_tokens(tool("shell", command="sed -i s/alpha/beta/ notes.txt && ./check.sh", description="edit"), int(os.environ.get("E2E_FATAL", "186000"))), with_tokens(tool("shell", command="sed -i s/alpha/beta/ notes.txt && ./check.sh", description="edit"), 30000), with_tokens({"text": "Replaced alpha by beta zone fatal; check passed."}, 31000)],
        "auto_count": True,
        "expect_text": "zone fatal",
        "expect_summary": 1,
    },
    "shape": {
        "steps": [with_tokens(tool("shell", command="cat notes.txt", description="read"), 20000), with_tokens(tool("shell", command="ls", description="list"), 40000), "SHAPE", with_tokens(tool("shell", command="sed -i s/alpha/beta/ notes.txt && ./check.sh", description="edit"), 30000), with_tokens({"text": "Replaced alpha by beta after overflow; check passed."}, 31000)],
        "direct": True,
        "expect_text": "after overflow",
        "expect_summary": 1,
    },
    "busy503": {
        "steps": [with_tokens(tool("shell", command="cat notes.txt", description="read"), 6000), {"http": 503, "retry_after": 90, "code": "engine_busy_protected"}, {"http": 503, "retry_after": 90, "code": "engine_busy_protected"}, with_tokens(tool("shell", command="sed -i s/alpha/beta/ notes.txt && ./check.sh", description="edit"), 7000), with_tokens({"text": "Replaced alpha by beta after busy; check passed."}, 8000)],
        "expect_text": "after busy",
    },
    "cut": {
        "steps": [with_tokens(tool("shell", command="cat notes.txt", description="read"), 6000), {"tool": "shell", "args": {"command": "sed -i s/alpha/beta/ notes.txt"}, "pt": 7000, "cut_after": 1}, with_tokens(tool("shell", command="sed -i s/alpha/beta/ notes.txt && ./check.sh", description="edit"), 7000), with_tokens({"text": "Replaced alpha by beta after cut; check passed."}, 8000)],
        "expect_text": "after cut",
    },
    "kill": {
        "steps": [with_tokens(tool("shell", command="cat notes.txt", description="read"), 6000), {"text": "never delivered", "hold": 600, "pt": 7000}],
        "kill_after_stuck": 20,
    },
    "longwait": {
        "steps": [with_tokens(tool("shell", command="cat notes.txt", description="read"), 6000), with_tokens(tool("shell", command="sed -i s/alpha/beta/ notes.txt && ./check.sh", description="edit"), 7000), with_tokens({"text": "Replaced alpha by beta after the long wait; check passed."}, 8000)],
        "hold_minutes": 35,
        "expect_text": "long wait",
    },
}


def make_repo(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "notes.txt").write_text("alpha line\nsecond line\n")
    (path / "check.sh").write_text("#!/bin/sh\ngrep -q beta notes.txt && echo CHECK_OK\n")
    (path / "check.sh").chmod(0o755)
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "init"]):
        subprocess.run(cmd, cwd=path, env=env, check=True, capture_output=True)


def opencode_env(workdir, config):
    home = workdir / "ochome"
    for name in ("config", "data", "state", "cache"):
        (home / name).mkdir(parents=True, exist_ok=True)
    cache_src = Path.home() / ".cache" / "opencode"
    if cache_src.is_dir() and not any((home / "cache").iterdir()):
        shutil.copytree(cache_src, home / "cache" / "opencode", symlinks=True, dirs_exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENCODE_")}
    env.update({"XDG_CONFIG_HOME": str(home / "config"), "XDG_DATA_HOME": str(home / "data"), "XDG_STATE_HOME": str(home / "state"), "XDG_CACHE_HOME": str(home / "cache"), "OPENCODE_DISABLE_CLAUDE_CODE": "1", "OPENCODE_CONFIG_CONTENT": json.dumps(config)})
    return env


async def renew(http, base, lease_id, stop):
    while not stop.is_set():
        try:
            await http.post(base + f"/v1/leases/{lease_id}/renew", json={"ttl_seconds": 600})
        except httpx.HTTPError:
            pass
        try:
            await asyncio.wait_for(stop.wait(), 60)
        except asyncio.TimeoutError:
            pass


async def holders(http, stack, seats, minutes):
    async def one(i):
        body = {"model": "local", "messages": [{"role": "user", "content": f"hold req:hold{i}"}], "max_tokens": 16, "stream": True, "x_tokens": 12, "x_delay": minutes * 60 / 12}
        try:
            async with http.stream("POST", stack.base + "/v1/chat/completions", json=body, headers={"x-session-id": f"holder{i}"}) as response:
                async for _ in response.aiter_raw():
                    pass
        except httpx.HTTPError:
            pass

    return [asyncio.ensure_future(one(i)) for i in range(seats)]


async def run_scenario(name, args):
    spec = SCENARIOS[name]
    workdir = Path(args.workdir) / name
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    overrides = {"conversation_seats": args.seats}
    stack = Stack(workdir, args.broker_port, args.engine_port, overrides, args.seats)
    stack.start()
    result = {"scenario": name, "findings": []}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10), trust_env=False) as http:
            response = await http.post(stack.base + "/v1/leases", json={"owner": "oc-e2e", "kind": "agent", "model_name": MODEL, "requested_agents": 1, "context_mode": "remaining", "ttl_seconds": 600})
            lease = response.json()
            lease_id = lease["lease_id"]
            window = min(WINDOW, int(lease.get("context_grant_tokens") or lease.get("context_length") or WINDOW))
            result["lease_window"] = window
            base_url = f"{stack.base}/v1/leases/{lease_id}"
            if spec.get("direct"):
                base_url = f"{stack.engine}/v1"
            config = agent_config(base_url, MODEL, window, default_output_tokens(16384, window), False, ())
            if args.owner:
                config["provider"]["local-broker"]["options"]["headers"] = {"x-broker-seat": "owner"}
            repo = workdir / "repo"
            make_repo(repo)
            steps = [json.loads(args.shape) | {"http": int(json.loads(args.shape).get("http", 400))} if s == "SHAPE" else s for s in spec["steps"]]
            script = {"steps": steps, "count_tokens": spec.get("count_tokens"), "count_after": spec.get("count_after_requests", 0), "auto_count": spec.get("auto_count", False), "clear_count_on_summary": spec.get("clear_count_on_summary", False)}
            await http.post(stack.engine + "/_test/script", json=script)
            stop = asyncio.Event()
            renewer = asyncio.ensure_future(renew(http, stack.base, lease_id, stop))
            held = []
            if spec.get("hold_minutes"):
                held = await holders(http, stack, args.seats, spec["hold_minutes"] if not args.hold_minutes else args.hold_minutes)
                await asyncio.sleep(5)
            out_path = workdir / "opencode.jsonl"
            executable = shutil.which("opencode") or str(Path.home() / ".opencode" / "bin" / "opencode")
            cmd = [executable, "run", "--standalone", "--format", "json", "--model", f"local-broker/{MODEL}", "--agent", "broker-worker", "--title", name, "--", TASK]
            t0 = time.monotonic()
            out = open(out_path, "w")
            proc = subprocess.Popen(cmd, cwd=repo, env=opencode_env(workdir, config), stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            killed = False
            deadline = t0 + (args.max_minutes * 60)
            while proc.poll() is None and time.monotonic() < deadline:
                await asyncio.sleep(1)
                if spec.get("kill_after_stuck") and not killed:
                    log = (await http.get(stack.engine + "/_test/reqlog")).json()["log"]
                    if len(log) >= 2 and time.monotonic() - t0 > spec["kill_after_stuck"]:
                        os.killpg(proc.pid, signal.SIGKILL)
                        killed = True
                        result["killed_at"] = round(time.monotonic() - t0, 1)
                        break
            if proc.poll() is None and not killed:
                os.killpg(proc.pid, signal.SIGKILL)
                result["findings"].append("opencode still running at the time limit")
            proc.wait()
            out.close()
            result["exit"] = proc.returncode
            result["seconds"] = round(time.monotonic() - t0, 1)
            if killed:
                await asyncio.sleep(args.settle)
            stop.set()
            await renewer
            reqlog = (await http.get(stack.engine + "/_test/reqlog")).json()
            state = (await http.get(stack.base + "/_test/state")).json()
            engine = (await http.get(stack.engine + "/_test/report")).json()
            for task in held:
                task.cancel()
            await http.delete(stack.base + f"/v1/leases/{lease_id}")
        result["reqlog"] = reqlog
        result["state"] = {key: state[key] for key in ("seats", "queue", "waiters", "calls", "leases", "reservations")}
        result["violations"] = state["log"]["violations"]
        result["engine_running"] = engine["running"]
        text = out_path.read_text(errors="replace")
        events = []
        for line in text.split("\n"):
            try:
                events.append(json.loads(line))
            except ValueError:
                if line.strip():
                    events.append({"raw": line[:300]})
        result["events"] = [(e.get("type"), (e.get("part") or {}).get("tool") or (e.get("part") or {}).get("text", "")[:80] or (e.get("error") or {}).get("name") or e.get("raw")) for e in events][:80]
        result["repo_ok"] = "beta" in (repo / "notes.txt").read_text()
        final_text = " ".join((e.get("part") or {}).get("text", "") for e in events if e.get("type") == "text")
        result["final_text"] = final_text[:200]
        if spec.get("expect_text") and spec["expect_text"] not in final_text:
            result["findings"].append("expected final text missing")
        if spec.get("expect_summary") and sum(1 for r in reqlog["log"] if r["summary"]) < spec["expect_summary"]:
            result["findings"].append("no compaction request seen")
        if state["calls"] or state["queue"]:
            result["findings"].append("broker leak: calls/queue not empty")
        if result["violations"]:
            result["findings"].append("broker invariants violated")
        if engine["running"]:
            result["findings"].append("engine still running a request")
    finally:
        stack.stop()
    Path(workdir / "result.json").write_text(json.dumps(result, indent=1, default=str))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=sorted(SCENARIOS))
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--broker-port", type=int, default=18700)
    parser.add_argument("--engine-port", type=int, default=18694)
    parser.add_argument("--seats", type=int, default=5)
    parser.add_argument("--max-minutes", type=float, default=15)
    parser.add_argument("--hold-minutes", type=float, default=0)
    parser.add_argument("--settle", type=float, default=15)
    parser.add_argument("--owner", action="store_true")
    parser.add_argument("--shape", default="{}")
    args = parser.parse_args()
    result = asyncio.run(run_scenario(args.scenario, args))
    print(json.dumps({k: v for k, v in result.items() if k not in ("state",)}, indent=1, default=str))
    return 1 if result["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
