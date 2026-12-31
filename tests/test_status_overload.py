import asyncio
import contextlib
import json
import os
import stat
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import uvicorn

import app as broker_module
import children
import test_broker_direct_runtime as base
from docker_runtime import DockerRuntime

MODELS = 6
RUNNING = json.dumps([{"Id": "c1", "State": {"Status": "running"}}])


def script(path, body):
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class SlowMachine:
    def __init__(self, directory, delay):
        self.directory = Path(directory)
        self.calls = self.directory / "calls"
        self.calls.write_text("")
        self.docker = script(self.directory / "docker", f"echo docker >> {self.calls}\nsleep {delay}\nif [ \"$1\" = image ]; then echo sha256:x; elif [ \"$1\" = inspect ]; then echo '{RUNNING}'; fi\n")
        script(self.directory / "nvidia-smi", f"echo smi >> {self.calls}\nsleep {delay}\ncase \"$*\" in *query-gpu*) echo 'RTX 3090, 24576, 1024';; esac\n")

    def spawned(self):
        return len(self.calls.read_text().splitlines())


class StatusOverloadTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self, machine):
        broker = base.DirectRuntimeTests().make_broker()
        for name in ("status", "model", "observe_external", "evaluate_external_pressure"):
            broker.__dict__.pop(name, None)
        broker.config["gpu_indices"] = [0]
        broker.gpu_indices = [0]
        broker.gpu_selector = "0"
        names = [f"model-{index}" for index in range(MODELS)]
        broker.config["codex_model_names"] = names
        broker.config["managed_models"] = names
        broker.config["container_runtime"] = {"managed_label": "managed", "executable": str(machine.docker), "models": {name: {"backend": "openai", "container_name": name, "image": f"image-{name}", "host_port": 9, "max_context_tokens": 2048, "max_concurrency": 4, "mounts": []} for name in names}}
        broker.docker = DockerRuntime(str(machine.docker), 30)
        broker.model_cache = {}
        broker.model_cache_ttl_seconds = 10.0
        broker.ready_container_id = "c1"
        broker.active_model = names[0]
        broker.power = None
        broker.external_snapshot = {"available": False, "external_memory_bytes": None}
        return broker

    @contextlib.asynccontextmanager
    async def serve(self, delay):
        with tempfile.TemporaryDirectory() as directory:
            machine = SlowMachine(directory, delay)
            broker = self.make_broker(machine)
            with patch.object(broker_module, "broker", broker), patch.dict(os.environ, {"PATH": f"{directory}:{os.environ['PATH']}"}):
                server = uvicorn.Server(uvicorn.Config(broker_module.app, host="127.0.0.1", port=0, log_level="error", lifespan="off", timeout_graceful_shutdown=1))
                task = asyncio.create_task(server.serve())
                while not server.started:
                    await asyncio.sleep(0.01)
                self.port = server.servers[0].sockets[0].getsockname()[1]
                self.server = server
                try:
                    yield broker, machine
                finally:
                    server.should_exit = True
                    await task
                    background = [item for item in asyncio.all_tasks() if item is not asyncio.current_task()]
                    for item in background:
                        item.cancel()
                    await asyncio.gather(*background, return_exceptions=True)

    async def get(self, path, timeout):
        started = time.monotonic()
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        try:
            writer.write(f"GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".encode())
            raw = await asyncio.wait_for(reader.read(), timeout)
        except asyncio.TimeoutError:
            return None, None, time.monotonic() - started
        finally:
            writer.close()
        head, _, body = raw.partition(b"\r\n\r\n")
        return int(head.split()[1]), body, time.monotonic() - started

    async def flood(self, delay, clients=120, patience=0.5):
        async with self.serve(delay) as (broker, machine):
            asks = [asyncio.create_task(self.get("/v1/status", patience)) for _ in range(clients)]
            await asyncio.sleep(0.2)
            health = [await self.get("/healthz", 10) for _ in range(5)]
            models = await self.get("/v1/models", 10)
            answers = await asyncio.gather(*asks)
            await asyncio.sleep(0.3)
            return {"answered": sum(code == 200 for code, _, _ in answers), "slowest_status": max(item[2] for item in answers), "slowest_health": max(item[2] for item in health), "models": models[0], "left": len(self.server.server_state.tasks), "spawned": machine.spawned()}

    async def test_many_impatient_status_clients_with_slow_docker(self):
        seen = await self.flood(1.5)
        self.assertEqual(seen["answered"], 120, seen)
        self.assertEqual(seen["left"], 0, seen)
        self.assertLess(seen["spawned"], 3 * MODELS, seen)
        self.assertLess(seen["slowest_health"], 1, seen)
        self.assertEqual(seen["models"], 200)


    async def test_everything_answers_while_docker_and_nvidia_smi_hang(self):
        async with self.serve(60) as (broker, machine):
            broker.model_cache = {name: (0.0, {"Id": "c1", "State": {"Status": "running"}} if name == "model-0" else None) for name in broker.configured_models()}

            def engine(request):
                if request.url.path == "/tokenize":
                    return httpx.Response(200, json={"count": 5})
                return httpx.Response(200, json={"choices": [{"message": {"content": "pong"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}})

            broker.client = httpx.AsyncClient(transport=httpx.MockTransport(engine))
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}", timeout=3) as client:
                answers = await asyncio.gather(*(client.get(path) for path in ("/v1/status", "/healthz", "/v1/models") * 20))
                self.assertEqual({answer.status_code for answer in answers}, {200})
                self.assertTrue(answers[0].json()["display"]["loaded"])
                chat = await client.post("/v1/chat/completions", json={"model": "model-0", "max_tokens": 8, "messages": [{"role": "user", "content": "ping"}]})
            self.assertEqual(chat.status_code, 200, chat.text)
            self.assertEqual(chat.json()["choices"][0]["message"]["content"], "pong")
            self.assertLess(machine.spawned(), 3 * MODELS)
            await broker.client.aclose()

    async def test_reservations_and_work_in_status_are_never_cached(self):
        async with self.serve(0.01) as (broker, machine):
            broker._ensure_card_schema()
            before = json.loads((await self.get("/v1/status", 3))[1])
            now = time.time()
            broker.db.execute("INSERT INTO photo_gpu_reservations(id,owner,expires,state,created,updated,gpus) VALUES('r','Game runner',?,'active',?,?,'[0]')", (now + 60, now, now))
            broker.inference_reservations["x"] = {"lease_id": "l", "choices": 1, "reserved_tokens": 7}
            after = json.loads((await self.get("/v1/status", 3))[1])
            self.assertEqual(before["admission"]["gpu_reservations"], [])
            self.assertEqual([item["owner"] for item in after["admission"]["gpu_reservations"]], ["Game runner"])
            self.assertEqual(after["inference"]["active_requests"], 1)

    async def test_facts_arrive_in_the_background_with_their_age(self):
        async with self.serve(0.01) as (broker, machine):
            first = json.loads((await self.get("/v1/status", 3))[1])
            self.assertIsNone(first["artifacts"]["model-0"]["image_present"])
            self.assertIsNone(first["models"][0]["observed_age_seconds"])
            await broker.shared.settle()
            second = json.loads((await self.get("/v1/status", 3))[1])
            self.assertTrue(second["artifacts"]["model-0"]["ready"])
            self.assertEqual(second["models"][0]["ready_replicas"], 1)
            self.assertGreaterEqual(second["models"][0]["observed_age_seconds"], 0)
            self.assertEqual(second["capacity_estimate"][0]["driver_used_bytes"], 1024 * 1024 ** 2)
            spawned = machine.spawned()
            for _ in range(20):
                await self.get("/v1/status", 3)
            await broker.shared.settle()
            self.assertLessEqual(machine.spawned() - spawned, 3)

    async def test_an_abandoned_long_poll_ends_with_its_client(self):
        async with self.serve(0.01) as (broker, machine):
            started, ended = asyncio.Event(), asyncio.Event()

            async def poll(*_):
                started.set()
                try:
                    await asyncio.sleep(30)
                finally:
                    ended.set()

            broker.wait_events = poll
            self.assertIsNone((await self.get("/v1/events", 0.3))[0])
            self.assertTrue(started.is_set())
            await asyncio.wait_for(ended.wait(), 2)

    async def test_an_abandoned_chat_stops_waiting_for_a_seat(self):
        async with self.serve(0.01) as (broker, machine):
            attempts = []

            async def acquire(spec):
                attempts.append(time.monotonic())
                raise broker_module.HTTPException(409, {"code": "x", "limiting_factor": "agent_queue", "retryable": True})

            broker.acquire = acquire
            for stream in (False, True):
                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{self.port}", timeout=0.4) as client:
                    with self.assertRaises(httpx.TimeoutException):
                        await client.post("/v1/chat/completions", json={"model": "model-0", "stream": stream, "messages": [{"role": "user", "content": "ping"}]})
                self.assertTrue(attempts)
                await asyncio.sleep(2.2)
                broker.revise_budget()
                await asyncio.sleep(0.2)
                count = len(attempts)
                broker.revise_budget()
                await asyncio.sleep(0.2)
                self.assertEqual(len(attempts), count, stream)
                self.assertEqual(len(self.server.server_state.tasks), 0)


class BackgroundFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_failing_cleanup_is_shown_and_not_repeated_every_sample(self):
        broker = base.DirectRuntimeTests().make_broker()
        broker.config["metrics_interval_seconds"] = 0.01
        broker.sample_engine_snapshot = AsyncMock()
        broker.sample_metrics_once = AsyncMock()
        broker.metrics = SimpleNamespace(rollup=Mock(side_effect=ValueError("damaged")))
        with patch.object(broker_module, "broker", broker):
            task = asyncio.create_task(broker.monitor_metrics())
            while broker.sample_metrics_once.await_count < 5:
                await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.assertEqual((await broker_module.health())["problems"], ["metrics_rollup"])
        self.assertEqual(broker.metrics.rollup.call_count, 1)
        self.assertIn("damaged", broker.background_failures["metrics_rollup"]["error"])
        with broker.background("metrics_rollup"):
            pass
        self.assertEqual(broker.background_failures, {})


class ContainerReadTests(unittest.IsolatedAsyncioTestCase):
    def make_broker(self, inspect):
        broker = base.DirectRuntimeTests().make_broker()
        del broker.model
        broker.config["container_runtime"] = {"models": {"m": {"backend": "openai", "container_name": "m", "max_context_tokens": 2048, "max_concurrency": 4}}}
        broker.model_cache = {}
        broker.ready_container_id = "old"
        broker.docker = AsyncMock()
        broker.docker.inspect = inspect
        return broker

    async def test_concurrent_callers_share_one_inspect(self):
        async def inspect(name):
            calls.append(name)
            await asyncio.sleep(0.05)
            return {"Id": "old", "State": {"Status": "running"}}

        calls = []
        broker = self.make_broker(inspect)
        models = await asyncio.gather(*(broker.model("m") for _ in range(50)))
        self.assertEqual(calls, ["m"])
        self.assertTrue(all(model["ready_replicas"] for model in models))

    async def test_an_inspect_from_before_a_change_cannot_restore_the_old_state(self):
        gate = asyncio.Event()
        answers = [{"Id": "old", "State": {"Status": "running"}}, None]

        async def inspect(name):
            answer = answers.pop(0)
            if answer:
                await gate.wait()
            return answer

        broker = self.make_broker(inspect)
        early = asyncio.create_task(broker.model("m"))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        broker.forget_containers("m")
        self.assertEqual((await broker.model("m"))["replicas"], 0)
        gate.set()
        await early
        self.assertIsNone(broker.model_cache["m"][1])
        self.assertEqual((await broker.model("m"))["replicas"], 0)

    async def test_a_failed_inspect_keeps_a_serving_model_serving(self):
        async def inspect(name):
            raise TimeoutError("docker is slow")

        broker = self.make_broker(inspect)
        broker.model_cache = {"m": (0.0, {"Id": "old", "State": {"Status": "running"}})}
        self.assertEqual((await broker.usable_model("m"))["ready_replicas"], 1)
        await broker.shared.settle()
        self.assertEqual((await broker.usable_model("m"))["ready_replicas"], 1)
        with self.assertRaises(TimeoutError):
            await broker.model("m")
        broker.model_ready = False
        with self.assertRaises(TimeoutError):
            await broker.usable_model("m")


class ChildrenTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        children.hanging.clear()
        self.addCleanup(children.hanging.clear)

    async def test_a_cancelled_docker_call_kills_its_process(self):
        with tempfile.TemporaryDirectory() as directory:
            pid = Path(directory) / "pid"
            docker = script(Path(directory) / "docker", f"echo $$ > {pid}\nexec sleep 60\n")
            task = asyncio.create_task(DockerRuntime(str(docker), 30).run("info"))
            while not pid.exists() or not pid.read_text().strip():
                await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self.assertFalse(Path(f"/proc/{pid.read_text().strip()}").exists())

    async def test_a_child_that_cannot_be_killed_is_not_waited_for_or_repeated(self):
        class Unkillable:
            returncode = None

            async def communicate(self):
                await asyncio.sleep(60)

            async def wait(self):
                await asyncio.sleep(60)

            def kill(self):
                pass

        child = Unkillable()
        with patch.object(children, "REAP_SECONDS", 0.05):
            with self.assertRaises(TimeoutError):
                await asyncio.wait_for(children.communicate(child, "nvidia-smi", 0.05), 2)
        with self.assertRaises(TimeoutError):
            children.refuse_while_hanging("nvidia-smi")
        with self.assertRaises(TimeoutError):
            children.run(["nvidia-smi"], 1)
        child.returncode = -9
        children.refuse_while_hanging("nvidia-smi")

    def test_a_slow_command_ends_at_its_limit(self):
        started = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            children.run(["sleep", "30"], 0.1)
        self.assertLess(time.monotonic() - started, 5)


class GitOffLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_polling_an_agent_does_not_stop_the_loop_and_shares_one_diff(self):
        broker = base.DirectRuntimeTests().make_broker()
        with tempfile.TemporaryDirectory() as directory:
            broker.db.execute("INSERT INTO agent_jobs(id,owner,state,created,updated,worktree_path) VALUES('a','Codex','running',1,1,?)", (directory,))
            calls = []

            def slow(*args, **options):
                calls.append(args)
                time.sleep(0.4)
                return subprocess.CompletedProcess(args, 0, " f | 1 +", "")

            with patch.object(broker_module.subprocess, "run", slow):
                polls = [asyncio.create_task(broker.poll_agent("a")) for _ in range(10)]
                worst, last = 0.0, time.monotonic()
                while not all(poll.done() for poll in polls):
                    await asyncio.sleep(0.01)
                    worst, last = max(worst, time.monotonic() - last), time.monotonic()
            self.assertEqual(len(calls), 1)
            self.assertEqual({poll.result()["diff"] for poll in polls}, {" f | 1 +"})
            self.assertLess(worst, 0.3)


if __name__ == "__main__":
    unittest.main()
