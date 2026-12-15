import asyncio
import hashlib
import json
import unittest
from unittest.mock import patch

from docker_runtime import DockerRuntime, DockerRuntimeError


class DockerRuntimeTests(unittest.TestCase):
    def test_command_invokes_docker_executable_directly(self):
        runtime = DockerRuntime("/usr/bin/docker")
        self.assertEqual(runtime.command("ps", "-a"), ["/usr/bin/docker", "ps", "-a"])

    def test_image_exists_distinguishes_missing_image_from_failure(self):
        runtime = DockerRuntime()

        async def present(*args, **kwargs):
            return "sha256:abc"

        async def absent(*args, **kwargs):
            return "Error response from daemon: No such image: runner:latest"

        async def broken(*args, **kwargs):
            return "Cannot connect to the Docker daemon"

        runtime.run = present
        self.assertTrue(asyncio.run(runtime.image_exists("runner:latest")))
        runtime.run = absent
        self.assertFalse(asyncio.run(runtime.image_exists("runner:latest")))
        runtime.run = broken
        with self.assertRaises(DockerRuntimeError):
            asyncio.run(runtime.image_exists("runner:latest"))

    def test_inspect_returns_none_for_absent_container(self):
        class Process:
            returncode = 1

            async def communicate(self):
                return b"[]\nerror: no such object: managed-model\n", None

        async def create_process(*args, **kwargs):
            return Process()

        runtime = DockerRuntime()
        with patch("docker_runtime.asyncio.create_subprocess_exec", create_process):
            self.assertIsNone(asyncio.run(runtime.inspect("managed-model")))

    def test_inspect_decodes_container_json(self):
        payload = '[{"Id":"id-1","State":{"Status":"running"}}]'

        class Process:
            returncode = 0

            async def communicate(self):
                return payload.encode(), None

        async def create_process(*args, **kwargs):
            return Process()

        runtime = DockerRuntime()
        with patch("docker_runtime.asyncio.create_subprocess_exec", create_process):
            inspected = asyncio.run(runtime.inspect("managed-model"))
        self.assertEqual(inspected["Id"], "id-1")
        self.assertEqual(inspected["State"]["Status"], "running")

    def test_start_mounts_named_volume_for_persistent_engine_cache(self):
        runtime = DockerRuntime()
        calls = []

        async def inspect(name):
            return {"Id": "container-id", "State": {"Status": "running"}} if name == "container-id" else None

        async def run(*args, **kwargs):
            calls.append(args)
            return "container-id"

        runtime.inspect = inspect
        runtime.run = run
        asyncio.run(runtime.start(
            "managed-model",
            "runner:latest",
            ("serve",),
            (8000, 8000),
            mounts=({"type": "volume", "source": "qwen-cache", "target": "/cache"},),
            gpu=False,
        ))
        self.assertIn("--mount", calls[0])
        self.assertIn("type=volume,source=qwen-cache,dst=/cache", calls[0])
        self.assertIn("io.codex.gpu-broker.spec-sha256", " ".join(map(str, calls[0])))

    def test_running_container_with_matching_spec_is_reused(self):
        runtime = DockerRuntime()
        calls = []
        current = None

        async def inspect(name):
            return current if name in ("managed-model", "container-id") else None

        async def run(*args, **kwargs):
            nonlocal current
            calls.append(args)
            if args[:2] == ("image", "inspect"):
                return "sha256:image-id"
            labels = {}
            for index, value in enumerate(args):
                if value == "--label":
                    key, label_value = args[index + 1].split("=", 1)
                    labels[key] = label_value
            current = {"Id": "container-id", "Image": "sha256:image-id", "State": {"Status": "running"}, "Config": {"Labels": labels}}
            return "container-id"

        runtime.inspect = inspect
        runtime.run = run
        requested = ("managed-model", "runner:latest", ("serve",), (8000, 8000))
        asyncio.run(runtime.start(*requested, environment={"MODE": "fast"}))
        reused = asyncio.run(runtime.start(*requested, environment={"MODE": "fast"}))
        self.assertEqual(reused["Id"], "container-id")
        self.assertEqual(len([call for call in calls if call[0] == "run"]), 1)

    def test_running_container_with_changed_environment_is_not_replaced(self):
        runtime = DockerRuntime()
        calls = []
        current = None

        async def inspect(name):
            return current if name in ("managed-model", "container-id") else None

        async def run(*args, **kwargs):
            nonlocal current
            calls.append(args)
            labels = {}
            for index, value in enumerate(args):
                if value == "--label":
                    key, label_value = args[index + 1].split("=", 1)
                    labels[key] = label_value
            current = {"Id": "container-id", "Image": "sha256:image-id", "State": {"Status": "running"}, "Config": {"Labels": labels}}
            return "container-id"

        runtime.inspect = inspect
        runtime.run = run
        requested = ("managed-model", "runner:latest", ("serve",), (8000, 8000))
        asyncio.run(runtime.start(*requested, environment={"MODE": "fast"}))
        with self.assertRaisesRegex(DockerRuntimeError, "different or unverified"):
            asyncio.run(runtime.start(*requested, environment={"MODE": "slow"}))
        self.assertEqual(len(calls), 1)
        self.assertEqual(current["State"]["Status"], "running")

    def test_gpu_device_selects_one_gpu_and_defaults_to_all(self):
        for device, expected in ((None, "all"), (1, "device=1"), ([0, 1], "\"device=0,1\"")):
            runtime = DockerRuntime()
            calls = []

            async def inspect(name):
                return {"State": {"Status": "running"}} if calls else None

            async def run(*args, **kwargs):
                calls.append(args)
                return "id"

            runtime.inspect = inspect
            runtime.run = run
            asyncio.run(runtime.start("managed-model", "runner:latest", ("serve",), (8000, 8000), gpu_device=device))
            start_call = next(item for item in calls if item[0] == "run")
            self.assertEqual(start_call[start_call.index("--gpus") + 1], expected)

    def test_running_container_with_changed_image_id_is_not_reused(self):
        runtime = DockerRuntime()

        async def inspect(name):
            return {"Image": "sha256:old", "State": {"Status": "running"}, "Config": {"Labels": {"io.codex.gpu-broker.spec-sha256": fingerprint}}}

        async def run(*args, **kwargs):
            return "sha256:new"

        runtime.inspect = inspect
        runtime.run = run
        specification = {"image": "runner:latest", "command": ["serve"], "port": [8000, 8000], "mounts": [], "environment": {}, "labels": {}, "gpu": True, "ipc_host": False}
        fingerprint = hashlib.sha256(json.dumps(specification, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with self.assertRaisesRegex(DockerRuntimeError, "different image ID"):
            asyncio.run(runtime.start("managed-model", "runner:latest", ("serve",), (8000, 8000)))


if __name__ == "__main__":
    unittest.main()
