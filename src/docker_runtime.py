import asyncio
import hashlib
import json

import children


class DockerRuntimeError(RuntimeError):
    def __init__(self, args, returncode, output):
        self.args_list = tuple(args)
        self.returncode = returncode
        self.output = output[-4000:]
        super().__init__(f"Docker command failed with exit {returncode}: {' '.join(args)}: {self.output}")


class DockerRuntime:
    def __init__(self, executable="/usr/bin/docker", timeout=30):
        self.executable = executable
        self.timeout = float(timeout)

    def command(self, *args):
        return [self.executable, *map(str, args)]

    async def run(self, *args, timeout=None, check=True):
        argv = self.command(*args)
        children.refuse_while_hanging(argv[0])
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            output, _ = await children.communicate(process, argv[0], timeout or self.timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"Docker command timed out: {' '.join(map(str, args))}")
        text = output.decode("utf-8", "replace").strip()
        if check and process.returncode:
            raise DockerRuntimeError(args, process.returncode, text)
        return text

    async def info(self):
        result = await self.run("info", "--format", "{{json .}}", timeout=15)
        return json.loads(result)

    async def image_exists(self, image):
        result = await self.run("image", "inspect", image, "--format", "{{.Id}}", check=False)
        text = result.strip()
        if text.startswith("sha256:"):
            return True
        if "no such image" in text.lower():
            return False
        raise DockerRuntimeError(("image", "inspect", image), 1, text)

    async def inspect(self, name):
        result = await self.run("inspect", name, check=False)
        if not result:
            return None
        if "no such object:" in result.lower() or "no such container:" in result.lower():
            return None
        try:
            value = json.loads(result)
        except json.JSONDecodeError as exc:
            raise DockerRuntimeError(("inspect", name), 1, result) from exc
        return value[0] if value else None

    async def containers_with_label(self, key, value):
        result = await self.run("ps", "-aq", "--filter", f"label={key}={value}")
        ids = result.splitlines()
        if not ids:
            return []
        inspected = await self.run("inspect", *ids)
        return json.loads(inspected)

    async def start(self, name, image, command, port, mounts=(), environment=None, labels=None, gpu=True, ipc_host=False, log_driver=None, ulimits=(), shm_size=None, stop_timeout=None, gpu_device=None, extra_ports=()):
        specification = {
            "image": image,
            "command": list(map(str, command)),
            "port": [int(port[0]), int(port[1])],
            **({"extra_ports": [[int(h), int(c)] for h, c in extra_ports]} if extra_ports else {}),
            "mounts": list(mounts),
            "environment": environment or {},
            "labels": labels or {},
            "gpu": bool(gpu),
            "ipc_host": bool(ipc_host),
        }
        if gpu_device is not None:
            specification["gpu_device"] = [int(item) for item in gpu_device] if isinstance(gpu_device, (list, tuple)) else int(gpu_device)
        if log_driver:
            specification["log_driver"] = str(log_driver)
        if ulimits:
            specification["ulimits"] = list(map(str, ulimits))
        if shm_size:
            specification["shm_size"] = str(shm_size)
        if stop_timeout:
            specification["stop_timeout"] = int(stop_timeout)
        fingerprint = hashlib.sha256(json.dumps(specification, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        fingerprint_label = "io.codex.gpu-broker.spec-sha256"
        current = await self.inspect(name)
        if current:
            state = (current.get("State") or {}).get("Status")
            if state == "running":
                actual_fingerprint = ((current.get("Config") or {}).get("Labels") or {}).get(fingerprint_label)
                if actual_fingerprint != fingerprint:
                    raise DockerRuntimeError(("start", name), 1, f"Running container {name} has a different or unverified image, environment, command, or runtime configuration. Stop it through the broker and recreate it before applying this profile; current container was left running.")
                image_id = (await self.run("image", "inspect", image, "--format", "{{.Id}}", check=False)).strip()
                if not image_id or current.get("Image") != image_id:
                    raise DockerRuntimeError(("start", name), 1, f"Running container {name} uses a different image ID than {image}. Stop it through the broker and recreate it before applying this profile; current container was left running.")
                return current
            await self.run("rm", "--force", name)
        args = ["run", "--detach", "--name", name, "--restart", "no", "--init"]
        if log_driver:
            args.extend(("--log-driver", str(log_driver)))
        if gpu:
            if gpu_device is None:
                args.extend(("--gpus", "all"))
            elif isinstance(gpu_device, (list, tuple)):
                args.extend(("--gpus", '"device=' + ",".join(str(int(item)) for item in gpu_device) + '"'))
            else:
                args.extend(("--gpus", f"device={int(gpu_device)}"))
        if ipc_host:
            args.extend(("--ipc", "host"))
        for item in ulimits:
            args.extend(("--ulimit", str(item)))
        if shm_size:
            args.extend(("--shm-size", str(shm_size)))
        if stop_timeout:
            args.extend(("--stop-timeout", str(int(stop_timeout))))
        args.extend(("--publish", f"127.0.0.1:{int(port[0])}:{int(port[1])}"))
        for host, inner in extra_ports:
            args.extend(("--publish", f"127.0.0.1:{int(host)}:{int(inner)}"))
        for item in mounts:
            mount_type = item.get("type", "bind")
            if mount_type not in ("bind", "volume"):
                raise ValueError(f"Unsupported Docker mount type: {mount_type}")
            source_key = "source" if mount_type == "volume" else "src"
            specification = f"type={mount_type},{source_key}={item['source']},dst={item['target']}"
            if item.get("read_only"):
                specification += ",readonly"
            args.extend(("--mount", specification))
        for key, value in (environment or {}).items():
            args.extend(("--env", f"{key}={value}"))
        for key, value in {**(labels or {}), fingerprint_label: fingerprint}.items():
            args.extend(("--label", f"{key}={value}"))
        args.extend((image, *map(str, command)))
        container_id = await self.run(*args, timeout=120)
        current = await self.inspect(container_id)
        if not current:
            raise DockerRuntimeError(tuple(args), 1, "Container was not inspectable after docker run")
        return current

    async def start_spec(self, model_name, specification, managed_label):
        labels = {managed_label: "true", f"{managed_label}.model": model_name}
        return await self.start(
            specification["container_name"],
            specification["image"],
            specification["command"],
            (specification["host_port"], specification["container_port"]),
            mounts=specification.get("mounts", ()),
            environment=specification.get("environment"),
            labels=labels,
            gpu=specification.get("gpu", True),
            gpu_device=specification.get("gpu_device"),
            ipc_host=specification.get("ipc_host", False),
            log_driver=specification.get("log_driver"),
            ulimits=specification.get("ulimits") or (),
            shm_size=specification.get("shm_size"),
            stop_timeout=specification.get("stop_timeout"),
            extra_ports=tuple(tuple(x) for x in specification.get("extra_ports") or ()),
        )

    async def stop_and_remove(self, name, timeout=30):
        current = await self.inspect(name)
        if not current:
            return {"container": name, "state": "absent"}
        state = (current.get("State") or {}).get("Status")
        if state == "running":
            await self.run("stop", "--time", int(timeout), name, timeout=timeout + 15)
        await self.run("rm", name)
        if await self.inspect(name):
            raise DockerRuntimeError(("rm", name), 1, "Container still exists after removal")
        return {"container": name, "state": "removed"}

    async def logs(self, name, tail=1000):
        return await self.run("logs", "--tail", int(tail), name, check=False)
