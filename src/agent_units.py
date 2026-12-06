import asyncio
import os
import re
import shlex
from pathlib import Path

from gpu_queue import run_command, user_bus_env

VALID_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
PASSTHROUGH_ENV = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME")


def unit_name(agent_id):
    return f"gpu-agent-{agent_id}"


def agent_directory(root, agent_id):
    return Path(root) / agent_id


class UnitProcess:
    def __init__(self, unit, directory, pid=None, poll_seconds=1.0):
        self.unit = unit
        self.directory = Path(directory)
        self.pid = pid
        self.poll_seconds = poll_seconds
        self.env = user_bus_env()
        self._code = None

    async def active(self):
        code, stdout, _ = await run_command(["systemctl", "--user", "show", self.unit, "-p", "LoadState", "-p", "ActiveState"], timeout=15, env=self.env)
        if code != 0:
            return True
        values = dict(line.split("=", 1) for line in stdout.splitlines() if "=" in line)
        if values.get("LoadState") == "not-found" or values.get("ActiveState") in ("inactive", "failed"):
            return False
        return True

    def exit_code(self):
        try:
            return int((self.directory / "exit").read_text().strip())
        except (OSError, ValueError):
            return None

    @property
    def returncode(self):
        return self._code

    async def poll(self):
        code = self.exit_code()
        if code is None and not await self.active():
            code = self.exit_code()
            if code is None:
                code = 143
        if code is not None:
            self._code = code
        return self._code

    async def wait(self):
        while await self.poll() is None:
            await asyncio.sleep(self.poll_seconds)
        return self._code

    async def terminate(self):
        await run_command(["systemctl", "--user", "stop", "--no-block", self.unit], timeout=15, env=self.env)
        try:
            await asyncio.wait_for(self.wait(), timeout=20)
        except asyncio.TimeoutError:
            await run_command(["systemctl", "--user", "kill", "--signal=SIGKILL", self.unit], timeout=15, env=self.env)

    def output(self):
        parts = []
        for name in ("out", "err"):
            try:
                parts.append((self.directory / name).read_text(encoding="utf-8", errors="replace"))
            except OSError:
                parts.append("")
        return parts[0], parts[1]


async def launch_unit(agent_id, root, args, cwd, env, max_seconds):
    directory = agent_directory(root, agent_id)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("exit", "exit.tmp", "out", "err"):
        (directory / name).unlink(missing_ok=True)
    env_file = directory / "env.sh"
    env_file.touch(mode=0o600)
    env_file.chmod(0o600)
    env_file.write_text("".join(f"export {key}={shlex.quote(str(value))}\n" for key, value in env.items() if VALID_NAME.fullmatch(key)), encoding="utf-8")
    runner = directory / "run.sh"
    runner.write_text(
        "#!/bin/bash\n"
        + f"source {shlex.quote(str(env_file))}\n"
        + " ".join(shlex.quote(str(value)) for value in args)
        + "\ncode=$?\n"
        f"echo \"$code\" > {shlex.quote(str(directory / 'exit.tmp'))} && mv {shlex.quote(str(directory / 'exit.tmp'))} {shlex.quote(str(directory / 'exit'))}\n"
        "exit \"$code\"\n",
        encoding="utf-8",
    )
    runner.chmod(0o755)
    unit = unit_name(agent_id)
    command = ["systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}",
               f"--property=WorkingDirectory={cwd}", f"--property=RuntimeMaxSec={int(max_seconds)}",
               "--property=TimeoutStopSec=10", "--property=KillMode=control-group",
               f"--property=StandardOutput=append:{directory / 'out'}", f"--property=StandardError=append:{directory / 'err'}"]
    command += ["--", "/bin/bash", str(runner)]
    code, stdout, stderr = await run_command(command, timeout=30, env=user_bus_env())
    if code != 0:
        raise RuntimeError((stderr or stdout or f"systemd-run exited {code}").strip()[:500])
    process = UnitProcess(unit, directory)
    code, stdout, _ = await run_command(["systemctl", "--user", "show", unit, "-p", "MainPID", "--value"], timeout=15, env=process.env)
    if code == 0 and stdout.strip().isdigit():
        process.pid = int(stdout.strip())
    return process


def attach_unit(agent_id, root):
    return UnitProcess(unit_name(agent_id), agent_directory(root, agent_id))
