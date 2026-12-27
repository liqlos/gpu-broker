import asyncio
import contextlib
import json
import logging
import os
from pathlib import Path
import socket
import struct
import uuid

from fastapi import HTTPException


log = logging.getLogger("uvicorn.error")


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if fields[0] == b"Z":
        return None
    return [Path("/proc/sys/kernel/random/boot_id").read_text().strip(), pid, int(fields[19])]


class PowerManager:
    def __init__(self, broker, actuator):
        self.broker = broker
        self.actuator = actuator
        self.session = None
        self.profile = "unknown"
        self.lock = asyncio.Lock()

    def exchange(self, command):
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.settimeout(10 if command == "game" else 3)
            client.connect(self.actuator)
            client.sendall(command.encode())
            if client.recv(64) != b"ok":
                raise OSError(f"hardware refused {command}")

    async def apply(self, command):
        try:
            await asyncio.to_thread(self.exchange, command)
        except OSError as exc:
            self.profile = "unknown"
            raise HTTPException(503, {"code": "gpu_power_unavailable", "reason": str(exc), "retryable": True}) from exc
        if command != "pulse":
            self.profile = command

    async def compute(self):
        if self.session or self.broker._active_runtime_maintenance():
            raise HTTPException(409, {"code": "gpu_profile_busy"})
        await self.apply("compute")

    async def enter_maintenance(self):
        await self.compute()
        self.profile = "maintenance"

    async def leave_maintenance(self):
        await self.apply("compute")

    def save(self):
        self.broker.db.execute("UPDATE photo_gpu_reservations SET runner=? WHERE id=? AND state='active'",
                               (json.dumps(self.session), self.session["id"]))

    async def begin(self, pid):
        token = identity(pid)
        if not token or self.session:
            raise HTTPException(409, "Game runner unavailable or already active")
        rid = uuid.uuid4().hex
        session = {"id": rid, "runner": token}
        await self.broker.reserve_photo_gpu_once("Game runner", reservation_id=rid, runner=json.dumps(session))
        self.session = session
        try:
            if identity(pid) != token:
                raise HTTPException(409, "Game runner exited")
            await self.apply("game")
        except BaseException:
            self.session["finished"] = True
            self.save()
            raise
        log.info("Game profile granted to runner %s", pid)

    async def accept(self, reader, writer):
        try:
            peer = writer.get_extra_info("socket")
            pid, uid, _ = struct.unpack("3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if uid != os.getuid():
                return
            async with self.lock:
                try:
                    await self.begin(pid)
                except HTTPException as exc:
                    detail = exc.detail
                    reason = detail.get("code") if isinstance(detail, dict) else detail
                    writer.write(f"GPU broker: {reason}".encode())
                else:
                    writer.write(b"ready")
            await writer.drain()
        finally:
            writer.close()

    async def reconcile(self):
        if self.session:
            session = self.session
            if session.get("finished") or identity(session["runner"][1]) != session["runner"]:
                await self.apply("compute")
                await self.broker.release_photo_gpu(session["id"], runner_exit=True)
                log.info("Game runner exited, compute profile restored")
            elif not session.get("tripped"):
                try:
                    await self.apply("pulse" if self.profile == "game" else "game")
                except HTTPException:
                    session["tripped"] = True
                    self.save()
                    raise
            elif self.profile != "compute":
                await self.apply("compute")
        elif self.broker._active_runtime_maintenance():
            self.profile = "maintenance"
        elif self.profile in ("maintenance", "unknown"):
            async with self.broker.lock:
                self.broker._expire_runtime_maintenance()
                await self.compute()

    async def monitor(self):
        while True:
            try:
                async with self.lock:
                    await self.reconcile()
            except HTTPException as exc:
                log.error("GPU profile reconciliation failed: %s", exc.detail)
            except Exception:
                log.exception("Failed to reconcile GPU profile, retrying")
            await asyncio.sleep(1)


def configured(broker):
    actuator = os.getenv("GPU_POWER_SOCKET")
    if not actuator:
        return None
    manager = PowerManager(broker, actuator)
    row = broker._active_full_photo_reservation()
    if row and row.get("runner"):
        manager.session = json.loads(row["runner"])
        if row["state"] == "starting":
            manager.session["finished"] = True
    return manager


@contextlib.asynccontextmanager
async def profiles(broker):
    manager = broker.power
    if not manager:
        yield
        return
    path = Path(os.environ["GPU_GAME_SOCKET"])
    path.unlink(missing_ok=True)
    async with await asyncio.start_unix_server(manager.accept, path=path):
        task = asyncio.create_task(manager.monitor())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if manager.session:
                with contextlib.suppress(HTTPException):
                    await manager.apply("compute")
