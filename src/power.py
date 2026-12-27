import asyncio
import contextlib
import json
from functools import partial
import logging
import os
from pathlib import Path
import socket
import struct
import time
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
    def __init__(self, broker):
        self.broker = broker
        self.settings = broker.config.get("power", {})
        self.profiles = self.settings.get("profiles", {})
        self.default = self.settings.get("default_profile")
        cards = self.settings.get("gpus", "all")
        self.cards = broker.normalize_reservation_gpus(None if cards == "all" else cards)
        self.session = None
        self.profile = None
        self.lock = asyncio.Lock()

    def exchange(self, command):
        spec = self.profiles.get(command, self.settings)
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.settimeout(spec["apply_timeout_seconds"])
            client.connect(self.settings["socket"])
            client.sendall(command.encode())
            return client.recv(64) == b"ok"

    async def apply(self, command, *, warm=False):
        if not self.settings:
            return
        try:
            verify = self.settings.get("verify")
            if warm and verify and await asyncio.to_thread(self.exchange, verify):
                return
            if not await asyncio.to_thread(self.exchange, command):
                raise OSError(f"hardware refused {command}")
        except OSError as exc:
            self.profile = None
            raise HTTPException(503, {"code": "gpu_power_unavailable", "reason": str(exc), "retryable": True}) from exc
        if command != self.settings.get("heartbeat"):
            self.profile = command

    async def restore(self, *, warm=False):
        await self.apply(self.default, warm=warm)

    async def prepare(self, cards, *, warm=False):
        if not self.settings or not set(self.cards).intersection(cards):
            return
        if self.session or self.broker._active_runtime_maintenance():
            raise HTTPException(409, {"code": "gpu_profile_busy"})
        await self.restore(warm=warm)

    def save(self):
        self.broker.db.execute("UPDATE photo_gpu_reservations SET runner=? WHERE id=? AND state='active'",
                               (json.dumps(self.session), self.session["id"]))

    async def begin(self, pid, name):
        token = identity(pid)
        if not token or self.session:
            raise HTTPException(409, "Runner unavailable or already active")
        rid = uuid.uuid4().hex
        session = {"id": rid, "runner": token, "profile": name}
        await self.broker.reserve_photo_gpu_once(self.profiles[name]["owner"], reservation_id=rid,
                                                  runner=json.dumps(session), gpus=self.cards)
        self.session = session
        try:
            if identity(pid) != token:
                raise HTTPException(409, "Runner exited")
            await self.apply(name)
        except BaseException:
            self.session["finished"] = True
            self.save()
            raise
        log.info("Granted profile %s to runner %s", name, pid)

    async def accept(self, name, reader, writer):
        try:
            peer = writer.get_extra_info("socket")
            pid, uid, _ = struct.unpack("3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if uid != os.getuid():
                return
            async with self.lock:
                try:
                    await self.begin(pid, name)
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
        session = self.session
        if session:
            name = session.get("profile")
            if session.get("finished") or identity(session["runner"][1]) != session["runner"]:
                await self.restore(warm=self.profile == self.default)
                await self.broker.release_photo_gpu(session["id"], runner_exit=True)
                self.session = None
                log.info("Runner exited, released profile %s", name)
            elif session.get("tripped") or name not in self.profiles:
                if self.profile != self.default:
                    await self.restore()
            else:
                try:
                    await self.apply(self.settings["heartbeat"])
                    self.profile = name
                except HTTPException:
                    session["tripped"] = True
                    self.save()
                    raise
            return
        maintenance = self.broker._active_runtime_maintenance()
        if maintenance:
            if maintenance["expires"] <= time.time():
                await self.broker.release_runtime_maintenance(maintenance["id"], expired=True)
        elif self.profile != self.default:
            async with self.broker.lock:
                await self.prepare(self.cards)

    async def monitor(self):
        while True:
            try:
                async with self.lock:
                    await self.reconcile()
            except HTTPException as exc:
                log.error("GPU profile reconciliation failed: %s", exc.detail)
            except Exception:
                log.exception("Failed to reconcile GPU profile, retrying")
            await asyncio.sleep(self.settings.get("heartbeat_seconds", 1))


def configured(broker):
    row = next((r for r in broker._active_photo_reservations() if r.get("runner")), None)
    if not row and not broker.config.get("power"):
        return None
    manager = PowerManager(broker)
    if row:
        manager.session = json.loads(row["runner"])
        if row["state"] == "starting":
            manager.session["finished"] = True
        if row["gpus"] != manager.cards:
            manager.session["tripped"] = True
    return manager


@contextlib.asynccontextmanager
async def profiles(broker):
    manager = broker.power
    if not manager:
        yield
        return
    async with contextlib.AsyncExitStack() as stack:
        for name, spec in manager.profiles.items():
            path = Path(spec["socket"])
            if path.is_socket():
                path.unlink()
            server = await asyncio.start_unix_server(partial(manager.accept, name), path=path)
            await stack.enter_async_context(server)
        task = asyncio.create_task(manager.monitor())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if manager.session:
                with contextlib.suppress(HTTPException):
                    await manager.restore()
