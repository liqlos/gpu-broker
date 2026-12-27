import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi import HTTPException

import power
import test_gpu_reservations as cards
import test_runtime_maintenance as maintenance
import test_scoped_budget as scoped


class ProfileTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.factory = cards.CardReservationTests()
        self.broker = self.factory.make_broker()
        self.manager = power.PowerManager(self.broker, "mock")
        self.broker.power = self.manager
        self.manager.exchange = Mock()

    async def test_starting_game_cannot_be_split_or_released_during_unload(self):
        async def unload():
            rid = self.broker._active_full_photo_reservation()["id"]
            with self.assertRaises(HTTPException):
                await self.broker.release_photo_gpu_cards(rid, [0])
            with self.assertRaises(HTTPException):
                await self.broker.release_photo_gpu(rid)
            raise RuntimeError("unload failed")

        self.broker._unload_model_for_photo = unload
        with self.assertRaisesRegex(RuntimeError, "unload failed"):
            await self.manager.begin(os.getpid())
        self.assertFalse(self.broker.draining)

    async def test_expiry_and_external_release_cannot_unpin_a_live_game(self):
        await self.manager.begin(os.getpid())
        rid = self.manager.session["id"]
        self.broker.db.execute("UPDATE photo_gpu_reservations SET expires=0")
        self.broker._expire_photo_reservation()
        self.assertEqual(self.broker._active_full_photo_reservation()["id"], rid)
        with self.assertRaises(HTTPException):
            await self.broker.release_photo_gpu(rid)
        with self.assertRaises(HTTPException):
            await self.broker.release_photo_gpu_cards(rid, [0])
        with self.assertRaises(HTTPException):
            await self.broker.acquire(self.factory.lease_request(cards.QWEN))
        self.manager.exchange.side_effect = OSError("disconnected")
        with self.assertRaises(HTTPException):
            await self.manager.reconcile()
        self.manager.exchange.side_effect = None
        await self.manager.reconcile()
        self.assertEqual(self.manager.profile, "compute")
        self.assertTrue(self.broker.draining)
        self.assertIsNone(self.broker.current_photo_reservation()["expires_at"])
        with patch.object(power, "identity", return_value=None):
            await self.manager.reconcile()
        self.assertFalse(self.broker.draining)

    async def test_restart_rejoins_same_runner_and_cleans_up_after_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "game.sock")
            env = dict(GPU_GAME_SOCKET=path, GPU_POWER_SOCKET="mock")
            with patch.dict(os.environ, env), patch.object(power.PowerManager, "exchange"):
                self.broker.power = power.configured(self.broker)
                async with power.profiles(self.broker):
                    r, w = await asyncio.open_unix_connection(path)
                    self.assertEqual(await asyncio.wait_for(r.read(50), 3), b"ready")
                    w.close()
                    await w.wait_closed()
                self.broker.db.execute("UPDATE photo_gpu_reservations SET expires=0")
                self.broker.power = power.configured(self.broker)
                async with power.profiles(self.broker):
                    await self.broker.power.reconcile()
                    self.assertEqual(self.broker.power.profile, "game")
                    with patch.object(power, "identity", return_value=["other boot", os.getpid(), 1]):
                        await self.broker.power.reconcile()
                    self.assertFalse(self.broker.draining)

    async def test_cold_start_stops_before_docker_if_hardware_refuses(self):
        broker = scoped.SingleCardBackendTests().make_broker()
        broker.power = power.PowerManager(broker, "mock")
        broker.power.exchange = Mock(side_effect=OSError("driver down"))
        broker.require_artifacts = AsyncMock()
        broker.gpu_memory_snapshot = AsyncMock(return_value=None)
        broker.observe_external = AsyncMock(return_value={"available": False})
        with self.assertRaises(HTTPException) as error:
            await broker.set_replicas({"name": "single-card-model"}, 1)
        self.assertEqual(error.exception.detail["code"], "gpu_power_unavailable")
        broker.docker.start_spec.assert_not_called()

    async def test_failed_confirmation_does_not_grant_work_or_leak_the_drain(self):
        self.manager.exchange.side_effect = OSError("driver down")
        with self.assertRaises(HTTPException):
            await self.broker.reserve_photo_gpu("gpuq:example")
        self.assertFalse(self.broker.draining)
        self.assertFalse(self.broker._active_photo_reservations())
        self.factory.loaded[cards.QWEN] = 1
        with self.assertRaises(HTTPException) as error:
            await self.broker.acquire(self.factory.lease_request(cards.QWEN))
        self.assertEqual(error.exception.detail["code"], "gpu_power_unavailable")
        self.assertFalse(self.broker.active_leases())

    async def test_exit_stays_exclusive_through_restore_and_refresh(self):
        await self.manager.begin(os.getpid())
        self.manager.session["finished"] = True
        self.manager.exchange.side_effect = OSError("restore failed")
        with self.assertRaises(HTTPException):
            await self.manager.reconcile()
        self.assertTrue(self.broker.current_photo_reservation()["held"])
        entered = asyncio.Event()
        done = asyncio.Event()

        previous = self.broker.external_sample_task = asyncio.get_running_loop().create_future()
        self.manager.apply = AsyncMock()

        async def refresh():
            self.assertTrue(previous.done())
            entered.set()
            await done.wait()

        self.broker.sample_external = refresh
        release = asyncio.create_task(self.manager.reconcile())
        await asyncio.sleep(0)
        self.assertFalse(release.done())
        self.manager.apply.assert_awaited_once_with("compute")
        previous.set_result(None)
        await asyncio.wait_for(entered.wait(), 2)
        try:
            self.assertTrue(self.broker.current_photo_reservation()["held"])
            with self.assertRaises(HTTPException):
                await self.broker.acquire(self.factory.lease_request(cards.QWEN))
            with self.assertRaises(HTTPException):
                await self.broker.reserve_photo_gpu("contender")
        finally:
            done.set()
            await release
        self.assertFalse(self.broker.current_photo_reservation()["held"])
        self.assertFalse(self.broker.draining)
        self.assertIsNone(self.manager.session)

    async def test_maintenance_is_not_reset_until_release_or_expiry(self):
        factory = maintenance.RuntimeMaintenanceTests()
        broker = factory.make_broker()
        manager = broker.power = power.PowerManager(broker, "mock")
        manager.exchange = Mock()
        for key in ["a"*32, "b"*32]:
            await factory.grant(broker, key)
            manager.exchange.reset_mock()
            await manager.reconcile()
            manager.exchange.assert_not_called()
            if key.startswith("a"):
                await broker.release_runtime_maintenance(key)
            else:
                broker.db.execute("UPDATE runtime_maintenance_reservations SET expires=0")
                await manager.reconcile()
            manager.exchange.assert_called_once_with("compute")
            self.assertFalse(broker.draining)
