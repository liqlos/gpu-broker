import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi import HTTPException

import config_loader
import power
import test_gpu_reservations as cards
import test_runtime_maintenance as maintenance
import test_scoped_budget as scoped


def settings():
    return {
        "socket": "/mock/default.sock", "default_profile": "standard", "verify": "probe",
        "gpus": "all", "heartbeat": "tick", "heartbeat_seconds": 1, "apply_timeout_seconds": 3,
        "profiles": {"fast": {"owner": "Test runner", "socket": "/mock/fast.sock", "apply_timeout_seconds": 7}},
    }


class ProfileTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.factory = cards.CardReservationTests()
        self.broker = self.factory.make_broker()
        self.broker.config["power"] = settings()
        self.broker.sample_external.return_value = {"available": True}
        self.manager = power.PowerManager(self.broker)
        self.broker.power = self.manager
        self.manager.exchange = Mock()

    async def test_starting_runner_cannot_be_split_or_released_during_unload(self):
        async def unload():
            rid = self.broker._active_full_photo_reservation()["id"]
            with self.assertRaises(HTTPException):
                await self.broker.release_photo_gpu_cards(rid, [0])
            with self.assertRaises(HTTPException):
                await self.broker.release_photo_gpu(rid)
            raise RuntimeError("unload failed")

        self.broker._unload_model_for_photo = unload
        with self.assertRaisesRegex(RuntimeError, "unload failed"):
            await self.manager.begin(os.getpid(), "fast")
        self.assertFalse(self.broker.draining)

    async def test_expiry_and_external_release_cannot_unpin_a_live_runner(self):
        await self.manager.begin(os.getpid(), "fast")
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
        self.assertEqual(self.manager.profile, "standard")
        self.assertTrue(self.broker.draining)
        self.assertIsNone(self.broker.current_photo_reservation()["expires_at"])
        with patch.object(power, "identity", return_value=None):
            await self.manager.reconcile()
        self.assertFalse(self.broker.draining)

    async def test_restart_rejoins_same_runner_and_cleans_up_after_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "fast.sock")
            self.broker.config["power"]["profiles"]["fast"]["socket"] = path
            with patch.object(power.PowerManager, "exchange"):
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
                    self.assertEqual(self.broker.power.profile, "fast")
                    with patch.object(power, "identity", return_value=["other boot", os.getpid(), 1]):
                        await self.broker.power.reconcile()
                    self.assertFalse(self.broker.draining)

    async def test_restart_after_hardware_fallback_never_reactivates_the_profile(self):
        await self.manager.begin(os.getpid(), "fast")
        manager = self.broker.power = power.configured(self.broker)
        manager.exchange = Mock(return_value=False)
        with self.assertRaises(HTTPException):
            await manager.reconcile()
        manager.exchange.assert_called_once_with("tick")
        manager = self.broker.power = power.configured(self.broker)
        manager.exchange = Mock()
        await manager.reconcile()
        manager.exchange.assert_called_once_with("standard")
        self.assertTrue(self.broker.draining)

    async def test_cold_start_stops_before_docker_if_hardware_refuses(self):
        broker = scoped.SingleCardBackendTests().make_broker()
        broker.config["power"] = settings()
        broker.power = power.PowerManager(broker)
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
        await self.manager.begin(os.getpid(), "fast")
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
            return {"available": True}

        self.broker.sample_external = refresh
        release = asyncio.create_task(self.manager.reconcile())
        await asyncio.sleep(0)
        self.assertFalse(release.done())
        self.manager.apply.assert_awaited_once_with("standard", warm=False)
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
        broker.config["power"] = settings()
        manager = broker.power = power.PowerManager(broker)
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
            manager.exchange.assert_called_once_with("standard")
            self.assertFalse(broker.draining)

    async def test_disabled_controller_reaps_persistent_runner_only_after_exit(self):
        await self.manager.begin(os.getpid(), "fast")
        self.broker.db.execute("UPDATE photo_gpu_reservations SET expires=0")
        del self.broker.config["power"]
        manager = self.broker.power = power.configured(self.broker)
        with patch.object(manager, "exchange") as rpc:
            await manager.reconcile()
            self.assertTrue(self.broker.draining)
            with patch.object(power, "identity", return_value=None):
                await manager.reconcile()
            rpc.assert_not_called()
        self.assertFalse(self.broker.draining)
        self.assertIsNone(power.configured(self.broker))

    async def test_failed_sample_retries_before_releasing_cards(self):
        await self.manager.begin(os.getpid(), "fast")
        self.manager.exchange.assert_called_once_with("fast")
        self.broker.sample_external.side_effect = [{"available": False}, {"available": True}]
        with patch.object(power, "identity", return_value=None):
            with self.assertRaises(HTTPException):
                await self.manager.reconcile()
            with self.assertRaises(HTTPException):
                await self.broker.reserve_photo_gpu("contender")
            await self.manager.reconcile()
        self.assertFalse(self.broker.draining)
        self.assertIsNone(self.manager.session)

    async def test_expired_maintenance_stays_exclusive_when_restore_fails(self):
        factory = maintenance.RuntimeMaintenanceTests()
        broker = factory.make_broker()
        broker.config["power"] = settings()
        broker.power = power.PowerManager(broker)
        broker.power.exchange = Mock()
        grant = await factory.grant(broker)
        broker.db.execute("UPDATE runtime_maintenance_reservations SET expires=0")
        broker.power = power.configured(broker)
        broker.power.exchange = Mock(side_effect=OSError("driver down"))
        broker._expire_runtime_maintenance()
        with self.assertRaises(HTTPException):
            await broker.power.reconcile()
        self.assertTrue(broker.draining)
        self.assertEqual(broker._active_runtime_maintenance()["id"], grant["maintenance_id"])
        with self.assertRaises(HTTPException):
            await factory.grant(broker)
        broker.power.exchange.side_effect = None
        await broker.power.reconcile()
        self.assertFalse(broker.draining)
        self.assertIsNone(broker._active_runtime_maintenance())

    async def test_unrelated_card_is_independent_of_runner(self):
        self.broker.config["power"]["gpus"] = [0]
        manager = self.broker.power = power.configured(self.broker)
        manager.exchange = Mock()
        await manager.begin(os.getpid(), "fast")
        self.assertEqual(list(self.broker.reserved_cards()), [0])
        await self.broker.reserve_photo_gpu("other", gpus=[1])
        manager.exchange.assert_called_once_with("fast")
        manager = self.broker.power = power.configured(self.broker)
        manager.exchange = Mock()
        with patch.object(power, "identity", return_value=None):
            await manager.reconcile()
        self.assertEqual(list(self.broker.reserved_cards()), [1])

    async def test_warm_admission_only_writes_on_drift(self):
        self.factory.loaded[cards.QWEN] = 1
        await self.broker.acquire(self.factory.lease_request(cards.QWEN))
        self.manager.exchange.assert_called_once_with("probe")
        self.manager.exchange.side_effect = [False, True]
        await self.broker.acquire(self.factory.lease_request(cards.QWEN))
        self.manager.exchange.assert_called_with("standard")

    def test_invalid_controller_configuration(self):
        config = {"power": settings()}
        self.assertEqual(config_loader.validate_power(config), [])
        profile = config["power"]["profiles"]["fast"]
        for invalid in (None, "relative.sock", config["power"]["socket"]):
            profile["socket"] = invalid
            self.assertTrue(config_loader.validate_power(config))
