import asyncio
import threading
import time

from test_broker_direct_runtime import DirectRuntimeTests


def make_broker():
    broker = DirectRuntimeTests().make_broker()
    del broker.observe_external
    return broker


async def wait_for_thread_event(event):
    assert await asyncio.to_thread(event.wait, 2)


def test_fresh_monitor_and_admission_waiters_share_one_sample():
    async def run():
        broker = make_broker()
        broker.external_snapshot = {"available": False, "external_memory_bytes": None}
        entered = threading.Event()
        release = threading.Event()
        calls = []

        def sampler():
            calls.append(True)
            entered.set()
            assert release.wait(2)
            return {"available": True, "external_memory_bytes": 321}

        broker.external_gpu = sampler
        monitor = asyncio.create_task(broker.sample_external())
        await wait_for_thread_event(entered)
        admission = asyncio.create_task(broker.observe_external())
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(monitor, admission)
        assert calls == [True]
        assert all(result["available"] for result in results)
        assert results[0]["sample_revision"] == results[1]["sample_revision"]

    asyncio.run(run())


def test_cancelled_waiter_does_not_cancel_shared_sample_or_sibling():
    async def run():
        broker = make_broker()
        broker.external_snapshot = {"available": False, "external_memory_bytes": None}
        entered = threading.Event()
        release = threading.Event()
        calls = []

        def sampler():
            calls.append(True)
            entered.set()
            assert release.wait(2)
            return {"available": True, "external_memory_bytes": 654}

        broker.external_gpu = sampler
        cancelled_waiter = asyncio.create_task(broker.observe_external())
        await wait_for_thread_event(entered)
        sibling_waiter = asyncio.create_task(broker.sample_external())
        await asyncio.sleep(0)
        cancelled_waiter.cancel()
        try:
            await cancelled_waiter
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("cancelled waiter returned normally")
        assert not sibling_waiter.done()
        release.set()
        result = await sibling_waiter
        assert result["available"]
        assert result["external_memory_bytes"] == 654
        assert calls == [True]

    asyncio.run(run())


def test_failed_sample_is_reobserved_and_success_keeps_existing_freshness():
    async def run():
        broker = make_broker()
        broker.external_snapshot = {"available": False, "external_memory_bytes": None}
        samples = [
            {"available": False, "external_busy": None, "error": "collector failed"},
            {"available": True, "external_memory_bytes": 987},
        ]
        calls = []

        def sampler():
            calls.append(True)
            return samples.pop(0)

        broker.external_gpu = sampler
        failed = await broker.observe_external()
        recovered = await broker.observe_external()
        cached = await broker.observe_external()
        assert failed["available"] is False
        assert recovered["available"] is True
        assert cached["sample_revision"] == recovered["sample_revision"]
        assert len(calls) == 2

    asyncio.run(run())


def test_photo_release_waits_for_old_sample_then_shares_fresh_sample_and_preserves_foreign_state():
    async def run():
        broker = make_broker()
        reservation_id = "photo-release-race"
        now = time.time()
        broker.db.execute("INSERT INTO photo_gpu_reservations(id,owner,expires,state,created,updated) VALUES(?,?,?,?,?,?)",
                          (reservation_id, "photo", now + 60, "active", now, now))
        broker.draining = True
        broker.drain_owner = reservation_id
        broker.model_state = "draining"
        foreign_task = object()
        foreign_process = object()
        broker.agent_tasks = {"foreign-job": foreign_task}
        broker.agent_processes = {"foreign-job": foreign_process}
        old_entered = threading.Event()
        old_release = threading.Event()
        fresh_entered = threading.Event()
        fresh_release = threading.Event()
        samples = []

        def sampler():
            samples.append(True)
            if len(samples) == 1:
                old_entered.set()
                assert old_release.wait(2)
                return {"available": True, "external_memory_bytes": 25 * 1024 ** 3}
            fresh_entered.set()
            assert fresh_release.wait(2)
            return {"available": True, "external_memory_bytes": 2 * 1024 ** 3}

        broker.external_gpu = sampler
        stale_before_release = asyncio.create_task(broker.sample_external())
        await wait_for_thread_event(old_entered)
        release_one = asyncio.create_task(broker.release_photo_gpu(reservation_id))
        await asyncio.sleep(0)
        release_two = asyncio.create_task(broker.release_photo_gpu(reservation_id))
        await asyncio.sleep(0)
        assert broker.draining
        assert not release_one.done() and not release_two.done()
        old_release.set()
        await wait_for_thread_event(fresh_entered)
        assert broker.draining
        assert not release_one.done() and not release_two.done()
        fresh_release.set()
        first_sample = await stale_before_release
        results = await asyncio.gather(release_one, release_two)
        assert first_sample["external_memory_bytes"] == 25 * 1024 ** 3
        assert samples == [True, True]
        assert all(result == {"reservation_id": reservation_id, "state": "released"} for result in results)
        assert broker.external_snapshot["external_memory_bytes"] == 2 * 1024 ** 3
        assert broker.external_snapshot["sample_revision"] == 2
        assert not broker.draining and broker.drain_owner is None
        assert broker.model_state == "ready"
        assert broker.agent_tasks["foreign-job"] is foreign_task
        assert broker.agent_processes["foreign-job"] is foreign_process
        repeated = await broker.release_photo_gpu(reservation_id)
        assert repeated == {"reservation_id": reservation_id, "state": "released"}
        assert samples == [True, True]

    asyncio.run(run())
