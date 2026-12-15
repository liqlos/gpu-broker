import asyncio
import time
import unittest

import test_conversation_seats as seats_module


class LeaseInflightTests(unittest.IsolatedAsyncioTestCase):
    make = seats_module.SeatTests.make

    async def test_a_lease_with_a_running_request_is_not_expired_under_it(self):
        broker = self.make()
        broker.config["lease_expiry_timeout_seconds"] = 0.2
        task = asyncio.ensure_future(asyncio.sleep(3600))
        broker.calls[task] = {"lease_id": "lease-0", "call_id": "c", "reservation_id": "c", "since": time.monotonic()}
        broker.db.execute("UPDATE leases SET expires=? WHERE id=?", (time.time() - 5, "lease-0"))
        await broker.expire_leases()
        await asyncio.sleep(0.05)
        cancelled = task.cancelled() or task.done()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertFalse(cancelled)
        self.assertEqual(broker.lease("lease-0")["state"], "active")
        self.assertGreater(broker.lease("lease-0")["expires"], time.time())

    async def test_an_idle_expired_lease_still_expires(self):
        broker = self.make()
        broker.config["lease_expiry_timeout_seconds"] = 0.2
        broker.db.execute("UPDATE leases SET expires=? WHERE id=?", (time.time() - 5, "lease-1"))
        await broker.expire_leases()
        self.assertEqual(broker.lease("lease-1")["state"], "expired")


if __name__ == "__main__":
    unittest.main()
