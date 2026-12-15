import asyncio
import json
import config_loader
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

import card_share
import test_gpu_queue as queue_base
from app import HTTPException
from gpu_queue import GpuQueue
import test_gpu_reservations as reservation_base

QWEN = reservation_base.QWEN


def sample(used0=1700, used1=300, util0=0.0, util1=0.0, queue0=None, queue1=None):
    return {
        0: {"total_mb": 24576, "used_mb": used0, "util_percent": util0, "util_max_percent": util0, "queue_mb": queue0 or {}},
        1: {"total_mb": 24576, "used_mb": used1, "util_percent": util1, "util_max_percent": util1, "queue_mb": queue1 or {}},
    }


class AdmitRuleTests(unittest.TestCase):
    def tenant(self, owner="gpuq:session", vram=2048, shareable=True, full=False):
        return {"id": "t", "owner": owner, "vram_mb": vram, "shareable": shareable, "full": full}

    def newcomer(self, vram=19456, shareable=True, full=True):
        return {"id": "n", "owner": "studio-gate", "vram_mb": vram, "shareable": shareable, "full": full}

    def test_fits_with_margin_on_an_idle_card(self):
        ok, detail = card_share.admit([0, 1], self.newcomer(), {0: [self.tenant()]}, sample(queue0={"abc": 1400}))
        self.assertTrue(ok, detail)
        self.assertEqual(detail["cards"][0]["committed_mb"], 2048 + 300)
        self.assertEqual(detail["cards"][0]["needed_mb"], 2048 + 300 + 19456 + 1536)

    def test_refused_when_memory_would_not_fit(self):
        ok, detail = card_share.admit([0, 1], self.newcomer(vram=22000), {0: [self.tenant()]}, sample())
        self.assertFalse(ok)
        self.assertIn("lacks memory", detail["reason"])

    def test_measured_use_counts_when_a_tenant_is_over_its_declaration(self):
        ok, detail = card_share.admit([0], self.newcomer(full=False), {0: [self.tenant()]}, sample(used0=6400, queue0={"abc": 6000}))
        self.assertFalse(ok)
        self.assertEqual(detail["cards"][0]["committed_mb"], 6000 + 400)

    def test_memory_of_the_other_tenant_counts_by_measurement_when_larger(self):
        mix = self.tenant(owner="studio-gate", vram=16000, full=True)
        ok, detail = card_share.admit([0], self.newcomer(vram=2048, full=False), {0: [mix]}, sample(used0=21500))
        self.assertFalse(ok)
        self.assertEqual(detail["cards"][0]["committed_mb"], 21500)

    def test_refused_when_the_card_is_busy(self):
        ok, detail = card_share.admit([0, 1], self.newcomer(), {0: [self.tenant()]}, sample(util0=40.0, queue0={"abc": 1400}))
        self.assertFalse(ok)
        self.assertIn("busy", detail["reason"])

    def test_light_request_joins_a_busy_card_when_memory_fits(self):
        generator = self.tenant(vram=16000)
        ok, detail = card_share.admit([1], self.newcomer(vram=2048, full=False), {1: [generator]}, sample(used1=15500, util1=98.0, queue1={"gen": 15000}))
        self.assertTrue(ok, detail)
        self.assertTrue(detail["cards"][1]["light"])
        self.assertEqual(detail["rules"]["light_vram_mb"], 2560)

    def test_heavier_request_still_waits_for_a_quiet_card(self):
        ok, detail = card_share.admit([1], self.newcomer(vram=4096, full=False), {1: [self.tenant(vram=8000)]}, sample(used1=7500, util1=98.0, queue1={"gen": 7000}))
        self.assertFalse(ok)
        self.assertIn("at most 2560 MiB", detail["reason"])

    def test_light_request_still_needs_memory_and_consent(self):
        ok, detail = card_share.admit([1], self.newcomer(vram=2048, full=False), {1: [self.tenant(vram=21000)]}, sample(used1=20500, util1=98.0, queue1={"gen": 20000}))
        self.assertFalse(ok)
        self.assertIn("lacks memory", detail["reason"])
        ok, detail = card_share.admit([1], self.newcomer(vram=2048, full=False), {1: [self.tenant(shareable=False, vram=None)]}, sample(used1=9000, util1=98.0))
        self.assertFalse(ok)
        self.assertIn("does not share", detail["reason"])

    def test_light_request_keeps_off_a_busy_tenant_that_spans_both_cards(self):
        for spanning in (self.tenant(full=True, vram=12000), {**self.tenant(vram=12000), "gpus": [0, 1]}):
            ok, detail = card_share.admit([1], self.newcomer(vram=2048, full=False), {1: [spanning]}, sample(used1=12000, util1=90.0, queue1={"gen": 11500}))
            self.assertFalse(ok)
            self.assertIn("spans several cards", detail["reason"])
            self.assertTrue(card_share.admit([1], self.newcomer(vram=2048, full=False), {1: [spanning]}, sample(used1=12000, util1=5.0, queue1={"gen": 11500}))[0])

    def test_light_limit_follows_the_config(self):
        config = {"gpu_sharing": {"light_vram_mb": 1024}}
        ok, detail = card_share.admit([1], self.newcomer(vram=2048, full=False), {1: [self.tenant(vram=8000)]}, sample(used1=7500, util1=98.0, queue1={"gen": 7000}), config)
        self.assertFalse(ok)
        self.assertIn("busy", detail["reason"])

    def test_refused_without_consent_or_declaration(self):
        self.assertFalse(card_share.admit([0], self.newcomer(shareable=False), {0: [self.tenant()]}, sample())[0])
        self.assertFalse(card_share.admit([0], self.newcomer(), {0: [self.tenant(shareable=False)]}, sample())[0])
        self.assertFalse(card_share.admit([0], self.newcomer(), {0: [self.tenant(vram=None)]}, sample())[0])
        self.assertFalse(card_share.admit([0], self.newcomer(), {0: [self.tenant()]}, None)[0])

    def test_only_one_whole_box_tenant(self):
        ok, detail = card_share.admit([0, 1], self.newcomer(), {0: [self.tenant(owner="studio-gate", full=True)]}, sample())
        self.assertFalse(ok)
        self.assertIn("whole box", detail["reason"])

    def test_parse_vram(self):
        self.assertEqual(card_share.parse_vram("3G"), 3072)
        self.assertEqual(card_share.parse_vram("2500M"), 2500)
        self.assertEqual(card_share.parse_vram("1.5GiB"), 1536)
        self.assertEqual(card_share.parse_vram(800), 800)
        self.assertIsNone(card_share.parse_vram(None))
        with self.assertRaises(ValueError):
            card_share.parse_vram("lots")

    def test_queue_unit_of_cgroup(self):
        self.assertEqual(card_share.queue_job_of("0::/user.slice/user-1000.slice/user@1000.service/app.slice/gpuq-0123456789ab-2.service\n"), "0123456789ab")
        self.assertIsNone(card_share.queue_job_of("0::/user.slice/user@1000.service/app.slice/comfy-mix.service"))


class BrokerSharingTests(reservation_base.CardReservationTests):
    def make_broker(self, loaded=None, measured=None):
        broker = super().make_broker(loaded)
        broker.card_sampler = AsyncMock(return_value=measured if measured is not None else sample(queue0={"abc": 1400}))
        return broker

    async def test_default_reservations_stay_exclusive(self):
        broker = self.make_broker()
        await broker.reserve_photo_gpu("gpuq:job", 900, gpus=[0])
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("studio-gate", 900, gpus=[0, 1], vram_mb=19456, shareable=True)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(caught.exception.detail["service_state"], "reserved")
        self.assertIn("does not share", caught.exception.detail["share"]["reason"])
        broker.card_sampler.reset_mock()
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("studio-gate", 900, gpus=[0, 1])
        self.assertNotIn("share", caught.exception.detail)
        broker.card_sampler.assert_not_awaited()

    async def test_whole_box_tenant_joins_a_light_queue_job(self):
        broker = self.make_broker()
        job = await broker.reserve_photo_gpu("gpuq:job", 900, gpus=[0], vram_mb=2048, shareable=True)
        mix = await broker.reserve_photo_gpu("studio-gate", 900, gpus=[0, 1], vram_mb=19456, shareable=True)
        self.assertEqual(mix["state"], "active")
        self.assertEqual(mix["gpus"], [0, 1])
        self.assertTrue(mix["shared"]["cards"][0]["needed_mb"] <= 24576)
        self.assertTrue(broker.draining)
        self.assertEqual(broker.drain_owner, mix["reservation_id"])
        tenants = broker.card_tenants()
        self.assertEqual([item["owner"] for item in tenants[0]], ["gpuq:job", "studio-gate"])
        self.assertEqual([item["owner"] for item in tenants[1]], ["studio-gate"])
        await broker.renew_photo_gpu(job["reservation_id"], 900)
        await broker.renew_photo_gpu(mix["reservation_id"], 900)
        current = broker.current_gpu_reservations()
        self.assertEqual(len(current["tenants"]["0"]), 2)

    async def test_refused_when_the_card_is_busy_or_full(self):
        broker = self.make_broker(measured=sample(util0=70.0, queue0={"abc": 1400}))
        await broker.reserve_photo_gpu("gpuq:job", 900, gpus=[0], vram_mb=2048, shareable=True)
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("studio-gate", 900, gpus=[0, 1], vram_mb=19456, shareable=True)
        self.assertIn("busy", caught.exception.detail["share"]["reason"])
        self.assertFalse(broker.draining)
        broker.card_sampler.return_value = sample(queue0={"abc": 1400})
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("studio-gate", 900, gpus=[0, 1], vram_mb=22000, shareable=True)
        self.assertIn("lacks memory", caught.exception.detail["share"]["reason"])
        self.assertEqual(broker.db.execute("SELECT COUNT(*) FROM photo_gpu_reservations WHERE state IN ('starting','active')").fetchone()[0], 1)

    async def test_light_renderer_joins_a_busy_single_card_job(self):
        broker = self.make_broker(measured=sample(used1=15500, util1=98.0, queue1={"gen": 15000}))
        await broker.reserve_photo_gpu("gpuq:generator", 900, gpus=[1], vram_mb=16000, shareable=True)
        frames = await broker.reserve_photo_gpu("frames", 900, gpus=[1], vram_mb=2048, shareable=True)
        self.assertEqual(frames["state"], "active")
        self.assertTrue(frames["shared"]["cards"][1]["light"])
        self.assertEqual([item["owner"] for item in broker.card_tenants()[1]], ["gpuq:generator", "frames"])
        self.assertEqual(broker.card_tenants()[1][0]["gpus"], [1])
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("other-tool", 900, gpus=[1], vram_mb=4096, shareable=True)
        self.assertIn("busy", caught.exception.detail["share"]["reason"])

    async def test_small_job_joins_a_shareable_whole_box_tenant_but_not_an_exclusive_one(self):
        broker = self.make_broker(measured=sample(used0=11000, used1=11000))
        mix = await broker.reserve_photo_gpu("studio-gate", 900, gpus=[0, 1], vram_mb=19456, shareable=True)
        job = await broker.reserve_photo_gpu("gpuq:job", 900, gpus=[0], vram_mb=2048, shareable=True)
        self.assertEqual(job["state"], "active")
        self.assertEqual(broker.drain_owner, mix["reservation_id"])
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("gpuq:other", 900, gpus=[1])
        self.assertEqual(caught.exception.detail["service_state"], "draining")
        exclusive = self.make_broker()
        await exclusive.reserve_photo_gpu("studio-gate", 900, gpus=[0, 1])
        with self.assertRaises(HTTPException) as caught:
            await exclusive.reserve_photo_gpu("gpuq:job", 900, gpus=[0], vram_mb=2048, shareable=True)
        self.assertEqual(caught.exception.detail["service_state"], "draining")

    async def test_releasing_one_tenant_keeps_the_llm_off_the_shared_card(self):
        broker = self.make_broker()
        job = await broker.reserve_photo_gpu("gpuq:job", 900, gpus=[0], vram_mb=2048, shareable=True)
        mix = await broker.reserve_photo_gpu("studio-gate", 900, gpus=[0, 1], vram_mb=19456, shareable=True)
        await broker.release_photo_gpu(mix["reservation_id"])
        self.assertFalse(broker.draining)
        self.assertEqual(set(broker.model_reservation_conflicts(QWEN)), {0})
        self.assertTrue(broker.model_admission_blocked(QWEN))
        self.assertEqual(self.loaded[QWEN], 0)
        await broker.release_photo_gpu(job["reservation_id"])
        self.assertEqual(broker.model_reservation_conflicts(QWEN), {})

    async def test_releasing_the_queue_job_keeps_the_whole_box_tenant(self):
        broker = self.make_broker()
        job = await broker.reserve_photo_gpu("gpuq:job", 900, gpus=[0], vram_mb=2048, shareable=True)
        mix = await broker.reserve_photo_gpu("studio-gate", 900, gpus=[0, 1], vram_mb=19456, shareable=True)
        await broker.release_photo_gpu(job["reservation_id"])
        self.assertTrue(broker.draining)
        self.assertEqual(broker.drain_owner, mix["reservation_id"])
        await broker.renew_photo_gpu(mix["reservation_id"], 900)
        self.assertEqual([item["owner"] for item in broker.card_tenants()[0]], ["studio-gate"])

    async def test_shareable_needs_a_declaration(self):
        broker = self.make_broker()
        with self.assertRaises(HTTPException) as caught:
            await broker.reserve_photo_gpu("gpuq:job", 900, gpus=[0], shareable=True)
        self.assertEqual(caught.exception.status_code, 422)


class SharingBroker(queue_base.FakeBroker):
    def __init__(self):
        super().__init__()
        self.share_calls = []

    def card_tenants(self):
        tenants = {}
        for rid, item in self.reservations.items():
            for card in item["gpus"]:
                tenants.setdefault(card, []).append({"id": rid, "owner": item["owner"], "vram_mb": item.get("vram_mb"), "shareable": item.get("shareable", False), "full": len(item["gpus"]) == 2})
        return tenants

    async def reserve_photo_gpu(self, owner, ttl_seconds=900, reservation_id=None, min_available_ram_gb=None, ram_wait_seconds=0, gpus=None, vram_mb=None, shareable=False):
        self.share_calls.append({"owner": owner, "gpus": gpus, "vram_mb": vram_mb, "shareable": shareable})
        gpus = sorted(gpus or self.gpu_indices)
        tenants = self.card_tenants()
        for card in gpus:
            if any(not shareable or not item["shareable"] for item in tenants.get(card, [])):
                raise HTTPException(409, {"code": "gpu_admission_busy", "service_state": "reserved"})
        self.reservations[reservation_id] = {"owner": owner, "gpus": gpus, "expires": time.time() + ttl_seconds, "vram_mb": vram_mb, "shareable": shareable}
        return {"reservation_id": reservation_id, "state": "active", "gpus": gpus}


class SharingProbe(queue_base.FakeProbe):
    def __init__(self):
        super().__init__()
        self.queue_mb = {0: {}, 1: {}}
        self.used = {0: 0, 1: 0}

    async def sample(self):
        cards = await super().sample()
        for card in cards:
            cards[card].update(queue_mb=dict(self.queue_mb[card]), used_mb=self.used[card], total_mb=24576)
        return cards


class QueueSharingTests(queue_base.QueueTests):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.broker = SharingBroker()
        self.runner = queue_base.FakeRunner(self.dir)
        self.probe = SharingProbe()
        self.woken = []
        self.queue = self.make_queue()

    def reserve_studio(self, shareable=True):
        self.broker.reservations["s" * 32] = {"owner": "studio-gate", "gpus": [0, 1], "expires": time.time() + 900, "vram_mb": 19456 if shareable else None, "shareable": shareable}

    async def test_shareable_job_joins_a_shareable_tenant_and_declares_its_need(self):
        self.reserve_studio()
        job = await self.submit(vram="2G", shareable=True, gpu_ids=[0])
        plain = await self.submit()
        await self.settle()
        self.assertEqual(self.queue.job(job["id"])["state"], "running")
        self.assertEqual(self.broker.share_calls[0], {"owner": f"gpuq:{job['name']}", "gpus": [0], "vram_mb": 2048, "shareable": True})
        self.assertEqual(self.queue.job(plain["id"])["state"], "queued")
        self.assertIn("reserved by studio-gate", self.queue.public(self.queue.job(plain["id"]))["reason"])
        self.assertTrue(self.queue.public(self.queue.job(job["id"]))["shareable"])

    async def test_shareable_job_prefers_a_free_card(self):
        self.broker.reservations["s" * 32] = {"owner": "studio-gate", "gpus": [1], "expires": time.time() + 900, "vram_mb": 19456, "shareable": True}
        job = await self.submit(vram="2G", shareable=True)
        await self.settle()
        self.assertEqual(json.loads(self.queue.job(job["id"])["cards"]), [0])

    async def test_exclusive_tenant_is_never_shared(self):
        self.reserve_studio(shareable=False)
        job = await self.submit(vram="2G", shareable=True)
        await self.settle()
        self.assertEqual(self.queue.job(job["id"])["state"], "queued")
        self.assertEqual(self.broker.share_calls, [])

    async def test_plain_jobs_reserve_without_share_arguments(self):
        job = await self.submit()
        await self.settle()
        self.assertEqual(self.queue.job(job["id"])["state"], "running")
        self.assertEqual(self.broker.share_calls[0]["shareable"], False)
        self.assertIsNone(self.broker.share_calls[0]["vram_mb"])

    async def test_job_over_its_declaration_loses_sharing_and_is_preempted_on_a_full_card(self):
        job = await self.submit(vram="2G", shareable=True, gpu_ids=[0])
        await self.settle()
        self.reserve_studio()
        self.probe.queue_mb[0] = {job["id"]: 3000}
        self.probe.used[0] = 20000
        await self.settle(1)
        self.assertEqual(self.queue.job(job["id"])["state"], "running")
        self.assertEqual(self.queue.job(job["id"])["shareable"], 0)
        kinds = [event["kind"] for event in self.queue.events_since(0, job["id"])]
        self.assertIn("vram_over_declared", kinds)
        self.probe.queue_mb[0] = {job["id"]: 4000}
        self.probe.used[0] = 24000
        self.runner.exit_on_term[self.unit_of(job["id"])] = 143
        await self.settle(2)
        self.assertEqual(self.queue.job(job["id"])["state"], "queued")
        self.assertEqual(self.queue.job(job["id"])["shareable"], 0)

    async def test_job_over_its_declaration_alone_on_its_card_is_not_preempted(self):
        job = await self.submit(vram="2G", shareable=True, gpu_ids=[0])
        await self.settle()
        self.probe.queue_mb[0] = {job["id"]: 23000}
        self.probe.used[0] = 24000
        await self.settle(2)
        self.assertEqual(self.queue.job(job["id"])["state"], "running")

    async def test_share_validation(self):
        with self.assertRaises(HTTPException) as caught:
            await self.submit(shareable=True)
        self.assertEqual(caught.exception.detail["code"], "invalid_vram")
        with self.assertRaises(HTTPException):
            await self.submit(vram="lots")
        with self.assertRaises(HTTPException):
            await self.submit(vram="1G", shareable="yes")


for name in [name for name in dir(queue_base.QueueTests) if name.startswith("test_")]:
    setattr(QueueSharingTests, name, None)
for name in [name for name in dir(reservation_base.CardReservationTests) if name.startswith("test_")]:
    setattr(BrokerSharingTests, name, None)


if __name__ == "__main__":
    unittest.main()


PROFILES = {
    "kimodo/run_gen.sh": {"vram": "17700M", "shareable": True},
    "generator/zimage_ref.py": {"vram": "17600M", "shareable": True},
    "marigold/run.sh": {"vram": "7G", "shareable": True},
    "pixal3d/mask.py": {"cpu": True},
    "pixal3d/run_mv.py": {"shareable": False},
}


class ShareProfileRuleTests(unittest.TestCase):
    root = Path("/srv/ai")

    def profile(self, command, cwd="/srv/ai/pixal3d"):
        return card_share.share_profile(command, cwd, PROFILES, self.root)

    def test_known_script_gets_its_measured_profile(self):
        self.assertEqual(self.profile("./run_gen.sh runs/a/plan.json runs/a/out", "/srv/ai/kimodo"), {"scripts": ["kimodo/run_gen.sh"], "vram_mb": 17700, "shareable": True})
        self.assertEqual(self.profile("HF_HUB_OFFLINE=1 ../toolkit/venv/bin/python -I ../generator/zimage_ref.py runs/x/z.json runs/x/painted --device cuda")["vram_mb"], 17600)

    def test_bundle_takes_the_largest_and_ignores_cpu_parts(self):
        command = "../generator/zimage_ref.py a b && /srv/ai/marigold/run.sh --out d x.png; .venv/bin/python -I mask.py apply c d e"
        self.assertEqual(self.profile(command), {"scripts": ["generator/zimage_ref.py", "marigold/run.sh"], "vram_mb": 17600, "shareable": True})

    def test_one_exclusive_part_makes_the_bundle_exclusive(self):
        command = "for p in a b; do ../toolkit/venv/bin/python -I ../generator/zimage_ref.py runs/$p/z.json runs/$p/painted; .venv/bin/python -I run_mv.py runs/$p/views runs/$p/s42 --low-vram; done"
        self.assertEqual(self.profile(command), {"scripts": ["generator/zimage_ref.py", "pixal3d/run_mv.py"], "vram_mb": None, "shareable": False})

    def test_unknown_or_foreign_script_leaves_the_job_undeclared(self):
        self.assertIsNone(self.profile("bash runs/regen.sh gangbox"))
        self.assertIsNone(self.profile("../generator/zimage_ref.py a b && /tmp/other.py"))
        self.assertIsNone(self.profile("python train.py", "/elsewhere"))
        self.assertIsNone(self.profile("nvidia-smi && sleep 5"))
        self.assertIsNone(self.profile(".venv/bin/python -I mask.py apply a b c"))
        self.assertIsNone(card_share.share_profile("./run_gen.sh a b", "/srv/ai/kimodo", None, self.root))

    def test_unbalanced_quotes_still_find_scripts(self):
        self.assertEqual(self.profile("./run_gen.sh 'a b", "/srv/ai/kimodo")["vram_mb"], 17700)


class QueueProfileTests(QueueSharingTests):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.root = self.dir / "ai"
        for folder in ("kimodo", "pixal3d"):
            (self.root / folder).mkdir(parents=True)
        self.queue.share_rules = {**self.queue.share_rules, "profiles": PROFILES, "profile_root": str(self.root)}

    async def test_submission_without_flags_takes_the_profile_and_shows_it(self):
        job = await self.submit(command="./run_gen.sh runs/a/plan.json runs/a/out", cwd=str(self.root / "kimodo"))
        self.assertEqual((job["vram_mb"], job["shareable"]), (17700, True))
        self.assertEqual(job["share_profile"], {"scripts": ["kimodo/run_gen.sh"], "vram_mb": 17700, "shareable": True})
        await self.settle()
        self.assertEqual(self.broker.share_calls[0]["vram_mb"], 17700)
        self.assertTrue(self.broker.share_calls[0]["shareable"])

    async def test_explicit_flags_win_over_the_profile(self):
        exclusive = await self.submit(command="./run_gen.sh a b", cwd=str(self.root / "kimodo"), shareable=False)
        self.assertEqual((exclusive["vram_mb"], exclusive["shareable"], exclusive["share_profile"]), (None, False, None))
        declared = await self.submit(command="./run_gen.sh a b", cwd=str(self.root / "kimodo"), vram="20G")
        self.assertEqual((declared["vram_mb"], declared["shareable"], declared["share_profile"]), (20480, False, None))

    async def test_exclusive_profile_is_recorded_without_sharing(self):
        job = await self.submit(command=".venv/bin/python -I run_mv.py v s --low-vram", cwd=str(self.root / "pixal3d"))
        self.assertEqual((job["vram_mb"], job["shareable"]), (None, False))
        self.assertEqual(job["share_profile"]["scripts"], ["pixal3d/run_mv.py"])

    async def test_plain_job_has_no_profile(self):
        job = await self.submit()
        self.assertIsNone(job["share_profile"])
        self.assertFalse(job["shareable"])


class ConfiguredProfilesTests(unittest.TestCase):
    def test_config_profiles_parse_and_point_at_real_scripts(self):
        import shutil
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            shipped = Path(directory) / "config"
            shutil.copytree(Path(__file__).parent.parent / "config", shipped, ignore=shutil.ignore_patterns("local"))
            rules = card_share.settings(config_loader.load(shipped))
        for key, profile in rules["profiles"].items():
            self.assertTrue(profile.get("why"), key)
            if profile.get("shareable"):
                self.assertLessEqual(card_share.parse_vram(profile["vram"]) + rules["light_vram_mb"] + rules["margin_mb"], 24576, key)
            self.assertTrue((card_share.PROFILE_ROOT / key).is_file(), key)

