import asyncio
import json
import sqlite3
import tempfile
import time
import tomllib
import unittest
from pathlib import Path

from fastapi import HTTPException

import resources
from gpu_queue import GpuQueue
from resources import (DEFAULT_WEIGHTS, apply_patch, apply_profile, batch_compatible, compose_patch, estimate_sequence, estimate_start, linger_applies,
                       misses_deadline, patch_shape_problems, policy_tree, profile_problems, queue_order_key, read_topic, score, tree_settings, validate_tree)
from test_gpu_queue import FakeBroker, FakeProbe, FakeRunner, SESS_A, SESS_B

ROOT = Path(__file__).resolve().parent.parent


def row(**extra):
    base = {"class": "normal", "submitted": 1000.0, "deadline": None, "deadline_due": False, "priority": 0, "project": "p", "cwd": "/x", "gpus_count": 1, "max_seconds": 3600}
    base.update(extra)
    return base


def key(job, usage, now=1_000_000.0, peers=None, weights=None, cap=14400):
    return queue_order_key({"deadline_due": False, **job}, usage, now, weights, peers, cap)


def fresh_row(**extra):
    extra.setdefault("submitted", 1_000_000.0 - 30)
    return row(**extra)


class ScoreTests(unittest.TestCase):
    NOW = 1_000_000.0

    def test_manual_priority_dominates_then_fair_share_then_age(self):
        usage = {"heavy": 9000.0, "light": 10.0}
        peers = {"heavy", "light"}
        urgent = fresh_row(project="heavy", priority=1)
        light = fresh_row(project="light")
        heavy = fresh_row(project="heavy", submitted=self.NOW - 60)
        self.assertGreater(score(urgent, usage, self.NOW, None, peers), score(light, usage, self.NOW, None, peers))
        self.assertGreater(score(light, usage, self.NOW, None, peers), score(heavy, usage, self.NOW, None, peers))
        same_owner_older = fresh_row(project="light", submitted=self.NOW - 600)
        self.assertGreater(score(same_owner_older, usage, self.NOW, None, peers), score(light, usage, self.NOW, None, peers))

    def test_alone_in_the_class_the_fair_term_is_off(self):
        usage = {"huge": 10 ** 7, "other": 5}
        jobs = [fresh_row(project="huge", submitted=self.NOW - 100), fresh_row(project="huge", submitted=self.NOW - 200)]
        self.assertEqual(sorted(jobs, key=lambda job: key(job, usage, peers={"huge"})), [jobs[1], jobs[0]])
        self.assertEqual(score(jobs[0], usage, self.NOW, None, {"huge"}), score(jobs[0], {}, self.NOW, None, {"huge"}))

    def test_one_huge_past_batch_does_not_change_the_order_when_no_one_else_queues(self):
        mine = [fresh_row(project="batch", submitted=self.NOW - 500 * i, priority=p) for i, p in enumerate([0, 0, 2, 0])]
        order = [id(job) for job in sorted(mine, key=lambda job: key(job, {}, peers={"batch"}))]
        huge = [id(job) for job in sorted(mine, key=lambda job: key(job, {"batch": 20 * 3600 * 2.0 * 10}, peers={"batch"}))]
        self.assertEqual(order, huge)

    def test_usage_counts_only_up_to_the_cap(self):
        peers = {"a", "b"}
        a = fresh_row(project="a")
        b = fresh_row(project="b")
        capped = {"a": 20 * 3600 * 2.0, "b": 14400.0}
        self.assertEqual(score(a, capped, self.NOW, None, peers), score(b, capped, self.NOW, None, peers))
        self.assertLess(score(a, {"a": 14400.0, "b": 100.0}, self.NOW, None, peers), score(b, {"a": 14400.0, "b": 100.0}, self.NOW, None, peers))
        self.assertLess(score(a, {"a": 10 ** 6, "b": 100.0}, self.NOW, None, peers, cap=10 ** 9), score(a, {"a": 10 ** 6, "b": 100.0}, self.NOW, None, peers))

    def test_six_hours_of_waiting_beats_any_fair_term(self):
        usage = {"heavy": 14400.0, "fresh": 0.0}
        peers = {"heavy", "fresh"}
        waited = fresh_row(project="heavy", submitted=self.NOW - 6 * 3600 - 60)
        newcomer = fresh_row(project="fresh", submitted=self.NOW - 5)
        self.assertEqual(sorted([newcomer, waited], key=lambda job: key(job, usage, peers=peers))[0], waited)
        shorter = fresh_row(project="heavy", submitted=self.NOW - 5 * 3600)
        self.assertEqual(sorted([waited, shorter, newcomer], key=lambda job: key(job, usage, peers=peers))[0], waited)

    def test_fair_term_only_reorders_inside_a_class_and_never_hides_a_job(self):
        usage = {"heavy": 14400.0, "light": 0.0}
        peers = {"heavy", "light"}
        background_light = fresh_row(project="light", **{"class": "background"})
        normal_heavy = fresh_row(project="heavy")
        self.assertEqual(sorted([background_light, normal_heavy], key=lambda job: key(job, usage, peers=peers))[0], normal_heavy)

    def test_weights_change_the_order(self):
        usage = {"a": 100.0, "b": 100.0}
        peers = {"a", "b"}
        now = 100000.0
        old = fresh_row(project="a", submitted=1.0)
        fresh = fresh_row(project="b", submitted=now - 10, priority=1)
        self.assertGreater(score(fresh, usage, now, None, peers), score(old, usage, now, None, peers))
        heavy_age = {"w_age": 10000.0, "w_manual": 0.0}
        self.assertGreater(score(old, usage, now, heavy_age, peers), score(fresh, usage, now, heavy_age, peers))
        small = fresh_row(project="a", max_seconds=600)
        big = fresh_row(project="b", max_seconds=86400, gpus_count=2)
        self.assertGreater(score(small, usage, now, {"w_size": 5.0}, peers), score(big, usage, now, {"w_size": 5.0}, peers))
        self.assertEqual(score(small, usage, now, None, peers), score({**small, "max_seconds": 1}, usage, now, None, peers))
        self.assertEqual(DEFAULT_WEIGHTS["w_size"], 0.0)

    def test_no_usage_at_all_gives_every_job_the_same_fair_term(self):
        self.assertEqual(score(fresh_row(project="a"), {}, 5000.0, None, {"a", "b"}), score(fresh_row(project="b"), {}, 5000.0, None, {"a", "b"}))


class ProfileTests(unittest.TestCase):
    def test_profile_fills_unset_fields_and_explicit_wins(self):
        profile = {"class": "background", "window": "01:00-08:00", "signal_before": 300, "preemptible": True, "retries": 2}
        merged, applied = apply_profile({"command": "x"}, profile)
        self.assertEqual((merged["class"], merged["window"], merged["signal_before"], merged["preemptible"], merged["retries"]), ("background", "01:00-08:00", 300, True, 2))
        self.assertEqual(sorted(applied), ["class", "preemptible", "retries", "signal_before", "window"])
        merged, applied = apply_profile({"command": "x", "class": "normal", "window": "02:00-03:00", "preemptible": False}, profile)
        self.assertEqual((merged["class"], merged["window"], merged["preemptible"]), ("normal", "02:00-03:00", False))
        self.assertNotIn("class", applied)
        merged, _ = apply_profile({"priority_class": "now"}, profile)
        self.assertNotIn("class", merged)

    def test_profile_problems(self):
        self.assertEqual(profile_problems("nightly", {"class": "background", "window": "01:00-08:00", "deadline": "24h", "retries": 1}), [])
        bad = profile_problems("x", {"class": "huge", "window": "9-10", "deadline": "soon", "retries": 99, "preemptible": "yes", "wat": 1, "escalate_to": "background"})
        self.assertEqual(len(bad), 6)
        self.assertTrue(profile_problems("x", {"class": "normal", "escalate_to": "background"}))
        self.assertTrue(profile_problems("bad name", {}))

    def test_shipped_profiles_are_valid(self):
        config = tomllib.loads((ROOT / "config" / "broker.toml").read_text(encoding="utf-8"))
        profiles = config["gpu_queue"]["profiles"]
        self.assertEqual(validate_tree(policy_tree(config["gpu_queue"], {})), [])
        self.assertEqual((profiles["nightly"]["class"], profiles["nightly"]["window"], profiles["nightly"]["signal_before"], profiles["nightly"]["preemptible"]), ("background", "01:00-08:00", 300, True))
        self.assertEqual((profiles["deadline-soft"]["class"], profiles["deadline-soft"]["deadline"], profiles["deadline-soft"]["escalate_to"]), ("background", "24h", "normal"))
        self.assertEqual(resources.validate(config), [])


class PolicyPatchTests(unittest.TestCase):
    def test_shape_rejects_unknown_keys(self):
        self.assertTrue(patch_shape_problems({}))
        self.assertTrue(patch_shape_problems({"nope": {}}))
        self.assertTrue(patch_shape_problems({"weights": {"w_x": 1}}))
        self.assertTrue(patch_shape_problems({"limits": {"max_everything": 1}}))
        self.assertTrue(patch_shape_problems({"profiles": {"a": {"colour": 1}}}))
        self.assertTrue(patch_shape_problems({"weights": 3}))
        self.assertEqual(patch_shape_problems({"weights": {"w_age": 1}, "profiles": {"a": None, "b": {"window": None}}, "yield": {"normal": {"normal": "preempt"}}}), [])

    def test_values_are_validated_on_the_resulting_tree(self):
        tree = policy_tree({}, {})
        self.assertEqual(validate_tree(apply_patch(tree, {"limits": {"max_preemptions": 5}, "weights": {"w_age": 2}})), [])
        self.assertTrue(validate_tree(apply_patch(tree, {"limits": {"max_preemptions": -1}})))
        self.assertTrue(validate_tree(apply_patch(tree, {"limits": {"now_ignores_min_run": "yes"}})))
        self.assertTrue(validate_tree(apply_patch(tree, {"weights": {"w_age": "big"}})))
        self.assertTrue(validate_tree(apply_patch(tree, {"escalation": {"escalation_cap": "huge"}})))
        self.assertTrue(patch_shape_problems({"yield": {"normal": {"normal": "explode"}}}))
        self.assertTrue(patch_shape_problems({"yield": {"nobody": {"normal": "wait"}}}))

    def test_null_removes_and_compose_keeps_it(self):
        base = {"profiles": {"a": {"class": "background", "window": "01:00-02:00"}}}
        self.assertEqual(apply_patch(base, {"profiles": {"a": {"window": None}}}), {"profiles": {"a": {"class": "background"}}})
        self.assertEqual(apply_patch(base, {"profiles": {"a": None}}), {"profiles": {}})
        merged = compose_patch({"weights": {"w_age": 1}}, {"weights": {"w_fair": 2}, "profiles": {"a": None}})
        self.assertEqual(merged, {"weights": {"w_age": 1, "w_fair": 2}, "profiles": {"a": None}})

    def test_tree_settings_round_trip(self):
        flat = tree_settings(policy_tree({"min_run_seconds": 5, "weights": {"w_size": 1}}, {}))
        self.assertEqual(flat["min_run_seconds"], 5)
        self.assertEqual(flat["weights"], {**DEFAULT_WEIGHTS, "w_size": 1.0})
        self.assertEqual(flat["batch_linger_seconds"], 120)
        self.assertEqual(flat["fair_cap_gpu_seconds"], 14400)


class EstimateTests(unittest.TestCase):
    def state(self, **busy):
        return {"now": 1000.0, "cards": [0, 1], "busy": busy}

    def test_single_card_goes_to_the_card_that_frees_first(self):
        state = self.state(**{})
        state["busy"] = {0: {"until": 1500.0, "why": "job a"}, 1: {"until": 2500.0, "why": "job b"}}
        estimate = estimate_start({"id": "n", "gpus_count": 1, "max_seconds": 100}, state)
        self.assertEqual((estimate["start"], estimate["finish"], estimate["unknown"]), (1500.0, 1600.0, False))

    def test_two_card_job_waits_for_the_later_card(self):
        state = {"now": 1000.0, "cards": [0, 1], "busy": {0: {"until": 1500.0, "why": ""}, 1: {"until": 2500.0, "why": ""}}}
        self.assertEqual(estimate_start({"id": "n", "gpus_count": 2, "max_seconds": 100}, state)["start"], 2500.0)

    def test_jobs_ahead_take_cards_first(self):
        state = {"now": 1000.0, "cards": [0, 1], "busy": {}, "ahead": [{"id": "a", "gpus_count": 2, "max_seconds": 600}]}
        self.assertEqual(estimate_start({"id": "n", "gpus_count": 1, "max_seconds": 60}, state)["start"], 1600.0)
        self.assertEqual(estimate_start({"id": "n", "gpus_count": 1, "max_seconds": 60}, {**state, "ahead": []})["start"], 1000.0)

    def test_unknown_end_is_marked_unknown_and_blocks_what_needs_it(self):
        state = {"now": 1000.0, "cards": [0, 1], "busy": {0: {"until": 1500.0, "why": ""}, 1: {"until": None, "why": "card 1 is used outside the broker"}}}
        jobs = [{"id": "a", "gpus_count": 1, "max_seconds": 100}, {"id": "b", "gpus_count": 2, "max_seconds": 100}, {"id": "c", "gpus_count": 1, "max_seconds": 100}]
        first, second, third = estimate_sequence(state, jobs)
        self.assertFalse(first["unknown"])
        self.assertTrue(second["unknown"])
        self.assertIn("outside the broker", second["reason"])
        self.assertTrue(third["unknown"])

    def test_pinned_cards_dependency_memory_and_not_before(self):
        state = {"now": 1000.0, "cards": [0, 1], "busy": {1: {"until": 1800.0, "why": ""}}, "card_memory": {0: 12000, 1: 24000}}
        self.assertEqual(estimate_start({"id": "n", "gpus_count": 1, "gpu_ids": [1], "max_seconds": 10}, state)["start"], 1800.0)
        self.assertEqual(estimate_start({"id": "n", "gpus_count": 1, "vram_mb": 20000, "max_seconds": 10}, state)["start"], 1800.0)
        self.assertTrue(estimate_start({"id": "n", "gpus_count": 1, "vram_mb": 30000, "max_seconds": 10}, state)["unknown"])
        self.assertEqual(estimate_start({"id": "n", "gpus_count": 1, "max_seconds": 10, "not_before": 1300.0}, state)["start"], 1300.0)
        parent = {"now": 1000.0, "cards": [0, 1], "busy": {}, "finished": {"p": 1700.0}}
        self.assertEqual(estimate_start({"id": "n", "gpus_count": 1, "max_seconds": 10, "after_job": "p"}, parent)["start"], 1700.0)
        self.assertTrue(estimate_start({"id": "n", "gpus_count": 1, "max_seconds": 10, "after_job": "unknown"}, parent)["unknown"])

    def test_deadline_check(self):
        known = {"unknown": False, "start": 0, "finish": 500.0}
        self.assertTrue(misses_deadline(known, 400.0))
        self.assertFalse(misses_deadline(known, 500.0))
        self.assertIsNone(misses_deadline({"unknown": True}, 400.0))
        self.assertIsNone(misses_deadline(known, None))


class LingerTests(unittest.TestCase):
    def test_rule(self):
        self.assertTrue(linger_applies(120, 1000, 1050, 1))
        self.assertFalse(linger_applies(0, 1000, 1050, 1))
        self.assertFalse(linger_applies(120, 1000, 1050, 0))
        self.assertFalse(linger_applies(120, 1000, 1200, 1))
        self.assertFalse(linger_applies(120, 1000, 1050, 1, llm_demand_age=5))
        self.assertTrue(linger_applies(120, 1000, 1050, 1, llm_demand_age=500))
        self.assertFalse(linger_applies(120, 1000, 1050, 1, urgent_waiting=True))

    def test_compatibility(self):
        job = {"class": "background", "gpus_count": 1, "gpu_ids": None}
        self.assertTrue(batch_compatible(job, [0, 1], "background"))
        self.assertFalse(batch_compatible(job, [0, 1], "normal"))
        self.assertFalse(batch_compatible({**job, "gpus_count": 2}, [0], "background"))
        self.assertTrue(batch_compatible({**job, "gpu_ids": "[1]"}, [0, 1], "background"))
        self.assertFalse(batch_compatible({**job, "gpu_ids": "[1]"}, [0], "background"))
        self.assertFalse(batch_compatible({**job, "vram_mb": 20000}, [0], "background", lambda card: 12000))


class TopicTests(unittest.TestCase):
    def test_read_topic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "env"
            path.write_text("SERVICES=a\nTOPIC='abc-123'\n", encoding="utf-8")
            self.assertEqual(read_topic(path), "abc-123")
            self.assertIsNone(read_topic(Path(tmp) / "missing"))
            path.write_text("OTHER=1\n", encoding="utf-8")
            self.assertIsNone(read_topic(path))


class Stage3Base(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.broker = FakeBroker()
        self.runner = FakeRunner(self.dir)
        self.probe = FakeProbe()
        self.sent = []
        self.queues = []
        self.queue = self.make_queue()

    def make_queue(self, **settings):
        config = {"gpu_queue": {"state_dir": str(self.dir), "db_path": str(self.dir / "queue.sqlite3"), "probe_seconds": 0, "renew_seconds": 0, "poll_seconds": 0.05, "card_preference": [1, 0], "min_run_seconds": 0, "batch_linger_seconds": 0, **settings}}

        async def waker(job):
            return None

        async def notifier(title, message, priority="default"):
            self.sent.append((title, message))

        queue = GpuQueue(self.broker, config, runner=self.runner, probe=self.probe, waker=waker, notifier=notifier)
        self.queues.append(queue)
        return queue

    async def asyncTearDown(self):
        for queue in self.queues:
            await queue.close()
        self.tmp.cleanup()

    async def settle(self, rounds=4, queue=None):
        queue = queue or self.queue
        for _ in range(rounds):
            await queue.tick()
            if queue.start_task is not None:
                await queue.start_task
            for task in list(queue.kill_tasks.values()):
                await task

    async def submit(self, **spec):
        return await self.queue.submit({"command": "python train.py", "cwd": self.tmp.name, "max_runtime": "1h", **spec})

    def use_clock(self):
        self.clock = [time.time()]
        self.queue.clock = lambda: self.clock[0]
        return self.clock

    def events(self, kind, job_id=None):
        rows = self.queue.db.execute("SELECT job_id,detail FROM queue_events WHERE kind=?", (kind,)).fetchall()
        return [json.loads(row["detail"] or "{}") for row in rows if job_id is None or row["job_id"] == job_id]

    def unit_of(self, job_id):
        return self.queue.job(job_id)["unit"]


class ProfileQueueTests(Stage3Base):
    PROFILES = {"autonomous-agent": {"class": "background", "preemptible": True, "always_preemptible": True},
                "nightly": {"class": "background", "window": "01:00-08:00", "signal_before": 300, "preemptible": True, "retries": 1},
                "quick": {"class": "normal", "llm_idle_seconds": 5},
                "soft": {"class": "background", "deadline": "24h", "escalate_to": "normal"}}

    async def asyncSetUp(self):
        await super().asyncSetUp()
        await self.queue.close()
        self.queue = self.make_queue(profiles=self.PROFILES)

    async def test_profile_fills_fields_and_is_stored(self):
        job = await self.submit(profile="nightly")
        stored = self.queue.job(job["id"])
        self.assertEqual((stored["class"], stored["run_window"], stored["signal_before_seconds"], stored["preemptible"], stored["retries"], stored["profile"]), ("background", "01:00-08:00", 300, 1, 1, "nightly"))
        self.assertEqual(job["profile"], "nightly")

    async def test_always_preemptible_survives_repeated_preemption(self):
        job = await self.submit(profile="autonomous-agent", gpus=2)
        for _ in range(4):
            await self.settle()
            current = self.queue.job(job["id"])
            self.assertEqual(current["state"], "running")
            self.runner.exit_on_term[current["unit"]] = 143
            self.queue.admission_blocked({"model": "qwen"}, {})
            await asyncio.sleep(0)
            await self.settle()
            self.queue.llm_demand_at = time.monotonic() - 10000
        current = self.queue.job(job["id"])
        self.assertEqual((current["preemptions"], current["preemptible"], current["always_preemptible"]), (4, 1, 1))
        self.assertEqual(self.events("preemption_limit", job["id"]), [])

    async def test_always_preemptible_rejects_class_and_escalation_overrides(self):
        for options in ({"class": "normal"}, {"preemptible": False}, {"deadline": "1h"}, {"escalate_to": "normal"}):
            with self.assertRaises(HTTPException):
                await self.submit(profile="autonomous-agent", **options)
        job = await self.submit(profile="autonomous-agent")
        with self.assertRaises(HTTPException):
            await self.queue.change(job["id"], {"class": "normal"})

    async def test_always_preemptible_dry_run(self):
        result = await self.submit(profile="autonomous-agent", gpus=2, dry_run=True)
        self.assertTrue(result["always_preemptible"])
        self.assertTrue(result["preemptible"])
        self.assertEqual(result["effective_class"], "background")
        self.assertFalse(result["created"])

    async def test_explicit_options_win(self):
        job = await self.submit(profile="nightly", **{"class": "normal"}, window="02:00-03:00", retries=0, preemptible=False)
        stored = self.queue.job(job["id"])
        self.assertEqual((stored["class"], stored["run_window"], stored["retries"], stored["preemptible"]), ("normal", "02:00-03:00", 0, 0))

    async def test_profile_deadline_is_relative_to_submit(self):
        before = time.time()
        job = await self.submit(profile="soft")
        stored = self.queue.job(job["id"])
        self.assertAlmostEqual(stored["deadline"], before + 86400, delta=5)
        self.assertEqual(stored["escalate_to"], "normal")

    async def test_profile_escalate_to_below_an_explicit_class_is_dropped(self):
        job = await self.submit(profile="soft", **{"class": "now"})
        stored = self.queue.job(job["id"])
        self.assertEqual((stored["class"], stored["escalate_to"]), ("now", None))

    async def test_profile_signal_longer_than_max_is_dropped(self):
        job = await self.submit(profile="nightly", max_runtime="2m")
        self.assertIsNone(self.queue.job(job["id"])["signal_before_seconds"])

    async def test_unknown_profile_is_a_validation_error(self):
        with self.assertRaises(HTTPException) as caught:
            await self.submit(profile="nope")
        self.assertEqual((caught.exception.status_code, caught.exception.detail["code"]), (422, "unknown_profile"))
        self.assertIn("nightly", caught.exception.detail["known"])
        self.assertEqual(self.queue.list_jobs("all"), [])

    async def test_profile_llm_idle_applies_in_the_gate(self):
        self.broker.loaded = 1
        self.broker.last_model_activity = time.monotonic() - 10
        plain = await self.submit(name="plain")
        await self.settle()
        self.assertEqual(self.queue.job(plain["id"])["state"], "queued")
        await self.queue.cancel(plain["id"])
        quick = await self.submit(name="quick", profile="quick")
        await self.settle()
        self.assertEqual(self.queue.job(quick["id"])["state"], "running")

    async def test_profile_age_after_seconds_applies_to_its_jobs_only(self):
        await self.queue.close()
        self.queue = self.make_queue(profiles={"aging": {"class": "background", "age_after_seconds": 100}})
        clock = self.use_clock()
        plain = await self.submit(**{"class": "background"})
        aged = await self.submit(profile="aging")
        clock[0] += 150
        self.assertEqual(self.queue.public(self.queue.job(plain["id"]))["effective_class"], "background")
        self.assertEqual(self.queue.public(self.queue.job(aged["id"]))["effective_class"], "normal")


class PolicyQueueTests(Stage3Base):
    async def test_view_lists_effective_settings(self):
        view = self.queue.policy_view()
        self.assertEqual(view["weights"], DEFAULT_WEIGHTS)
        self.assertEqual(view["limits"]["max_preemptions"], 3)
        self.assertEqual(view["throughput"]["batch_linger_seconds"], 0)
        self.assertEqual(view["yield"]["normal"]["background"], "preempt")
        self.assertEqual(view["override"], {})

    async def test_patch_applies_live_and_persists_across_instances(self):
        view = self.queue.change_policy({"weights": {"w_age": 2}, "limits": {"max_preemptions": 7}, "profiles": {"night2": {"class": "background", "window": "02:00-06:00"}}, "yield": {"normal": {"normal": "preempt"}}})
        self.assertEqual(view["weights"]["w_age"], 2)
        self.assertEqual(self.queue.weights["w_age"], 2)
        self.assertEqual(self.queue.max_preemptions, 7)
        self.assertTrue(self.queue.policy.can_preempt("normal", "normal"))
        job = await self.submit(profile="night2")
        self.assertEqual(self.queue.job(job["id"])["run_window"], "02:00-06:00")
        self.assertTrue((self.dir / "policy.json").exists())
        second = self.make_queue()
        again = second.policy_view()
        self.assertEqual(again["weights"]["w_age"], 2)
        self.assertEqual(again["limits"]["max_preemptions"], 7)
        self.assertEqual(again["profiles"]["night2"]["window"], "02:00-06:00")
        self.assertTrue(second.policy.can_preempt("normal", "normal"))
        self.assertEqual(second.max_preemptions, 7)

    async def test_override_beats_the_toml_value_and_null_resets(self):
        await self.queue.close()
        self.queue = self.make_queue(max_preemptions=9, profiles={"keep": {"class": "background"}})
        self.assertEqual(self.queue.max_preemptions, 9)
        self.queue.change_policy({"limits": {"max_preemptions": 2}})
        self.assertEqual(self.make_queue(max_preemptions=9).max_preemptions, 2)
        self.queue.change_policy({"limits": {"max_preemptions": None}, "profiles": {"keep": None}})
        self.assertEqual(self.queue.max_preemptions, 3)
        self.assertNotIn("keep", self.queue.policy_view()["profiles"])
        third = self.make_queue(max_preemptions=9, profiles={"keep": {"class": "background"}})
        self.assertEqual(third.max_preemptions, 3)
        self.assertNotIn("keep", third.policy_view()["profiles"])

    async def test_invalid_patches_change_nothing(self):
        for patch in ({"weights": {"w_x": 1}}, {"nope": 1}, {"limits": {"max_preemptions": -2}}, {"profiles": {"a": {"class": "huge"}}}, {"weights": {"w_age": "x"}}, {}, [1]):
            with self.assertRaises(HTTPException) as caught:
                self.queue.change_policy(patch)
            self.assertEqual((caught.exception.status_code, caught.exception.detail["code"]), (422, "invalid_policy"))
        self.assertFalse((self.dir / "policy.json").exists())
        self.assertEqual(self.queue.weights, DEFAULT_WEIGHTS)

    async def test_a_broken_override_file_is_ignored_with_an_event(self):
        (self.dir / "policy.json").write_text('{"weights": {"w_x": 1}}', encoding="utf-8")
        queue = self.make_queue()
        self.assertEqual(queue.weights, DEFAULT_WEIGHTS)
        rows = queue.db.execute("SELECT kind FROM queue_events WHERE kind='policy_override_ignored'").fetchall()
        self.assertEqual(len(rows), 1)

    async def test_weights_change_the_start_order_live(self):
        self.probe.occupy(0)
        self.probe.occupy(1)
        old = await self.submit(name="old")
        newer = await self.submit(name="newer", priority=1)
        self.assertEqual([job["name"] for job in self.queue.ordered_queue()], ["newer", "old"])
        self.queue.change_policy({"weights": {"w_age": 100000000.0, "w_manual": 0}})
        self.clock = [time.time() + 7200]
        self.queue.clock = lambda: self.clock[0]
        self.assertEqual([job["name"] for job in self.queue.ordered_queue()], ["old", "newer"])
        self.assertEqual(old["name"], "old")

    async def test_priority_still_dominates_with_default_weights(self):
        self.probe.occupy(0)
        self.probe.occupy(1)
        first = await self.submit(name="first")
        urgent = await self.submit(name="urgent", priority=1)
        self.assertEqual([job["id"] for job in self.queue.ordered_queue()], [urgent["id"], first["id"]])


class EstimateQueueTests(Stage3Base):
    async def start_blocker(self):
        job = await self.submit(name="blocker", gpus=2, hold=0)
        await self.settle()
        self.assertEqual(self.queue.job(job["id"])["state"], "running")
        return job

    def table_count(self):
        return self.queue.db.execute("SELECT COUNT(*) FROM queue_jobs").fetchone()[0]

    async def test_dry_run_creates_nothing_and_predicts(self):
        blocker = await self.start_blocker()
        before_dirs = sorted(path.name for path in self.dir.iterdir())
        before_rows = self.table_count()
        events_before = self.queue.db.execute("SELECT COUNT(*) FROM queue_events").fetchone()[0]
        report = await self.submit(dry_run=True, gpus=2)
        self.assertTrue(report["dry_run"])
        self.assertFalse(report["created"])
        started = self.queue.job(blocker["id"])["started"]
        self.assertAlmostEqual(report["eta"]["start"], started + 3600, delta=5)
        self.assertAlmostEqual(report["eta"]["finish"], started + 7200, delta=5)
        self.assertIsNone(report["will_miss_deadline"])
        self.assertEqual(self.table_count(), before_rows)
        self.assertEqual(sorted(path.name for path in self.dir.iterdir()), before_dirs)
        self.assertEqual(self.queue.db.execute("SELECT COUNT(*) FROM queue_events").fetchone()[0], events_before)

    async def test_dry_run_with_deadline_says_whether_it_will_be_missed(self):
        await self.start_blocker()
        late = await self.submit(dry_run=True, deadline="30m")
        self.assertIs(late["will_miss_deadline"], True)
        self.assertIn("warning", late)
        fine = await self.submit(dry_run=True, deadline="3h")
        self.assertIs(fine["will_miss_deadline"], False)
        self.assertNotIn("warning", fine)
        self.assertEqual(self.table_count(), 1)

    async def test_dry_run_still_validates(self):
        with self.assertRaises(HTTPException):
            await self.submit(dry_run=True, profile="nope")
        with self.assertRaises(HTTPException):
            await self.submit(dry_run=True, deadline="nonsense")
        with self.assertRaises(HTTPException):
            await self.submit(dry_run="yes")

    async def test_dry_run_counts_jobs_ahead_and_priority(self):
        await self.start_blocker()
        ahead = await self.submit(name="ahead", gpus=2)
        behind = await self.submit(dry_run=True, gpus=2)
        first = await self.submit(dry_run=True, gpus=2, priority=50)
        self.assertAlmostEqual(behind["eta"]["start"] - first["eta"]["start"], 3600, delta=5)
        self.assertEqual(self.queue.public(self.queue.job(ahead["id"]))["eta"]["start"], first["eta"]["start"])

    async def test_real_submit_warns_when_the_deadline_will_be_missed(self):
        await self.start_blocker()
        late = await self.submit(deadline="30m")
        self.assertIn("warning", late)
        self.assertIs(late["will_miss_deadline"], True)
        fine = await self.submit(deadline="3h")
        self.assertNotIn("warning", fine)
        self.assertEqual(self.queue.job(late["id"])["state"], "queued")

    async def test_queued_jobs_show_an_eta_and_started_jobs_do_not(self):
        blocker = await self.start_blocker()
        queued = await self.submit(name="later")
        item = self.queue.public(self.queue.job(queued["id"]))
        self.assertFalse(item["eta"]["unknown"])
        self.assertIsNotNone(item["eta"]["start"])
        self.assertNotIn("eta", self.queue.public(self.queue.job(blocker["id"])))
        listed = {job["id"]: job for job in self.queue.list_jobs("active")}
        self.assertIn("eta", listed[queued["id"]])

    async def test_foreign_reservation_gives_an_eta_and_names_its_end_in_the_reason(self):
        self.broker.reservations["r1"] = {"owner": "studio", "gpus": [0, 1], "expires": time.time() + 600}
        job = await self.submit()
        await self.settle()
        item = self.queue.public(self.queue.job(job["id"]))
        self.assertIn("reserved by studio until", item["reason"])
        self.assertIn("unless it is renewed", item["reason"])
        self.assertFalse(item["eta"]["unknown"])
        self.assertAlmostEqual(item["eta"]["start"], time.time() + 600, delta=10)

    async def test_card_used_outside_the_broker_makes_the_eta_unknown(self):
        self.probe.occupy(0)
        self.probe.occupy(1)
        job = await self.submit()
        await self.settle()
        item = self.queue.public(self.queue.job(job["id"]))
        self.assertTrue(item["eta"]["unknown"])
        self.assertIn("outside the broker", item["eta"]["reason"])

    async def test_reserve_refused_is_logged_once_per_interval(self):
        clock = self.use_clock()
        await self.queue.close()
        self.queue = self.make_queue(reserve_refused_log_seconds=300)
        clock = self.use_clock()

        async def refuse(*args, **kwargs):
            raise HTTPException(409, {"code": "gpu_admission_busy"})

        self.broker.reserve_photo_gpu = refuse
        job = await self.submit(hold=0)
        for _ in range(6):
            self.queue.retry_after.clear()
            await self.settle(1)
            clock[0] += 20
        self.assertEqual(len(self.events("reserve_refused", job["id"])), 1)
        clock[0] += 400
        self.queue.retry_after.clear()
        await self.settle(1)
        self.assertEqual(len(self.events("reserve_refused", job["id"])), 2)


class WarningTests(Stage3Base):
    async def setup_blocked(self, **settings):
        await self.queue.close()
        self.queue = self.make_queue(**settings)
        self.use_clock()
        blocker = await self.submit(name="blocker", gpus=2, hold=0)
        await self.settle()
        self.assertEqual(self.queue.job(blocker["id"])["state"], "running")

    async def test_deadline_warning_is_sent_once(self):
        await self.setup_blocked(warn_enabled=True, warn_check_seconds=300, warn_wait_seconds=10 ** 6)
        late = await self.submit(name="late", deadline="30m")
        await self.settle()
        self.assertEqual(self.sent, [])
        self.clock[0] += 301
        await self.settle()
        self.assertEqual(len(self.sent), 1)
        self.assertIn(late["id"], self.sent[0][1])
        self.assertIn("deadline", self.sent[0][0])
        self.clock[0] += 301
        await self.settle()
        self.clock[0] += 301
        await self.settle()
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.queue.job(late["id"])["warned"], "deadline")
        self.assertEqual(self.events("warning_sent", late["id"]), [{"warning": "deadline"}])
        self.assertEqual(self.events("warn_check_failed"), [])

    async def test_wait_warning_is_sent_once_and_separately(self):
        await self.setup_blocked(warn_enabled=True, warn_check_seconds=60, warn_wait_seconds=1000)
        job = await self.submit(name="slow")
        await self.settle()
        self.assertEqual(self.sent, [])
        self.clock[0] += 1500
        await self.settle()
        self.assertEqual(len(self.sent), 1)
        self.assertIn("waits long", self.sent[0][0])
        self.clock[0] += 500
        await self.settle()
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.queue.job(job["id"])["warned"], "wait")

    async def test_checks_are_spaced(self):
        await self.setup_blocked(warn_enabled=True, warn_check_seconds=300, warn_wait_seconds=10 ** 6)
        await self.settle()
        stamp = self.queue.last_warn_check
        self.clock[0] += 100
        await self.settle()
        self.assertEqual(self.queue.last_warn_check, stamp)
        self.clock[0] += 250
        await self.settle()
        self.assertGreater(self.queue.last_warn_check, stamp)

    async def test_nothing_is_sent_when_disabled(self):
        await self.setup_blocked(warn_wait_seconds=10)
        await self.submit(name="late", deadline="30m")
        self.clock[0] += 5000
        await self.settle()
        self.assertEqual(self.sent, [])
        self.assertIsNone(self.queue.job(self.queue.list_jobs("active")[0]["id"])["warned"])

    async def test_enabling_it_live_through_the_policy(self):
        await self.setup_blocked(warn_wait_seconds=10 ** 6)
        await self.submit(name="late", deadline="30m")
        await self.settle()
        self.assertEqual(self.sent, [])
        self.queue.change_policy({"notify": {"warn_enabled": True}})
        self.clock[0] += 301
        await self.settle()
        self.assertEqual(len(self.sent), 1)

    async def test_failed_send_is_retried_at_the_next_check(self):
        await self.setup_blocked(warn_enabled=True, warn_check_seconds=60, warn_wait_seconds=10 ** 6)
        calls = []

        def broken(title, message, priority="default"):
            calls.append(message)
            if len(calls) == 1:
                raise RuntimeError("ntfy down")

        self.queue.notifier = broken
        job = await self.submit(name="late", deadline="30m")
        self.clock[0] += 61
        await self.settle()
        self.assertIsNone(self.queue.job(job["id"])["warned"])
        self.assertEqual(len(self.events("warn_failed", job["id"])), 1)
        self.clock[0] += 61
        await self.settle()
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.queue.job(job["id"])["warned"], "deadline")


class RetryTests(Stage3Base):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        await self.queue.close()
        self.queue = self.make_queue(retry_backoff_seconds=60)
        self.use_clock()

    async def fail_once(self, job_id, code=1):
        self.runner.finish(self.unit_of(job_id), code)
        await self.settle()

    async def test_success_after_one_failure(self):
        job = await self.submit(retries=2, hold=0)
        await self.settle()
        await self.fail_once(job["id"])
        current = self.queue.job(job["id"])
        self.assertEqual((current["state"], current["retry_count"], current["attempts"]), ("queued", 1, 1))
        self.assertIn("starts after", self.queue.public(current)["reason"])
        self.assertGreater(current["gpu_seconds"], -1)
        await self.settle()
        self.assertEqual(self.queue.job(job["id"])["state"], "queued")
        self.clock[0] += 61
        await self.settle()
        current = self.queue.job(job["id"])
        self.assertEqual((current["state"], current["attempts"]), ("running", 2))
        self.assertEqual(self.runner.launched[-1][1]["GPUQ_ATTEMPT"], "2")
        self.runner.finish(self.unit_of(job["id"]), 0)
        await self.settle()
        self.assertEqual(self.queue.job(job["id"])["state"], "succeeded")
        self.assertEqual(self.events("retry_scheduled", job["id"])[0]["retry"], 1)

    async def test_exhaustion_ends_failed_and_backoff_doubles(self):
        job = await self.submit(retries=2, hold=0)
        await self.settle()
        for _ in range(2):
            await self.fail_once(job["id"])
            self.clock[0] += 1000
            await self.settle()
        self.assertEqual(self.queue.job(job["id"])["state"], "running")
        await self.fail_once(job["id"], 3)
        current = self.queue.job(job["id"])
        self.assertEqual((current["state"], current["exit_code"], current["attempts"]), ("failed", 3, 3))
        self.assertEqual([item["backoff_seconds"] for item in self.events("retry_scheduled", job["id"])], [60, 120])
        self.assertEqual(self.broker.reservations, {})

    async def test_failed_attempts_count_in_usage(self):
        job = await self.submit(retries=1, hold=0)
        await self.settle()
        self.queue.update(job["id"], started=self.clock[0] - 500)
        await self.fail_once(job["id"])
        current = self.queue.job(job["id"])
        self.assertGreaterEqual(current["gpu_seconds"], 400)
        self.assertGreater(self.queue.usage_table().get(self.queue.job(job["id"])["project"], 0), 100)

    async def test_no_retry_without_the_option(self):
        job = await self.submit(hold=0)
        await self.settle()
        await self.fail_once(job["id"])
        self.assertEqual(self.queue.job(job["id"])["state"], "failed")

    async def test_cancel_is_not_retried(self):
        job = await self.submit(retries=3, hold=0, grace=1)
        await self.settle()
        self.runner.exit_on_term[self.unit_of(job["id"])] = 143
        await self.queue.cancel(job["id"])
        await self.settle()
        self.assertEqual(self.queue.job(job["id"])["state"], "cancelled")
        self.assertEqual(self.events("retry_scheduled", job["id"]), [])

    async def test_timeout_is_not_retried(self):
        job = await self.submit(retries=3, hold=0)
        await self.settle()
        (self.dir / job["id"] / "service-result").write_text("timeout")
        await self.fail_once(job["id"], 137)
        self.assertEqual(self.queue.job(job["id"])["state"], "timed_out")
        self.assertEqual(self.events("retry_scheduled", job["id"]), [])

    async def test_exit_143_is_not_retried(self):
        job = await self.submit(retries=3, hold=0)
        await self.settle()
        await self.fail_once(job["id"], 143)
        self.assertEqual(self.queue.job(job["id"])["state"], "failed")

    async def test_dependency_failure_is_not_retried(self):
        parent = await self.submit(hold=0)
        child = await self.submit(after=parent["id"], retries=3, hold=0)
        await self.settle()
        await self.fail_once(parent["id"])
        await self.settle()
        self.assertEqual(self.queue.job(parent["id"])["state"], "failed")
        self.assertEqual(self.queue.job(child["id"])["state"], "cancelled")
        self.assertEqual(self.events("retry_scheduled", child["id"]), [])

    async def test_retries_can_be_changed_and_are_validated(self):
        job = await self.submit(hold=0)
        await self.queue.change(job["id"], {"retries": 2})
        self.assertEqual(self.queue.job(job["id"])["retries"], 2)
        with self.assertRaises(HTTPException):
            await self.queue.change(job["id"], {"retries": 99})
        with self.assertRaises(HTTPException):
            await self.submit(retries=-1)
        with self.assertRaises(HTTPException):
            await self.submit(retries=True)

    async def test_backoff_job_does_not_block_others(self):
        job = await self.submit(retries=1, hold=0, gpus=2)
        await self.settle()
        await self.fail_once(job["id"])
        other = await self.submit(name="other", hold=0, gpus=2)
        await self.settle()
        self.assertEqual(self.queue.job(other["id"])["state"], "running")


class BatchTests(Stage3Base):
    async def start_pair(self, linger):
        await self.queue.close()
        self.queue = self.make_queue(batch_linger_seconds=linger)
        first = await self.submit(name="first", gpus=2, session_id=SESS_A, project="one", **{"class": "background"})
        second = await self.submit(name="second", session_id=SESS_B, project="two", **{"class": "background"})
        await self.settle()
        self.assertEqual(self.queue.job(first["id"])["state"], "running")
        self.assertEqual(self.queue.job(second["id"])["state"], "queued")
        return first, second

    async def test_next_job_of_the_class_starts_back_to_back_while_the_llm_is_loaded(self):
        first, second = await self.start_pair(120)
        self.broker.loaded = 1
        self.broker.last_model_activity = time.monotonic()
        reservations = self.broker.reserve_calls
        self.runner.finish(self.unit_of(first["id"]), 0)
        await self.settle()
        self.assertEqual(self.queue.job(second["id"])["state"], "running")
        self.assertEqual(self.broker.reserve_calls, reservations)
        self.assertEqual(len(self.events("batch_hold_started", first["id"])), 1)

    async def test_without_linger_the_llm_gate_holds_the_second_job_back(self):
        first, second = await self.start_pair(0)
        self.broker.loaded = 1
        self.broker.last_model_activity = time.monotonic()
        self.runner.finish(self.unit_of(first["id"]), 0)
        await self.settle()
        self.assertEqual(self.queue.job(second["id"])["state"], "queued")
        self.assertEqual(self.events("batch_hold_started"), [])

    async def test_an_llm_request_releases_the_batch_hold_at_once(self):
        first, second = await self.start_pair(120)
        self.runner.finish(self.unit_of(first["id"]), 0)

        async def nothing():
            return None

        self.queue.dispatch = nothing
        await self.settle(1)
        self.assertIn(f"batch:{first['id']}", self.queue.holds)
        self.queue.admission_blocked({"model": "qwen"}, {})
        await asyncio.sleep(0.05)
        self.assertEqual(self.queue.holds, {})
        self.assertEqual(self.broker.reservations, {})

    async def test_the_hold_ends_after_the_linger(self):
        first, second = await self.start_pair(120)
        clock = self.use_clock()
        self.runner.finish(self.unit_of(first["id"]), 0)

        async def nothing():
            return None

        self.queue.dispatch = nothing
        await self.settle(1)
        self.assertIn(f"batch:{first['id']}", self.queue.holds)
        clock[0] += 121
        await self.settle(1)
        self.assertEqual(self.queue.holds, {})

    async def test_no_hold_when_nothing_compatible_is_waiting(self):
        await self.queue.close()
        self.queue = self.make_queue(batch_linger_seconds=120)
        job = await self.submit(name="only", session_id=SESS_A, hold=0, **{"class": "background"})
        await self.settle()
        self.runner.finish(self.unit_of(job["id"]), 0)
        await self.settle()
        self.assertEqual(self.queue.holds, {})
        self.assertEqual(self.broker.reservations, {})

    async def test_other_class_does_not_use_the_hold_and_a_higher_class_releases_it(self):
        await self.queue.close()
        self.queue = self.make_queue(batch_linger_seconds=120)
        first = await self.submit(name="first", gpus=2, session_id=SESS_A, project="one", **{"class": "background"})
        second = await self.submit(name="second", session_id=SESS_B, project="two", **{"class": "background"})
        await self.settle()
        urgent = await self.submit(name="urgent", session_id=SESS_B, project="two")
        self.runner.finish(self.unit_of(first["id"]), 0)
        await self.settle()
        self.assertEqual(self.queue.job(urgent["id"])["state"], "running")
        self.assertEqual(self.queue.job(second["id"])["state"], "running")

    async def test_the_batch_hold_does_not_survive_a_failed_renewal(self):
        first, second = await self.start_pair(120)
        original = self.broker.renew_photo_gpu
        calls = {"count": 0}

        async def flaky(reservation_id, ttl_seconds=900):
            calls["count"] += 1
            raise HTTPException(404, {"code": "photo_gpu_reservation_not_active"})

        self.broker.renew_photo_gpu = flaky
        self.runner.finish(self.unit_of(first["id"]), 0)
        await self.settle(1)
        self.assertEqual(self.queue.holds, {})
        self.broker.renew_photo_gpu = original


class MigrationTests(Stage3Base):
    async def test_stage_two_database_is_upgraded_in_place(self):
        job = await self.submit(name="old", hold=0, **{"class": "background"})
        await self.queue.close()
        self.queues.remove(self.queue)
        self.queue.db.close()
        connection = sqlite3.connect(self.dir / "queue.sqlite3", isolation_level=None)
        for column in ("profile", "retries", "retry_count", "not_before", "warned"):
            connection.execute(f"ALTER TABLE queue_jobs DROP COLUMN {column}")
        names = {item[1] for item in connection.execute("PRAGMA table_info(queue_jobs)").fetchall()}
        self.assertTrue({"profile", "retries", "retry_count", "not_before", "warned"}.isdisjoint(names))
        connection.close()
        upgraded = self.make_queue()
        names = {item["name"] for item in upgraded.db.execute("PRAGMA table_info(queue_jobs)").fetchall()}
        self.assertTrue({"profile", "retries", "retry_count", "not_before", "warned"} <= names)
        stored = upgraded.job(job["id"])
        self.assertEqual((stored["retries"], stored["retry_count"], stored["profile"], stored["warned"], stored["not_before"]), (0, 0, None, None, None))
        item = upgraded.public(stored)
        self.assertEqual((item["retries"], item["profile"]), (0, None))
        self.queue = upgraded
        again = await self.submit(name="new", retries=1)
        self.assertEqual(upgraded.job(again["id"])["retries"], 1)
        self.assertEqual(len(upgraded.ordered_queue()), 2)
        await self.settle()


class CliAndApiTests(Stage3Base):
    def load_cli(self):
        import importlib.machinery
        import importlib.util
        loader = importlib.machinery.SourceFileLoader("gpuq_cli", str(ROOT / "bin" / "gpuq"))
        spec = importlib.util.spec_from_loader("gpuq_cli", loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        return module

    def test_policy_pairs_become_a_nested_patch(self):
        cli = self.load_cli()
        patch = cli.policy_patch(["weights.w_age=2", "profiles.nightly.window=02:00-06:00", "limits.now_ignores_min_run=true", "profiles.old=none", "notify.warn_wait_seconds=3600", "profiles.deadline-soft.deadline=12h"])
        self.assertEqual(patch, {"weights": {"w_age": 2}, "profiles": {"nightly": {"window": "02:00-06:00"}, "old": None, "deadline-soft": {"deadline": "12h"}}, "limits": {"now_ignores_min_run": True}, "notify": {"warn_wait_seconds": 3600}})
        self.assertEqual(patch_shape_problems(patch), [])

    def test_eta_text(self):
        cli = self.load_cli()
        self.assertEqual(cli.eta_text(None), "")
        self.assertEqual(cli.eta_text({"unknown": True}), ", eta unknown")
        self.assertTrue(cli.eta_text({"unknown": False, "start": time.time()}).startswith(", eta "))

    def test_submit_help_lists_the_new_options(self):
        import subprocess
        import sys
        result = subprocess.run([sys.executable, str(ROOT / "bin" / "gpuq"), "submit", "--help"], capture_output=True, text=True, timeout=30)
        for option in ("--profile", "--retries", "--dry-run"):
            self.assertIn(option, result.stdout)
        result = subprocess.run([sys.executable, str(ROOT / "bin" / "gpuq"), "policy", "set", "--help"], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    async def test_http_routes_and_mcp_tool_share_the_queue_policy(self):
        import app as broker_app
        paths = {(method, route.path) for route in broker_app.app.routes for method in getattr(route, "methods", ())}
        self.assertIn(("GET", "/v1/queue/policy"), paths)
        self.assertIn(("PATCH", "/v1/queue/policy"), paths)
        original = broker_app.job_queue
        broker_app.job_queue = self.queue
        try:
            view = await broker_app.queue_policy()
            self.assertEqual(view["weights"], DEFAULT_WEIGHTS)
            changed = await broker_app.queue_policy_patch({"weights": {"w_size": 3}})
            self.assertEqual(changed["weights"]["w_size"], 3)
            with self.assertRaises(HTTPException):
                await broker_app.queue_policy_patch({"bogus": 1})
            tool = await broker_app.gpu_queue_policy({"limits": {"max_preemptions": 4}})
            self.assertEqual(tool["limits"]["max_preemptions"], 4)
            self.assertEqual((await broker_app.gpu_queue_policy())["limits"]["max_preemptions"], 4)
        finally:
            broker_app.job_queue = original


if __name__ == "__main__":
    unittest.main()
