import time
import unittest
from datetime import datetime

import resources
from resources import Policy, chunk_for, decayed_point, decayed_seconds, effective_class, escalation, in_window, llm_gate_reason, lost_work, normalize_window, owner_of, parse_deadline, parse_window, plan_preemption, rate_limit_reached, recent_stamps, unload_limit_reason


def job(**extra):
    base = {"class": "background", "submitted": 1000.0, "deadline": None, "escalate_to": None, "deadline_from": None, "after_job": None}
    base.update(extra)
    return base


class OwnerTests(unittest.TestCase):
    def test_plain_project_is_its_own_owner(self):
        self.assertEqual(owner_of({"project": "soul", "session_cwd": "/x/other"}), "soul")

    def test_agent_project_charges_the_session_project(self):
        self.assertEqual(owner_of({"project": "agent-ab12", "cwd": "/w/agent-ab12", "session_cwd": "/home/a/Projects/soul"}), "soul")

    def test_agent_in_a_claude_worktree_is_charged_to_the_repository(self):
        item = {"project": "agent-a6be", "cwd": "/home/a/Projects/oculus/.claude/worktrees/agent-a6be/sub", "session_cwd": "/home/a/Projects/oculus/.claude/worktrees/agent-a6be/sub"}
        self.assertEqual(owner_of(item), "oculus")
        self.assertEqual(owner_of({**item, "session_cwd": None}), "oculus")

    def test_agent_without_known_session_keeps_raw_project(self):
        self.assertEqual(owner_of({"project": "agent-ab12", "cwd": "/w/agent-ab12", "session_cwd": "/w/agent-ab12"}), "agent-ab12")
        self.assertEqual(owner_of({"project": "agent-ab12", "cwd": "/w/x", "session_cwd": None}), "agent-ab12")
        self.assertEqual(owner_of({"project": "agent-ab12", "cwd": "/w/x", "session_cwd": "/p/agent-other"}), "agent-ab12")


class DecayTests(unittest.TestCase):
    def test_usage_halves_after_one_half_life(self):
        fresh = decayed_seconds(900, 1000, 1000, 86400)
        aged = decayed_seconds(900, 1000, 1000 + 86400, 86400)
        self.assertAlmostEqual(fresh, 100, delta=0.1)
        self.assertAlmostEqual(aged, fresh / 2, delta=0.1)

    def test_old_work_is_never_cut_off_abruptly(self):
        before = decayed_seconds(0, 3600, 86400 - 1, 86400)
        after = decayed_seconds(0, 3600, 86400 + 1, 86400)
        self.assertAlmostEqual(before, after, delta=1)

    def test_point_penalty_decays(self):
        self.assertAlmostEqual(decayed_point(600, 0, 43200, 43200), 300)
        self.assertEqual(decayed_point(600, 100, 100, 86400), 600)


class EffectiveClassTests(unittest.TestCase):
    def test_stored_class_without_deadline_or_aging(self):
        self.assertEqual(effective_class(job(), 10 ** 7, {}, 3600), "background")

    def test_aging_is_disabled_by_default(self):
        self.assertEqual(effective_class(job(), 1000 + 30 * 86400, {"age_step_seconds": 60}, 3600), "background")

    def test_aging_rises_one_step_per_step_and_stops_at_cap(self):
        settings = {"age_after_seconds": 3600, "age_step_seconds": 3600}
        self.assertEqual(effective_class(job(), 1000 + 3599, settings, 60), "background")
        self.assertEqual(effective_class(job(), 1000 + 3600, settings, 60), "normal")
        self.assertEqual(effective_class(job(), 1000 + 3600 * 5, settings, 60), "normal")

    def test_cap_never_lowers_a_stored_class(self):
        settings = {"age_after_seconds": 1, "escalation_cap": "background"}
        self.assertEqual(effective_class(job(**{"class": "normal"}), 10 ** 6, settings, 60), "normal")

    def test_deadline_not_yet_due(self):
        item = job(deadline=100000.0)
        self.assertEqual(effective_class(item, 100000 - 3600 - 900 - 1, {}, 3600), "background")
        self.assertEqual(escalation(item, 5000, {}, 3600), ("background", False))

    def test_deadline_due_raises_one_step_immediately(self):
        item = job(deadline=100000.0)
        self.assertEqual(escalation(item, 100000 - 3600 - 900, {}, 3600), ("normal", True))

    def test_cap_normal_blocks_now_even_when_long_overdue(self):
        item = job(deadline=100000.0)
        self.assertEqual(effective_class(item, 100000 + 10 * 86400, {}, 3600), "normal")

    def test_now_only_when_the_job_or_config_allows_it(self):
        item = job(deadline=100000.0, escalate_to="now")
        due = 100000 - 3600 - 900
        self.assertEqual(effective_class(item, due, {}, 3600), "normal")
        self.assertEqual(effective_class(item, due + 3600, {}, 3600), "now")
        self.assertEqual(effective_class(job(deadline=100000.0), due + 3600, {"escalation_cap": "now"}, 3600), "now")

    def test_dependent_job_does_not_age_before_parent_succeeds(self):
        settings = {"age_after_seconds": 10, "age_step_seconds": 10}
        self.assertEqual(effective_class(job(after_job="abc"), 10 ** 6, settings, 60), "background")
        self.assertEqual(effective_class(job(after_job="abc", deadline=2000.0), 10 ** 6, settings, 60), "background")

    def test_dependent_job_counts_from_parent_success(self):
        settings = {"age_after_seconds": 100, "age_step_seconds": 100}
        item = job(after_job="abc", deadline_from=50000.0)
        self.assertEqual(effective_class(item, 50050, settings, 60), "background")
        self.assertEqual(effective_class(item, 50100, settings, 60), "normal")
        late = job(after_job="abc", deadline=1500.0, deadline_from=50000.0)
        self.assertEqual(escalation(late, 50000, {}, 60), ("normal", True))


class DeadlineParseTests(unittest.TestCase):
    def test_duration_is_relative(self):
        self.assertEqual(parse_deadline("24h", 1000), 1000 + 86400)
        self.assertEqual(parse_deadline(90, 1000), 1090)

    def test_time_of_day_is_the_next_occurrence(self):
        now = datetime(2026, 12, 9, 12, 0).timestamp()
        self.assertEqual(parse_deadline("18:30", now), datetime(2026, 12, 9, 18, 30).timestamp())
        self.assertEqual(parse_deadline("08:00", now), datetime(2026, 12, 10, 8, 0).timestamp())

    def test_iso_time(self):
        self.assertEqual(parse_deadline("2026-12-24T10:00", 0), datetime(2026, 12, 24, 10, 0).timestamp())

    def test_garbage_is_rejected(self):
        for value in ("soon", "25:00", "", True):
            with self.assertRaises(ValueError, msg=value):
                parse_deadline(value, 0)


class PlanTests(unittest.TestCase):
    def plan(self, victim, requester="normal", **kwargs):
        view = {0: {"state": "queue", "job_id": "v", "class": victim["class"], "preemptible": True}}
        return plan_preemption(Policy(), requester, None, {0}, 1, view, {"v": victim}, **kwargs)

    def victim(self, **extra):
        return {"id": "v", "state": "running", "class": "background", "preemptible": True, "started": 1000.0, "deadline": None, **extra}

    def test_young_victim_is_protected(self):
        plan = self.plan(self.victim(), now=1100.0, min_run=600)
        self.assertEqual(plan["victims"], [])
        self.assertFalse(plan["feasible"])

    def test_old_victim_is_chosen(self):
        self.assertEqual(self.plan(self.victim(), now=1700.0, min_run=600)["victims"], ["v"])

    def test_now_respects_min_run_unless_allowed(self):
        self.assertEqual(self.plan(self.victim(), "now", now=1100.0, min_run=600)["victims"], [])
        self.assertEqual(self.plan(self.victim(), "now", now=1100.0, min_run=600, now_ignores_min_run=True)["victims"], ["v"])

    def test_requester_does_not_preempt_an_earlier_deadline(self):
        victim = self.victim(deadline=5000.0)
        self.assertEqual(self.plan(victim, now=9000.0, requester_deadline=6000.0)["victims"], [])
        self.assertEqual(self.plan(victim, now=9000.0, requester_deadline=4000.0)["victims"], ["v"])
        self.assertEqual(self.plan(victim, now=9000.0)["victims"], ["v"])


class WindowTests(unittest.TestCase):
    def at(self, hour, minute=0):
        return datetime(2026, 12, 9, hour, minute).timestamp()

    def test_inside_and_outside_a_plain_window(self):
        self.assertTrue(in_window("01:00-07:00", self.at(1, 0)))
        self.assertTrue(in_window("01:00-07:00", self.at(6, 59)))
        self.assertFalse(in_window("01:00-07:00", self.at(7, 0)))
        self.assertFalse(in_window("01:00-07:00", self.at(0, 59)))
        self.assertFalse(in_window("01:00-07:00", self.at(12, 0)))

    def test_window_may_wrap_midnight(self):
        self.assertTrue(in_window("22:00-06:00", self.at(23, 30)))
        self.assertTrue(in_window("22:00-06:00", self.at(0, 0)))
        self.assertTrue(in_window("22:00-06:00", self.at(5, 59)))
        self.assertFalse(in_window("22:00-06:00", self.at(6, 0)))
        self.assertFalse(in_window("22:00-06:00", self.at(21, 59)))

    def test_no_window_is_never_inside(self):
        self.assertFalse(in_window(None, self.at(3)))
        self.assertFalse(in_window("", self.at(3)))
        self.assertFalse(in_window("garbage", self.at(3)))

    def test_validation_and_normalisation(self):
        self.assertEqual(normalize_window(" 1:05 - 7:30 "), "01:05-07:30")
        self.assertEqual(parse_window("22:00-06:00"), (1320, 360))
        for bad in ("", "1-2", "24:00-05:00", "10:60-11:00", "10:00-10:00", "10:00", "10:00-11:00-12:00", "aa:bb-cc:dd"):
            with self.assertRaises(ValueError, msg=bad):
                parse_window(bad)


class GateOverrideTests(unittest.TestCase):
    def reason(self, **kwargs):
        args = dict(policy=Policy(), job_class="background", busy=None, llm_loaded=True, llm_idle_seconds=100, quiet_since_demand=10, demand_seen=True)
        args.update(kwargs)
        return llm_gate_reason(**args)

    def test_default_background_rules_are_unchanged(self):
        self.assertIn("after the last LLM request", self.reason())
        self.assertIn("start after 600 s", self.reason(demand_seen=False))

    def test_window_idle_replaces_the_background_idle_and_ignores_demand(self):
        self.assertIsNone(self.reason(idle_needed=60, ignore_demand=True))
        self.assertIn("start after 200 s", self.reason(idle_needed=200, ignore_demand=True))

    def test_busy_llm_still_blocks_inside_the_window(self):
        self.assertIn("LLM work in flight", self.reason(busy={"active_requests": 1}, idle_needed=60, ignore_demand=True))


class RateLimitTests(unittest.TestCase):
    def test_zero_means_unlimited(self):
        self.assertFalse(rate_limit_reached(0, [1.0] * 100, 2.0))
        self.assertIsNone(unload_limit_reason(0, [1.0] * 100, 2.0))

    def test_limit_counts_the_last_hour_only(self):
        stamps = [100.0, 200.0, 300.0]
        self.assertTrue(rate_limit_reached(3, stamps, 3699.0))
        self.assertFalse(rate_limit_reached(3, stamps, 3701.0))
        self.assertEqual(recent_stamps(stamps, 3701.0), [200.0, 300.0])
        self.assertTrue(rate_limit_reached(2, stamps, 3701.0))

    def test_reason_text(self):
        self.assertEqual(unload_limit_reason(2, [10.0, 20.0], 30.0), "waits: LLM unload limit reached (2 per hour)")
        self.assertIsNone(unload_limit_reason(3, [10.0, 20.0], 30.0))


class ChunkTests(unittest.TestCase):
    def job(self, **extra):
        return {"max_seconds": 7200, "min_chunk_seconds": None, "signal_before_seconds": None, **extra}

    def test_job_that_fits_keeps_its_limit(self):
        self.assertEqual(chunk_for(self.job(), None, 1000.0), 7200)
        self.assertEqual(chunk_for(self.job(), 1000.0 + 7200, 1000.0), 7200)

    def test_plain_job_that_does_not_fit_cannot_start(self):
        self.assertIsNone(chunk_for(self.job(), 1000.0 + 7199, 1000.0))

    def test_chunk_job_takes_the_gap_when_it_is_long_enough(self):
        job = self.job(min_chunk_seconds=600, signal_before_seconds=60)
        self.assertEqual(chunk_for(job, 1000.0 + 1800, 1000.0), 1800)
        self.assertEqual(chunk_for(job, 1000.0 + 600, 1000.0), 600)
        self.assertIsNone(chunk_for(job, 1000.0 + 599, 1000.0))

    def test_chunk_never_exceeds_the_limit(self):
        job = self.job(min_chunk_seconds=600, signal_before_seconds=60, max_seconds=1000)
        self.assertEqual(chunk_for(job, 1000.0 + 5000, 1000.0), 1000)

    def test_chunk_without_signal_is_ignored(self):
        self.assertIsNone(chunk_for(self.job(min_chunk_seconds=600), 1000.0 + 1800, 1000.0))


class VictimOrderTests(unittest.TestCase):
    def plan(self, victims, requester="normal", need=1, **kwargs):
        view = {card: {"state": "queue", "job_id": item["id"], "class": item["class"], "preemptible": True} for card, item in enumerate(victims)}
        jobs = {item["id"]: {"state": "running", "preemptible": True, "started": 1000.0, "deadline": None, "saved_at": None, **item} for item in victims}
        return plan_preemption(Policy(), requester, None, None, need, view, jobs, now=5000.0, **kwargs)

    def test_lost_work_counts_from_the_later_of_save_and_start(self):
        self.assertEqual(lost_work({"started": 1000.0, "saved_at": 4000.0}, 5000.0), 1000.0)
        self.assertEqual(lost_work({"started": 4500.0, "saved_at": 4000.0}, 5000.0), 500.0)
        self.assertEqual(lost_work({"started": 1000.0}, 5000.0), 4000.0)
        self.assertEqual(lost_work({"started": 1000.0}, None), 0.0)

    def test_least_lost_work_goes_first(self):
        plan = self.plan([{"id": "a", "class": "background", "saved_at": 1500.0}, {"id": "b", "class": "background", "saved_at": 4900.0}])
        self.assertEqual(plan["victims"], ["b"])

    def test_class_still_beats_lost_work(self):
        plan = self.plan([{"id": "a", "class": "background", "saved_at": 1500.0}, {"id": "n", "class": "normal", "saved_at": 4900.0, "preemptible": True}], requester="now")
        self.assertEqual(plan["victims"], ["a"])

    def test_latest_start_breaks_a_tie(self):
        plan = self.plan([{"id": "old", "class": "background", "started": 1000.0}, {"id": "new", "class": "background", "started": 2000.0, "saved_at": 2000.0}])
        self.assertEqual(plan["victims"], ["new"])
        plan = self.plan([{"id": "old", "class": "background", "started": 1000.0, "saved_at": 3000.0}, {"id": "new", "class": "background", "started": 2000.0, "saved_at": 3000.0}])
        self.assertEqual(plan["victims"], ["new"])

    def test_protected_background_is_skipped_unless_requester_is_now(self):
        victims = [{"id": "a", "class": "background"}]
        self.assertEqual(self.plan(victims, protect_background=True)["victims"], [])
        self.assertFalse(self.plan(victims, protect_background=True)["feasible"])
        self.assertEqual(self.plan(victims, requester="now", protect_background=True)["victims"], ["a"])
        self.assertEqual(self.plan(victims)["victims"], ["a"])


if __name__ == "__main__":
    unittest.main()
