import unittest

import config_loader
import resources
from resources import Policy, llm_gate_reason, plan_preemption


def job(job_id, cls, preemptible=True, state="running", started=1.0):
    return {"id": job_id, "class": cls, "preemptible": preemptible, "state": state, "started": started}


def view_of(*items):
    view = {}
    for card, item in enumerate(items):
        view[card] = item
    return view


def on_card(job_id, cls):
    return {"state": "queue", "job_id": job_id, "class": cls}


class PolicyTests(unittest.TestCase):
    def test_default_table_matches_documented_classes(self):
        policy = Policy()
        self.assertTrue(policy.can_preempt("now", "normal"))
        self.assertTrue(policy.can_preempt("now", "background"))
        self.assertFalse(policy.can_preempt("now", "now"))
        self.assertTrue(policy.can_preempt("normal", "background"))
        self.assertFalse(policy.can_preempt("normal", "normal"))
        self.assertFalse(policy.can_preempt("background", "background"))
        self.assertTrue(policy.can_preempt("llm", "background"))
        self.assertFalse(policy.can_preempt("llm", "normal"))
        self.assertFalse(policy.can_preempt("normal", "background", preemptible=False))

    def test_config_overrides_one_cell(self):
        policy = Policy.from_config({"resources": {"yield": {"normal": {"normal": "preempt"}}}})
        self.assertTrue(policy.can_preempt("normal", "normal"))
        self.assertFalse(policy.can_preempt("normal", "now"))

    def test_hold_release_rule(self):
        policy = Policy()
        self.assertTrue(policy.can_release_hold("llm", "now"))
        self.assertTrue(policy.can_release_hold("normal", "normal"))
        self.assertFalse(policy.can_release_hold("normal", "now"))

    def test_validation_names_bad_cells(self):
        problems = resources.validate({"resources": {"yield": {"normal": {"normal": "kill", "bogus": "wait"}, "robot": {}}}})
        self.assertEqual(len(problems), 3)

    def test_loader_rejects_bad_yield_table(self):
        config = {"container_runtime": {"models": {}}, "resources": {"yield": {"normal": {"normal": "kill"}}}}
        self.assertTrue(any("resources.yield" in problem for problem in config_loader.validate(config)))


class GateTests(unittest.TestCase):
    def test_busy_llm_blocks_every_class(self):
        policy = Policy()
        for cls in ("now", "normal", "background"):
            self.assertIn("LLM work in flight", llm_gate_reason(policy, cls, {"active_requests": 2}, False, 0, 9999, False))

    def test_idle_thresholds_per_class(self):
        policy = Policy()
        self.assertIsNone(llm_gate_reason(policy, "now", None, True, 0, 0, False))
        self.assertIn("60 s", llm_gate_reason(policy, "normal", None, True, 10, 0, False))
        self.assertIsNone(llm_gate_reason(policy, "normal", None, True, 61, 0, False))
        self.assertIn("600 s", llm_gate_reason(policy, "background", None, True, 10, 9999, False))
        self.assertIsNone(llm_gate_reason(policy, "normal", None, False, 0, 0, False))

    def test_background_waits_after_demand(self):
        policy = Policy(demand_quiet=900)
        self.assertIn("background waits", llm_gate_reason(policy, "background", None, False, 9999, 100, True))
        self.assertIsNone(llm_gate_reason(policy, "background", None, False, 9999, 1000, True))


class PreemptionPlanTests(unittest.TestCase):
    def test_now_preempts_normal_and_background_oldest_class_first(self):
        jobs = {"n": job("n", "normal"), "b": job("b", "background")}
        view = view_of(on_card("n", "normal"), on_card("b", "background"))
        plan = plan_preemption(Policy(), "now", None, None, 2, view, jobs)
        self.assertEqual(plan["victims"], ["b", "n"])

    def test_normal_does_not_preempt_normal(self):
        jobs = {"n": job("n", "normal")}
        plan = plan_preemption(Policy(), "normal", None, None, 1, view_of(on_card("n", "normal")), jobs)
        self.assertEqual((plan["victims"], plan["feasible"]), ([], False))

    def test_non_preemptible_is_kept(self):
        jobs = {"b": job("b", "background", preemptible=False)}
        plan = plan_preemption(Policy(), "now", None, None, 1, view_of(on_card("b", "background")), jobs)
        self.assertEqual(plan["victims"], [])

    def test_stops_when_enough(self):
        jobs = {"a": job("a", "background", started=1), "b": job("b", "background", started=2)}
        plan = plan_preemption(Policy(), "normal", None, None, 1, view_of(on_card("a", "background"), on_card("b", "background")), jobs)
        self.assertEqual(plan["victims"], ["b"])

    def test_holds_are_released_before_jobs(self):
        jobs = {"b": job("b", "background")}
        view = view_of({"state": "queue", "hold": "s1", "class": "normal"}, on_card("b", "background"))
        plan = plan_preemption(Policy(), "normal", None, None, 1, view, jobs)
        self.assertEqual((plan["release_holds"], plan["victims"]), (["s1"], []))

    def test_own_hold_counts_as_free_and_free_card_needs_nothing(self):
        view = view_of({"state": "queue", "hold": "me", "class": "normal"}, {"state": "free"})
        plan = plan_preemption(Policy(), "normal", "me", None, 2, view, {})
        self.assertEqual((plan["feasible"], plan["victims"], plan["release_holds"]), (True, [], []))

    def test_preempting_job_counts_as_incoming(self):
        jobs = {"b": job("b", "background", state="preempting")}
        plan = plan_preemption(Policy(), "now", None, None, 1, view_of(on_card("b", "background")), jobs)
        self.assertEqual((plan["feasible"], plan["victims"]), (True, []))


class HoldersTests(unittest.TestCase):
    def test_snapshot_rows_and_would_yield(self):
        rows = resources.holders([{"id": "j", "class": "background", "preemptible": 1, "gpus": [0]}], {"s": {"class": "normal", "gpus": [1]}}, [{"owner": "studio", "gpus": [1], "state": "active"}], {"active_requests": 1})
        kinds = [row["kind"] for row in rows]
        self.assertEqual(kinds, ["llm", "reservation", "job", "hold"])
        actions = {row["kind"]: row["action"] for row in resources.would_yield(Policy(), "normal", rows)}
        self.assertEqual(actions, {"llm": "wait", "reservation": "wait", "job": "preempt", "hold": "release"})


if __name__ == "__main__":
    unittest.main()
