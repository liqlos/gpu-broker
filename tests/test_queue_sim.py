import argparse
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import queue_sim


def options(**extra):
    base = {"cards": 2, "age_after": 3600.0, "age_step": 3600.0, "cap": "normal", "half_life": 86400.0, "penalty": 600.0}
    base.update(extra)
    return argparse.Namespace(**base)


def make_db(path, rows):
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE queue_jobs (id TEXT, class TEXT, submitted REAL, started REAL, finished REAL, gpus_count INTEGER, max_seconds INTEGER, project TEXT, state TEXT, priority INTEGER, cwd TEXT, session_cwd TEXT)")
    for number, (cls, submitted, started, finished, gpus, project) in enumerate(rows):
        connection.execute("INSERT INTO queue_jobs VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (f"j{number}", cls, submitted, started, finished, gpus, 7200, project, "succeeded", 0, "/w", None))
    connection.commit()
    connection.close()


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "q.sqlite3")

    def tearDown(self):
        self.tmp.cleanup()

    def test_replays_a_tiny_history_on_both_rule_sets(self):
        rows = [("normal", 0, 0, 1000, 2, "a"), ("normal", 10, 1000, 2000, 2, "a"), ("normal", 20, 2000, 3000, 2, "b"), ("background", 30, 3000, 4000, 1, "c"), ("normal", 40, 3000, 3500, 1, "a")]
        make_db(self.path, rows)
        jobs, skipped, results = queue_sim.run(self.path, options())
        self.assertEqual((len(jobs), skipped), (5, 0))
        for name in ("old", "new"):
            self.assertEqual(results[name]["normal"]["count"], 4)
            self.assertEqual(results[name]["background"]["count"], 1)
        self.assertEqual(results["old"]["normal"]["max"], 2960)

    def test_fair_share_lets_the_light_project_go_first_under_both_rules(self):
        rows = [("normal", 0, 0, 5000, 2, "heavy"), ("normal", 100, 5000, 6000, 2, "heavy"), ("normal", 200, 6000, 7000, 2, "light")]
        make_db(self.path, rows)
        jobs, _ = queue_sim.load(self.path)
        waits = queue_sim.simulate(jobs, queue_sim.Rules("new", options(), 2), 2)
        self.assertLess(waits["j2"], waits["j1"] + 1000)
        self.assertEqual(waits["j2"], 4800)

    def test_aging_rescues_a_background_job_only_under_the_new_rules(self):
        rows = [("normal", 0, 0, 20000, 2, "a"), ("normal", 100, 0, 1100, 2, "p"), ("background", 50, 0, 100, 2, "z")]
        make_db(self.path, rows)
        jobs, _ = queue_sim.load(self.path)
        old = queue_sim.simulate(jobs, queue_sim.Rules("old", options(), 2), 2)
        new = queue_sim.simulate(jobs, queue_sim.Rules("new", options(age_after=100.0, age_step=100.0), 2), 2)
        self.assertEqual(old["j2"], 21050)
        self.assertEqual(new["j2"], 19950)

    def test_jobs_that_never_ran_are_skipped_and_the_database_is_not_written(self):
        make_db(self.path, [("normal", 0, None, None, 1, "a"), ("normal", 5, 5, 10, 1, "a")])
        before = Path(self.path).read_bytes()
        jobs, skipped, results = queue_sim.run(self.path, options())
        self.assertEqual((len(jobs), skipped), (1, 1))
        self.assertEqual(Path(self.path).read_bytes(), before)

    def test_main_prints_a_table(self):
        make_db(self.path, [("normal", 0, 0, 10, 1, "a")])
        import io
        import contextlib
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(queue_sim.main([self.path]), 0)
        self.assertIn("old rules", out.getvalue())
        self.assertIn("new rules", out.getvalue())
        self.assertIn("normal", out.getvalue())


if __name__ == "__main__":
    unittest.main()
