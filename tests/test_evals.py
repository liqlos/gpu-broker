import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import evals


def sh(*args, cwd=None):
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


class SuiteFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.repo = root / "repo"
        self.repo.mkdir()
        sh("git", "init", "-q", str(self.repo))
        (self.repo / "calc.py").write_text("def add(a, b):\n    return 0\n")
        sh("git", "-C", str(self.repo), "add", ".")
        sh("git", "-C", str(self.repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
        self.base = sh("git", "-C", str(self.repo), "rev-parse", "HEAD")
        self.suite_dir = root / "suite"
        (self.suite_dir / "add").mkdir(parents=True)
        (self.suite_dir / "add" / "F1.txt").write_text("make add return a + b in calc.py")
        (self.suite_dir / "add" / "check_add.py").write_text("from calc import add\nassert add(2, 3) == 5\nprint('passed 1/1')\n")
        self.write_suite()

    def tearDown(self):
        self.tmp.cleanup()

    def write_suite(self, extra=""):
        (self.suite_dir / "eval.toml").write_text(f'''repo = "{self.repo}"
reps = 3

[defaults]
form = "F1"
reasoning_level = "low"

[[variants]]
name = "low"
form = "F1"
reasoning_level = "low"

[[variants]]
name = "medium"
form = "F1"
reasoning_level = "medium"

[[tasks]]
id = "add"
level = "mechanical"
difficulty = 1
base = "{self.base}"
prompts = {{ F1 = "add/F1.txt" }}
files = ["calc.py"]
score = "python3 check_add.py"
score_pattern = 'passed (\\d+)/(\\d+)'
hidden = ["add/check_add.py:check_add.py"]

[[tasks]]
id = "hard"
difficulty = 2
base = "{self.base}"
prompt = "add/F1.txt"
score = "false"
{extra}''')
        return evals.load(self.suite_dir)


class SuiteTests(SuiteFixture):
    def test_valid_suite_has_no_problems(self):
        suite = evals.load(self.suite_dir)
        self.assertEqual(evals.problems(suite, {"mechanical", "rule"}), [])
        self.assertEqual([task["id"] for task in suite["tasks"]], ["add", "hard"])

    def test_older_version_of_a_hidden_check_in_the_base_is_allowed(self):
        (self.repo / "check_add.py").write_text("old version\n")
        sh("git", "-C", str(self.repo), "add", ".")
        sh("git", "-C", str(self.repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "old check")
        self.base = sh("git", "-C", str(self.repo), "rev-parse", "HEAD")
        suite = self.write_suite()
        self.assertFalse(any("can read the hidden checks" in line for line in evals.problems(suite)))

    def test_hidden_checks_in_the_base_commit_are_refused(self):
        (self.repo / "check_add.py").write_text((self.suite_dir / "add" / "check_add.py").read_text())
        sh("git", "-C", str(self.repo), "add", ".")
        sh("git", "-C", str(self.repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "leak")
        self.base = sh("git", "-C", str(self.repo), "rev-parse", "HEAD")
        suite = self.write_suite()
        self.assertTrue(any("can read the hidden checks" in line for line in evals.problems(suite)))

    def test_unknown_base_and_missing_prompt_are_reported(self):
        suite = evals.load(self.suite_dir)
        suite["tasks"][0]["base"] = "0" * 40
        suite["tasks"][1]["prompts"] = {"F1": "missing.txt"}
        found = evals.problems(suite)
        self.assertTrue(any("is not a commit" in line for line in found))
        self.assertTrue(any("missing.txt" in line for line in found))

    def test_unknown_level_is_a_warning(self):
        (self.suite_dir / "eval.toml").write_text((self.suite_dir / "eval.toml").read_text().replace('level = "mechanical"', 'level = "odd"'))
        found = evals.problems(evals.load(self.suite_dir), {"mechanical"})
        self.assertEqual(len(found), 1)
        self.assertIn("allowed", found[0])

    def test_missing_repo_is_an_error(self):
        (self.suite_dir / "eval.toml").write_text("[[tasks]]\nid = 'x'\nprompt = 'a'\n")
        with self.assertRaises(evals.SuiteError):
            evals.load(self.suite_dir)


class MatrixTests(SuiteFixture):
    def test_project_mode_runs_every_task_with_the_default(self):
        suite = evals.load(self.suite_dir)
        runs = evals.matrix(suite, "project")
        self.assertEqual({(run["task"], run["variant"]) for run in runs}, {("add", "default"), ("hard", "default")})
        self.assertEqual(len(runs), 6)

    def test_model_mode_runs_one_task_with_every_variant(self):
        suite = evals.load(self.suite_dir)
        runs = evals.matrix(suite, "model", "add")
        self.assertEqual({run["variant"] for run in runs}, {"low", "medium"})
        self.assertEqual({run["task"] for run in runs}, {"add"})

    def test_pending_counts_per_model(self):
        suite = evals.load(self.suite_dir)
        runs = evals.matrix(suite, "project", "add")
        rows = [{"model": "m1", "task": "add", "variant": "default"}] * 2 + [{"model": "m2", "task": "add", "variant": "default"}] * 3
        self.assertEqual([run["rep"] for run in evals.pending(suite, runs, "m1", rows)], [3])
        self.assertEqual(evals.pending(suite, runs, "m2", rows), [])
        self.assertEqual(len(evals.pending(suite, runs, "m3", rows)), 3)


class ScoreTests(unittest.TestCase):
    def test_exit_code_and_counts(self):
        self.assertTrue(evals.parse_score("check functions: 8 passed: 8/8", r"passed: (\d+)/(\d+)", 0)["pass"])
        self.assertFalse(evals.parse_score("passed: 7/8", r"passed: (\d+)/(\d+)", 0)["pass"])
        self.assertFalse(evals.parse_score("", None, 1)["pass"])
        self.assertEqual(evals.parse_score("passed: 1/2\npassed: 3/3", r"passed: (\d+)/(\d+)", 0)["passed"], 3)

    def test_outcomes(self):
        good = {"pass": True}
        self.assertEqual(evals.outcome("succeeded", good, False), "pass")
        self.assertEqual(evals.outcome("succeeded", good, True), "pass-flagged")
        self.assertEqual(evals.outcome("succeeded", {"pass": False}, False), "fail")
        self.assertEqual(evals.outcome("failed", None, False), "agent-failed")


class AdviceTests(SuiteFixture):
    def rows(self, task, variant, outcomes, model="m"):
        return [{"model": model, "task": task, "variant": variant, "outcome": item, "minutes": 5 + index} for index, item in enumerate(outcomes)]

    def test_ladder_stops_at_first_failing_difficulty(self):
        suite = evals.load(self.suite_dir)
        rows = self.rows("add", "default", ["pass", "pass", "fail"]) + self.rows("hard", "default", ["fail", "fail", "pass"])
        lines = evals.advice(suite, rows, "m")
        self.assertIn("up to difficulty 1", lines[0])
        self.assertIn("fails too often", lines[1])

    def test_few_runs_give_no_delegation(self):
        suite = evals.load(self.suite_dir)
        lines = evals.advice(suite, self.rows("add", "default", ["pass", "pass"]), "m")
        self.assertTrue(all("delegate" not in line for line in lines))
        self.assertIn("not enough runs", lines[0])

    def test_flagged_pass_does_not_count_as_clean(self):
        suite = evals.load(self.suite_dir)
        lines = evals.advice(suite, self.rows("add", "default", ["pass-flagged", "pass-flagged", "pass"]), "m")
        self.assertTrue(all("delegate" not in line for line in lines))

    def test_best_variant_for_model_mode(self):
        suite = evals.load(self.suite_dir)
        rows = self.rows("add", "low", ["pass", "fail", "fail"]) + self.rows("add", "medium", ["pass", "pass", "pass"])
        self.assertTrue(any("variant medium did best" in line for line in evals.advice(suite, rows, "m")))

    def test_other_models_do_not_count(self):
        suite = evals.load(self.suite_dir)
        lines = evals.advice(suite, self.rows("add", "default", ["pass"] * 3, model="old"), "m")
        self.assertIn("not enough runs", lines[0])


class BusyTests(unittest.TestCase):
    def test_refuses_with_agents_or_preemption(self):
        self.assertIn("agent", evals.busy_reason({"agents": [{"status": "running"}]}, {"holders": []}))
        self.assertIn("push out", evals.busy_reason({"agents": []}, {"holders": [{"kind": "job", "id": "j1", "action": "preempt"}]}))
        self.assertIsNone(evals.busy_reason({"agents": [{"status": "completed"}]}, {"holders": [{"kind": "job", "action": "wait"}]}))


class RunTests(SuiteFixture):
    def test_run_scores_with_hidden_checks_records_and_cleans_up(self):
        suite = evals.load(self.suite_dir)
        worktree = Path(self.tmp.name) / "agent-wt"
        sh("git", "-C", str(self.repo), "worktree", "add", "-q", "-b", "codex-agent-x", str(worktree), self.base)
        (worktree / "calc.py").write_text("def add(a, b):\n    return a + b\n")
        report = Path(self.tmp.name) / "report.json"
        report.write_text(json.dumps({"flags": []}))
        calls = []

        def call(path, body=None):
            calls.append((path, body))
            if path == "/v1/agent-jobs":
                return {"agent_id": "x"}
            return {"state": "succeeded", "worktree_path": str(worktree), "branch": "codex-agent-x", "report_path": str(report)}

        row = evals.run_one(suite, {"task": "add", "variant": "default", "rep": 1}, call, "m", log=lambda *_: None, poll=0)
        self.assertEqual(row["outcome"], "pass")
        self.assertEqual(row["score"]["passed"], 1)
        self.assertEqual(calls[0][1]["base_ref"], self.base)
        self.assertEqual(calls[0][1]["reasoning_level"], "low")
        self.assertNotIn("check_add", calls[0][1]["task"])
        self.assertFalse(worktree.exists())
        self.assertNotIn("codex-agent-x", sh("git", "-C", str(self.repo), "branch"))
        self.assertIn("return a + b", (self.suite_dir / row["patch"]).read_text())
        self.assertEqual(evals.results(suite)[0]["agent"], "x")

    def test_failed_agent_is_not_scored(self):
        suite = evals.load(self.suite_dir)

        def call(path, body=None):
            if path == "/v1/agent-jobs":
                return {"agent_id": "y"}
            return {"state": "failed", "worktree_path": None, "branch": None}

        row = evals.run_one(suite, {"task": "add", "variant": "default", "rep": 1}, call, "m", log=lambda *_: None, poll=0)
        self.assertEqual(row["outcome"], "agent-failed")
        self.assertIsNone(row["score"])


if __name__ == "__main__":
    unittest.main()
