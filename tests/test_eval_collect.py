import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import eval_collect
import eval_tasks
import evals
from opencode_agent import run_facts


def sh(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip()


def commit(repo, message):
    sh("git", "-C", str(repo), "add", "-A")
    sh("git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", message)
    return sh("git", "-C", str(repo), "rev-parse", "HEAD")


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "repo"
        project = self.repo / "app"
        (project / "tests").mkdir(parents=True)
        sh("git", "init", "-q", str(self.repo))
        (project / "calc.py").write_text("def add(a, b):\n    return a + b\n")
        (project / "tests" / "test_calc.py").write_text("from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")
        (project / "AGENTS.md").write_text("# App\n\nRules.\n")
        commit(self.repo, "feat: add")
        (project / "calc.py").write_text("def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n")
        (project / "tests" / "test_calc.py").write_text("from calc import add, mul\n\ndef test_add():\n    assert add(2, 3) == 5\n\ndef test_mul():\n    assert mul(2, 3) == 6\n")
        self.good = commit(self.repo, "feat(math): multiply two numbers")
        (project / "README").write_text("docs\n")
        commit(self.repo, "docs: readme")
        (project / "calc.py").write_text("def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return b * a\n")
        (project / "tests" / "test_calc.py").write_text((project / "tests" / "test_calc.py").read_text() + "\ndef test_mul_zero():\n    assert mul(0, 3) == 0\n")
        self.noop = commit(self.repo, "refactor: swap mul operands")
        self.project = project
        self.where = eval_tasks.paths(str(project))
        self.test = "python3 -m pytest -q -p no:cacheprovider"

    def tearDown(self):
        self.tmp.cleanup()

    def test_candidates_list_commits_with_code_and_checks(self):
        found = eval_collect.candidates(self.where["top"], self.where["prefix"], eval_collect.TEST_PATTERN, 50)
        self.assertEqual([item["sha"] for item in found], [self.good])
        self.assertEqual(found[0]["kind"], "feature")
        self.assertEqual(found[0]["area"], "math")
        self.assertEqual(found[0]["checks"], ["app/tests/test_calc.py"])

    def test_validate_keeps_only_checks_that_fail_before_and_pass_after(self):
        work = os.path.join(self.where["state"], "work")
        os.makedirs(work)
        command = "cd app && " + self.test
        good = eval_collect.commit_info(self.where["top"], self.good, eval_collect.TEST_PATTERN)
        self.assertIsNone(eval_collect.validate(self.where["top"], good, command, work, 120))
        noop = eval_collect.commit_info(self.where["top"], self.noop, eval_collect.TEST_PATTERN)
        self.assertIn("already pass", eval_collect.validate(self.where["top"], noop, command, work, 120))
        self.assertEqual(sh("git", "-C", str(self.repo), "worktree", "list").count("\n"), 0)

    def write_task(self, task_id="mul"):
        folder = Path(self.where["state"]) / "tasks" / task_id
        (folder / "hidden" / "app" / "tests").mkdir(parents=True)
        (folder / "hidden" / "app" / "tests" / "test_calc.py").write_text(sh("git", "-C", str(self.repo), "show", f"{self.good}:app/tests/test_calc.py") + "\n")
        (folder / "task.md").write_text("Goal: multiply.\n")
        (folder / "task.json").write_text(json.dumps({"base": self.good + "^", "kind": "feature", "area": "math", "size": 1, "files": ["app/calc.py"], "score": "cd app && " + self.test, "hidden": [{"source": "hidden/app/tests/test_calc.py", "target": "app/tests/test_calc.py"}]}))

    def test_tasks_load_and_check(self):
        self.write_task()
        data = eval_tasks.suite(self.where)
        self.assertEqual([task["id"] for task in data["tasks"]], ["mul"])
        self.assertEqual(data["tasks"][0]["hidden"], [("tasks/mul/hidden/app/tests/test_calc.py", "app/tests/test_calc.py")])
        self.assertEqual(eval_tasks.check(self.where, data), [])

    def test_status_shows_tasks_runs_and_staleness(self):
        self.write_task()
        Path(self.where["state"], "results.jsonl").write_text(json.dumps({"model": "m1", "task": "mul", "variant": "medium", "outcome": "pass", "minutes": 7, "agent": "a1"}) + "\n")
        os.makedirs(Path(self.where["state"], "verdicts"))
        Path(self.where["state"], "verdicts", "a1.json").write_text("{}")
        eval_tasks.write(self.where, "## Local model\n\nrules\n", "m0")
        lines = eval_tasks.status(self.where, "m1")
        self.assertIn("stale", "\n".join(lines))
        self.assertIn("mul: medium: pass, 7 min, judged", "\n".join(lines))

    def test_write_replaces_only_its_section(self):
        eval_tasks.write(self.where, "first\n", "m1")
        target = eval_tasks.write(self.where, "<!-- gpu-eval:begin x -->\nsecond\n<!-- gpu-eval:end -->\n", "m2")
        text = Path(target).read_text()
        self.assertTrue(text.startswith("# App\n\nRules.\n"))
        self.assertEqual(text.count(evals.BEGIN), 1)
        self.assertIn("second", text)
        self.assertNotIn("first", text)
        self.assertEqual(evals.block_model(target), "m2")


class RunFactsTests(unittest.TestCase):
    def test_tokens_are_summed_and_history_reads_found(self):
        events = [
            {"type": "step_finish", "part": {"tokens": {"input": 100, "output": 10, "reasoning": 5, "cache": {"read": 50}}}},
            {"type": "step_finish", "part": {"tokens": {"input": 200, "output": 20, "reasoning": 0, "cache": {"read": 0}}}},
            {"type": "tool_use", "part": {"tool": "bash", "state": {"input": {"command": "git log --oneline -5"}}}},
            {"type": "tool_use", "part": {"tool": "bash", "state": {"input": {"command": "git status && pytest -q"}}}},
            {"type": "tool_use", "part": {"tool": "bash", "state": {"input": {"command": "git diff HEAD"}}}},
        ]
        facts = run_facts("\n".join(json.dumps(event) for event in events))
        self.assertEqual(facts["usage"]["total"], 385)
        self.assertEqual(facts["usage"]["steps"], 2)
        self.assertEqual(facts["history_reads"], ["git log --oneline -5"])


if __name__ == "__main__":
    unittest.main()
