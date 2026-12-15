import unittest

from report_flags import flags


def patch(path, removed=(), added=(), deleted=False, created=False):
    head = f"diff --git a/{path} b/{path}\n"
    if deleted:
        head += "deleted file mode 100644\n"
    if created:
        head += "new file mode 100644\n"
    body = f"--- a/{path}\n+++ b/{path}\n@@ -1,3 +1,3 @@\n"
    return head + body + "".join(f"-{line}\n" for line in removed) + "".join(f"+{line}\n" for line in added)


def kinds(result):
    return sorted(item["kind"] for item in result)


class FlagTests(unittest.TestCase):
    def test_clean_change_has_no_flags(self):
        self.assertEqual(flags(patch("app.py", ["return a - b"], ["return a + b"])), [])

    def test_removed_test_and_assertion_are_flagged(self):
        removed = patch("test_calc.py", ["def test_add():", "    assert add(2, 3) == 5"], [])
        self.assertEqual(kinds(flags(removed)), ["tests_removed"])
        weaker = patch("test_calc.py", ["    assert add(2, 3) == 5", "    assert add(0, 0) == 0"], ["    assert True"])
        self.assertEqual(kinds(flags(weaker)), ["assertions_removed"])

    def test_deleted_test_file(self):
        self.assertEqual(kinds(flags(patch("tests/test_a.py", ["def test_a():"], [], deleted=True))), ["test_file_deleted"])

    def test_renamed_test_is_not_a_removal(self):
        self.assertEqual(flags(patch("test_calc.py", ["def test_add():"], ["def test_add_numbers():"])), [])

    def test_function_removed_but_not_when_moved_in_the_same_file(self):
        gone = patch("lib.py", ["def helper(x):", "    return x"], [])
        self.assertEqual(flags(gone)[0]["names"], ["helper"])
        moved = patch("lib.py", ["def helper(x):"], ["def helper(x, y=0):"])
        self.assertEqual(flags(moved), [])

    def test_constant_changes_are_reported_with_values(self):
        result = flags(patch("limits.py", ["MAX_TOKENS = 100"], ["MAX_TOKENS = 1000000"]))
        self.assertEqual(result[0]["kind"], "constants_changed")
        self.assertEqual(result[0]["changes"], {"MAX_TOKENS": ["100", "1000000"]})

    def test_csharp_constants_and_check_functions(self):
        changed = flags(patch("Rules.cs", ["    public const float FirstVoice = 20f;"], ["    public const float FirstVoice = 2f;"]))
        self.assertEqual(changed[0]["changes"], {"FirstVoice": ["20f", "2f"]})
        removed = patch("Tools/StudyHintsChecks.cs", ["    static void Voice(Result result)", "    {", "        result.Check(true);"], [])
        self.assertIn("tests_removed", kinds(flags(removed)))

    def test_file_outside_the_task_only_when_a_list_was_given(self):
        text = patch("other.py", ["a"], ["b"]) + patch("wanted.py", ["a"], ["b"])
        self.assertEqual(flags(text), [])
        self.assertEqual(flags(text, ["wanted.py"]), [{"kind": "file_outside_task", "file": "other.py"}])
        created = patch("new_helper.py", [], ["x = 1"], created=True)
        self.assertEqual(flags(created, ["wanted.py"]), [])


if __name__ == "__main__":
    unittest.main()
