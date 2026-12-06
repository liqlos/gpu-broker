import unittest

from fastapi import HTTPException

from reasoning import apply_reasoning_level, default_output_tokens, normalize_reasoning_level


class ReasoningTests(unittest.TestCase):
    def test_levels_use_distinct_budgets_and_leave_answer_space(self):
        budgets = []
        for level in ("low", "medium", "xhigh"):
            body = apply_reasoning_level({"max_tokens": 1024}, level)
            self.assertEqual(body["reasoning_effort"], level)
            self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
            self.assertLess(body["thinking_token_budget"], 1024)
            budgets.append(body["thinking_token_budget"])
        self.assertEqual(budgets, [128, 384, 768])
        self.assertEqual(apply_reasoning_level({"max_tokens": 16384}, "xhigh")["thinking_token_budget"], 12288)

    def test_off_disables_thinking(self):
        body = apply_reasoning_level({"max_tokens": 1024}, "off")
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        self.assertNotIn("thinking_token_budget", body)

    def test_invalid_level_is_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            normalize_reasoning_level("maximum")
        self.assertEqual(raised.exception.status_code, 422)

    def test_high_is_xhigh_alias(self):
        self.assertEqual(normalize_reasoning_level("high"), "xhigh")
        self.assertEqual(apply_reasoning_level({"max_tokens": 1024}, "high")["reasoning_effort"], "xhigh")
        self.assertEqual(normalize_reasoning_level(None), "xhigh")

    def test_default_output_respects_lease_context(self):
        self.assertEqual(default_output_tokens(8192, 8192), 2048)
        self.assertEqual(default_output_tokens(8192, 106496), 8192)


if __name__ == "__main__":
    unittest.main()
