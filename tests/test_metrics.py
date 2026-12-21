import sqlite3
import time
import unittest

import metrics


def make_store():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    return metrics.MetricsStore(db)


class MetricsTests(unittest.TestCase):
    def test_record_latest_and_summary(self):
        store = make_store()
        now = time.time()
        store.record({"generation_tps": 10.0, "slots_busy": 2}, now - 20)
        store.record({"generation_tps": 30.0, "slots_busy": 4}, now - 5)
        self.assertEqual(store.latest()["generation_tps"], 30.0)
        summary = store.summary(1, now)
        self.assertEqual(summary["generation_tps"]["avg"], 20.0)
        self.assertEqual(summary["slots_busy"]["max"], 4)

    def test_rollup_keeps_totals_and_drops_detail(self):
        store = make_store()
        now = time.time()
        old = now - metrics.DETAIL_SECONDS - 7200
        store.record({"x": 2.0}, old)
        store.record({"x": 4.0}, old + 10)
        store.record({"x": 6.0}, now)
        store.rollup(now)
        self.assertEqual(store.db.execute("SELECT COUNT(*) FROM metric_points").fetchone()[0], 1)
        summary = store.summary(60, now)
        self.assertEqual(summary["x"]["samples"], 3)
        self.assertEqual(summary["x"]["avg"], 4.0)
        self.assertEqual(summary["x"]["max"], 6.0)
        store.rollup(now)
        self.assertEqual(store.summary(60, now)["x"]["samples"], 3)

    def test_none_values_are_skipped(self):
        store = make_store()
        store.record({"a": None, "b": 1})
        self.assertEqual(list(store.latest()), ["b"])

    def test_slot_speed_from_decoded_deltas(self):
        slot = lambda decoded, task=7: {"id": 0, "id_task": task, "is_processing": True, "n_prompt_tokens": 1000, "n_prompt_tokens_cache": 900, "next_token": [{"n_decoded": decoded}]}
        first, seen = metrics.slot_numbers([slot(100), {"id": 1, "is_processing": False}], {}, 100.0)
        self.assertEqual(first["slots_busy"], 1)
        self.assertEqual(first["slots_total"], 2)
        self.assertEqual(first["generation_tps"], 0.0)
        self.assertAlmostEqual(first["prompt_cache_hit"], 0.9)
        second, _ = metrics.slot_numbers([slot(150)], seen, 102.0)
        self.assertEqual(second["generation_tps"], 25.0)
        third, _ = metrics.slot_numbers([slot(10, task=8)], seen, 104.0)
        self.assertEqual(third["generation_tps"], 0.0)

    def test_cache_failure_count(self):
        text = "x failed to find 165000 available cells in kv cache\nok\nfailed to restore kv cache\n"
        self.assertEqual(metrics.count_cache_failures(text), 2)

    def test_generated_rate_counts_requests_between_samples_and_resets_on_restart(self):
        first, previous = metrics.generated_token_rate("llamacpp:tokens_generated_total 100\n", "old", None, 100)
        self.assertIsNone(first)
        rate, previous = metrics.generated_token_rate("llamacpp:tokens_generated_total 240\n", "old", previous, 105)
        self.assertEqual(rate, 28)
        first, previous = metrics.generated_token_rate("llamacpp:tokens_generated_total 300\n", "new", previous, 110)
        self.assertIsNone(first)
        rate, _ = metrics.generated_token_rate("llamacpp:tokens_generated_total 300\n", "new", previous, 115)
        self.assertEqual(rate, 0)

    def test_agent_rates_share_an_interval_and_exclude_unlabelled_requests(self):
        first, second = "a" * 32, "b" * 32
        prefix = "# TYPE llamacpp:broker_agent_tokens_total counter\n"
        before = prefix + f'llamacpp:broker_agent_tokens_total{{agent="{first}"}} 100\n'
        rates, previous = metrics.agent_token_rates(before, "engine", None, 10)
        self.assertIsNone(rates)
        after = prefix + (
            f'llamacpp:broker_agent_tokens_total{{agent="{first}"}} 130\n'
            f'llamacpp:broker_agent_tokens_total{{agent="{second}"}} 60\n'
            'llamacpp:tokens_generated_total 1000\n'
        )
        rates, previous = metrics.agent_token_rates(after, "engine", previous, 13)
        self.assertEqual(rates, {first: 10, second: 20})
        rates, _ = metrics.agent_token_rates(after, "engine", previous, 16)
        self.assertEqual(rates, {first: 0, second: 0})
        rates, _ = metrics.agent_token_rates(after, "other engine", previous, 16)
        self.assertIsNone(rates)
        self.assertEqual(metrics.count_cache_failures(""), 0)


if __name__ == "__main__":
    unittest.main()
