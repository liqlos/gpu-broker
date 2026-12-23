import sqlite3
import time
import unittest

import engines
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
        first, previous = metrics.generated_token_rate(100, "old", None, 100)
        self.assertIsNone(first)
        rate, previous = metrics.generated_token_rate(240, "old", previous, 105)
        self.assertEqual(rate, 28)
        first, previous = metrics.generated_token_rate(300, "new", previous, 110)
        self.assertIsNone(first)
        rate, _ = metrics.generated_token_rate(300, "new", previous, 115)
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


    def test_every_backend_has_a_live_speed_source(self):
        for name, engine in engines.ENGINES.items():
            if name != "openai":
                self.assertTrue(engine.token_counter or engine.slots_path, name)

    def test_counter_total_reads_each_engine_format(self):
        self.assertEqual(metrics.counter_total("qengine_generated_tokens_total 43304\n", engines.ENGINES["qengine"].token_counter), 43304)
        self.assertEqual(metrics.counter_total("llamacpp:tokens_generated_total 12\n", engines.ENGINES["llamacpp"].token_counter), 12)
        vllm = 'vllm:generation_tokens_total{engine="0",model_name="m"} 1.5e+03\nvllm:generation_tokens_total{engine="1",model_name="m"} 20.0\nvllm:generation_tokens_created{engine="0"} 1.7e+09\n'
        self.assertEqual(metrics.counter_total(vllm, engines.ENGINES["vllm"].token_counter), 1520)
        self.assertIsNone(metrics.counter_total("llamacpp:tokens_predicted_total 5\n", engines.ENGINES["llamacpp"].token_counter))

    def test_engine_speed_is_split_by_decode_time(self):
        clock = metrics.DecodeClock()
        clock.take(0)
        clock.start("a", "lease-a", 0)
        clock.start("direct", "lease-direct", 0)
        clock.start("b", "lease-b", 1)
        clock.stop("b", 2)
        busy = clock.take(3)
        self.assertEqual(busy, {"lease-a": 3, "lease-direct": 3, "lease-b": 1})
        rates = metrics.shared_agent_rates(70, busy, {"first": "lease-a", "second": "lease-b", "idle": "lease-c"})
        self.assertEqual(rates, {"first": 30, "second": 10, "idle": 0})
        clock.stop("a", 4)
        self.assertEqual(clock.take(6), {"lease-a": 1, "lease-direct": 3})
        clock.stop("direct", 6)
        clock.take(7)
        self.assertEqual(clock.spans, {})
        self.assertEqual(metrics.shared_agent_rates(0.0, {}, {"first": "lease-a"}), {"first": 0})
        self.assertIsNone(metrics.shared_agent_rates(None, {}, {"first": "lease-a"}))


if __name__ == "__main__":
    unittest.main()
