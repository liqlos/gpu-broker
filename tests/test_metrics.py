import sqlite3
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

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

    def test_failed_rollup_counts_nothing(self):
        store = make_store()
        now = time.time()
        old = now - metrics.DETAIL_SECONDS - 7200
        store.record({"x": 2.0}, old)
        store.db.execute("CREATE TRIGGER broken BEFORE DELETE ON metric_points BEGIN SELECT RAISE(ABORT, 'broken'); END")
        for _ in range(3):
            with self.assertRaises(sqlite3.DatabaseError):
                store.rollup(now)
        self.assertEqual(store.db.execute("SELECT COUNT(*) FROM metric_hourly").fetchone()[0], 0)
        store.db.execute("DROP TRIGGER broken")
        store.rollup(now)
        self.assertEqual(store.summary(60, now)["x"]["samples"], 1)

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

    def test_counter_speed_counts_requests_between_samples_and_resets_on_restart(self):
        meter = metrics.SpeedMeter()
        read = lambda total, source="old": metrics.Counters((source,), total)
        self.assertEqual(meter.sample("m", read(100), None, {}, 100), (None, None))
        self.assertEqual(meter.sample("m", read(240), None, {}, 105)[0], 28)
        self.assertEqual(meter.sample("m", read(300, "new"), None, {}, 110), (None, None))
        self.assertEqual(meter.sample("m", read(300, "new"), None, {}, 115), (0, {}))
        self.assertEqual(meter.sample("other", read(900, "new"), None, {}, 120), (None, None))

    def test_engine_agent_counters_win_over_the_split(self):
        first, second = "a" * 32, "b" * 32
        llama = engines.ENGINES["llamacpp"]
        prefix = "# TYPE llamacpp:broker_agent_tokens_total counter\n"
        before = prefix + f'llamacpp:broker_agent_tokens_total{{agent="{first}"}} 100\n'
        after = prefix + (
            f'llamacpp:broker_agent_tokens_total{{agent="{first}"}} 130\n'
            f'llamacpp:broker_agent_tokens_total{{agent="{second}"}} 60\n'
        )
        self.assertIsNone(llama.agent_totals("llamacpp:tokens_generated_total 1\n"))
        meter = metrics.SpeedMeter()
        meter.sample("m", metrics.Counters(("s",), 0, llama.agent_totals(before)), None, {}, 10)
        _, rates = meter.sample("m", metrics.Counters(("s",), 1000, llama.agent_totals(after)), None, {}, 13)
        self.assertEqual(rates, {first: 10, second: 20})

    def test_only_the_llamacpp_engine_marks_agent_requests(self):
        for name, engine in engines.ENGINES.items():
            body = {}
            engine.tag_agent(body, "agent")
            self.assertEqual(body, {"_broker_agent_id": "agent"} if name == "llamacpp" else {})

    def test_counter_total_reads_each_engine_format(self):
        self.assertEqual(metrics.counter_total("qengine_generated_tokens_total 43304\n", engines.ENGINES["qengine"].token_counter), 43304)
        self.assertEqual(metrics.counter_total("llamacpp:tokens_generated_total 12\n", engines.ENGINES["llamacpp"].token_counter), 12)
        vllm = 'vllm:generation_tokens_total{engine="0",model_name="m"} 1.5e+03\nvllm:generation_tokens_total{engine="1",model_name="m"} 20.0\nvllm:generation_tokens_created{engine="0"} 1.7e+09\n'
        self.assertEqual(metrics.counter_total(vllm, engines.ENGINES["vllm"].token_counter), 1520)
        self.assertIsNone(metrics.counter_total("llamacpp:tokens_predicted_total 5\n", engines.ENGINES["llamacpp"].token_counter))

    def test_engine_speed_is_split_by_decode_time(self):
        leases = {"first": "lease-a", "second": "lease-b", "idle": "lease-c"}
        meter = metrics.SpeedMeter()
        read = lambda total: metrics.Counters(("s",), total)
        meter.sample("m", read(0), None, leases, 0)
        meter.start("a", "lease-a", 0)
        meter.start("direct", "lease-direct", 0)
        meter.start("b", "lease-b", 1)
        meter.stop("b", 2)
        self.assertEqual(meter.sample("m", read(210), None, leases, 3), (70, {"first": 30, "second": 10, "idle": 0}))
        meter.stop("a", 4)
        self.assertEqual(meter.sample("m", read(250), None, leases, 7)[1], {"first": 2, "second": 0, "idle": 0})
        meter.stop("direct", 7)
        meter.sample("m", read(250), None, leases, 8)
        self.assertEqual(meter.spans, {})

    def test_an_engine_with_no_metrics_code_still_shows_speed(self):
        leases = {"agent": "lease-a"}
        meter = metrics.SpeedMeter()
        meter.sample("new-model", None, None, leases, 0)
        meter.start("first", "lease-a", 0)
        self.assertEqual(meter.sample("new-model", None, None, leases, 1), (None, None))
        meter.sample("new-model", None, None, leases, 0)
        meter.stop("first", 2, 200)
        self.assertEqual(meter.sample("new-model", None, None, leases, 2), (100, {"agent": 100}))
        meter.start("second", "lease-a", 2)
        self.assertEqual(meter.sample("new-model", None, None, leases, 5), (100, {"agent": 100}))
        meter.stop("second", 5, 150)
        self.assertEqual(meter.sample("new-model", None, None, leases, 8), (0, {"agent": 0}))
        self.assertEqual(meter.sample("another-model", None, None, leases, 11), (0, {"agent": 0}))
        self.assertEqual(meter.latest, 0)

    def test_a_reply_that_arrives_at_once_is_not_an_absurd_speed(self):
        leases = {"agent": "lease-a"}
        meter = metrics.SpeedMeter()
        meter.sample("m", None, None, leases, 0)
        meter.start("burst", "lease-a", 1)
        meter.stop("burst", 1.001, 300)
        self.assertEqual(meter.latest, 0)
        rate, agents = meter.sample("m", None, None, leases, 3)
        self.assertAlmostEqual(rate, 100)
        self.assertEqual(agents, {"agent": 100})
        meter.start("same-instant", "lease-a", 4)
        meter.stop("same-instant", 4, 90)
        self.assertEqual(meter.sample("m", None, None, leases, 6)[1], {"agent": 30})


    def test_direct_requests_count_without_any_agent(self):
        meter = metrics.SpeedMeter()
        read = lambda total: metrics.Counters(("s",), total)
        meter.sample("m", read(0), None, {}, 0)
        for call in range(16):
            meter.start(call, f"direct-{call}", 0)
        self.assertEqual(meter.sample("m", read(2000), None, {}, 5), (400, {}))

    def test_a_direct_stream_shows_speed_on_an_engine_without_a_counter(self):
        meter = metrics.SpeedMeter()
        meter.sample("m", None, None, {}, 0)
        for call in range(16):
            meter.start(call, f"direct-{call}", 0)
            meter.progress(call, 500)
        self.assertEqual(meter.sample("m", None, None, {}, 5), (400, {}))
        for call in range(16):
            meter.progress(call, 1000)
            meter.stop(call, 10)
        self.assertEqual(meter.sample("m", None, None, {}, 10), (400, {}))
        self.assertEqual(meter.sample("m", None, None, {}, 15), (0, {}))

    def test_a_finished_reply_corrects_the_live_estimate(self):
        meter = metrics.SpeedMeter()
        meter.sample("m", None, None, {}, 0)
        meter.start("a", "direct", 0)
        meter.progress("a", 800)
        meter.stop("a", 2, 100)
        self.assertEqual(meter.sample("m", None, None, {}, 2)[0], 50)
        meter.start("b", "direct", 2)
        meter.progress("b", 400)
        self.assertEqual(meter.sample("m", None, None, {}, 3)[0], 50)

    def test_hidden_reasoning_does_not_distort_the_estimate(self):
        meter = metrics.SpeedMeter()
        meter.sample("m", None, None, {}, 0)
        meter.start("a", "direct", 0)
        meter.progress("a", 40)
        meter.stop("a", 2, 4000)
        self.assertEqual(meter.bytes_per_token, 2)

    def test_a_silent_open_stream_keeps_the_last_known_speed(self):
        meter = metrics.SpeedMeter()
        meter.sample("m", None, None, {}, 0)
        meter.start("a", "direct", 0)
        meter.progress("a", 400)
        meter.stop("a", 2)
        meter.sample("m", None, None, {}, 2)
        meter.start("b", "direct", 2)
        self.assertEqual(meter.sample("m", None, None, {}, 4)[0], 50)


class CounterEngine(engines.Engine):
    name = "counter-only"
    token_counter = "new_engine_tokens_total"


class ConnectorTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_new_engine_only_names_its_counter(self):
        response = SimpleNamespace(text="new_engine_tokens_total 42\n", headers={}, raise_for_status=lambda: None)
        broker = SimpleNamespace(route=AsyncMock(return_value={"base_url": "http://engine"}), client=SimpleNamespace(get=AsyncMock(return_value=response)))
        self.assertEqual(await CounterEngine().read_counters(broker, "m", {}), metrics.Counters(("http://engine", None), 42, None))
        broker.client.get.assert_awaited_once_with("http://engine/metrics", timeout=2)
        self.assertIsNone(await engines.Engine().read_counters(broker, "m", {}))


class PairMeterTests(unittest.TestCase):
    def test_same_window_no_stale_or_cross_attempt_rate(self):
        meter = metrics.PairMeter()
        attempt = ("job", 1, "unit")
        def values():
            return [row["current_tps"] for row in meter.display(attempt, 13, 6)]
        meter.sample(attempt, [1000, 2000], 10, 6)
        self.assertEqual(values(), [None, None])
        meter.sample(attempt, [1360, 2600], 13, 6)
        self.assertEqual(values(), [120, 200])
        self.assertTrue(all(row["current_tps"] is None for row in meter.display(attempt, 20, 6)))
        meter.sample(attempt, [1360, None], 16, 6)
        self.assertEqual([row["current_tps"] for row in meter.display(attempt, 16, 6)], [0, None])
        meter.sample(attempt, [1, 2750], 19, 6)
        self.assertEqual([row["current_tps"] for row in meter.display(attempt, 19, 6)], [None, None])
        self.assertTrue(all(row["current_tps"] is None for row in meter.display(("job", 2, "unit"), 19, 6)))

    def test_only_running_pair_is_exposed(self):
        job = {"profile":"autonomous-agent","gpus_count":2,"state":"running","id":"a","attempts":1,"unit":"u"}
        queue = SimpleNamespace(running_jobs=lambda: [job])
        self.assertEqual(metrics.autonomous_attempt(queue), ("a", 1, "u"))
        for edit in ({"state":"preempting"}, {"gpus_count":1}, {"profile":"nightly"}):
            queue.running_jobs = lambda edit=edit: [{**job,**edit}]
            self.assertIsNone(metrics.autonomous_attempt(queue))


if __name__ == "__main__":
    unittest.main()
