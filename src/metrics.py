import collections
import math
import re
import time
import typing

DETAIL_SECONDS = 86400
KEEP_HOURLY_SECONDS = 90 * 86400
CACHE_FAILURE = re.compile(r"failed to restore kv cache|failed to find \d+ available cells in kv cache")


class MetricsStore:
    def __init__(self, db):
        self.db = db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS metric_points (
                ts REAL NOT NULL,
                name TEXT NOT NULL,
                value REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS metric_points_name_ts ON metric_points(name, ts);
            CREATE TABLE IF NOT EXISTS metric_hourly (
                hour INTEGER NOT NULL,
                name TEXT NOT NULL,
                samples INTEGER NOT NULL,
                avg REAL NOT NULL,
                min REAL NOT NULL,
                max REAL NOT NULL,
                total REAL NOT NULL,
                PRIMARY KEY (hour, name)
            );
        """)

    def record(self, values, ts=None):
        ts = time.time() if ts is None else ts
        rows = [(ts, name, float(value)) for name, value in values.items() if value is not None]
        if rows:
            self.db.executemany("INSERT INTO metric_points(ts,name,value) VALUES(?,?,?)", rows)

    def rollup(self, now=None):
        self.db.execute("SAVEPOINT rollup")
        try:
            self.move_to_hourly(now)
        except BaseException:
            self.db.execute("ROLLBACK TO rollup")
            raise
        finally:
            self.db.execute("RELEASE rollup")

    def move_to_hourly(self, now=None):
        now = time.time() if now is None else now
        cutoff = now - DETAIL_SECONDS
        self.db.execute("""
            INSERT INTO metric_hourly(hour,name,samples,avg,min,max,total)
            SELECT CAST(ts/3600 AS INTEGER), name, COUNT(*), AVG(value), MIN(value), MAX(value), SUM(value)
            FROM metric_points WHERE ts<? GROUP BY CAST(ts/3600 AS INTEGER), name
            ON CONFLICT(hour,name) DO UPDATE SET
                avg=(metric_hourly.avg*metric_hourly.samples + excluded.avg*excluded.samples)/(metric_hourly.samples+excluded.samples),
                min=MIN(metric_hourly.min, excluded.min),
                max=MAX(metric_hourly.max, excluded.max),
                total=metric_hourly.total+excluded.total,
                samples=metric_hourly.samples+excluded.samples
        """, (cutoff,))
        self.db.execute("DELETE FROM metric_points WHERE ts<?", (cutoff,))
        self.db.execute("DELETE FROM metric_hourly WHERE hour<?", (int((now - KEEP_HOURLY_SECONDS) / 3600),))

    def latest(self, max_age=30):
        rows = self.db.execute("SELECT name, value FROM metric_points WHERE ts>=? AND ts=(SELECT MAX(ts) FROM metric_points p WHERE p.name=metric_points.name)", (time.time() - max_age,)).fetchall()
        return {row["name"]: row["value"] for row in rows}

    def summary(self, hours=24, now=None):
        now = time.time() if now is None else now
        since = now - hours * 3600
        stats = {}
        for row in self.db.execute("SELECT name, COUNT(*) n, AVG(value) avg, MIN(value) min, MAX(value) max, SUM(value) total FROM metric_points WHERE ts>=? GROUP BY name", (since,)).fetchall():
            stats[row["name"]] = {"samples": row["n"], "avg": row["avg"], "min": row["min"], "max": row["max"], "total": row["total"]}
        for row in self.db.execute("SELECT name, SUM(samples) n, SUM(avg*samples)/SUM(samples) avg, MIN(min) min, MAX(max) max, SUM(total) total FROM metric_hourly WHERE hour>=? GROUP BY name", (int(since / 3600),)).fetchall():
            current = stats.get(row["name"])
            if current is None:
                stats[row["name"]] = {"samples": row["n"], "avg": row["avg"], "min": row["min"], "max": row["max"], "total": row["total"]}
            else:
                samples = current["samples"] + row["n"]
                current["avg"] = (current["avg"] * current["samples"] + row["avg"] * row["n"]) / samples
                current["min"] = min(current["min"], row["min"])
                current["max"] = max(current["max"], row["max"])
                current["total"] += row["total"]
                current["samples"] = samples
        return stats


def slot_numbers(slots, previous, now):
    processing = [slot for slot in slots if slot.get("is_processing")]
    values = {
        "slots_busy": len(processing),
        "slots_total": len(slots),
        "slot_context_tokens": 0,
        "prompt_cached_tokens": 0,
        "prompt_total_tokens": 0,
    }
    tps = 0.0
    seen = {}
    for slot in processing:
        decoded = int(((slot.get("next_token") or [{}])[0]).get("n_decoded") or 0)
        prompt = int(slot.get("n_prompt_tokens") or 0)
        values["slot_context_tokens"] += prompt + decoded
        values["prompt_total_tokens"] += prompt
        values["prompt_cached_tokens"] += int(slot.get("n_prompt_tokens_cache") or 0)
        key = (slot.get("id"), slot.get("id_task"))
        seen[key] = (decoded, now)
        before = previous.get(key)
        if before and now > before[1] and decoded >= before[0]:
            tps += (decoded - before[0]) / (now - before[1])
    values["generation_tps"] = tps
    values["prompt_cache_hit"] = values["prompt_cached_tokens"] / values["prompt_total_tokens"] if values["prompt_total_tokens"] else None
    return values, seen


def count_cache_failures(log_text):
    return len(CACHE_FAILURE.findall(log_text or ""))


def counter_total(text, name):
    values = re.findall(rf"^{re.escape(name)}(?:\{{[^}}]*\}})? ([0-9][0-9.eE+-]*)$", text, re.M)
    return sum(map(float, values)) if values else None


class Counters(typing.NamedTuple):
    source: tuple
    total: float
    agents: dict | None = None


class Span:
    def __init__(self, lease_id, started):
        self.lease_id = lease_id
        self.started = started
        self.ended = None
        self.tokens = None
        self.streamed = 0
        self.sampled = 0


class SpeedMeter:
    BYTES_PER_TOKEN = 4

    def __init__(self):
        self.bytes_per_token = self.BYTES_PER_TOKEN
        self.spans = {}
        self.speeds = {}
        self.latest = 0
        self.model = None
        self.previous = None
        self.since = None

    def start(self, call_id, lease_id, now):
        self.spans.setdefault(call_id, Span(lease_id, now))

    def progress(self, call_id, streamed):
        span = self.spans.get(call_id)
        if span and span.ended is None:
            span.streamed = streamed

    def stop(self, call_id, now, tokens=None):
        span = self.spans.get(call_id)
        if not span or span.ended is not None:
            return
        span.ended, span.tokens = now, tokens
        if tokens and span.streamed and tokens >= 32:
            self.bytes_per_token = min(8, max(2, span.streamed / tokens))
        produced = tokens or span.streamed / self.bytes_per_token
        if produced and now - span.started >= 1:
            self.speeds[span.lease_id] = self.latest = produced / (now - span.started)

    def produced(self, span, inside, until):
        fresh, span.sampled = span.streamed - span.sampled, span.streamed
        if fresh:
            return fresh / self.bytes_per_token
        if span.tokens and not span.streamed:
            return span.tokens * (inside / (until - span.started) if until > span.started else 1)
        return 0 if span.ended is not None and span.streamed else None

    def window(self, since, now):
        pieces = []
        for call_id, span in list(self.spans.items()):
            if since is not None:
                until = now if span.ended is None else span.ended
                inside = until - max(span.started, since)
                if inside > 0 or (inside == 0 and (span.tokens or span.streamed > span.sampled)):
                    pieces.append((span.lease_id, inside, self.produced(span, inside, until)))
            if span.ended is not None:
                del self.spans[call_id]
        return pieces

    def sample(self, model, counters, estimate, agent_leases, now):
        if model != self.model:
            self.model, self.speeds, self.latest, self.previous = model, {}, 0, None
            self.bytes_per_token = self.BYTES_PER_TOKEN
        since, self.since = self.since, now
        pieces = self.window(since, now)
        busy = collections.Counter()
        for lease, seconds, _ in pieces:
            busy[lease] += seconds
        measured = self.speeds
        self.speeds = {lease: speed for lease, speed in measured.items() if lease in agent_leases.values()}
        if counters:
            return self.counted(counters, busy, agent_leases, now)
        if estimate is not None:
            return estimate, split_by_lease(estimate, busy, agent_leases)
        if since is None or now <= since:
            return None, None
        weights, unknown = collections.Counter(), False
        for lease, seconds, produced in pieces:
            if produced is None:
                speed = measured.get(lease, self.latest)
                unknown = unknown or not speed
                produced = speed * seconds
            weights[lease] += produced / (now - since)
        rate = sum(weights.values())
        if unknown and not rate:
            return None, None
        return rate, split_by_lease(rate, weights, agent_leases)

    def counted(self, counters, busy, agent_leases, now):
        previous, self.previous = self.previous, (counters, now)
        if previous is None:
            return None, None
        old, old_time = previous
        if old.source != counters.source or counters.total < old.total or now <= old_time:
            return None, None
        span = now - old_time
        rate = (counters.total - old.total) / span
        if counters.agents is None:
            return rate, split_by_lease(rate, busy, agent_leases)
        return rate, {
            agent: round(max(0, count - (old.agents or {}).get(agent, 0)) / span)
            for agent, count in counters.agents.items()
        }


def split_by_lease(rate, weights, agent_leases):
    whole = sum(weights.values())
    owners = collections.Counter(agent_leases.values())
    return {
        agent: round(rate * weights.get(lease, 0) / whole / owners[lease]) if whole else 0
        for agent, lease in agent_leases.items()
    }


def autonomous_attempt(queue):
    if queue:
        for job in queue.running_jobs():
            if job.get("profile") == "autonomous-agent" and job["gpus_count"] == 2 and job["state"] == "running":
                return job["id"], job["attempts"], job["unit"]
    return None


class PairMeter:
    labels = ("Dory", "Glimmer")

    def __init__(self):
        self.attempt = None
        self.timestamp = None
        self.samples = {}

    def sample(self, attempt, counts, now, ttl):
        if self.attempt != attempt:
            self.samples.clear()
        self.attempt = attempt
        self.timestamp = now
        for label, value in zip(self.labels, counts, strict=True):
            previous = self.samples.pop(label, None)
            if value is None or not math.isfinite(value) or value < 0:
                continue
            rate = None
            if previous and 0 < now - previous[0] <= ttl and value >= previous[1]:
                rate = (value - previous[1]) / (now - previous[0])
            self.samples[label] = (now, value, rate)

    def display(self, attempt, now, ttl):
        fresh = attempt == self.attempt and self.timestamp is not None and 0 <= now - self.timestamp <= ttl
        return [
            {"label": label, "current_tps": self.samples[label][2] if fresh and label in self.samples else None}
            for label in self.labels
        ]
