import collections
import re
import time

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


def generated_token_rate(total, source, previous, now):
    current = (source, total, now)
    if previous is None:
        return None, current
    old_source, old_total, old_time = previous
    if source != old_source or total < old_total or now <= old_time:
        return None, current
    return (total - old_total) / (now - old_time), current


def agent_token_rates(text, source, previous, now):
    if "# TYPE llamacpp:broker_agent_tokens_total counter" not in text:
        return None, None
    counters = {agent: int(count) for agent, count in re.findall(
        r'^llamacpp:broker_agent_tokens_total\{agent="([0-9a-f]{32})"\} ([0-9]+)$', text, re.M,
    )}
    current = (source, counters, now)
    if previous is None or previous[0] != source or now <= previous[2]:
        return None, current
    _, old_counters, old_time = previous
    span = now - old_time
    return {
        agent: round(max(0, count - old_counters.get(agent, 0)) / span)
        for agent, count in counters.items()
    }, current


class DecodeClock:
    def __init__(self):
        self.spans = {}
        self.since = None

    def start(self, call_id, lease_id, now):
        self.spans.setdefault(call_id, [lease_id, now, None])

    def stop(self, call_id, now):
        span = self.spans.get(call_id)
        if span and span[2] is None:
            span[2] = now

    def take(self, now):
        since, self.since = self.since, now
        busy = {}
        for call_id, (lease_id, started, ended) in list(self.spans.items()):
            if since is not None:
                seconds = (now if ended is None else ended) - max(started, since)
                if seconds > 0:
                    busy[lease_id] = busy.get(lease_id, 0) + seconds
            if ended is not None:
                del self.spans[call_id]
        return busy


def shared_agent_rates(rate, busy, agent_leases):
    if rate is None:
        return None
    whole = sum(busy.values())
    owners = collections.Counter(agent_leases.values())
    return {
        agent: round(rate * busy.get(lease, 0) / whole / owners[lease]) if whole else 0
        for agent, lease in agent_leases.items()
    }
