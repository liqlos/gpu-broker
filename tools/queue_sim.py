#!/usr/bin/env python3
import argparse
import heapq
import os
import sqlite3
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from resources import CLASSES, decayed_point, decayed_seconds, escalation, owner_of

LONG_WAIT = 3 * 3600
OLD_WINDOW = 86400


def load(path):
    connection = sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(queue_jobs)").fetchall()}
    wanted = ["id", "class", "submitted", "started", "finished", "gpus_count", "max_seconds", "project", "state", "priority", "cwd", "session_cwd"]
    select = ",".join(name if name in columns else f"NULL AS {name}" for name in wanted)
    rows = [dict(row) for row in connection.execute(f"SELECT {select} FROM queue_jobs ORDER BY submitted").fetchall()]
    connection.close()
    jobs, skipped = [], 0
    for row in rows:
        if row["started"] is None or row["finished"] is None or row["class"] not in CLASSES:
            skipped += 1
            continue
        row["cwd"] = row["cwd"] or ""
        row["gpus"] = max(1, int(row["gpus_count"] or 1))
        row["duration"] = max(1.0, float(row["finished"]) - float(row["started"]))
        row["max_seconds"] = max(int(row["max_seconds"] or 0), int(row["duration"]))
        row["priority"] = int(row["priority"] or 0)
        jobs.append(row)
    return jobs, skipped


class Rules:
    def __init__(self, name, options, cards):
        self.name = name
        self.options = options
        self.cards = cards
        self.new = name == "new"
        self.records = {}
        self.penalties = {}

    def key_of(self, job):
        return owner_of(job) if self.new else job["project"]

    def usage(self, key, now):
        total = 0.0
        for start, end, gpus in self.records.get(key, ()):
            if self.new:
                total += decayed_seconds(start, min(end, now), now, self.options.half_life) * gpus
            else:
                since = now - OLD_WINDOW
                if end > since:
                    total += max(0.0, min(end, now) - max(start, since)) * gpus
        if self.new:
            total += sum(decayed_point(amount, at, now, self.options.half_life) for at, amount in self.penalties.get(key, ()))
        return total

    def settings(self):
        return {"age_after_seconds": self.options.age_after, "age_step_seconds": self.options.age_step, "escalation_cap": self.options.cap}

    def order(self, queue, now):
        usage = {}
        keyed = []
        for job in queue:
            key = self.key_of(job)
            if key not in usage:
                usage[key] = self.usage(key, now)
            if self.new:
                cls, due = escalation({"class": job["class"], "submitted": job["submitted"]}, now, self.settings(), job["max_seconds"])
                keyed.append(((-CLASSES[cls], 0 if due else 1, 0, -job["priority"], usage[key], job["submitted"]), job))
            else:
                keyed.append(((-CLASSES[job["class"]], -job["priority"], usage[key], job["submitted"]), job))
        keyed.sort(key=lambda item: item[0])
        return [job for _, job in keyed]

    def start(self, job, now):
        key = self.key_of(job)
        self.records.setdefault(key, []).append((now, now + job["duration"], job["gpus"]))
        if self.new and self.options.penalty > 0:
            self.penalties.setdefault(key, []).append((now, self.options.penalty))


def simulate(jobs, rules, cards=2):
    pending = sorted(jobs, key=lambda job: job["submitted"])
    arrivals = 0
    queue, running = [], []
    free = cards
    waits = {}
    now = pending[0]["submitted"] if pending else 0.0
    while arrivals < len(pending) or queue or running:
        while arrivals < len(pending) and pending[arrivals]["submitted"] <= now:
            queue.append(pending[arrivals])
            arrivals += 1
        while running and running[0][0] <= now:
            _, gpus, _ = heapq.heappop(running)
            free += gpus
        started = True
        while started and queue:
            started = False
            ordered = rules.order(queue, now)
            shadow = None
            for index, job in enumerate(ordered):
                if job["gpus"] <= free and (shadow is None or now + job["max_seconds"] <= shadow):
                    queue.remove(job)
                    free -= job["gpus"]
                    heapq.heappush(running, (now + job["duration"], job["gpus"], job["id"]))
                    rules.start(job, now)
                    waits[job["id"]] = now - job["submitted"]
                    started = True
                    break
                if shadow is None:
                    need, available = job["gpus"] - free, 0
                    shadow = float("inf")
                    for end, gpus, _ in sorted(running):
                        available += gpus
                        if available >= need:
                            shadow = end
                            break
        upcoming = []
        if arrivals < len(pending):
            upcoming.append(pending[arrivals]["submitted"])
        if running:
            upcoming.append(running[0][0])
        if not upcoming:
            break
        now = max(now, min(upcoming))
    return waits


def stats(jobs, waits):
    table = {}
    for cls in sorted(CLASSES, key=lambda name: -CLASSES[name]):
        values = [waits[job["id"]] for job in jobs if job["class"] == cls and job["id"] in waits]
        if values:
            table[cls] = {"count": len(values), "mean": sum(values) / len(values), "max": max(values), "long": sum(1 for value in values if value > LONG_WAIT)}
    return table


def hours(seconds):
    return f"{seconds / 3600:.2f}h"


def render(label, table):
    lines = [f"{label}", f"  {'class':<12}{'count':>7}{'mean wait':>12}{'max wait':>12}{'> 3h':>7}"]
    for cls, row in table.items():
        lines.append(f"  {cls:<12}{row['count']:>7}{hours(row['mean']):>12}{hours(row['max']):>12}{row['long']:>7}")
    return "\n".join(lines)


def run(path, options):
    jobs, skipped = load(path)
    results = {}
    for name in ("old", "new"):
        rules = Rules(name, options, options.cards)
        results[name] = stats(jobs, simulate(jobs, rules, options.cards))
    return jobs, skipped, results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay recorded queue jobs under the old and the new ordering rules (no preemption, no LLM gating, recorded run times).")
    parser.add_argument("db", help="queue.sqlite3 (opened read-only)")
    parser.add_argument("--cards", type=int, default=2)
    parser.add_argument("--age-after", type=float, default=3600.0, dest="age_after", help="seconds a job waits before it rises one class (default 3600)")
    parser.add_argument("--age-step", type=float, default=3600.0, dest="age_step")
    parser.add_argument("--cap", default="normal", choices=list(CLASSES))
    parser.add_argument("--half-life", type=float, default=86400.0, dest="half_life")
    parser.add_argument("--penalty", type=float, default=600.0)
    options = parser.parse_args(argv)
    jobs, skipped, results = run(options.db, options)
    print(f"{len(jobs)} jobs replayed on {options.cards} cards ({skipped} never ran, skipped)")
    print(render("old rules: stored class, 24 h usage window, per project", results["old"]))
    print(render(f"new rules: owner usage, half-life {hours(options.half_life)}, start penalty {options.penalty:.0f}, aging after {hours(options.age_after)} step {hours(options.age_step)}, cap {options.cap}", results["new"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
