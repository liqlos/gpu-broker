import os
import re
import time
from datetime import datetime

CLASSES = {"now": 3, "normal": 2, "background": 1}
RANK_NAMES = {rank: name for name, rank in CLASSES.items()}
DEFAULT_SLACK = 900
DEFAULT_AGE_STEP = 3600
DEFAULT_HALF_LIFE = 86400
REQUESTERS = ("now", "normal", "background", "llm")
ACTIONS = ("wait", "preempt")

DEFAULT_YIELD = {
    "now": {"now": "wait", "normal": "preempt", "background": "preempt", "llm": "wait"},
    "normal": {"now": "wait", "normal": "wait", "background": "preempt", "llm": "wait"},
    "background": {"now": "wait", "normal": "wait", "background": "wait", "llm": "wait"},
    "llm": {"now": "wait", "normal": "wait", "background": "preempt"},
}


class Policy:
    def __init__(self, table=None, llm_idle=None, demand_quiet=900):
        self.table = {requester: dict(row) for requester, row in DEFAULT_YIELD.items()}
        for requester, row in (table or {}).items():
            self.table.setdefault(requester, {}).update(row)
        self.llm_idle = dict(llm_idle or {"now": 0, "normal": 60, "background": 600})
        self.demand_quiet = demand_quiet

    @classmethod
    def from_config(cls, config, llm_idle=None, demand_quiet=900):
        settings = (config or {}).get("resources") or {}
        return cls(settings.get("yield"), llm_idle, demand_quiet)

    def action(self, requester, holder):
        return self.table.get(requester, {}).get(holder, "wait")

    def can_preempt(self, requester, holder_class, preemptible=True):
        return bool(preemptible) and self.action(requester, holder_class) == "preempt"

    def can_release_hold(self, requester, holder_class):
        if requester == "llm":
            return True
        return CLASSES[requester] >= CLASSES[holder_class]


def validate(config):
    problems = []
    table = ((config or {}).get("resources") or {}).get("yield") or {}
    for requester, row in table.items():
        if requester not in REQUESTERS:
            problems.append(f"resources.yield.{requester}: unknown requester, expected one of {list(REQUESTERS)}")
            continue
        for holder, action in (row or {}).items():
            if holder not in CLASSES:
                problems.append(f"resources.yield.{requester}.{holder}: unknown holder class, expected one of {list(CLASSES)}")
            elif action not in ACTIONS:
                problems.append(f"resources.yield.{requester}.{holder}: {action!r} is not one of {list(ACTIONS)}")
    return problems


def llm_gate_reason(policy, job_class, busy, llm_loaded, llm_idle_seconds, quiet_since_demand, demand_seen, idle_needed=None, ignore_demand=False):
    if busy:
        parts = []
        if busy.get("active_requests"):
            parts.append(f"{busy['active_requests']} LLM request(s)")
        if busy.get("active_leases"):
            parts.append(f"{len(busy['active_leases'])} lease(s)")
        if busy.get("active_jobs"):
            parts.append(f"{len(busy['active_jobs'])} agent job(s)")
        if busy.get("active_batches"):
            parts.append(f"{len(busy['active_batches'])} batch(es)")
        return "LLM work in flight on these cards: " + (", ".join(parts) or "busy")
    if job_class == "background" and demand_seen and not ignore_demand and quiet_since_demand < policy.demand_quiet:
        return f"background waits {int(policy.demand_quiet - quiet_since_demand)} s more after the last LLM request that a queue job blocked"
    needed = policy.llm_idle.get(job_class, 0) if idle_needed is None else idle_needed
    if needed and llm_loaded and llm_idle_seconds < needed:
        return f"LLM is loaded and was used {int(llm_idle_seconds)} s ago; {job_class} jobs start after {needed} s of LLM idleness"
    return None


HOUR = 3600
WINDOW_PATTERN = re.compile(r"(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})")


def parse_window(text):
    match = WINDOW_PATTERN.fullmatch(str(text).strip())
    if not match:
        raise ValueError("use a window like 01:00-07:00 (local time, may wrap midnight)")
    h1, m1, h2, m2 = (int(part) for part in match.groups())
    if h1 > 23 or h2 > 23 or m1 > 59 or m2 > 59:
        raise ValueError("bad time of day in the window")
    if (h1, m1) == (h2, m2):
        raise ValueError("the window is empty: start and end are equal")
    return h1 * 60 + m1, h2 * 60 + m2


def normalize_window(text):
    start, end = parse_window(text)
    return f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"


def in_window(window, now_ts):
    if not window:
        return False
    try:
        start, end = parse_window(window)
    except ValueError:
        return False
    moment = datetime.fromtimestamp(now_ts)
    minutes = moment.hour * 60 + moment.minute
    if start < end:
        return start <= minutes < end
    return minutes >= start or minutes < end


def chunk_for(job, shadow, now):
    max_seconds = int(job["max_seconds"])
    if shadow is None or now + max_seconds <= shadow:
        return max_seconds
    chunk = job.get("min_chunk_seconds")
    if not chunk or not job.get("signal_before_seconds"):
        return None
    gap = shadow - now
    if gap < chunk:
        return None
    return int(min(gap, max_seconds))


def recent_stamps(stamps, now, window=HOUR):
    return [stamp for stamp in stamps if 0 <= now - stamp < window]


def rate_limit_reached(limit, stamps, now, window=HOUR):
    limit = int(limit or 0)
    return limit > 0 and len(recent_stamps(stamps, now, window)) >= limit


def unload_limit_reason(limit, stamps, now):
    if rate_limit_reached(limit, stamps, now):
        return f"waits: LLM unload limit reached ({int(limit)} per hour)"
    return None


def lost_work(job, now):
    if now is None:
        return 0.0
    since = max(job.get("saved_at") or 0.0, job.get("started") or 0.0)
    return max(0.0, now - since)


WORKTREE_MARK = "/.claude/worktrees/"


def owner_of(job):
    project = job.get("project") or ""
    if not project.startswith("agent-"):
        return project
    cwd = str(job.get("cwd") or "").rstrip("/")
    session_cwd = str(job.get("session_cwd") or "").rstrip("/")
    for path in (session_cwd, cwd):
        if WORKTREE_MARK in path + "/":
            root = (path + "/").split(WORKTREE_MARK, 1)[0]
            name = " ".join(os.path.basename(root).split())[:64]
            if name:
                return name
    if session_cwd and session_cwd != cwd:
        name = " ".join(os.path.basename(session_cwd).split())[:64]
        if name and not name.startswith("agent-"):
            return name
    return project


def decay_weight(age, half_life):
    return 0.5 ** (max(0.0, age) / max(1.0, float(half_life)))


def decayed_seconds(start, end, now, half_life):
    if end <= start:
        return 0.0
    half_life = max(1.0, float(half_life))
    scale = half_life / 0.6931471805599453
    return scale * (decay_weight(now - end, half_life) - decay_weight(now - start, half_life))


def decayed_point(amount, at, now, half_life):
    return amount * decay_weight(now - at, half_life)


def escalation(job, now, settings, expected_runtime):
    stored = job["class"]
    settings = settings or {}
    cap_name = job.get("escalate_to") or settings.get("escalation_cap") or "normal"
    cap = max(CLASSES.get(cap_name, CLASSES["normal"]), CLASSES[stored])
    step = float(settings.get("age_step_seconds", DEFAULT_AGE_STEP)) or DEFAULT_AGE_STEP
    parent = job.get("after_job")
    since = job.get("deadline_from")
    if parent and since is None:
        return stored, False
    deadline = job.get("deadline")
    steps, due = 0, False
    if deadline is not None:
        begin = deadline - (expected_runtime or 0) - float(settings.get("slack_seconds", DEFAULT_SLACK))
        if since is not None:
            begin = max(begin, since)
        if now >= begin:
            due = True
            steps = 1 + int((now - begin) // step)
    else:
        after = float(settings.get("age_after_seconds", 0) or 0)
        if after > 0:
            waited = now - max(job.get("submitted") or 0, since or 0)
            if waited >= after:
                steps = 1 + int((waited - after) // step)
    rank = min(CLASSES[stored] + steps, cap)
    return RANK_NAMES[rank], due


def effective_class(job, now, settings, expected_runtime):
    return escalation(job, now, settings, expected_runtime)[0]


def parse_deadline(value, now):
    if isinstance(value, bool):
        raise ValueError("a deadline is a duration, a time of day or an ISO time")
    if isinstance(value, (int, float)):
        return float(value) if value > 10 ** 9 else now + float(value)
    text = str(value).strip()
    if not text:
        raise ValueError("empty deadline")
    clock = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
    if clock:
        hour, minute = int(clock.group(1)), int(clock.group(2))
        if hour > 23 or minute > 59:
            raise ValueError("bad time of day")
        today = datetime.fromtimestamp(now).replace(hour=hour, minute=minute, second=0, microsecond=0)
        target = today.timestamp()
        return target if target > now else target + 86400
    duration = re.fullmatch(r"(?:(\d+)d)?\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s?)?", text.lower())
    if duration and any(duration.groups()):
        days, hours, minutes, seconds = (int(part or 0) for part in duration.groups())
        return now + days * 86400 + hours * 3600 + minutes * 60 + seconds
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        raise ValueError("use a duration like 24h, a time like 18:30 or an ISO time")


def plan_preemption(policy, requester, session, wanted, need, view, jobs, now_states=("preempting", "cancelling"), now=None, min_run=0, now_ignores_min_run=False, requester_deadline=None, protect_background=False):
    free, incoming, victims, holds = set(), set(), {}, {}
    for card, info in view.items():
        if wanted is not None and card not in wanted:
            continue
        if info["state"] == "free":
            free.add(card)
        elif info["state"] == "queue" and "job_id" in info:
            other = jobs[info["job_id"]]
            if other["state"] in now_states:
                incoming.add(card)
            elif other["state"] == "running" and policy.can_preempt(requester, other["class"], other["preemptible"]):
                young = min_run and now is not None and other.get("started") is not None and now - other["started"] < min_run and not (requester == "now" and now_ignores_min_run)
                earlier = requester_deadline is not None and other.get("deadline") is not None and other["deadline"] < requester_deadline
                shielded = protect_background and requester != "now" and other["class"] == "background"
                if not young and not earlier and not shielded:
                    victims.setdefault(other["id"], set()).add(card)
        elif info["state"] == "queue":
            holder = info["hold"]
            if holder == session:
                free.add(card)
            elif policy.can_release_hold(requester, info["class"]):
                holds.setdefault(holder, set()).add(card)
    have = len(free) + len(incoming)
    potential = sum(len(cards) for cards in victims.values()) + sum(len(cards) for cards in holds.values())
    if have >= need or have + potential < need:
        return {"feasible": have >= need, "release_holds": [], "victims": []}
    missing = need - have
    release = []
    for holder, cards in holds.items():
        if missing <= 0:
            break
        release.append(holder)
        missing -= len(cards)
    order = sorted(victims, key=lambda job_id: (CLASSES[jobs[job_id]["class"]], lost_work(jobs[job_id], now), -(jobs[job_id]["started"] or 0)))
    chosen = []
    for job_id in order:
        if missing <= 0:
            break
        chosen.append(job_id)
        missing -= len(victims[job_id])
    return {"feasible": True, "release_holds": release, "victims": chosen}


def holders(queue_jobs, holds, reservations, llm):
    rows = []
    if llm.get("active_requests") or llm.get("active_leases") or llm.get("active_jobs") or llm.get("active_batches"):
        rows.append({"kind": "llm", "class": "normal", "detail": {key: llm[key] for key in ("active_requests", "active_leases", "active_jobs", "active_batches") if key in llm}})
    for item in reservations:
        rows.append({"kind": "reservation", "class": item.get("class", "normal"), "owner": item.get("owner"), "gpus": item.get("gpus"), "state": item.get("state")})
    for job in queue_jobs:
        rows.append({"kind": "job", "class": job["class"], "id": job["id"], "name": job.get("name"), "gpus": job.get("gpus"), "preemptible": bool(job.get("preemptible"))})
    for session, hold in holds.items():
        rows.append({"kind": "hold", "class": hold["class"], "session": str(session)[:8], "gpus": hold["gpus"]})
    return rows


def would_yield(policy, requester, rows):
    out = []
    for row in rows:
        if row["kind"] == "job":
            out.append({**row, "action": "preempt" if policy.can_preempt(requester, row["class"], row.get("preemptible", True)) else "wait"})
        elif row["kind"] == "hold":
            out.append({**row, "action": "release" if policy.can_release_hold(requester, row["class"]) else "wait"})
        else:
            out.append({**row, "action": policy.action(requester, row["class"])})
    return out
