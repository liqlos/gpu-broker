import copy
import json
import math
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
    problems = yield_problems(((config or {}).get("resources") or {}).get("yield") or {})
    problems.extend(validate_tree(policy_tree((config or {}).get("gpu_queue") or {}, {})))
    return problems


def yield_problems(table):
    problems = []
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


DEFAULT_WEIGHTS = {"w_age": 10.0, "w_fair": 60.0, "w_size": 0.0, "w_manual": 1000.0}
DEFAULT_FAIR_CAP = 14400
MAX_RETRIES = 10
PROFILE_KEYS = ("class", "llm_idle_seconds", "preemptible", "always_preemptible", "escalate_to", "age_after_seconds", "window", "deadline", "signal_before", "retries")
PROFILE_NAME = re.compile(r"^[A-Za-z0-9._-]{1,32}$")
SECTIONS = {
    "limits": {"max_llm_unloads_per_hour": ("int0", 0), "max_preemptions_per_hour": ("int0", 0), "max_preemptions": ("int0", 3), "min_run_seconds": ("num0", 600), "now_ignores_min_run": ("bool", False)},
    "escalation": {"age_after_seconds": ("num0", 0), "age_step_seconds": ("pos", DEFAULT_AGE_STEP), "escalation_cap": ("class", "normal"), "slack_seconds": ("num0", DEFAULT_SLACK)},
    "fairness": {"usage_half_life_seconds": ("pos", DEFAULT_HALF_LIFE), "start_penalty_gpu_seconds": ("num0", 600), "fair_cap_gpu_seconds": ("num0", DEFAULT_FAIR_CAP)},
    "llm_idle": {"normal_llm_idle_seconds": ("num0", 60), "background_llm_idle_seconds": ("num0", 600), "window_llm_idle_seconds": ("num0", 60), "background_after_llm_demand_seconds": ("num0", 900)},
    "notify": {"warn_enabled": ("bool", False), "warn_check_seconds": ("pos", 300), "warn_wait_seconds": ("num0", 21600)},
    "retry": {"retry_backoff_seconds": ("num0", 60)},
    "throughput": {"batch_linger_seconds": ("num0", 120), "reserve_refused_log_seconds": ("num0", 300)},
}
POLICY_TOP = tuple(SECTIONS) + ("weights", "profiles", "yield")


def duration_seconds(value):
    if isinstance(value, bool):
        raise ValueError("a duration is seconds or a form like 90m, 2h, 1h30m")
    if isinstance(value, (int, float)):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("a duration must be finite")
        return int(value)
    text = str(value).strip().lower()
    match = re.fullmatch(r"(?:(\d+)d)?\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s?)?", text)
    if not text or not match or not any(match.groups()):
        raise ValueError("a duration is seconds or a form like 90m, 2h, 1h30m")
    days, hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def number_problem(kind, value):
    if kind == "bool":
        return None if isinstance(value, bool) else "must be true or false"
    if kind == "class":
        return None if value in CLASSES else f"must be one of {list(CLASSES)}"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "must be a number"
    if kind == "int0":
        return None if isinstance(value, int) and value >= 0 else "must be a whole number, 0 or more"
    if kind == "num0":
        return None if value >= 0 else "must be 0 or more"
    if kind == "pos":
        return None if value > 0 else "must be more than 0"
    return None


def profile_problems(name, profile):
    where = f"profiles.{name}"
    if not PROFILE_NAME.match(str(name)):
        return [f"{where}: the name must be 1 to 32 letters, digits, dots, dashes or underscores"]
    if not isinstance(profile, dict):
        return [f"{where}: must be a table of settings"]
    problems = []
    for key, value in profile.items():
        if key not in PROFILE_KEYS:
            problems.append(f"{where}.{key}: unknown key, expected one of {list(PROFILE_KEYS)}")
            continue
        if key in ("class", "escalate_to"):
            if value not in CLASSES:
                problems.append(f"{where}.{key}: must be one of {list(CLASSES)}")
        elif key in ("preemptible", "always_preemptible"):
            if not isinstance(value, bool):
                problems.append(f"{where}.{key}: must be true or false")
        elif key == "llm_idle_seconds":
            problem = number_problem("num0", value)
            if problem:
                problems.append(f"{where}.{key}: {problem}")
        elif key == "age_after_seconds":
            problem = number_problem("num0", value)
            if problem:
                problems.append(f"{where}.{key}: {problem}")
        elif key == "retries":
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_RETRIES:
                problems.append(f"{where}.{key}: must be a whole number from 0 to {MAX_RETRIES}")
        elif key == "window":
            try:
                parse_window(value)
            except (ValueError, TypeError) as exc:
                problems.append(f"{where}.{key}: {exc}")
        elif key in ("deadline", "signal_before"):
            try:
                if duration_seconds(value) <= 0:
                    problems.append(f"{where}.{key}: must be a positive duration")
            except ValueError as exc:
                problems.append(f"{where}.{key}: {exc}")
    if profile.get("always_preemptible") and (profile.get("class") != "background" or not profile.get("preemptible")):
        problems.append(f"{where}.always_preemptible: requires class background and preemptible true")
    if profile.get("always_preemptible") and (profile.get("deadline") or profile.get("escalate_to", "background") != "background"):
        problems.append(f"{where}.always_preemptible: cannot escalate")
    if profile.get("class") in CLASSES and profile.get("escalate_to") in CLASSES and CLASSES[profile["escalate_to"]] < CLASSES[profile["class"]]:
        problems.append(f"{where}.escalate_to: lower than the class {profile['class']}")
    return problems


def policy_tree(settings, yield_table):
    settings = settings or {}
    tree = {section: {key: settings.get(key, default) for key, (_, default) in keys.items()} for section, keys in SECTIONS.items()}
    tree["weights"] = {**DEFAULT_WEIGHTS, **(settings.get("weights") or {})}
    tree["profiles"] = copy.deepcopy(settings.get("profiles") or {})
    tree["yield"] = copy.deepcopy(yield_table or {})
    return tree


def tree_settings(tree):
    flat = {}
    for section, keys in SECTIONS.items():
        for key, (_, default) in keys.items():
            flat[key] = (tree.get(section) or {}).get(key, default)
    flat["weights"] = {key: float(value) for key, value in {**DEFAULT_WEIGHTS, **(tree.get("weights") or {})}.items()}
    flat["profiles"] = copy.deepcopy(tree.get("profiles") or {})
    return flat


def validate_tree(tree):
    problems = []
    for section, keys in SECTIONS.items():
        values = tree.get(section) or {}
        for key, value in values.items():
            if key not in keys:
                problems.append(f"{section}.{key}: unknown setting, expected one of {list(keys)}")
                continue
            problem = number_problem(keys[key][0], value)
            if problem:
                problems.append(f"{section}.{key}: {problem}")
    for key, value in (tree.get("weights") or {}).items():
        if key not in DEFAULT_WEIGHTS:
            problems.append(f"weights.{key}: unknown weight, expected one of {list(DEFAULT_WEIGHTS)}")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            problems.append(f"weights.{key}: must be a number")
    profiles = tree.get("profiles") or {}
    if not isinstance(profiles, dict):
        problems.append("profiles: must be a table")
    else:
        for name, profile in profiles.items():
            problems.extend(profile_problems(name, profile))
    return problems


def patch_shape_problems(patch):
    if not isinstance(patch, dict) or not patch:
        return ["the patch must be a non-empty JSON object"]
    problems = []
    for section, body in patch.items():
        if section not in POLICY_TOP:
            problems.append(f"{section}: unknown key, expected one of {list(POLICY_TOP)}")
        elif not isinstance(body, dict):
            problems.append(f"{section}: must be an object")
        elif section in SECTIONS:
            for key in body:
                if key not in SECTIONS[section]:
                    problems.append(f"{section}.{key}: unknown setting, expected one of {list(SECTIONS[section])}")
        elif section == "weights":
            for key in body:
                if key not in DEFAULT_WEIGHTS:
                    problems.append(f"weights.{key}: unknown weight, expected one of {list(DEFAULT_WEIGHTS)}")
        elif section == "profiles":
            for name, profile in body.items():
                if not PROFILE_NAME.match(str(name)):
                    problems.append(f"profiles.{name}: the name must be 1 to 32 letters, digits, dots, dashes or underscores")
                elif profile is not None and not isinstance(profile, dict):
                    problems.append(f"profiles.{name}: must be an object or null")
                elif profile:
                    for key in profile:
                        if key not in PROFILE_KEYS:
                            problems.append(f"profiles.{name}.{key}: unknown key, expected one of {list(PROFILE_KEYS)}")
        elif section == "yield":
            for requester, row in body.items():
                if not isinstance(row, dict):
                    problems.append(f"yield.{requester}: must be an object")
            problems.extend(yield_problems({requester: row for requester, row in body.items() if isinstance(row, dict)}))
    return problems


def apply_patch(base, patch):
    out = copy.deepcopy(base)
    for key, value in patch.items():
        if value is None:
            out.pop(key, None)
        elif isinstance(value, dict):
            current = out.get(key)
            out[key] = apply_patch(current if isinstance(current, dict) else {}, value)
        else:
            out[key] = value
    return out


def compose_patch(old, patch):
    out = copy.deepcopy(old)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = compose_patch(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_profile(spec, profile):
    spec = dict(spec)
    applied = []
    for key in ("class", "preemptible", "escalate_to", "window", "deadline", "signal_before", "retries"):
        if key not in (profile or {}):
            continue
        unset = spec.get("class") is None and spec.get("priority_class") is None if key == "class" else spec.get(key) is None
        if unset:
            spec[key] = profile[key]
            applied.append(key)
    return spec, applied


def fair_share(job, usage_by_owner, peers=None, cap=DEFAULT_FAIR_CAP):
    owners = set(usage_by_owner) if peers is None else set(peers)
    owners.add(owner_of(job))
    if len(owners) < 2:
        return None
    limit = float("inf") if cap is None else float(cap)
    used = {owner: min(max(0.0, usage_by_owner.get(owner, 0.0)), limit) for owner in owners}
    total = sum(used.values())
    if total <= 0:
        return 0.0
    return used[owner_of(job)] / total


def score(job, usage_by_owner, now, weights=None, peers=None, cap=DEFAULT_FAIR_CAP):
    weight = {**DEFAULT_WEIGHTS, **(weights or {})}
    age_hours = max(0.0, now - float(job.get("submitted") or now)) / HOUR
    size_term = -float(job.get("gpus_count") or job.get("gpus") or 1) * float(job.get("max_seconds") or 0) / HOUR
    share = fair_share(job, usage_by_owner, peers, cap)
    fair_term = 0.0 if share is None else weight["w_fair"] * (1.0 - share)
    return weight["w_age"] * age_hours + fair_term + weight["w_size"] * size_term + weight["w_manual"] * float(job.get("priority") or 0)


def queue_order_key(job, usage_by_owner, now, weights=None, peers=None, cap=DEFAULT_FAIR_CAP):
    due = job["deadline_due"]
    return (-CLASSES[job["class"]], 0 if due else 1, (job["deadline"] or 0) if due else 0, -score(job, usage_by_owner, now, weights, peers, cap), job["submitted"])


def cards_of(job):
    wanted = job.get("gpu_ids")
    if isinstance(wanted, str):
        wanted = json.loads(wanted)
    return list(wanted) if wanted else None


def estimate_sequence(state, jobs):
    now = state["now"]
    free_at, why = {}, {}
    busy = state.get("busy") or {}
    for card in state["cards"]:
        info = busy.get(card)
        if info is None:
            free_at[card] = now
        else:
            until = info.get("until")
            free_at[card] = None if until is None else max(now, until)
            why[card] = info.get("why")
    finished = dict(state.get("finished") or {})
    memory = state.get("card_memory") or {}
    results = []
    for job in jobs:
        count = int(job.get("gpus_count") or job.get("gpus") or 1)
        need_mb = job.get("vram_mb") or 0
        pool = [card for card in free_at if not need_mb or memory.get(card) is None or memory[card] >= need_mb]
        wanted = cards_of(job)
        result = {"start": None, "finish": None, "unknown": True, "reason": None}
        if wanted:
            chosen = list(wanted)
            fits = all(card in pool for card in chosen)
        else:
            chosen = sorted(pool, key=lambda card: (math.inf if free_at[card] is None else free_at[card], card))[:count]
            fits = len(chosen) >= count
        if not fits:
            result["reason"] = f"no {len(wanted) if wanted else count} card(s) with enough memory"
            results.append(result)
            if job.get("id") is not None:
                finished[job["id"]] = None
            continue
        start = now
        parent = job.get("after_job")
        blocked = None
        if parent:
            if parent not in finished or finished[parent] is None:
                blocked = f"waits for job {parent}, whose end is not known"
            else:
                start = max(start, finished[parent])
        for card in chosen:
            if free_at[card] is None and blocked is None:
                blocked = why.get(card) or f"card {card} is busy and its end is not known"
        if blocked is None:
            start = max([start, job.get("not_before") or 0] + [free_at[card] for card in chosen])
            end = start + float(job["max_seconds"])
            result.update({"start": start, "finish": end, "unknown": False})
        else:
            end = None
            result["reason"] = blocked
        for card in chosen:
            free_at[card] = end
        if job.get("id") is not None:
            finished[job["id"]] = end
        results.append(result)
    return results


def estimate_start(job, state):
    return estimate_sequence(state, list(state.get("ahead") or []) + [job])[-1]


def misses_deadline(estimate, deadline):
    if deadline is None or estimate is None or estimate.get("unknown"):
        return None
    return estimate["finish"] > deadline


def batch_compatible(candidate, cards, hold_class, card_memory=None):
    if candidate["class"] != hold_class:
        return False
    wanted = cards_of(candidate)
    if wanted:
        if not set(wanted) <= set(cards):
            return False
    elif int(candidate.get("gpus_count") or 1) > len(cards):
        return False
    need = candidate.get("vram_mb")
    if need and card_memory is not None and any(card_memory(card) < need for card in cards):
        return False
    return True


def linger_applies(linger_seconds, ended_at, now, compatible_waiting, llm_demand_age=None, urgent_waiting=False, llm_quiet_seconds=60):
    if not linger_seconds or linger_seconds <= 0 or compatible_waiting <= 0 or urgent_waiting:
        return False
    if llm_demand_age is not None and llm_demand_age < llm_quiet_seconds:
        return False
    return 0 <= now - ended_at < linger_seconds


def read_topic(path):
    try:
        with open(path, encoding="utf-8") as handle:
            rows = handle.read().splitlines()
    except OSError:
        return None
    for row in rows:
        key, sep, value = row.strip().partition("=")
        if sep and key.strip() == "TOPIC":
            return value.strip().strip("'\"") or None
    return None
