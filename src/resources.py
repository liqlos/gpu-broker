CLASSES = {"now": 3, "normal": 2, "background": 1}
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


def llm_gate_reason(policy, job_class, busy, llm_loaded, llm_idle_seconds, quiet_since_demand, demand_seen):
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
    if job_class == "background" and demand_seen and quiet_since_demand < policy.demand_quiet:
        return f"background waits {int(policy.demand_quiet - quiet_since_demand)} s more after the last LLM request that a queue job blocked"
    needed = policy.llm_idle.get(job_class, 0)
    if needed and llm_loaded and llm_idle_seconds < needed:
        return f"LLM is loaded and was used {int(llm_idle_seconds)} s ago; {job_class} jobs start after {needed} s of LLM idleness"
    return None


def plan_preemption(policy, requester, session, wanted, need, view, jobs, now_states=("preempting", "cancelling")):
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
    order = sorted(victims, key=lambda job_id: (CLASSES[jobs[job_id]["class"]], -(jobs[job_id]["started"] or 0)))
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
