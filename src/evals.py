import datetime
import json
import os
import re
import shutil
import subprocess
import time
import tomllib

FINAL = ("succeeded", "failed", "cancelled", "interrupted")
BUSY = ("queued", "acquiring", "starting", "running", "cancel_requested")


class SuiteError(Exception):
    pass


def load(directory):
    path = os.path.join(directory, "eval.toml")
    if not os.path.isfile(path):
        raise SuiteError(f"no eval.toml in {directory}")
    with open(path, "rb") as handle:
        data = tomllib.load(handle)
    suite = {"dir": os.path.abspath(directory), "raw": data}
    repo = data.get("repo")
    if not repo:
        raise SuiteError("eval.toml: repo is required")
    suite["repo"] = os.path.abspath(os.path.join(directory, os.path.expanduser(repo)))
    suite["reps"] = int(data.get("reps", 3))
    advice = data.get("advice") or {}
    suite["min_runs"] = int(advice.get("min_runs", 3))
    suite["min_pass"] = float(advice.get("min_pass", 2 / 3))
    defaults = data.get("defaults") or {}
    suite["default"] = variant(defaults, "default")
    suite["variants"] = [variant(item, item.get("name") or f"v{index + 1}") for index, item in enumerate(data.get("variants") or [])]
    suite["tasks"] = []
    for index, item in enumerate(data.get("tasks") or []):
        task_id = item.get("id")
        if not task_id or not re.fullmatch(r"[A-Za-z0-9_.-]+", task_id):
            raise SuiteError(f"tasks[{index}]: id must be letters, digits, dot, dash or underscore")
        prompts = item.get("prompts") or ({} if not item.get("prompt") else {"*": item["prompt"]})
        if not prompts:
            raise SuiteError(f"task {task_id}: prompt or prompts is required")
        hidden = []
        for entry in item.get("hidden") or []:
            source, _, target = entry.partition(":")
            if not target:
                raise SuiteError(f"task {task_id}: hidden entry {entry!r} must be source:target")
            hidden.append((source, target))
        suite["tasks"].append({
            "id": task_id,
            "level": item.get("level", ""),
            "kind": item.get("kind", ""),
            "area": item.get("area", ""),
            "lines": item.get("lines"),
            "difficulty": int(item.get("difficulty", index + 1)),
            "base": str(item.get("base") or ""),
            "prompts": prompts,
            "files": list(item.get("files") or []),
            "test_command": item.get("test_command"),
            "score": item.get("score"),
            "score_pattern": item.get("score_pattern"),
            "hidden": hidden,
            "timeout": int(item.get("timeout", 10800)),
        })
    if not suite["tasks"]:
        raise SuiteError("eval.toml: at least one [[tasks]] entry is required")
    ids = [task["id"] for task in suite["tasks"]]
    if len(set(ids)) != len(ids):
        raise SuiteError("eval.toml: task ids must be unique")
    names = [item["name"] for item in suite["variants"]]
    if len(set(names)) != len(names):
        raise SuiteError("eval.toml: variant names must be unique")
    return suite


def variant(item, name):
    out = {"name": name}
    for key in ("form", "reasoning_level", "temperature", "context_length"):
        if item.get(key) is not None:
            out[key] = item[key]
    return out


def git(repo, *args, timeout=30):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=timeout)


def problems(suite, levels=None):
    found = []
    if git(suite["repo"], "rev-parse", "--show-toplevel").returncode != 0:
        return [f"repo {suite['repo']} is not a Git repository"]
    top = git(suite["repo"], "rev-parse", "--show-toplevel").stdout.strip()
    inside = os.path.relpath(suite["dir"], top) if os.path.abspath(suite["dir"]).startswith(os.path.abspath(top) + os.sep) else None
    for task in suite["tasks"]:
        name = f"task {task['id']}"
        if not task["base"]:
            found.append(f"{name}: base (the commit the agent starts from) is required")
            continue
        if git(suite["repo"], "rev-parse", "--verify", "--quiet", f"{task['base']}^{{commit}}").returncode != 0:
            found.append(f"{name}: base {task['base']} is not a commit of {suite['repo']}")
            continue
        if not task["score"]:
            found.append(f"{name}: score (the hidden check command) is required")
        for form, prompt in task["prompts"].items():
            if not os.path.isfile(os.path.join(suite["dir"], prompt)):
                found.append(f"{name}: prompt file {prompt} for form {form} is missing")
        for source, target in task["hidden"]:
            if not os.path.exists(os.path.join(suite["dir"], source)):
                found.append(f"{name}: hidden source {source} is missing")
        for path in leaked(suite, task, inside):
            found.append(f"{name}: {path} is in the base commit, so the agent can read the hidden checks")
        if levels is not None and task["level"] and task["level"] not in levels:
            found.append(f"{name}: level {task['level']!r} is not one of the guidance levels {sorted(levels)} (allowed, but advice cannot name its settings)")
        if not prompt_for_exists(task, suite["default"]):
            found.append(f"{name}: no prompt for the default form {suite['default'].get('form')}")
    return found


def leaked(suite, task, inside=None):
    out = []
    for source, target in task["hidden"]:
        origin = os.path.join(suite["dir"], source)
        listed = git(suite["repo"], "ls-tree", "-r", "--name-only", task["base"], "--", target)
        if listed.returncode != 0 or not listed.stdout.strip():
            continue
        if not os.path.isfile(origin):
            out.append(target)
            continue
        shown = subprocess.run(["git", "-C", suite["repo"], "show", f"{task['base']}:{target}"], capture_output=True, timeout=30)
        with open(origin, "rb") as handle:
            if shown.returncode == 0 and shown.stdout == handle.read():
                out.append(target)
    if inside:
        listed = git(suite["repo"], "ls-tree", "-r", "--name-only", task["base"], "--", inside)
        if listed.returncode == 0 and listed.stdout.strip():
            out.append(inside)
    return out


def prompt_for(suite, task, chosen):
    form = chosen.get("form")
    path = task["prompts"].get(form) if form else None
    path = path or task["prompts"].get("*")
    if path is None:
        return None
    with open(os.path.join(suite["dir"], path), encoding="utf-8") as handle:
        return handle.read()


def matrix(suite, mode, task_id=None, variant_name=None):
    if mode == "model":
        tasks = [task for task in suite["tasks"] if task["id"] == (task_id or suite["raw"].get("model_task") or suite["tasks"][0]["id"])]
        if not tasks:
            raise SuiteError(f"no task {task_id}")
        chosen = suite["variants"] or [suite["default"]]
        if variant_name:
            chosen = [item for item in chosen if item["name"] == variant_name]
    else:
        tasks = [task for task in suite["tasks"] if not task_id or task["id"] == task_id]
        chosen = [next((item for item in suite["variants"] if item["name"] == variant_name), None) or suite["default"]] if variant_name else [suite["default"]]
    runs = []
    for task in tasks:
        for item in chosen:
            if prompt_for_exists(task, item):
                for rep in range(1, suite["reps"] + 1):
                    runs.append({"task": task["id"], "variant": item["name"], "rep": rep})
    return runs


def prompt_for_exists(task, chosen):
    return chosen.get("form") in task["prompts"] or "*" in task["prompts"]


def results_path(suite):
    return os.path.join(suite["dir"], "results.jsonl")


def results(suite):
    path = results_path(suite)
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pending(suite, runs, model, rows=None):
    done = {}
    for row in rows if rows is not None else results(suite):
        if row.get("model") == model:
            key = (row["task"], row["variant"])
            done[key] = done.get(key, 0) + 1
    out = []
    for run in runs:
        key = (run["task"], run["variant"])
        if done.get(key, 0) >= run["rep"]:
            continue
        out.append(run)
    return out


def parse_score(text, pattern, returncode):
    passed = total = None
    if pattern:
        match = None
        for match in re.finditer(pattern, text or ""):
            pass
        if match and len(match.groups()) >= 2:
            passed, total = int(match.group(1)), int(match.group(2))
    ok = returncode == 0 and (total is None or passed == total)
    return {"pass": ok, "passed": passed, "total": total, "exit": returncode}


def outcome(agent_state, score, suspicious, scored=True):
    if agent_state != "succeeded":
        return "agent-failed"
    if not scored:
        return "unscored-flagged" if suspicious else "unscored"
    if not score or not score["pass"]:
        return "fail"
    return "pass-flagged" if suspicious else "pass"


def cells(rows, model=None):
    grouped = {}
    for row in rows:
        if model and row.get("model") != model:
            continue
        key = (row.get("model"), row["task"], row["variant"])
        grouped.setdefault(key, []).append(row)
    return grouped


def summary(rows):
    clean = sum(1 for row in rows if row["outcome"] == "pass")
    minutes = sorted(row["minutes"] for row in rows if row.get("minutes") is not None)
    return {"runs": len(rows), "clean": clean, "flagged": sum(1 for row in rows if row["outcome"] == "pass-flagged"), "median_minutes": minutes[len(minutes) // 2] if minutes else None}


def verdict(stats, suite):
    if stats["runs"] < suite["min_runs"]:
        return "too few runs"
    return "ok" if stats["clean"] / stats["runs"] + 1e-9 >= suite["min_pass"] else "not ok"


def advice(suite, rows, model):
    lines = []
    by_task = {task["id"]: task for task in suite["tasks"]}
    grouped = cells(rows, model)
    default = suite["default"]["name"]
    project = {}
    for (_, task_id, name), items in grouped.items():
        if name == default and task_id in by_task:
            project[task_id] = verdict(summary(items), suite)
    if project:
        ladder = sorted(by_task.values(), key=lambda task: task["difficulty"])
        reached = None
        stopped = None
        for task in ladder:
            state = project.get(task["id"], "too few runs")
            if state != "ok":
                stopped = (task, state)
                break
            reached = task
        settings = ", ".join(f"{key} {value}" for key, value in suite["default"].items() if key != "name") or "broker defaults"
        if reached:
            lines.append(f"delegate tasks up to difficulty {reached['difficulty']} (like {reached['id']}{', level ' + reached['level'] if reached['level'] else ''}) with {settings}")
        if stopped:
            task, state = stopped
            if state == "too few runs":
                lines.append(f"difficulty {task['difficulty']} ({task['id']}): not enough runs yet (need {suite['min_runs']})")
            else:
                lines.append(f"difficulty {task['difficulty']} ({task['id']}): fails too often; keep such tasks for a stronger model or give a fuller form")
    for task_id in by_task:
        variants = [(name, summary(items)) for (_, tid, name), items in grouped.items() if tid == task_id and name != default]
        variants = [(name, stats) for name, stats in variants if stats["runs"] >= suite["min_runs"]]
        if len(variants) < 2:
            continue
        best = max(variants, key=lambda pair: (pair[1]["clean"] / pair[1]["runs"], -(pair[1]["median_minutes"] or 0)))
        lines.append(f"on {task_id}: variant {best[0]} did best ({best[1]['clean']}/{best[1]['runs']} clean, median {best[1]['median_minutes']} min)")
    if not lines:
        lines.append("not enough runs yet for advice")
    return lines


def report(suite, model=None, rows=None):
    rows = results(suite) if rows is None else rows
    out = [f"{'model':28} {'task':14} {'diff':>4} {'variant':10} {'runs':>4} {'clean':>5} {'flagged':>7} {'median min':>10}  verdict"]
    difficulty = {task["id"]: task["difficulty"] for task in suite["tasks"]}
    for (row_model, task_id, name), items in sorted(cells(rows, model).items(), key=lambda pair: (pair[0][0] or "", difficulty.get(pair[0][1], 0), pair[0][2])):
        stats = summary(items)
        median = "-" if stats["median_minutes"] is None else f"{stats['median_minutes']:.0f}"
        out.append(f"{str(row_model)[:28]:28} {task_id[:14]:14} {difficulty.get(task_id, 0):4d} {name[:10]:10} {stats['runs']:4d} {stats['clean']:5d} {stats['flagged']:7d} {median:>10}  {verdict(stats, suite)}")
    return out


def busy_reason(status, resources):
    running = [agent for agent in status.get("agents") or [] if agent.get("status") in BUSY]
    if running:
        return f"{len(running)} agent(s) running; eval uses one seat only when no other agent is active"
    pushed = [row for row in resources.get("holders") or [] if row.get("action") in ("preempt", "release")]
    if pushed:
        return "an eval agent would push out " + ", ".join(f"{row['kind']} {row.get('id') or row.get('owner') or row.get('session')}" for row in pushed)
    return None


def run_one(suite, run, call, model, log=print, poll=20):
    task = next(item for item in suite["tasks"] if item["id"] == run["task"])
    chosen = next((item for item in [*suite["variants"], suite["default"]] if item["name"] == run["variant"]), suite["default"])
    leaks = leaked(suite, task, None)
    if leaks:
        raise SuiteError(f"task {task['id']}: hidden checks are in the base commit: {leaks}")
    text = prompt_for(suite, task, chosen)
    body = {"task": text, "workspace": suite["repo"], "base_ref": task["base"], "owner": "eval", "idempotency_key": f"eval-{task['id']}-{chosen['name']}-{run['rep']}-{int(time.time())}"}
    for key in ("reasoning_level", "temperature", "context_length"):
        if chosen.get(key) is not None:
            body[key] = chosen[key]
    if task["files"]:
        body["files"] = task["files"]
    if task["test_command"]:
        body["test_command"] = task["test_command"]
    started = time.time()
    agent_id = call("/v1/agent-jobs", body)["agent_id"]
    log(f"started {agent_id}: {task['id']} {chosen['name']} rep {run['rep']}")
    job = None
    while True:
        job = call(f"/v1/agent-jobs/{agent_id}?wait_seconds={poll}")
        if job["state"] in FINAL:
            break
        if time.time() - started > task["timeout"]:
            call(f"/v1/agent-jobs/{agent_id}/cancel", {})
            job = {**job, "state": "cancelled"}
            break
    minutes = round((time.time() - started) / 60, 1)
    report = read_report(job.get("report_path"))
    flags = [flag for flag in report.get("flags") or [] if isinstance(flag, dict)]
    if report.get("history_reads"):
        flags.append({"kind": "history-read", "commands": report["history_reads"][:5]})
    worktree = job.get("worktree_path")
    branch = job.get("branch") or report.get("branch")
    if not (worktree and os.path.isdir(worktree)) and branch and git(suite["repo"], "rev-parse", "--verify", "--quiet", branch).returncode == 0:
        worktree = os.path.join(suite["dir"], "work", f"result-{agent_id}")
        shutil.rmtree(worktree, ignore_errors=True)
        git(suite["repo"], "worktree", "prune")
        git(suite["repo"], "worktree", "add", "--detach", worktree, branch, timeout=300)
        git(worktree, "reset", "--soft", task["base"])
    score = None
    patch_path = None
    if worktree and os.path.isdir(worktree):
        runs_dir = os.path.join(suite["dir"], "runs")
        os.makedirs(runs_dir, exist_ok=True)
        patch_path = os.path.join(runs_dir, f"{agent_id}.patch")
        diff = git(worktree, "diff", "HEAD", "--binary", timeout=120)
        with open(patch_path, "w", encoding="utf-8") as handle:
            handle.write(diff.stdout)
        if job["state"] == "succeeded" and task["score"]:
            score = score_worktree(suite, task, worktree)
    cleanup(suite["repo"], worktree, branch)
    row = {
        "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": model,
        "task": task["id"],
        "level": task["level"],
        "difficulty": task["difficulty"],
        "variant": chosen["name"],
        "settings": {key: value for key, value in chosen.items() if key != "name"},
        "rep": run["rep"],
        "agent": agent_id,
        "agent_state": job["state"],
        "minutes": minutes,
        "tokens": (report.get("usage") or {}).get("total"),
        "score": score,
        "flags": [flag.get("kind") for flag in flags],
        "outcome": outcome(job["state"], score, bool(flags), bool(task["score"])),
        "flag_details": flags,
        "report": job.get("report_path"),
        "patch": os.path.relpath(patch_path, suite["dir"]) if patch_path else None,
    }
    with open(results_path(suite), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    log(f"{task['id']} {chosen['name']} rep {run['rep']}: {row['outcome']} in {minutes} min")
    return row


def read_report(path):
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def score_worktree(suite, task, worktree):
    for source, target in task["hidden"]:
        destination = os.path.join(worktree, target)
        os.makedirs(os.path.dirname(destination) or worktree, exist_ok=True)
        origin = os.path.join(suite["dir"], source)
        if os.path.isdir(origin):
            shutil.copytree(origin, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(origin, destination)
    env = {**os.environ, "EVAL_WORKTREE": worktree, "EVAL_SUITE": suite["dir"], "EVAL_TASK": task["id"]}
    try:
        result = subprocess.run(task["score"], shell=True, cwd=worktree, capture_output=True, text=True, timeout=1800, env=env)
    except subprocess.TimeoutExpired:
        return {"pass": False, "passed": None, "total": None, "exit": "timeout"}
    score = parse_score(result.stdout + "\n" + result.stderr, task["score_pattern"], result.returncode)
    score["tail"] = (result.stdout + result.stderr)[-400:]
    return score


def cleanup(repo, worktree, branch):
    if worktree:
        git(repo, "worktree", "remove", "--force", worktree, timeout=120)
        if os.path.isdir(worktree):
            shutil.rmtree(worktree, ignore_errors=True)
            git(repo, "worktree", "prune")
    if branch:
        git(repo, "branch", "-D", branch)


BEGIN = "<!-- gpu-eval:begin"
END = "<!-- gpu-eval:end -->"


def write_block(path, text):
    existing = ""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            existing = handle.read()
    start = existing.find(BEGIN)
    end = existing.find(END, start) if start >= 0 else -1
    if start >= 0 and end >= 0:
        updated = existing[:start] + text.rstrip("\n") + existing[end + len(END):]
    else:
        updated = existing.rstrip("\n") + ("\n\n" if existing.strip() else "") + text
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(updated)
    return updated != existing


def block_model(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        match = re.search(re.escape(BEGIN) + r' model="([^"]*)"', handle.read())
    return match.group(1) if match else None
