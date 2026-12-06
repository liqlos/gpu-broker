import datetime
import json
import os
import re

import eval_collect
import evals

STATE = ".gpu-eval"


class TaskError(Exception):
    pass


def paths(project):
    project, top, prefix = eval_collect.locate(project)
    return {"project": project, "top": top, "prefix": prefix, "state": os.path.join(project, STATE)}


def task_ids(state):
    folder = os.path.join(state, "tasks")
    if not os.path.isdir(folder):
        return []
    return sorted(name for name in os.listdir(folder) if os.path.isfile(os.path.join(folder, name, "task.json")))


def load_task(state, task_id):
    folder = os.path.join(state, "tasks", task_id)
    try:
        with open(os.path.join(folder, "task.json"), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as error:
        raise TaskError(f"task {task_id}: cannot read task.json: {error}")
    if not os.path.isfile(os.path.join(folder, "task.md")):
        raise TaskError(f"task {task_id}: task.md is missing")
    for key in ("base",):
        if not data.get(key):
            raise TaskError(f"task {task_id}: task.json needs {key}")
    hidden = []
    for entry in data.get("hidden") or []:
        source, target = (entry.get("source"), entry.get("target")) if isinstance(entry, dict) else entry
        hidden.append((os.path.join("tasks", task_id, source), target))
    return {
        "id": task_id,
        "level": data.get("level", ""),
        "kind": data.get("kind", ""),
        "area": data.get("area", ""),
        "difficulty": int(data.get("size") or 0),
        "lines": data.get("lines"),
        "base": str(data["base"]),
        "prompts": {"*": os.path.join("tasks", task_id, "task.md")},
        "files": list(data.get("files") or []),
        "test_command": data.get("test_command"),
        "score": data.get("score"),
        "score_pattern": data.get("score_pattern"),
        "hidden": hidden,
        "timeout": int(data.get("timeout") or 10800),
    }


def suite(where):
    tasks = [load_task(where["state"], task_id) for task_id in task_ids(where["state"])]
    return {
        "dir": where["state"],
        "repo": where["top"],
        "raw": {},
        "reps": 1,
        "min_runs": 2,
        "min_pass": 2 / 3,
        "default": {"name": "medium", "reasoning_level": "medium"},
        "variants": [{"name": name, "reasoning_level": name} for name in ("low", "medium", "xhigh")],
        "tasks": tasks,
    }


def check(where, data):
    found = []
    for task in data["tasks"]:
        if evals.git(where["top"], "rev-parse", "--verify", "--quiet", f"{task['base']}^{{commit}}").returncode != 0:
            found.append(f"task {task['id']}: base {task['base']} is not a commit")
            continue
        for source, target in task["hidden"]:
            if not os.path.exists(os.path.join(where["state"], source)):
                found.append(f"task {task['id']}: hidden file {source} is missing")
        for path in evals.leaked(data, task):
            found.append(f"task {task['id']}: the base commit already holds the hidden {path}")
    return found


def run(where, task_id, reasoning, call, model):
    data = suite(where)
    task = next((item for item in data["tasks"] if item["id"] == task_id), None)
    if task is None:
        raise TaskError(f"no task {task_id} in {where['state']}/tasks")
    problems = check(where, {**data, "tasks": [task]})
    if problems:
        raise TaskError("; ".join(problems))
    rows = [row for row in evals.results(data) if row.get("model") == model and row["task"] == task_id and row["variant"] == reasoning]
    return evals.run_one(data, {"task": task_id, "variant": reasoning, "rep": len(rows) + 1}, call, model)


def verdict_path(state, agent):
    return os.path.join(state, "verdicts", f"{agent}.json")


def status(where, model):
    data = suite(where)
    rows = [row for row in evals.results(data) if row.get("model") == model]
    lines = [f"project: {where['project']}", f"local model now: {model}"]
    target = instructions(where)
    written = evals.block_model(target)
    if written:
        lines.append(f"{os.path.basename(target)} section: measured with {written}" + ("" if written == model else " (stale: local serves another model now)"))
    else:
        lines.append(f"{os.path.basename(target)} section: not written yet")
    lines.append(f"tasks: {len(data['tasks'])}")
    for task in data["tasks"]:
        mine = [row for row in rows if row["task"] == task["id"]]
        cells = []
        for row in mine:
            judged = "judged" if os.path.isfile(verdict_path(where["state"], row["agent"])) else "not judged"
            cells.append(f"{row['variant']}: {row['outcome']}, {row.get('minutes')} min, {judged}")
        lines.append(f"  {task['id']}: " + ("; ".join(cells) if cells else "not run"))
    return lines


def instructions(where):
    for name in ("AGENTS.md", "CLAUDE.md"):
        path = os.path.join(where["project"], name)
        if os.path.isfile(path):
            return path
    return os.path.join(where["project"], "AGENTS.md")


def write(where, text, model):
    body = re.sub(r"<!-- gpu-eval:(begin[^>]*|end) -->\n?", "", text).strip()
    date = datetime.date.today().isoformat()
    block = f'{evals.BEGIN} model="{model}" date="{date}" -->\n{body}\n{evals.END}\n'
    target = instructions(where)
    evals.write_block(target, block)
    return target
