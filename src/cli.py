#!/usr/bin/env python3
import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = os.environ.get("GPU_BROKER_API", "http://127.0.0.1:8096")
BUSY_AGENT_STATES = ("waiting_capacity", "queued", "acquiring", "starting", "running", "cancelling", "cancel_requested")
FINAL_AGENT_STATES = ("succeeded", "failed", "cancelled", "interrupted")


def call(path, body=None, method=None, timeout=3600):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"}, method=method or ("GET" if body is None else "POST"))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", "replace")
        try:
            detail = json.loads(raw).get("detail", raw)
        except ValueError:
            detail = raw
        print(f"gpu: HTTP {error.code}: {json.dumps(detail, ensure_ascii=False) if not isinstance(detail, str) else detail}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as error:
        print(f"gpu: broker is not reachable at {BASE}: {error.reason}", file=sys.stderr)
        sys.exit(5)


def show(data):
    json.dump(data, sys.stdout, ensure_ascii=False, indent=2)
    print()


def busy_reasons(status):
    reasons = []
    inference = status.get("inference") or {}
    survive = inference.get("agents_survive_restart", False)
    agents = [agent for agent in status.get("agents") or [] if agent.get("status") in BUSY_AGENT_STATES and not (survive and agent.get("owner") != "Codex cloud")]
    if agents:
        reasons.append(f"{len(agents)} agent(s) running")
    active = (inference.get("active_requests") or 0) - (inference.get("agent_requests") or 0 if survive else 0)
    if active:
        reasons.append(f"{active} model request(s) in flight")
    batches = (status.get("admission") or {}).get("active_batches") or []
    if batches:
        reasons.append(f"{len(batches)} batch(es) running")
    return reasons


def cmd_status(args):
    status = call("/v1/status")
    show({key: status.get(key) for key in ("model_state", "runtime", "admission", "leases", "agents", "queue", "inference", "context_grants", "backend_load_error")})


def cmd_raw(args):
    show(call("/v1/status"))


def cmd_section(name):
    def run(args):
        show(call("/v1/status").get(name))
    return run


def cmd_top(args):
    for name, value in sorted(call("/v1/metrics?hours=1")["latest"].items()):
        print(f"{name:26} {value:.1f}" if isinstance(value, float) else f"{name:26} {value}")


def cmd_resources(args):
    path = "/v1/resources" + (f"?requester={args.requester}" if args.requester else "")
    data = call(path)
    for row in data["holders"]:
        extra = f"  -> {row['action']}" if "action" in row else ""
        who = row.get("id") or row.get("owner") or row.get("session") or ""
        print(f"{row['kind']:12} {row['class']:11} {str(who):34} gpus={row.get('gpus')}{extra}")
    if not data["holders"]:
        print("nothing holds the cards")


def guidance_from_config(full=False):
    sys.path.insert(0, HERE)
    import config_loader
    path = os.environ.get("GPU_BROKER_CONFIG", os.path.join(ROOT, "config"))
    try:
        config = config_loader.load(path)
        return config if full else config.get("guidance") or {}
    except config_loader.ConfigError as exc:
        print("\n".join(exc.problems), file=sys.stderr)
        sys.exit(1)


def cmd_docs(args):
    sys.path.insert(0, HERE)
    import guidance
    config = guidance_from_config(full=True)
    data = config.get("guidance") or {}
    if not data:
        print("gpu: no guidance.toml found")
        sys.exit(1)
    growth = bool(config.get("context_ledger") and config.get("context_growth") and config.get("agent_runner") == "pi")
    if args.section == "levels":
        print(guidance.levels_text(data, growth))
    elif args.section == "acceptance":
        print(guidance.acceptance_text(data))
    elif args.section == "forms":
        print(guidance.forms_text(data))
    else:
        print(guidance.markdown(data, growth), end="")


def eval_dir(args):
    if args.dir:
        return args.dir
    if getattr(args, "repo", None):
        return os.path.join(os.path.abspath(os.path.expanduser(args.repo)), ".gpu-eval")
    return "."


def eval_suite(args):
    import evals
    import guidance
    try:
        suite = evals.load(eval_dir(args))
    except (evals.SuiteError, OSError, ValueError) as error:
        print(f"gpu: {error}", file=sys.stderr)
        sys.exit(1)
    levels = set((guidance_from_config() or {}).get("levels") or {}) or None
    return evals, suite, levels


def eval_model(args):
    if getattr(args, "model_id", None):
        return args.model_id
    for entry in call("/v1/models").get("data") or []:
        if entry.get("id") == "local":
            return f"{entry.get('resolves_to')} {entry.get('backend') or ''}".strip()
    return "unknown"


def cmd_eval_check(args):
    evals, suite, levels = eval_suite(args)
    found = evals.problems(suite, levels)
    for line in found:
        print(line)
    print(f"{len(suite['tasks'])} task(s), {len(suite['variants'])} variant(s), {suite['reps']} rep(s); {len(found)} problem(s)")
    sys.exit(1 if any("allowed" not in line for line in found) else 0)


def cmd_eval_plan(args):
    evals, suite, _ = eval_suite(args)
    runs = evals.matrix(suite, args.mode, args.task, args.variant)
    model = eval_model(args)
    left = evals.pending(suite, runs, model)
    print(f"{args.mode} mode for {model}: {len(runs)} run(s), {len(left)} pending")
    for run in left:
        print(f"  {run['task']} {run['variant']} rep {run['rep']}")


def cmd_eval_run(args):
    evals, suite, levels = eval_suite(args)
    found = [line for line in evals.problems(suite, levels) if "allowed" not in line]
    if found:
        for line in found:
            print(line, file=sys.stderr)
        sys.exit(1)
    model = eval_model(args)
    done = 0
    while args.max_runs is None or done < args.max_runs:
        left = evals.pending(suite, evals.matrix(suite, args.mode, args.task, args.variant), model)
        if not left:
            print("nothing pending")
            break
        reason = evals.busy_reason(call("/v1/status"), call("/v1/resources?requester=llm"))
        if reason:
            print(f"not now: {reason}")
            sys.exit(3)
        if args.dry_run:
            print(f"would run: {left[0]['task']} {left[0]['variant']} rep {left[0]['rep']} on {model}")
            return
        evals.run_one(suite, left[0], call, model)
        done += 1
    for line in evals.advice(suite, evals.results(suite), model):
        print("advice: " + line)


def cmd_eval_report(args):
    evals, suite, _ = eval_suite(args)
    rows = evals.results(suite)
    model = None if args.all_models else eval_model(args)
    for line in evals.report(suite, model, rows):
        print(line)
    for line in evals.advice(suite, rows, model or (rows[-1]["model"] if rows else None)):
        print("advice: " + line)
    print("advice only: runs differ run to run, so a cell needs several runs before it means anything")


EVAL_PROMPT = os.path.join(ROOT, "prompts", "eval.md")


def eval_where(args):
    import eval_tasks
    try:
        return eval_tasks.paths(args.repo or ".")
    except Exception as error:
        print(f"gpu: {error}", file=sys.stderr)
        sys.exit(1)


def cmd_eval(args):
    import eval_tasks
    where = eval_where(args)
    try:
        for line in eval_tasks.status(where, eval_model(args)):
            print(line)
    except eval_tasks.TaskError as error:
        print(f"gpu: {error}", file=sys.stderr)
        sys.exit(1)
    print(f"\nTo measure or refresh, have your coding agent follow {EVAL_PROMPT} (gpu eval prompt prints it).")


def cmd_eval_prompt(args):
    with open(EVAL_PROMPT, encoding="utf-8") as handle:
        print(handle.read().replace("{BROKER}", ROOT), end="")


def cmd_eval_candidates(args):
    import eval_collect
    where = eval_where(args)
    found = eval_collect.candidates(where["top"], where["prefix"], args.tests or eval_collect.TEST_PATTERN, args.scan)
    if args.json:
        for item in found:
            print(json.dumps(item, ensure_ascii=False))
        return
    for item in found:
        print(f"{item['sha'][:10]} size {item['difficulty']} {item['lines']:4d} lines {len(item['code'])} files {item['kind']:8} {item['area'][:20]:20} {item['subject'][:80]}")
        print(f"           checks: {', '.join(item['checks'])}")
    print(f"{len(found)} commit(s) change code together with check files")


def cmd_eval_validate(args):
    import eval_collect
    where = eval_where(args)
    try:
        info = eval_collect.commit_info(where["top"], args.commit, args.tests or eval_collect.TEST_PATTERN)
    except eval_collect.CollectError as error:
        print(f"gpu: {error}", file=sys.stderr)
        sys.exit(1)
    if args.checks:
        info["checks"] = args.checks.split(",")
    if not info["checks"]:
        print(f"{info['sha'][:10]}: no check files changed (pass --checks or --tests)")
        sys.exit(1)
    command = f"cd {where['prefix']} && {args.test}" if where["prefix"] else args.test
    work = os.path.join(where["state"], "work")
    os.makedirs(work, exist_ok=True)
    reason = eval_collect.validate(where["top"], info, command, work, args.timeout)
    if reason:
        print(f"{info['sha'][:10]} rejected: {reason}")
        sys.exit(1)
    print(f"{info['sha'][:10]} ok: checks {', '.join(info['checks'])} fail on {info['parent'][:10]} and pass on the commit twice")


def cmd_eval_task(args):
    import eval_tasks
    where = eval_where(args)
    try:
        row = eval_tasks.run(where, args.task, args.reasoning, call, eval_model(args))
    except (eval_tasks.TaskError, evals_error()) as error:
        print(f"gpu: {error}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(row, ensure_ascii=False, indent=1))


def evals_error():
    import evals
    return evals.SuiteError


def cmd_eval_write(args):
    import eval_tasks
    where = eval_where(args)
    with open(args.file, encoding="utf-8") as handle:
        text = handle.read()
    target = eval_tasks.write(where, text, eval_model(args))
    print(f"written: the gpu-eval section of {target}")


def cmd_machine(args):
    data = call("/v1/machine")
    if args.json:
        show(data)
        return
    machine = data["machine"]
    print(data["summary"])
    cpu = machine.get("cpu") or {}
    ram = machine.get("ram") or {}
    print(f"cpu: {cpu.get('model')} ({cpu.get('threads')} threads); ram: {ram.get('available_gb')} of {ram.get('total_gb')} GB available")
    for gpu in machine.get("gpus") or []:
        print(f"gpu {gpu['index']}: {gpu.get('name')} {gpu.get('memory_mb')} MiB {gpu.get('bus') or ''}")
    for disk in machine.get("disks") or []:
        free = disk.get("free_bytes")
        print(f"disk {disk['path']}: {disk['kind']} {disk.get('fstype')}, {round(free / 1073741824, 1) if free is not None else '?'} GB free")
    for name, info in data["models"].items():
        state = "fits" if info["fits"] else "does not fit: " + "; ".join(info["problems"])
        print(f"model {name} on gpus {info['gpus']}: {state}")


def cmd_stats(args):
    print(f"{'metric':26} {'avg':>12} {'min':>12} {'max':>12} {'samples':>8}")
    for name, row in sorted(call(f"/v1/metrics?hours={args.hours}")["summary"].items()):
        print(f"{name:26} {row['avg']:12.2f} {row['min']:12.2f} {row['max']:12.2f} {row['samples']:8d}")


def cmd_usage(args):
    import datetime
    sys.path.insert(0, HERE)
    import usage_log
    today = datetime.date.today()
    if args.day:
        start = end = datetime.date.fromisoformat(args.day)
    elif args.start:
        start = datetime.date.fromisoformat(args.start)
        end = datetime.date.fromisoformat(args.end) if args.end else today
    else:
        end = today
        start = today - datetime.timedelta(days=args.days - 1)
    if args.dir:
        directory = args.dir
    else:
        import config_loader
        path = os.environ.get("GPU_BROKER_CONFIG", os.path.join(ROOT, "config"))
        try:
            config = config_loader.load(path)
        except config_loader.ConfigError as exc:
            print("\n".join(exc.problems), file=sys.stderr)
            sys.exit(1)
        base = config_base(path)
        configured = config.get("usage_log_dir")
        if configured:
            directory = str((Path(configured).expanduser() if Path(str(configured)).expanduser().is_absolute() else (Path(base) / configured).resolve()))
        else:
            directory = os.path.join(config.get("state_dir", os.path.join(ROOT, "var")), "metrics")
    data = usage_log.summarise(directory, start, end)
    if args.json:
        show(data)
        print()
    else:
        print(usage_log.format_summary(data))


def cmd_model_ls(args):
    status = call("/v1/status")
    for model in status.get("models") or []:
        state = "loaded" if model.get("ready_replicas") else "starting" if model.get("replicas") else "unloaded"
        print(f"{model['name']:28} {model.get('backend', ''):10} {state}")
    print(f"state: {status.get('model_state')}")


def cmd_model_unload(args):
    if args.force and not args.yes:
        status = call("/v1/status")
        agents = [item for item in status.get("agents") or [] if item.get("status") in ("waiting_capacity", "running", "cancelling")]
        batches = (status.get("admission") or {}).get("active_batches") or []
        if agents or batches:
            print(f"gpu: --force cancels {len(agents)} running agent(s) and {len(batches)} batch(es); their unfinished work is lost:", file=sys.stderr)
            for item in agents:
                print(f"  {item['id'][:8]}  {item.get('owner') or '-'}  {str(item.get('task') or '')[:70]}", file=sys.stderr)
            for batch in batches:
                print(f"  batch {batch}", file=sys.stderr)
            print("gpu: plain 'gpu unload' waits for them to finish; add --yes to cancel them anyway", file=sys.stderr)
            sys.exit(2)
    show(call("/v1/model/unload", {"force": args.force, "wait_seconds": args.wait}))


def cmd_model_check(args):
    smoke = os.path.join(ROOT, "tools", "smoke", "run.sh")
    import config_loader

    config_path = os.environ.get("GPU_BROKER_CONFIG", os.path.join(ROOT, "config"))
    config = config_loader.load(config_path)
    name = args.model or config["model_aliases"].get("local")
    model = config["container_runtime"]["models"].get(name)
    if model is None:
        sys.exit(f"gpu: unknown model {name!r}; name a model or set the local alias")
    if args.gpus is None:
        cards = model.get("gpu_indices") or call("/v1/machine")["managed_gpus"]
        gpu_args = ["--cards", ",".join(map(str, cards))]
    else:
        gpu_args = ["--gpus", str(args.gpus)]
    os.execvp("gpuq", ["gpuq", "submit", "--class", "normal", *gpu_args,
                      "--env", f"GPU_BROKER_CONFIG={os.path.abspath(config_path)}",
                      "--max", "1h", "--note", "Read summary.md in the smoke output; report PASS/FAIL per test",
                      "--wait", "--", smoke, name])


def cmd_model_use(args):
    sys.path.insert(0, HERE)
    import config_loader
    directory = os.environ.get("GPU_BROKER_CONFIG", os.path.join(ROOT, "config"))
    config = config_loader.load(directory)
    models = config["container_runtime"]["models"]
    if args.model not in models:
        print(f"gpu: {args.model} is not defined; known: {', '.join(sorted(models))}")
        sys.exit(1)
    if args.alias == args.model or not re.fullmatch(r"[A-Za-z0-9_.-]+", args.alias):
        print("gpu: the alias must be letters, digits, '.', '_' or '-' and differ from the model name")
        sys.exit(1)
    path = os.path.join(directory, "local", "aliases.toml")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        open(path, "w", encoding="utf-8").close()
    lines = open(path, encoding="utf-8").read().splitlines()
    found = False
    for index, line in enumerate(lines):
        if line.split("=", 1)[0].strip() == args.alias:
            lines[index] = f'{args.alias} = "{args.model}"'
            found = True
    if not found:
        lines.append(f'{args.alias} = "{args.model}"')
    previous = open(path, encoding="utf-8").read()
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    try:
        problems = config_loader.validate(config_loader.load(directory))
    except config_loader.ConfigError as exc:
        problems = exc.problems
    if problems:
        open(path, "w", encoding="utf-8").write(previous)
        print("\n".join(problems))
        sys.exit(1)
    try:
        result = call("/v1/config/reload", {})
    except BaseException:
        open(path, "w", encoding="utf-8").write(previous)
        raise
    show(result)
    print(f"alias {args.alias} now points to {args.model}; the model loads on its first request and the previous one is unloaded then")


def cmd_model_pin(args):
    sys.path.insert(0, HERE)
    import config_loader
    directory = os.environ.get("GPU_BROKER_CONFIG", os.path.join(ROOT, "config"))
    spec = config_loader.load(directory)["container_runtime"]["models"].get(args.model)
    if spec is None:
        print(f"gpu: {args.model} is not defined")
        sys.exit(1)
    image = spec["image"].split("@")[0]
    done = subprocess.run(["docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", image], capture_output=True, text=True)
    digest = done.stdout.strip()
    if done.returncode != 0 or "@sha256:" not in digest:
        print(f"gpu: no registry digest for {image}: {done.stderr.strip() or 'image was not pulled from a registry'}")
        sys.exit(1)
    print(f'image = "{digest}"')
    print("put this line in the model file (or its engine file); the container is recreated the next time the model starts")


def cmd_agent_start(args):
    task = sys.stdin.read() if args.task == "-" else args.task
    body = {"task": task, "workspace": os.path.abspath(args.workspace)}
    for key, value in (("files", args.file or None), ("test_command", args.test), ("context_length", args.context), ("reasoning_level", args.reasoning), ("temperature", args.temperature), ("model", args.model), ("idempotency_key", args.key), ("context_mode", args.context_mode)):
        if value is not None:
            body[key] = value
    if args.owner:
        body["owner"] = args.owner
    result = call("/v1/agent-jobs", body)
    show(result)
    if args.wait:
        sys.exit(wait_agent(result["agent_id"], args.timeout))


def cmd_agent_ls(args):
    agents = call("/v1/status").get("agents") or []
    for agent in agents:
        print(f"{agent['id']}  {agent.get('status', ''):16} {str(agent.get('context_tokens') or ''):>8}  {(agent.get('task') or '')[:90]}")
    if not agents:
        print("no agents")


def cmd_agent_show(args):
    show(call(f"/v1/agent-jobs/{args.agent_id}?full_result={'true' if args.full else 'false'}"))


def wait_agent(agent_id, timeout):
    started = time.time()
    while True:
        job = call(f"/v1/agent-jobs/{agent_id}?wait_seconds=20")
        if job["state"] in FINAL_AGENT_STATES:
            show(job)
            return 0 if job["state"] == "succeeded" else 1
        if timeout and time.time() - started > timeout:
            print(f"gpu: still {job['state']} after {timeout} s", file=sys.stderr)
            return 4


def cmd_agent_wait(args):
    sys.exit(wait_agent(args.agent_id, args.timeout))


def cmd_agent_cancel(args):
    show(call(f"/v1/agent-jobs/{args.agent_id}/cancel", {}))


def cmd_reserve(args):
    body = {"owner": args.owner, "ttl_seconds": args.ttl}
    if args.gpus:
        body["gpus"] = [int(item) for item in args.gpus.split(",")]
    if args.vram:
        body["vram_mb"] = args.vram
    if args.shareable:
        body["shareable"] = True
    if args.reservation_class != "normal":
        body["reservation_class"] = args.reservation_class
    show(call("/v1/gpu-reservations", body))


def cmd_release(args):
    body = {"owner": args.owner} if args.owner else None
    path = f"/v1/gpu-reservations/{args.reservation_id}"
    if args.gpus:
        show(call(path + "/release", {"gpus": [int(item) for item in args.gpus.split(",")], "owner": args.owner}))
    else:
        show(call(path, body, method="DELETE"))


def format_event(source, event):
    stamp = time.strftime("%H:%M:%S", time.localtime(event.get("created") or event.get("ts") or time.time()))
    detail = event.get("payload") if "payload" in event else event.get("detail")
    name = event.get("event") or event.get("kind")
    ident = event.get("lease_id") or event.get("job_id") or ""
    return f"{stamp} {source:6} {name:22} {ident[:12]:12} {json.dumps(detail, ensure_ascii=False) if detail else ''}"


def drain_cursors():
    broker_cursor = 0
    while True:
        page = call(f"/v1/events?after_cursor={broker_cursor}&wait_seconds=0")
        if not page["events"]:
            break
        broker_cursor = page["cursor"]
    queue_cursor = 0
    while True:
        page = call(f"/v1/queue/events?after={queue_cursor}")
        if not page:
            break
        queue_cursor = page[-1]["seq"]
    return broker_cursor, queue_cursor


def cmd_events(args):
    broker_cursor, queue_cursor = (args.after, 0) if args.history or args.after else drain_cursors()
    while True:
        page = call(f"/v1/events?after_cursor={broker_cursor}&wait_seconds={5 if args.follow else 0}")
        for event in page["events"]:
            print(format_event("broker", event), flush=True)
        broker_cursor = page["cursor"]
        for event in call(f"/v1/queue/events?after={queue_cursor}"):
            print(format_event("queue", event), flush=True)
            queue_cursor = event["seq"]
        if not args.follow:
            return


def config_base(path):
    return os.path.dirname(os.path.abspath(path)) if os.path.isdir(path) else ROOT


def config_problems(path):
    sys.path.insert(0, HERE)
    import config_loader
    try:
        config = config_loader.load(path)
    except config_loader.ConfigError as exc:
        return None, exc.problems
    problems = config_loader.validate(config)
    base = config_base(path) if os.path.isdir(path) else None
    problems = problems + config_loader.validate_runtime(config, base)
    return config, problems


def cmd_config(args):
    if args.action == "reload":
        show(call("/v1/config/reload", {}))
        return
    path = os.environ.get("GPU_BROKER_CONFIG", os.path.join(ROOT, "config"))
    config, problems = config_problems(path)
    if args.action == "show":
        if config is not None:
            show(config)
    print("\n".join(problems) if problems else "configuration is valid", file=sys.stderr if args.action == "show" else sys.stdout)
    if config is not None and not problems:
        sys.path.insert(0, HERE)
        import config_loader
        for line in config_loader.growth_warnings(config):
            print(line, file=sys.stderr)
    sys.exit(1 if problems else 0)


def cmd_doctor(args):
    sys.path.insert(0, HERE)
    import agent_mcp
    import runners
    path = os.environ.get("GPU_BROKER_CONFIG", os.path.join(ROOT, "config"))
    base = config_base(path)
    config, problems = config_problems(path)
    report = {"configuration": {"path": path, "valid": not problems, "problems": problems or []}}
    if config is not None:
        probe = runners.probe(config, base)
        report["agent_runner"] = probe
        server_table = agent_mcp.servers(config)
        profiles = agent_mcp.profile_summary(config)
        referenced = {name for profile in profiles for name in profile.get("servers", [])}
        report["agent_mcp"] = {"servers": {}, "profiles": profiles, "referenced": sorted(referenced)}
        for name, server in server_table.items():
            if not isinstance(server, dict):
                report["agent_mcp"]["servers"][name] = {"type": "invalid", "enabled": True, "ok": False, "detail": "server entry must be a table"}
                continue
            row = {"type": "remote" if server.get("url") or server.get("type") == "remote" else "local", "enabled": server.get("enabled", True) is not False, "ok": True, "detail": None}
            if row["enabled"]:
                if row["type"] == "remote":
                    row["detail"] = str(server.get("url") or "")
                else:
                    command = agent_mcp.resolve_command(server, base)
                    row["detail"] = command[0] if command else ""
                    row["ok"] = bool(command) and os.path.isfile(command[0]) and os.access(command[0], os.X_OK)
                    if not row["ok"]:
                        row["detail"] = (row["detail"] or "<empty>") + " (not found or not executable)"
                missing_env = [name for name in agent_mcp.env_references(server) if name not in os.environ]
                if missing_env:
                    row["missing_environment"] = missing_env
            report["agent_mcp"]["servers"][name] = row
    if args.json:
        show(report)
    else:
        print(f"configuration: {'valid' if report['configuration']['valid'] else 'invalid'} ({path})")
        for problem in report["configuration"]["problems"]:
            print(f"  - {problem}")
        runner = report.get("agent_runner")
        if runner:
            if not runner.get("enabled"):
                print("agent_runner: none (local agents disabled)")
            else:
                status = f"{runner['version'] or 'unknown'} expected {runner['expected_version']}" if runner.get("expected_version") else str(runner.get("version") or "unknown")
                print(f"agent_runner: {runner['runner']} {'ready' if runner.get('available') else 'NOT READY'} ({runner.get('executable') or '<unset>'}; {status})")
                if runner.get("error"):
                    print(f"  - {runner['error']}")
        if "agent_mcp" in report:
            print(f"mcp servers: {len(report['agent_mcp']['servers'])}, profiles: {len(report['agent_mcp']['profiles'])}")
            for profile in report["agent_mcp"]["profiles"]:
                workspace = ", ".join(profile["workspaces"]) if profile["workspaces"] else "default"
                print(f"  profile {profile['name']} [{workspace}]: {', '.join(profile['servers']) or 'none'}")
            for name, row in report["agent_mcp"]["servers"].items():
                if not row["enabled"]:
                    print(f"  server {name}: disabled")
                    continue
                state = "ok" if row["ok"] else "unavailable"
                extra = f"; missing environment: {', '.join(row['missing_environment'])}" if row.get("missing_environment") else ""
                print(f"  server {name}: {state} ({row['type']}) {row['detail']}{extra}")
    runner = report.get("agent_runner") or {}
    runner_ok = not runner.get("enabled") or runner.get("available")
    referenced = set(report.get("agent_mcp", {}).get("referenced", []))
    servers_ok = all(row.get("ok", True) for name, row in report.get("agent_mcp", {}).get("servers", {}).items() if row.get("enabled", True) and name in referenced)
    sys.exit(0 if report["configuration"]["valid"] and runner_ok and servers_ok else 1)


def cmd_restart(args):
    started = time.time()
    while True:
        reasons = busy_reasons(call("/v1/status"))
        if not reasons or args.force:
            break
        if not args.when_idle or time.time() - started > args.wait:
            show({"restarted": False, "busy": reasons, "waited_seconds": round(time.time() - started)})
            sys.exit(3)
        time.sleep(5)
    subprocess.run(["sudo", "-n", "systemctl", "restart", "gpu-broker.service"], check=True)
    deadline = time.time() + 120
    while time.time() < deadline:
        try:
            call("/healthz", timeout=5)
            show({"restarted": True, "was_busy": reasons, "waited_seconds": round(time.time() - started)})
            return
        except SystemExit:
            time.sleep(2)
    show({"restarted": True, "healthy": False})
    sys.exit(4)


def cmd_job(args):
    show(call("/v1/agent-jobs/" + args.job_id))


def cmd_batch(args):
    show(call("/v1/batches/" + args.batch_id))


def build_parser():
    parser = argparse.ArgumentParser(prog="gpu", description="Control the GPU broker. Queue commands: gpu queue submit|wait|ls|show|log|cancel|set|done (same as gpuq).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add(name, func, help=None, **kwargs):
        p = sub.add_parser(name, help=help, **kwargs)
        p.set_defaults(func=func)
        return p

    add("status", cmd_status, "model, leases, agents, queue, inference")
    add("top", cmd_top, "latest metric values")
    p = add("stats", cmd_stats, "metric summary")
    p.add_argument("--hours", type=float, default=24)
    p.add_argument("--day", action="store_const", const=24.0, dest="hours")
    p = add("usage", cmd_usage, "request, seat and engine usage from var/metrics/*.jsonl (no broker call)")
    p.add_argument("--day", help="one day, YYYY-MM-DD")
    p.add_argument("--from", dest="start", help="first day, YYYY-MM-DD")
    p.add_argument("--to", dest="end", help="last day, default today")
    p.add_argument("--days", type=int, default=1, help="last N days including today (default 1)")
    p.add_argument("--dir", help="metrics directory (default var/metrics)")
    p.add_argument("--json", action="store_true")
    p = add("resources", cmd_resources, "who holds the cards; --as shows who would yield to a requester")
    p.add_argument("--as", dest="requester", choices=["now", "normal", "background", "llm"])
    p = add("docs", cmd_docs, "guidance for local agents from guidance_path or config/guidance.toml (markdown for AGENTS.md)")
    p.add_argument("section", nargs="?", choices=["levels", "forms", "acceptance"])
    p = sub.add_parser("eval", help="how well the local model handles this project's work; without a subcommand shows what is measured")
    p.add_argument("--repo", help="project folder (default: current directory)")
    p.add_argument("--model-id", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_eval)
    evaluation = p.add_subparsers(dest="action", title="steps used by the evaluation prompt (gpu eval prompt), and eval.toml suites")
    q = evaluation.add_parser("prompt", help="print the evaluation prompt for a coding agent")
    q.set_defaults(func=cmd_eval_prompt)
    q = evaluation.add_parser("candidates", help="past commits that change code together with check files")
    q.add_argument("--repo")
    q.add_argument("--tests", help="regex for check files (default: common test paths)")
    q.add_argument("--scan", type=int, default=600)
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_eval_candidates)
    q = evaluation.add_parser("validate", help="do a commit's checks fail on its parent and pass on it (twice)")
    q.add_argument("commit")
    q.add_argument("--test", required=True, help="command that runs the checks, from the project folder")
    q.add_argument("--repo")
    q.add_argument("--tests", help="regex for check files")
    q.add_argument("--checks", help="comma-separated check files instead of --tests")
    q.add_argument("--timeout", type=int, default=1800)
    q.set_defaults(func=cmd_eval_validate)
    q = evaluation.add_parser("task", help="run one task of .gpu-eval/tasks on the local model and score it; blocks until done")
    q.add_argument("task")
    q.add_argument("--reasoning", choices=("low", "medium", "xhigh"), default="medium")
    q.add_argument("--repo")
    q.add_argument("--model-id", help=argparse.SUPPRESS)
    q.set_defaults(func=cmd_eval_task)
    q = evaluation.add_parser("write", help="put a file's text into the project's AGENTS.md as the gpu-eval section, labelled with the current model")
    q.add_argument("file")
    q.add_argument("--repo")
    q.add_argument("--model-id", help=argparse.SUPPRESS)
    q.set_defaults(func=cmd_eval_write)
    for name, func, help_text in (("check", cmd_eval_check, "validate the suite"), ("plan", cmd_eval_plan, "show pending runs"), ("run", cmd_eval_run, "run pending runs one at a time, only while no other agent works"), ("report", cmd_eval_report, "results and advice")):
        p = evaluation.add_parser(name, help=help_text)
        p.add_argument("--repo", help="project folder; the suite is <repo>/.gpu-eval")
        p.add_argument("--dir", help="suite directory with eval.toml")
        p.add_argument("--model-id", help="label results with this model instead of asking the broker")
        if name in ("plan", "run"):
            p.add_argument("--mode", choices=("project", "model"), default="project", help="project: every task with the default variant; model: one task with every variant")
            p.add_argument("--task")
            p.add_argument("--variant")
        if name == "run":
            p.add_argument("--max-runs", type=int)
            p.add_argument("--dry-run", action="store_true")
        if name == "report":
            p.add_argument("--all-models", action="store_true")
        p.set_defaults(func=func)
    p = add("machine", cmd_machine, "GPUs, RAM, CPU and disks the broker sees, and whether each model's requirements fit")
    p.add_argument("--json", action="store_true")
    p = add("doctor", cmd_doctor, "validate config, selected agent runner version and explicit MCP servers")
    p.add_argument("--json", action="store_true")
    add("raw", cmd_raw, "full /v1/status")
    add("leases", cmd_section("leases"))
    add("agents", cmd_section("agents"))

    model = sub.add_parser("model", help="models").add_subparsers(dest="action", required=True)
    p = model.add_parser("ls")
    p.set_defaults(func=cmd_model_ls)
    p = model.add_parser("unload")
    p.add_argument("--force", action="store_true", help="cancel running agents and batches instead of waiting for them")
    p.add_argument("--yes", action="store_true", help="with --force: cancel even when agents or batches are running")
    p.add_argument("--wait", type=int, default=300)
    p.set_defaults(func=cmd_model_unload)
    p = model.add_parser("use", help="point an alias (default local) at a model and reload the config")
    p.add_argument("model")
    p.add_argument("--alias", default="local")
    p.set_defaults(func=cmd_model_use)
    p = model.add_parser("pin", help="print the image line with the registry digest of a model's image")
    p.add_argument("model")
    p.set_defaults(func=cmd_model_pin)
    p = model.add_parser("check", help="smoke test through the queue (unloads the model while it runs)")
    p.add_argument("model", nargs="?", help="model name (default: what local points to)")
    p.add_argument("--gpus", type=int, help="override the model's configured cards with a card count")
    p.set_defaults(func=cmd_model_check)
    p = add("unload", cmd_model_unload, "same as model unload")
    p.add_argument("--force", action="store_true", help="cancel running agents and batches instead of waiting for them")
    p.add_argument("--yes", action="store_true", help="with --force: cancel even when agents or batches are running")
    p.add_argument("--wait", type=int, default=300)
    p = add("check", cmd_model_check, "same as model check")
    p.add_argument("model", nargs="?", help="model name (default: what local points to)")
    p.add_argument("--gpus", type=int, help="override the model's configured cards with a card count")

    agent = sub.add_parser("agent", help="local coding agents").add_subparsers(dest="action", required=True)
    p = agent.add_parser("start", help="start an agent; TASK or - for stdin")
    p.add_argument("task")
    p.add_argument("--workspace", default=os.getcwd())
    p.add_argument("--file", action="append")
    p.add_argument("--test")
    p.add_argument("--context", type=int)
    p.add_argument("--reasoning", choices=["off", "low", "medium", "high", "xhigh", "max"])
    p.add_argument("--temperature", type=float)
    p.add_argument("--model")
    p.add_argument("--key")
    p.add_argument("--context-mode", choices=["fixed", "remaining"])
    p.add_argument("--owner")
    p.add_argument("--wait", action="store_true")
    p.add_argument("--timeout", type=int, default=0)
    p.set_defaults(func=cmd_agent_start)
    p = agent.add_parser("ls")
    p.set_defaults(func=cmd_agent_ls)
    p = agent.add_parser("show")
    p.add_argument("agent_id")
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=cmd_agent_show)
    p = agent.add_parser("wait", help="exit 0 if it succeeded, 1 otherwise, 4 at --timeout")
    p.add_argument("agent_id")
    p.add_argument("--timeout", type=int, default=0)
    p.set_defaults(func=cmd_agent_wait)
    p = agent.add_parser("cancel")
    p.add_argument("agent_id")
    p.set_defaults(func=cmd_agent_cancel)

    p = add("reserve", cmd_reserve, "reserve cards for an application (holds until released or the ttl ends)")
    p.add_argument("--owner", required=True)
    p.add_argument("--gpus", help="comma separated card indices; omit for the whole machine")
    p.add_argument("--ttl", type=int, default=900)
    p.add_argument("--vram", type=int, help="MiB needed when sharing a card")
    p.add_argument("--shareable", action="store_true")
    p.add_argument("--class", dest="reservation_class", choices=("now", "normal", "background"), default="normal", help="background yields its cards after a grace when others need them")
    p = add("release", cmd_release, "give a reservation back")
    p.add_argument("reservation_id")
    p.add_argument("--owner")
    p.add_argument("--gpus", help="release only these cards")

    p = add("events", cmd_events, "broker and queue events")
    p.add_argument("-f", "--follow", action="store_true")
    p.add_argument("--history", action="store_true", help="start from the oldest kept event")
    p.add_argument("--after", type=int, default=0)

    p = sub.add_parser("config", help="configuration files")
    p.add_argument("action", choices=("check", "show", "reload"))
    p.set_defaults(func=cmd_config)
    p = add("restart", cmd_restart, "restart the broker (waits for idle with --when-idle; exit 3 if busy)")
    p.add_argument("--when-idle", action="store_true")
    p.add_argument("--wait", type=int, default=900)
    p.add_argument("--force", action="store_true")
    p = add("job", cmd_job)
    p.add_argument("job_id")
    p = add("batch", cmd_batch)
    p.add_argument("batch_id")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
