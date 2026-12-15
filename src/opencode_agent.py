import json
import re
import os
from pathlib import Path


def clean_config_home(root, source=None):
    source = Path(source or os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    wanted = {entry.name: entry for entry in source.iterdir() if entry.name != "opencode"} if source.is_dir() else {}
    for link in root.iterdir():
        if link.is_symlink() and (link.name not in wanted or os.readlink(link) != str(wanted[link.name])):
            link.unlink()
    for name, entry in wanted.items():
        target = root / name
        if not target.exists() and not target.is_symlink():
            target.symlink_to(entry)
    return root


def mcp_servers(global_mcp):
    servers = (global_mcp or {}).get("servers")
    return dict(servers) if isinstance(servers, dict) else dict(global_mcp or {})


def web_server(global_mcp, name, tools, deny=("agent_*",)):
    server = mcp_servers(global_mcp).get(name) if name else None
    if not isinstance(server, dict) or not tools:
        return None
    return {"name": name, "server": {**server, "enabled": True, "codemode": False}, "tools": [f"{name}_{tool}" for tool in tools], "deny": [f"{name}_{pattern}" for pattern in deny]}


WORKER_PROMPT = "Complete the assigned task in this isolated worktree. Do not launch other agents and do not take GPUs yourself; project scripts the task names may queue their own GPU or Unity work. A command moved to the background is still running: wait for it, then read its output file. Do not write code comments. Give a concise final answer describing changes and checks."


SUMMARY_ROOM = 24576


def compaction_buffer(context_length, output_limit):
    return min(context_length // 4, SUMMARY_ROOM)


def agent_config(base_url, model_name, context_length, output_limit, ask_mode, mcp_names=(), display_name=None, web=None, vision=False, read_dirs=()):
    permission = {"*": "deny", "read": "allow", "glob": "allow", "grep": "allow", "list": "allow"}
    if not ask_mode:
        permission.update(edit="allow", bash="allow", shell="allow")
    if read_dirs:
        permission["external_directory"] = {"*": "deny", **{f"{str(path).rstrip('/')}/**": "allow" for path in read_dirs}}
        if not ask_mode:
            permission["edit"] = {"*": "allow", **{f"{str(path).rstrip('/')}/**": "deny" for path in read_dirs}}
    mcp = {name: {"enabled": False} for name in mcp_names}
    for server in ([web] if isinstance(web, dict) else web or []):
        mcp[server["name"]] = server["server"]
        permission[f"{server['name']}_*"] = "allow"
        permission.update({pattern: "deny" for pattern in server.get("deny", [])})
    return {
        "model": f"local-broker/{model_name}",
        "small_model": f"local-broker/{model_name}",
        "enabled_providers": ["local-broker"],
        "mcp": mcp,
        "agent": {
            "broker-worker": {"mode": "primary", "permission": permission, "prompt": WORKER_PROMPT + (" To look at an image, such as a rendered frame, open the png with the read tool." if vision else "")}
        },
        "provider": {
            "local-broker": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Local GPU broker",
                "options": {"baseURL": base_url, "apiKey": "local-codex-broker-lease", "headerTimeout": 21660000, "chunkTimeout": 960000},
                "models": {model_name: {"name": display_name or f"{model_name} (local)", "tool_call": True, "reasoning": True, "attachment": bool(vision), "modalities": {"input": ["text", "image"] if vision else ["text"], "output": ["text"]}, "limit": {"context": context_length, "output": output_limit}}},
            }
        },
        "permission": permission,
        "share": "disabled",
        "autoupdate": False,
        "compaction": {"auto": True, "background": False, "buffer": compaction_buffer(context_length, output_limit)},
    }


def cloud_agent_config(cloud, api_key, ask_mode, mcp_names=()):
    permission = {"*": "deny", "read": "allow", "glob": "allow", "grep": "allow", "list": "allow"}
    if not ask_mode:
        permission.update(edit="allow", bash="allow")
    provider_id = cloud["provider"]
    model_id = cloud["model"]
    ref = f"{provider_id}/{model_id}"
    return {
        "model": ref,
        "small_model": ref,
        "enabled_providers": [provider_id],
        "mcp": {name: {"enabled": False} for name in mcp_names},
        "agent": {
            "cloud-worker": {"mode": "primary", "permission": permission, "prompt": "Complete the assigned task in this isolated worktree. Do not launch agents or GPU processes. Do not write code comments. Give a concise final answer describing changes and checks."}
        },
        "provider": {
            provider_id: {
                "npm": "@ai-sdk/openai-compatible",
                "name": cloud.get("display_name", provider_id),
                "options": {"baseURL": cloud["base_url"], "apiKey": api_key},
                "models": {model_id: {"name": cloud.get("model_name", model_id), "tool_call": True, "reasoning": True, "options": {"reasoningEffort": cloud.get("reasoning_effort", "high")}, "limit": {"context": int(cloud.get("context_tokens", 1048576)), "output": int(cloud.get("output_tokens", 32768))}}},
            }
        },
        "permission": permission,
        "share": "disabled",
        "autoupdate": False,
        "compaction": {"auto": True, "prune": True, "reserved": 8192},
    }


HISTORY_READ = re.compile(r"\bgit\b[^|;&]*\b(log|show|reflog|rev-list|cat-file|whatchanged|blame)\b|\bgit\b[^|;&]*--all\b|\bgit\b[^|;&]*\b(checkout|switch|diff)\b[^|;&]*\b(main|master|origin/|[0-9a-f]{7,40})\b")


def run_facts(history):
    usage = {"steps": 0, "input": 0, "output": 0, "reasoning": 0, "cache_read": 0}
    reads = []
    for line in history.split("\n"):
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            continue
        part = event.get("part") or {}
        if event.get("type") == "step_finish":
            tokens = part.get("tokens") or {}
            usage["steps"] += 1
            for key in ("input", "output", "reasoning"):
                usage[key] += int(tokens.get(key) or 0)
            usage["cache_read"] += int((tokens.get("cache") or {}).get("read") or 0)
        elif event.get("type") == "tool_use" and part.get("tool") in ("bash", "shell"):
            command = str(((part.get("state") or {}).get("input") or {}).get("command") or "")
            if HISTORY_READ.search(command):
                reads.append(command[:200])
    usage["total"] = usage["input"] + usage["cache_read"] + usage["output"] + usage["reasoning"]
    return {"usage": usage, "history_reads": reads}


def parse_events(history):
    messages = []
    errors = []
    last_reason = None
    for line in history.split("\n"):
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            continue
        part = event.get("part") or {}
        if event.get("type") == "text" and isinstance(part.get("text"), str):
            messages.append(part["text"])
        elif event.get("type") == "error":
            error = event.get("error") or part
            errors.append(json.dumps(error, ensure_ascii=False))
        elif event.get("type") == "step_finish":
            last_reason = part.get("reason")
    if last_reason == "length":
        errors.append("OpenCode response reached the output token limit")
    return "\n\n".join(messages).strip(), "\n".join(errors)
