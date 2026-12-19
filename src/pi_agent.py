import fnmatch
import json
import re
from pathlib import Path

from opencode_agent import compaction_buffer

PI_VERSION = "1.10.0"
PI_PACKAGE = "@earendil-works/pi-coding-agent"
PROVIDER = "local-broker"
ASK_TOOLS = "read,grep,find,ls,mcp__*"
CONTEXT_NAMES = ("AGENTS.md", "CLAUDE.md")
ENV_REFERENCE = re.compile(r"\{env:([A-Za-z_][A-Za-z0-9_]*)\}")


def env_value(value):
    return ENV_REFERENCE.sub(r"${\1}", value) if isinstance(value, str) else value


def pi_server(server, timeout_seconds):
    if server.get("url") or server.get("type") == "remote":
        entry = {"url": server["url"]}
        if server.get("headers"):
            entry["headers"] = {key: env_value(value) for key, value in server["headers"].items()}
    else:
        command = server.get("command") or []
        command = [command] if isinstance(command, str) else list(command)
        entry = {"command": command[0], "args": command[1:]}
        if server.get("environment"):
            entry["env"] = {key: env_value(value) for key, value in server["environment"].items()}
        if server.get("cwd"):
            entry["cwd"] = server["cwd"]
    entry["timeout"] = timeout_seconds
    entry["exposure"] = "direct"
    return entry


def denied_tool(name, tool, patterns):
    return any(fnmatch.fnmatch(tool, pattern) or fnmatch.fnmatch(tool, f"{name}_{pattern}") or fnmatch.fnmatch(f"{name}_{tool}", pattern) for pattern in patterns)


def agent_mcp(entries=(), timeout_seconds=1800):
    servers = {}
    for item in entries:
        name = item["name"]
        raw = item["server"]
        timeout = item.get("timeout_seconds") or timeout_seconds
        entry = pi_server(raw, timeout)
        tools = list(item.get("tools") or [])
        deny = list(item.get("deny") or [])
        tools_specified = item.get("tools_specified", "tools" in item)
        if tools_specified:
            exact = [tool for tool in tools if "*" not in tool and not denied_tool(name, tool, deny)]
            patterns = [tool for tool in tools if "*" in tool]
            overrides = {tool: "direct" for tool in exact}
            for pattern in deny:
                overrides[pattern] = "hidden"
            for pattern in patterns:
                if pattern in deny or pattern in overrides:
                    continue
                overrides[pattern] = "direct"
            overrides.setdefault("*", "hidden")
            entry["exposure"] = "hidden"
            entry["toolExposure"] = overrides
        elif deny:
            overrides = {pattern: "hidden" for pattern in deny}
            overrides.setdefault("*", "direct")
            entry["exposure"] = "hidden"
            entry["toolExposure"] = overrides
        else:
            entry["exposure"] = "direct"
        servers[name] = entry
    return {"mcpServers": servers}


THINKING_LEVELS = {"off": "none", "minimal": None, "low": "low", "medium": "medium", "high": None, "xhigh": "xhigh", "max": None}
THINKING_ALIASES = {"high": "xhigh", "max": "xhigh"}
HTTP_IDLE_TIMEOUT_MS = 21660000
RETRY = {"enabled": True, "maxRetries": 10, "baseDelayMs": 2000, "maxAgentDelayMs": 30000}
KEEP_RECENT_TOKENS = 20000
COMPACTION_THRESHOLD = 0.85
MIN_COMPACTION_ROOM = 8192
EXTENSION_NAME = "context-window.js"
EXTENSION_SOURCE = Path(__file__).with_name("pi_context_window.js")
BASE_PROMPT_TOKENS = 6000


def compaction_plan(context_length, output_limit, threshold=COMPACTION_THRESHOLD):
    window = int(context_length)
    share = min(0.95, max(0.5, float(threshold)))
    reserve = max(window - int(window * share), min(window // 4, MIN_COMPACTION_ROOM))
    return {"reserve_tokens": reserve, "keep_recent_tokens": min(KEEP_RECENT_TOKENS, window // 5), "output_tokens": max(256, min(int(output_limit), reserve)), "threshold_tokens": window - reserve}


def thinking_level(level):
    level = str(level or "medium").lower()
    level = THINKING_ALIASES.get(level, level)
    return level if THINKING_LEVELS.get(level) else "medium"


def agent_models(base_url, model_name, context_length, output_limit, display_name=None, vision=False):
    model = {"id": model_name, "name": display_name or f"{model_name} (local)", "reasoning": True, "thinkingLevelMap": THINKING_LEVELS, "input": ["text", "image"] if vision else ["text"], "contextWindow": context_length, "maxTokens": output_limit, "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}
    return {"providers": {PROVIDER: {"name": "Local GPU broker", "baseUrl": base_url, "api": "openai-completions", "apiKey": "local-pi-broker-lease", "models": [model]}}}


def prompt_estimate(*texts_and_files):
    chars = 0
    for item in texts_and_files:
        for part in item if isinstance(item, (list, tuple)) else [item]:
            if isinstance(part, Path):
                chars += part.stat().st_size if part.is_file() else 0
            else:
                chars += len(part or "")
    return BASE_PROMPT_TOKENS + chars // 3


def agent_settings(context_length, output_limit, reasoning_level=None, compaction_threshold=COMPACTION_THRESHOLD, reserve_tokens=None):
    if reserve_tokens:
        reserve, keep = int(reserve_tokens), KEEP_RECENT_TOKENS
    elif compaction_threshold is None:
        reserve, keep = compaction_buffer(context_length, output_limit), KEEP_RECENT_TOKENS
    else:
        plan = compaction_plan(context_length, output_limit, compaction_threshold)
        reserve, keep = plan["reserve_tokens"], plan["keep_recent_tokens"]
    return {"compaction": {"enabled": True, "reserveTokens": reserve, "keepRecentTokens": keep}, "defaultThinkingLevel": thinking_level(reasoning_level), "httpIdleTimeoutMs": HTTP_IDLE_TIMEOUT_MS, "cacheWarming": "off", "quietStartup": True, "retry": dict(RETRY)}


def context_files(worktree_path):
    return [Path(worktree_path) / name for name in CONTEXT_NAMES if (Path(worktree_path) / name).is_file()]


def write_agent_dir(root, entries, base_url, model_name, context_length, output_limit, display_name=None, vision=False, timeout_seconds=1800, reasoning_level=None, compaction_threshold=COMPACTION_THRESHOLD, reserve_tokens=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for stale in root.iterdir():
        if stale.is_file():
            stale.unlink()
    (root / "mcp.json").write_text(json.dumps(agent_mcp(entries, timeout_seconds), indent=1))
    (root / "models.json").write_text(json.dumps(agent_models(base_url, model_name, context_length, output_limit, display_name, vision), indent=1))
    (root / "settings.json").write_text(json.dumps(agent_settings(context_length, output_limit, reasoning_level, compaction_threshold, reserve_tokens), indent=1))
    if reserve_tokens:
        (root / EXTENSION_NAME).write_text(EXTENSION_SOURCE.read_text(encoding="utf-8"), encoding="utf-8")
    return root


START_MESSAGE = "Begin the assigned task described in your system prompt."


def write_brief(root, instructions):
    path = Path(root) / "brief.md"
    path.write_text("# Assigned task\n\n" + instructions, encoding="utf-8")
    return path


def tool_prefix(name):
    return "mcp__" + re.sub(r"[^A-Za-z0-9_]", "_", name) + "__"


def excluded_tools(entries=()):
    found = []
    for item in entries:
        prefix = tool_prefix(item["name"])
        for pattern in item.get("deny") or []:
            pattern = pattern[len(item["name"]) + 1:] if pattern.startswith(item["name"] + "_") else pattern
            found.append(prefix + pattern)
    return found


def agent_args(executable, agent_dir, model_name, prompt, instructions, ask_mode, contexts=(), files=(), exclude=(), extension=None):
    args = [executable, "--agent-dir", str(agent_dir), "--mode", "json", "--no-session", "--no-approve", "--offline", "--no-context-files", "--no-skills", "--no-prompt-templates", "--model", f"{PROVIDER}/{model_name}", "--append-system-prompt", prompt]
    if extension:
        args.extend(["--extension", str(extension)])
    for path in contexts:
        args.extend(["--append-system-prompt", str(path)])
    if ask_mode:
        args.extend(["--tools", ASK_TOOLS])
    if exclude:
        args.extend(["--exclude-tools", ",".join(exclude)])
    args.append("--")
    args.extend(f"@{path}" for path in files)
    args.append(instructions)
    return args
