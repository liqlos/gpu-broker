import os
import re
import shutil
from pathlib import Path
from urllib.parse import urlparse

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
ENV_REFERENCE = re.compile(r"\{env:([A-Za-z_][A-Za-z0-9_]*)\}")
DEPRECATED_KEYS = ("agent_mcp_exclude", "agent_tool_mcp", "agent_web_mcp", "agent_web_tools", "agent_web_deny", "agent_web_fallback_mcp", "agent_web_fallback_tools")


def config_table(config):
    table = config.get("agent_mcp")
    return table if isinstance(table, dict) else {}


def servers(config):
    value = config_table(config).get("servers")
    return value if isinstance(value, dict) else {}


def profiles(config):
    value = config_table(config).get("profiles")
    return value if isinstance(value, dict) else {}


def command_list(server):
    command = server.get("command")
    if isinstance(command, str):
        return [command] if command.strip() else []
    if isinstance(command, list):
        return [item for item in command if isinstance(item, str)]
    return []


def resolve_command(server, base):
    command = command_list(server)
    if not command:
        return []
    first = command[0]
    if "/" not in first:
        found = shutil.which(first)
        resolved = found or first
    else:
        path = Path(first).expanduser()
        if not path.is_absolute():
            path = Path(base) / path
        resolved = os.path.normpath(os.path.abspath(str(path)))
    return [resolved, *command[1:]]


def normalize_server(server, base=None):
    normalized = {key: value for key, value in server.items() if key not in ("tools", "deny", "timeout_seconds")}
    if server.get("url") or server.get("type") == "remote":
        normalized.setdefault("type", "remote")
        if "url" in normalized:
            normalized["url"] = str(normalized["url"])
        if "headers" in normalized and isinstance(normalized["headers"], dict):
            normalized["headers"] = dict(normalized["headers"])
        normalized.pop("command", None)
        normalized.pop("environment", None)
    else:
        normalized.setdefault("type", "local")
        if base is not None:
            command = resolve_command(server, base)
        else:
            command = command_list(server)
        if command:
            normalized["command"] = command
        if isinstance(normalized.get("environment"), dict):
            normalized["environment"] = dict(normalized["environment"])
        if normalized.get("cwd"):
            cwd = Path(str(normalized["cwd"])).expanduser()
            if not cwd.is_absolute() and base is not None:
                cwd = Path(base) / cwd
            normalized["cwd"] = os.path.normpath(os.path.abspath(str(cwd)))
        normalized.pop("url", None)
        normalized.pop("headers", None)
    return normalized


def resolve_profile(config, repo_root, base=None):
    root = str(Path(repo_root).resolve())
    default = None
    for name, profile in profiles(config).items():
        if not isinstance(profile, dict):
            continue
        workspaces = profile.get("workspaces") or []
        if workspaces:
            for workspace in workspaces:
                path = Path(str(workspace)).expanduser()
                if not path.is_absolute() and base is not None:
                    path = Path(base) / path
                if str(path.resolve()) == root:
                    return name, profile
        else:
            default = (name, profile)
    return default or (None, {"servers": []})


def granted(config, repo_root, base=None):
    _, profile = resolve_profile(config, repo_root, base)
    table = servers(config)
    result = []
    for name in profile.get("servers") or []:
        raw = table.get(name)
        if not isinstance(raw, dict) or raw.get("enabled", True) is False:
            continue
        server = normalize_server(raw, base)
        tools = [item for item in (raw.get("tools") or []) if isinstance(item, str) and item] if isinstance(raw.get("tools"), list) else []
        deny = [item for item in (raw.get("deny") or []) if isinstance(item, str) and item] if isinstance(raw.get("deny"), list) else []
        timeout = raw.get("timeout_seconds")
        result.append({"name": name, "server": {**server, "enabled": True}, "tools": tools, "tools_specified": "tools" in raw, "deny": deny, "timeout_seconds": timeout})
    return result


def profile_summary(config, repo_root=None, base=None):
    if repo_root is not None:
        name, profile = resolve_profile(config, repo_root, base)
        return {"profile": name, "servers": list(profile.get("servers") or [])}
    rows = []
    for name, profile in profiles(config).items():
        if not isinstance(profile, dict):
            continue
        workspaces = profile.get("workspaces") if isinstance(profile.get("workspaces"), list) else []
        granted = profile.get("servers") if isinstance(profile.get("servers"), list) else []
        rows.append({"name": name, "workspaces": [str(item) for item in workspaces], "servers": [str(item) for item in granted]})
    return rows


def env_references(server):
    names = set()
    for key in ("environment", "headers"):
        values = server.get(key)
        if isinstance(values, dict):
            for value in values.values():
                if isinstance(value, str):
                    names.update(ENV_REFERENCE.findall(value))
    return sorted(names)
