import hashlib
import json
import math
import os
import re
import tomllib
from pathlib import Path
from urllib.parse import urlparse

import agent_mcp
import guidance
import resources
import runners
from engines import ENGINES

PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
FIXED_LIMIT_KEYS = ("max_context_tokens", "max_concurrency")


class ConfigError(Exception):
    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def source_version(root):
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted((root / "src").glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def read_toml(path):
    try:
        return tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError([f"{path}: {exc}"]) from exc


def substitute(value, spec):
    if isinstance(value, str):
        return PLACEHOLDER.sub(lambda match: str(spec[match.group(1)]) if match.group(1) in spec and not isinstance(spec[match.group(1)], (list, dict)) else match.group(0), value)
    if isinstance(value, list):
        return [substitute(item, spec) for item in value]
    if isinstance(value, dict):
        return {key: substitute(item, spec) for key, item in value.items()}
    return value


STATE_PATHS = {"broker_db_path": "broker.sqlite3", "agent_worktree_root": "agents/worktrees", "agent_unit_root": "agents/units", "agent_report_root": "agents/reports", "agent_config_home": "agents/config-home", "pi_agent_root": "agents/pi"}


def resolve_paths(config, base):
    def resolve(value):
        path = Path(str(value)).expanduser()
        return path if path.is_absolute() else (base / path).resolve()
    state = resolve(config.get("state_dir", "var"))
    config["state_dir"] = str(state)
    config["models_root"] = str(resolve(config.get("models_root", "../models")))
    for key, relative in STATE_PATHS.items():
        config[key] = str(resolve(config[key]) if key in config else state / relative)
    queue = dict(config.get("gpu_queue") or {})
    queue["state_dir"] = str(resolve(queue["state_dir"]) if "state_dir" in queue else state / "queue")
    config["gpu_queue"] = queue
    cloud = config.get("cloud_agents")
    if isinstance(cloud, dict) and cloud.get("credentials_file"):
        cloud["credentials_file"] = str(resolve(cloud["credentials_file"]))
    read_dirs = config.get("agent_external_read_dirs")
    if isinstance(read_dirs, list):
        config["agent_external_read_dirs"] = [str(resolve(value)) for value in read_dirs]
    return config


def merge(base, extra):
    out = dict(base)
    for key, value in extra.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def layered(directory, sub):
    files = {path.name: path for path in sorted((directory / sub).glob("*.toml"))}
    local = directory / "local" / sub
    files.update({path.name: path for path in sorted(local.glob("*.toml"))})
    return [files[name] for name in sorted(files)]


def assemble(directory):
    directory = Path(directory)
    raw = read_toml(directory / "broker.toml")
    if (directory / "local" / "broker.toml").exists():
        raw = merge(raw, read_toml(directory / "local" / "broker.toml"))
    broker_root = str(directory.resolve().parent)
    ai_root = str(directory.resolve().parent.parent)
    raw = substitute(raw, {"broker_root": broker_root, "ai_root": ai_root})
    def _resolve(value):
        path = Path(str(value)).expanduser()
        return path if path.is_absolute() else (Path(broker_root) / path).resolve()
    state_value = str(_resolve(raw.get("state_dir", "var")))
    models_value = str(_resolve(raw.get("models_root", "../models")))
    raw = substitute(raw, {"broker_root": broker_root, "ai_root": ai_root, "state_dir": state_value, "models_root": models_value})
    raw["allowed_workspace_roots"] = [str(Path(str(root)).expanduser()) for root in raw.get("allowed_workspace_roots") or []]
    config = resolve_paths(raw, broker_root)
    config["_broker_root"] = broker_root
    engines = {path.stem: read_toml(path) for path in layered(directory, "engines")}
    models = {}
    enabled = []
    for path in layered(directory, "models"):
        data = read_toml(path)
        name = data.pop("name", path.stem)
        is_enabled = data.pop("enabled", True)
        spec = {**engines.get(data.get("backend"), {}), **data}
        spec = substitute(spec, {"models_root": config["models_root"], "state_dir": config["state_dir"], "ai_root": ai_root, "broker_root": broker_root, **spec})
        models[name] = spec
        if is_enabled:
            enabled.append(name)
    runtime = dict(config.get("container_runtime") or {})
    runtime["models"] = models
    config["container_runtime"] = runtime
    aliases_path = directory / "aliases.toml"
    config["model_aliases"] = read_toml(aliases_path) if aliases_path.exists() else {}
    if (directory / "local" / "aliases.toml").exists():
        config["model_aliases"].update(read_toml(directory / "local" / "aliases.toml"))
    base = directory.resolve().parent
    guidance_value = raw.get("guidance_path")
    if guidance_value:
        guidance_path = Path(str(guidance_value)).expanduser()
        if not guidance_path.is_absolute():
            guidance_path = (base / guidance_path).resolve()
        try:
            config["guidance"] = guidance.load_path(guidance_path)
        except guidance.GuidanceError as exc:
            raise ConfigError([str(exc)]) from exc
        config["guidance_path"] = str(guidance_path)
    else:
        config["guidance"] = guidance.load(directory)
        config["guidance_path"] = str((directory / "guidance.toml").resolve())
    config.setdefault("agent_runner", "none")
    config.setdefault("agent_mcp", {"servers": {}, "profiles": {}})
    enabled.sort(key=lambda name: name != config["model_aliases"].get("local"))
    config.setdefault("managed_models", enabled)
    config.setdefault("codex_model_names", enabled)
    return config


def load(path):
    path = Path(path)
    if path.is_dir():
        return assemble(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError([f"{path}: {exc}"]) from exc


REQUIRE_KEYS = ("gpus", "min_vram_mb_per_gpu", "min_vram_mb_total", "min_ram_gb", "min_cpu_threads", "disk", "min_free_disk_gb")
DISK_KINDS = ("network", "hdd", "usb", "ssd", "nvme", "ram")


AGENT_GUARANTEE_TOKENS = 163840


def growth_warnings(config):
    if not (config.get("context_ledger") and config.get("context_growth") and config.get("agent_runner") == "pi"):
        return []
    models = (config.get("container_runtime") or {}).get("models") or {}
    guarantee = int(config.get("agent_guarantee_tokens", AGENT_GUARANTEE_TOKENS))
    warnings = []
    for name in config.get("managed_models") or []:
        limit = (models.get(name) or {}).get("max_context_tokens")
        if limit is not None and int(limit) < guarantee:
            warnings.append(f"warning: model {name}: max_context_tokens {limit} is below agent_guarantee_tokens {guarantee}; agent guarantees and ceilings are capped at {limit}")
    return warnings


def validate(config):
    problems = []
    if "agent_min_context_tokens" in config:
        minimum = config["agent_min_context_tokens"]
        low = max(2048, 2 * int(config.get("context_headroom_tokens", 32768)))
        high = int(config.get("agent_guarantee_tokens", AGENT_GUARANTEE_TOKENS))
        if type(minimum) is not int or not low <= minimum <= high:
            problems.append(f"agent_min_context_tokens must be between {low} and {high}")
    runtime = config.get("container_runtime") or {}
    models = runtime.get("models") or {}
    if not models:
        problems.append("no models defined")
    for name, spec in models.items():
        backend = spec.get("backend")
        if backend not in ENGINES:
            problems.append(f"model {name}: backend {backend!r} is not one of {sorted(ENGINES)}")
            continue
        if not isinstance(spec.get("resident_only", False), bool):
            problems.append(f"model {name}: resident_only must be a boolean")
        elif spec.get("resident_only"):
            if backend != "qengine" or not spec.get("stats_url") or not isinstance(spec.get("requires"), dict) or not spec["requires"].get("gpus"):
                problems.append(f"model {name}: resident_only requires qengine, stats_url and requires.gpus")
            if str((spec.get("environment") or {}).get("FLASH_MAX_SEQS")) != str(spec.get("max_concurrency")):
                problems.append(f"model {name}: resident_only needs FLASH_MAX_SEQS equal to max_concurrency")
        if "vision" in spec and not isinstance(spec["vision"], bool):
            problems.append(f"model {name}: vision must be a boolean")
        exact = spec.get("exact_context_pool", False)
        if not isinstance(exact, bool):
            problems.append(f"model {name}: exact_context_pool must be a boolean")
        elif exact and backend != "qengine":
            problems.append(f"model {name}: exact_context_pool requires qengine")
        overhead = spec.get("seat_overhead_tokens", 0)
        if isinstance(overhead, bool) or not isinstance(overhead, int) or overhead < 0:
            problems.append(f"model {name}: seat_overhead_tokens must be a non-negative integer")
        for key in ("container_name", "image", "host_port", "container_port"):
            if key not in spec:
                problems.append(f"model {name}: {key} is required")
        for key in ("host_port", "container_port"):
            if key in spec and (isinstance(spec[key], bool) or not isinstance(spec[key], int) or not 1 <= spec[key] <= 65535):
                problems.append(f"model {name}: {key} must be an integer in 1..65535")
        for key in FIXED_LIMIT_KEYS:
            if not isinstance(spec.get(key), int) or isinstance(spec.get(key), bool) or spec[key] < 1:
                problems.append(f"model {name}: {key} must be a positive integer")
        requires = spec.get("requires")
        if requires is not None:
            if not isinstance(requires, dict):
                problems.append(f"model {name}: requires must be a table")
            else:
                for key, value in requires.items():
                    if key not in REQUIRE_KEYS:
                        problems.append(f"model {name}: requires.{key} is unknown, expected one of {sorted(REQUIRE_KEYS)}")
                    elif key == "disk":
                        if value not in DISK_KINDS:
                            problems.append(f"model {name}: requires.disk must be one of {list(DISK_KINDS)}")
                    elif isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                        problems.append(f"model {name}: requires.{key} must be a positive number")
        if spec.get("gpu_indices") is not None and (not isinstance(spec["gpu_indices"], list) or not all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in spec["gpu_indices"])):
            problems.append(f"model {name}: gpu_indices must be a list of card indices")
        left = [match for text in spec.get("command") or [] if isinstance(text, str) for match in PLACEHOLDER.findall(text)]
        if left:
            problems.append(f"model {name}: unresolved placeholders {sorted(set(left))} in command")
    for key in ("managed_models", "codex_model_names"):
        for name in config.get(key) or []:
            if name not in models:
                problems.append(f"{key}: {name} is not a defined model")
    for alias, target in (config.get("model_aliases") or {}).items():
        if target not in models:
            problems.append(f"alias {alias}: {target} is not a defined model")
        elif target not in (config.get("managed_models") or []):
            problems.append(f"alias {alias}: {target} is disabled")
    ports = {}
    for name, spec in models.items():
        port = spec.get("host_port")
        if port in ports:
            problems.append(f"models {ports[port]} and {name} use the same host_port {port}")
        ports.setdefault(port, name)
    if "power" in config:
        problems.extend(validate_power(config))
    problems.extend(resources.validate(config))
    problems.extend(guidance.validate(config.get("guidance") or {}))
    problems.extend(validate_agent_mcp(config))
    runner = config.get("agent_runner", "none")
    if runner not in runners.RUNNERS:
        problems.append(f"broker.toml: agent_runner {runner!r} must be one of {', '.join(runners.RUNNERS)}")
    indices = config.get("gpu_indices")
    if indices is not None and indices != "auto" and (not isinstance(indices, list) or not indices or not all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in indices) or len(set(indices)) != len(indices)):
        problems.append('broker.toml: gpu_indices must be "auto" or a list of unique card indices')
    for key in ("host", "port", "public_url"):
        if key not in config:
            problems.append(f"broker.toml: {key} is required")
    return problems


def validate_power(config):
    settings = config["power"]
    if not isinstance(settings, dict) or not isinstance(settings.get("profiles", {}), dict):
        return ["power and power.profiles must be tables"]
    problems = []
    paths = set()
    commands = set()

    def command(name, value):
        if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", value) or value in commands:
            problems.append(f"{name}: expected a unique command name of 1-64 ASCII characters")
        else:
            commands.add(value)

    def seconds(name, value):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            problems.append(f"{name}: expected a positive number of seconds")

    def endpoint(name, spec):
        path = spec.get("socket")
        if not isinstance(path, str) or not Path(path).is_absolute() or len(os.fsencode(path)) > 107 or os.path.normpath(path) in paths:
            problems.append(f"{name}.socket: expected a unique absolute Unix socket path")
        else:
            paths.add(os.path.normpath(path))
        seconds(name + ".apply_timeout_seconds", spec.get("apply_timeout_seconds"))

    endpoint("power", settings)
    command("power.default_profile", settings.get("default_profile"))
    if "verify" in settings:
        command("power.verify", settings["verify"])
    gpus = settings.get("gpus")
    indices = config.get("gpu_indices", "auto")
    if gpus != "all" and (not isinstance(gpus, list) or not gpus or any(type(i) is not int or i < 0 for i in gpus)
                          or len(set(gpus)) != len(gpus) or isinstance(indices, list) and any(i not in indices for i in gpus)):
        problems.append('power.gpus: expected "all" or a nonempty subset of gpu_indices')
    if settings.get("profiles"):
        command("power.heartbeat", settings.get("heartbeat"))
        seconds("power.heartbeat_seconds", settings.get("heartbeat_seconds"))
    for name, spec in settings.get("profiles", {}).items():
        key = f"power.profiles.{name}"
        command(key, name)
        if not isinstance(spec, dict) or not isinstance(spec.get("owner"), str) or not spec["owner"].strip():
            problems.append(f"{key}: expected a table with an owner")
            continue
        if set(spec) - {"socket", "apply_timeout_seconds", "owner"}:
            problems.append(f"{key}: only socket, apply_timeout_seconds and owner belong in a runner profile")
        endpoint(key, spec)
    return problems


def validate_agent_mcp(config):
    problems = []
    for key in agent_mcp.DEPRECATED_KEYS:
        if key in config:
            problems.append(f"broker.toml: {key} is no longer supported; define servers in [agent_mcp.servers] and grant them in [agent_mcp.profiles] instead (docs/CONFIG.md)")
    table = config.get("agent_mcp")
    if table is None:
        return problems
    if not isinstance(table, dict):
        return problems + ["agent_mcp must be a table with servers and profiles"]
    for key in table:
        if key not in ("servers", "profiles"):
            problems.append(f"agent_mcp: unknown key {key!r}; expected servers or profiles")
    server_table = table.get("servers", {})
    profiles_table = table.get("profiles", {})
    if not isinstance(server_table, dict):
        problems.append("agent_mcp.servers must be a table")
        server_table = {}
    if not isinstance(profiles_table, dict):
        problems.append("agent_mcp.profiles must be a table")
        profiles_table = {}
    for name, server in server_table.items():
        where = f"agent_mcp.servers.{name}"
        if not agent_mcp.NAME.match(str(name)):
            problems.append(f"{where}: server name must use letters, digits, '_' or '-'")
        if not isinstance(server, dict):
            problems.append(f"{where}: must be a table")
            continue
        remote = bool(server.get("url")) or server.get("type") == "remote"
        local = bool(server.get("command")) or server.get("type") == "local"
        if server.get("type") not in (None, "local", "remote"):
            problems.append(f"{where}.type must be local or remote")
        if remote and local:
            problems.append(f"{where}: set either url or command, not both")
        elif remote:
            url = server.get("url")
            parsed = urlparse(str(url)) if isinstance(url, str) else None
            if not url or not parsed or parsed.scheme not in ("http", "https") or not parsed.netloc:
                problems.append(f"{where}.url must be an http(s) URL")
            headers = server.get("headers")
            if headers is not None and (not isinstance(headers, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items())):
                problems.append(f"{where}.headers must be a table of strings")
        elif local:
            command = server.get("command")
            if isinstance(command, str):
                valid = bool(command.strip())
            elif isinstance(command, list):
                valid = bool(command) and all(isinstance(item, str) and item.strip() for item in command)
            else:
                valid = False
            if not valid:
                problems.append(f"{where}.command must be a nonempty string or list of strings")
            environment = server.get("environment")
            if environment is not None and (not isinstance(environment, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in environment.items())):
                problems.append(f"{where}.environment must be a table of strings")
        else:
            problems.append(f"{where}: set type = \"local\" with command or type = \"remote\" with url")
        if "tools" in server and (not isinstance(server["tools"], list) or not all(isinstance(item, str) and item for item in server["tools"])):
            problems.append(f"{where}.tools must be a list of tool names")
        if "deny" in server and (not isinstance(server["deny"], list) or not all(isinstance(item, str) and item for item in server["deny"])):
            problems.append(f"{where}.deny must be a list of permission patterns")
        if "timeout_seconds" in server and (isinstance(server["timeout_seconds"], bool) or not isinstance(server["timeout_seconds"], int) or server["timeout_seconds"] < 1):
            problems.append(f"{where}.timeout_seconds must be a positive integer")
        if "enabled" in server and not isinstance(server["enabled"], bool):
            problems.append(f"{where}.enabled must be true or false")
    defaults = []
    seen_workspaces = {}
    for name, profile in profiles_table.items():
        where = f"agent_mcp.profiles.{name}"
        if not isinstance(profile, dict):
            problems.append(f"{where}: must be a table")
            continue
        for key in profile:
            if key not in ("servers", "workspaces"):
                problems.append(f"{where}: unknown key {key!r}; expected servers or workspaces")
        granted = profile.get("servers")
        if not isinstance(granted, list) or not all(isinstance(item, str) for item in granted):
            problems.append(f"{where}.servers must be a list of server names")
            granted = []
        for server_name in granted:
            if server_name not in server_table:
                problems.append(f"{where}: server {server_name!r} is not defined in agent_mcp.servers")
            elif isinstance(server_table.get(server_name), dict) and server_table[server_name].get("enabled", True) is False:
                problems.append(f"{where}: server {server_name!r} is disabled")
        workspaces = profile.get("workspaces", [])
        if not isinstance(workspaces, list) or not all(isinstance(item, str) and item.strip() for item in workspaces):
            problems.append(f"{where}.workspaces must be a list of directory paths")
            workspaces = []
        if not workspaces:
            defaults.append(name)
        for workspace in workspaces:
            path = Path(workspace).expanduser()
            if not path.is_absolute():
                problems.append(f"{where}.workspaces: {workspace!r} must be an absolute path")
                continue
            key = str(path.resolve())
            if key in seen_workspaces and seen_workspaces[key] != name:
                problems.append(f"{where}.workspaces: {workspace} is already assigned to profile {seen_workspaces[key]!r}")
            seen_workspaces[key] = name
    if len(defaults) > 1:
        problems.append(f"agent_mcp.profiles: more than one default profile without workspaces: {', '.join(defaults)}")
    return problems


def validate_runtime(config, base=None):
    problems = []
    root = Path(base) if base is not None else Path(config.get("_broker_root") or Path(__file__).resolve().parents[1])
    probe = runners.probe(config, root)
    if probe.get("enabled") and not probe.get("available"):
        problems.append(f"agent_runner: {probe.get('error')}")
    cloud = config.get("cloud_agents")
    if isinstance(cloud, dict) and cloud.get("enabled", True) and cloud.get("provider"):
        path = runners.executable(config, root, "opencode")
        version, error = runners.run_version(path)
        if error:
            problems.append(f"cloud_agents: OpenCode is not runnable at {path or '<unset>'}: {error}")
        elif probe.get("runner") != "opencode":
            if not version:
                problems.append(f"cloud_agents: OpenCode at {path} printed no version")
    checked = set()
    for profile in agent_mcp.profiles(config).values():
        if not isinstance(profile, dict):
            continue
        names = profile.get("servers")
        if not isinstance(names, list):
            continue
        for server_name in names:
            if not isinstance(server_name, str) or server_name in checked:
                continue
            checked.add(server_name)
            server = agent_mcp.servers(config).get(server_name)
            if not isinstance(server, dict) or server.get("enabled", True) is False:
                continue
            if server.get("url") or server.get("type") == "remote":
                continue
            command = agent_mcp.resolve_command(server, root)
            if not command:
                problems.append(f"agent_mcp.servers.{server_name}: command is empty")
                continue
            first = command[0]
            path = Path(first)
            if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
                problems.append(f"agent_mcp.servers.{server_name}: executable not found or not executable: {first}")
    return problems


def load_checked(path, runtime=True, base=None):
    config = load(path)
    problems = validate(config)
    if runtime:
        problems = problems + validate_runtime(config, base if base is not None else (Path(path).resolve().parent if Path(path).is_dir() else None))
    if problems:
        raise ConfigError(problems)
    return config


RESTART_KEYS = ("host", "port", "state_dir", "broker_db_path", "agent_unit_root", "lan_hosts", "gpu_queue", "power", "gpu_indices", "max_agent_leases", "model_start_timeout_seconds", "docker_command_timeout_seconds")


def reload_into(target, path):
    new = load_checked(path)
    changed = sorted(key for key in set(target) | set(new) if target.get(key) != new.get(key))
    old_docker = (target.get("container_runtime") or {}).get("executable")
    new_docker = (new.get("container_runtime") or {}).get("executable")
    restart = [key for key in changed if key in RESTART_KEYS]
    if old_docker != new_docker:
        restart.append("container_runtime.executable")
    for key in set(target) - set(new):
        if key not in RESTART_KEYS:
            del target[key]
    for key, value in new.items():
        if key not in RESTART_KEYS:
            target[key] = value
    if old_docker is not None and old_docker != new_docker:
        runtime = dict(target.get("container_runtime") or {})
        runtime["executable"] = old_docker
        target["container_runtime"] = runtime
    return {"changed": changed, "restart_required": sorted(set(restart))}
