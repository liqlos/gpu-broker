import json
import re
import tomllib
from pathlib import Path

import guidance
import resources
from engines import ENGINES

PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")
FIXED_LIMIT_KEYS = ("max_context_tokens", "max_concurrency")


class ConfigError(Exception):
    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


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


STATE_PATHS = {"broker_db_path": "broker.sqlite3", "agent_worktree_root": "agents/worktrees", "agent_unit_root": "agents/units", "agent_report_root": "agents/reports", "agent_config_home": "agents/config-home"}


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
    raw["allowed_workspace_roots"] = [str(Path(str(root)).expanduser()) for root in raw.get("allowed_workspace_roots") or []]
    config = resolve_paths(raw, directory.resolve().parent)
    engines = {path.stem: read_toml(path) for path in layered(directory, "engines")}
    models = {}
    enabled = []
    for path in layered(directory, "models"):
        data = read_toml(path)
        name = data.pop("name", path.stem)
        is_enabled = data.pop("enabled", True)
        spec = {**engines.get(data.get("backend"), {}), **data}
        spec = substitute(spec, {"models_root": config["models_root"], "state_dir": config["state_dir"], "ai_root": str(directory.resolve().parent.parent), **spec})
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
    config["guidance"] = guidance.load(directory)
    config.setdefault("managed_models", enabled)
    config.setdefault("codex_model_names", enabled)
    return config


def load(path):
    path = Path(path)
    if path.is_dir():
        return assemble(path)
    return json.loads(path.read_text(encoding="utf-8"))


REQUIRE_KEYS = ("gpus", "min_vram_mb_per_gpu", "min_vram_mb_total", "min_ram_gb", "min_cpu_threads", "disk", "min_free_disk_gb")
DISK_KINDS = ("network", "hdd", "usb", "ssd", "nvme", "ram")


def validate(config):
    problems = []
    runtime = config.get("container_runtime") or {}
    models = runtime.get("models") or {}
    if not models:
        problems.append("no models defined")
    for name, spec in models.items():
        backend = spec.get("backend")
        if backend not in ENGINES:
            problems.append(f"model {name}: backend {backend!r} is not one of {sorted(ENGINES)}")
            continue
        for key in ("container_name", "image", "host_port"):
            if key not in spec:
                problems.append(f"model {name}: {key} is required")
        if ENGINES[backend].fixed_limits:
            for key in FIXED_LIMIT_KEYS:
                if not isinstance(spec.get(key), int) or spec[key] < 1:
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
    ports = {}
    for name, spec in models.items():
        port = spec.get("host_port")
        if port in ports:
            problems.append(f"models {ports[port]} and {name} use the same host_port {port}")
        ports.setdefault(port, name)
    problems.extend(resources.validate(config))
    problems.extend(guidance.validate(config.get("guidance") or {}))
    indices = config.get("gpu_indices")
    if indices is not None and indices != "auto" and (not isinstance(indices, list) or not indices or not all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in indices) or len(set(indices)) != len(indices)):
        problems.append('broker.toml: gpu_indices must be "auto" or a list of unique card indices')
    for key in ("host", "port", "public_url"):
        if key not in config:
            problems.append(f"broker.toml: {key} is required")
    return problems


def load_checked(path):
    config = load(path)
    problems = validate(config)
    if problems:
        raise ConfigError(problems)
    return config


RESTART_KEYS = ("host", "port", "state_dir", "broker_db_path", "agent_unit_root", "lan_hosts", "gpu_queue", "gpu_indices")


def reload_into(target, path):
    new = load_checked(path)
    changed = sorted(key for key in set(target) | set(new) if target.get(key) != new.get(key))
    for key in set(target) - set(new):
        del target[key]
    target.update(new)
    return {"changed": changed, "restart_required": [key for key in changed if key in RESTART_KEYS]}
