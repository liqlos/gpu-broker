import os
import shutil
import subprocess
import sys
from pathlib import Path

import pi_agent

RUNNERS = ("none", "pi", "opencode")
RUNNER_NAMES = {"pi": "Pi", "opencode": "OpenCode"}
PI_VERSION = pi_agent.PI_VERSION


def selected(config):
    runner = config.get("agent_runner", "none")
    return runner if isinstance(runner, str) else None


def resolve_executable(value, root):
    if not value:
        return ""
    value = str(value)
    if "/" not in value and not value.startswith("~"):
        return shutil.which(value) or value
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(root) / path
    return os.path.normpath(os.path.abspath(str(path)))


def executable(config, root, runner=None):
    runner = selected(config) if runner is None else runner
    root = Path(root).resolve()
    if runner == "pi":
        return resolve_executable(config.get("pi_executable") or str(root / "var" / "pi" / "node_modules" / ".bin" / "pi"), root)
    if runner == "opencode":
        return resolve_executable(config.get("opencode_executable") or shutil.which("opencode") or "", root)
    return ""


def run_version(path):
    path = Path(str(path)).expanduser() if path else None
    if not path or not path.is_file():
        return None, "executable is missing"
    try:
        result = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=30)
    except OSError as exc:
        return None, str(exc)
    except subprocess.TimeoutExpired:
        return None, "version check timed out"
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[:200]
        return None, f"version check exited {result.returncode}" + (f": {detail}" if detail else "")
    version = result.stdout.strip().splitlines()[0].strip() if result.stdout.strip() else ""
    if not version:
        return None, "version check printed nothing"
    return version, None


def probe(config, root):
    runner = selected(config)
    info = {"runner": runner, "enabled": runner not in (None, "none"), "executable": None, "available": False, "version": None, "expected_version": None, "error": None}
    if runner not in RUNNERS:
        info["error"] = f"unknown agent runner {runner!r}; expected one of {', '.join(RUNNERS)}"
        return info
    if runner == "none":
        return info
    path = executable(config, root, runner)
    info["executable"] = path or None
    if runner == "pi":
        info["expected_version"] = PI_VERSION
    version, error = run_version(path)
    if error:
        info["error"] = f"{RUNNER_NAMES[runner]} is not runnable at {path or '<unset>'}: {error}"
        return info
    info["version"] = version
    if runner == "pi" and version != PI_VERSION:
        info["error"] = f"Pi version {version} does not match required {PI_VERSION}"
        return info
    info["available"] = True
    return info


def print_selected(config_dir, root):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import config_loader
    try:
        config = config_loader.load(config_dir)
    except config_loader.ConfigError as exc:
        print("\n".join(exc.problems), file=sys.stderr)
        return 1
    runner = selected(config)
    print(runner or "")
    return 0
