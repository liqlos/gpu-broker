import tomllib
from pathlib import Path


class GuidanceError(Exception):
    pass


def load_path(path):
    path = Path(path)
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise GuidanceError(f"{path}: {exc}") from exc


def load(directory, path=None):
    target = Path(path) if path else Path(directory) / "guidance.toml"
    try:
        return load_path(target)
    except GuidanceError:
        return {}


def validate(data):
    problems = []
    for name, row in (data.get("levels") or {}).items():
        if row.get("reasoning_level") not in ("off", "low", "medium", "xhigh"):
            problems.append(f"guidance levels.{name}: reasoning_level must be off, low, medium or xhigh")
        temperature = row.get("temperature")
        if temperature is not None and not 0 <= temperature <= 2:
            problems.append(f"guidance levels.{name}: temperature must be 0..2")
    for name, row in (data.get("forms") or {}).items():
        if "{task}" not in (row.get("template") or ""):
            problems.append(f"guidance forms.{name}: template must contain {{task}}")
    return problems


def levels_text(data, growth=False):
    if growth:
        lines = [f"Status: {data.get('status', 'unknown')}", "", "Agent windows grow with the work, so task types set no window: leave context_length unset unless a task is known to need more than the default ceiling.", "", "| task type | reasoning_level | temperature | note |", "|---|---|---|---|"]
        for name, row in (data.get("levels") or {}).items():
            lines.append(f"| {name}: {row.get('title', '')} | {row.get('reasoning_level')} | {row.get('temperature', 'default')} | {row.get('note', '')} |")
        return "\n".join(lines)
    lines = [f"Status: {data.get('status', 'unknown')}", "", "| task type | reasoning_level | context_length | temperature | note |", "|---|---|---|---|---|"]
    for name, row in (data.get("levels") or {}).items():
        lines.append(f"| {name}: {row.get('title', '')} | {row.get('reasoning_level')} | {row.get('context_length', 'default')} | {row.get('temperature', 'default')} | {row.get('note', '')} |")
    return "\n".join(lines)


def forms_text(data):
    parts = []
    for name, row in (data.get("forms") or {}).items():
        parts.append(f"{name} - {row.get('title', '')}\n\n{row.get('template', '')}")
    return "\n\n".join(parts)


def acceptance_text(data):
    return "\n".join(f"- {rule}" for rule in (data.get("acceptance") or {}).get("rules") or [])


def render_task(data, form, task, files=None, test_command=None):
    row = (data.get("forms") or {}).get(form)
    if row is None:
        raise KeyError(form)
    return row["template"].format(task=task, files=", ".join(files or []) or "<files>", test_command=test_command or "<test command>")


def markdown(data, growth=False):
    return "\n\n".join([
        "## Local agents of the GPU broker",
        "Use local agents only where the project's instructions or the user ask for them. Task types and settings for `gpu_agent_start`:",
        levels_text(data, growth),
        "Task forms (fill the angle-bracket parts):",
        forms_text(data),
        "Acceptance:",
        acceptance_text(data),
    ]) + "\n"


def live_text(latest, summary, model, seats, pool):
    speed = (summary or {}).get("generation_tps") or {}
    lines = [f"model: {model}", f"seats: {seats}", f"context pool: {pool} tokens"]
    if speed.get("samples"):
        lines.append(f"generation speed over 24 h while busy: average {speed['avg']:.0f}, best {speed['max']:.0f} tokens/s across all seats")
    else:
        lines.append("generation speed: not measured yet")
    for name in ("slots_busy", "requests_active", "generation_tps"):
        if name in (latest or {}):
            lines.append(f"now {name}: {latest[name]:.0f}")
    return "\n".join(lines)
