import asyncio
import os
import re
import shlex
from pathlib import Path

import children


DEFAULTS = {
    "margin_mb": 1536,
    "max_util_percent": 15,
    "light_vram_mb": 2560,
    "util_samples": 5,
    "util_interval_seconds": 0.4,
    "over_tolerance_mb": 512,
    "near_full_mb": 1024,
}

PROFILE_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_SUFFIXES = (".py", ".sh")

QUEUE_UNIT = re.compile(r"gpuq-([0-9a-f]{12})-\d+\.service")


def settings(config):
    return {**DEFAULTS, **((config or {}).get("gpu_sharing") or {})}


def parse_vram(value):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("vram must be a size like 3G or 2500M")
    if isinstance(value, (int, float)):
        mb = int(value)
    else:
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([GgMm]?)(?:i?[Bb])?\s*", str(value))
        if not match:
            raise ValueError("vram must be a size like 3G or 2500M")
        number, unit = float(match.group(1)), match.group(2).upper()
        mb = int(number * 1024) if unit == "G" else int(number)
    if not 1 <= mb <= 1048576:
        raise ValueError("vram must be between 1 MiB and 1 TiB")
    return mb


def command_scripts(command, cwd):
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        tokens = command.split()
    scripts = []
    for token in tokens:
        if not token.endswith(SCRIPT_SUFFIXES):
            continue
        scripts.append(Path(os.path.normpath(Path(cwd) / os.path.expanduser(token))))
    return scripts


def share_profile(command, cwd, profiles, root=None):
    if not profiles:
        return None
    base = Path(root) if root is not None else PROFILE_ROOT
    matched = []
    for script in command_scripts(command, cwd):
        try:
            key = script.relative_to(base).as_posix()
        except ValueError:
            return None
        profile = profiles.get(key)
        if not isinstance(profile, dict):
            return None
        matched.append((key, profile))
    working = [(key, profile) for key, profile in matched if not profile.get("cpu")]
    if not working:
        return None
    names = [key for key, _ in working]
    if any(not profile.get("shareable") for _, profile in working):
        return {"scripts": names, "vram_mb": None, "shareable": False}
    return {"scripts": names, "vram_mb": max(parse_vram(profile["vram"]) for _, profile in working), "shareable": True}


def queue_job_of(cgroup_text):
    match = QUEUE_UNIT.search(cgroup_text or "")
    return match.group(1) if match else None


async def _run(args, timeout=15):
    program = str(args[0])
    try:
        children.refuse_while_hanging(program)
    except TimeoutError:
        return 124, ""
    proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        stdout, _ = await children.communicate(proc, program, timeout)
    except asyncio.TimeoutError:
        return 124, ""
    return proc.returncode, stdout.decode(errors="replace")


def _cgroup(pid):
    try:
        return Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


async def sample_cards(samples=5, interval=0.4):
    readings = {}
    for index in range(max(1, int(samples))):
        if index:
            await asyncio.sleep(interval)
        code, stdout = await _run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"])
        if code != 0:
            return None
        for line in stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 5 or not parts[0].isdigit():
                continue
            card = int(parts[0])
            entry = readings.setdefault(card, {"uuid": parts[1], "used": [], "total_mb": 0, "util": []})
            try:
                entry["used"].append(int(float(parts[2])))
                entry["total_mb"] = int(float(parts[3]))
                entry["util"].append(float(parts[4]))
            except ValueError:
                continue
    code, stdout = await _run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"])
    by_uuid = {entry["uuid"]: card for card, entry in readings.items()}
    queue = {card: {} for card in readings}
    if code == 0:
        for line in stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 3 or not parts[0].isdigit() or parts[1] not in by_uuid:
                continue
            job_id = queue_job_of(_cgroup(int(parts[0])))
            if job_id is None:
                continue
            try:
                mb = int(float(parts[2]))
            except ValueError:
                continue
            card = by_uuid[parts[1]]
            queue[card][job_id] = queue[card].get(job_id, 0) + mb
    result = {}
    for card, entry in readings.items():
        if not entry["used"] or not entry["util"]:
            continue
        result[card] = {
            "total_mb": entry["total_mb"],
            "used_mb": max(entry["used"]),
            "util_percent": round(sum(entry["util"]) / len(entry["util"]), 1),
            "util_max_percent": max(entry["util"]),
            "queue_mb": queue.get(card, {}),
        }
    return result


def is_queue_owner(owner):
    return str(owner or "").startswith("gpuq:")


def admit(gpus, newcomer, tenants, measured, config=None):
    rules = settings(config)
    detail = {"rules": {key: rules[key] for key in ("margin_mb", "max_util_percent", "light_vram_mb")}, "cards": {}}
    if not newcomer.get("shareable"):
        return False, {**detail, "reason": "the request does not agree to share"}
    if not newcomer.get("vram_mb"):
        return False, {**detail, "reason": "a shared request must declare vram_mb"}
    light = newcomer["vram_mb"] <= rules["light_vram_mb"]
    for card in gpus:
        present = tenants.get(card) or []
        if not present:
            continue
        exclusive = [item for item in present if not item.get("shareable") or not item.get("vram_mb")]
        if exclusive:
            holder = exclusive[0]
            return False, {**detail, "card": card, "reason": f"card {card} is held by {holder.get('owner')}, which does not share or declared no memory need"}
        if newcomer.get("full") and any(item.get("full") for item in present):
            return False, {**detail, "card": card, "reason": f"card {card} already has a tenant that holds the whole box"}
        sample = (measured or {}).get(card)
        if not sample:
            return False, {**detail, "card": card, "reason": f"card {card} could not be measured"}
        total = sample["total_mb"]
        used = sample["used_mb"]
        queue_measured = sum((sample.get("queue_mb") or {}).values())
        queue_declared = sum(item["vram_mb"] for item in present if is_queue_owner(item.get("owner")))
        other_declared = sum(item["vram_mb"] for item in present if not is_queue_owner(item.get("owner")))
        other_measured = max(0, used - queue_measured)
        committed = max(queue_declared, queue_measured) + max(other_declared, other_measured)
        need = committed + newcomer["vram_mb"] + rules["margin_mb"]
        card_detail = {"total_mb": total, "used_mb": used, "committed_mb": committed, "needed_mb": need,
                       "util_percent": sample["util_percent"], "tenants": [item.get("owner") for item in present]}
        detail["cards"][card] = card_detail
        if need > total:
            return False, {**detail, "card": card, "reason": f"card {card} lacks memory: tenants hold or declared {committed} MiB, the request needs {newcomer['vram_mb']} MiB plus a {rules['margin_mb']} MiB margin, the card has {total} MiB"}
        spanning = any(item.get("full") or len(item.get("gpus") or ()) > 1 for item in present)
        card_detail["light"] = light and not spanning
        if card_detail["light"]:
            continue
        if sample["util_percent"] > rules["max_util_percent"]:
            if light:
                return False, {**detail, "card": card, "reason": f"card {card} is {sample['util_percent']}% busy and a tenant spans several cards, a light request joins such a card only under {rules['max_util_percent']}%"}
            return False, {**detail, "card": card, "reason": f"card {card} is {sample['util_percent']}% busy on average, sharing is allowed under {rules['max_util_percent']}% unless the request declares at most {rules['light_vram_mb']} MiB"}
    return True, detail
