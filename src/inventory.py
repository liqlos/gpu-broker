import json
import os
import shutil
import subprocess

NETWORK_FS = ("nfs", "nfs4", "cifs", "smb3", "smbfs", "fuse.sshfs", "9p", "ceph", "glusterfs", "autofs")
DISK_RANK = {"unknown": -1, "network": 0, "hdd": 1, "usb": 2, "ssd": 3, "nvme": 4, "ram": 5}


def run(args, timeout=10):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def parse_nvidia(text):
    gpus = []
    for line in (text or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        memory = parts[3].split()[0]
        gpus.append({"index": int(parts[0]), "uuid": parts[1], "name": parts[2], "memory_mb": int(float(memory)) if memory.replace(".", "", 1).isdigit() else None,
                     "bus": parts[4] if len(parts) > 4 else None, "compute": parts[5] if len(parts) > 5 else None, "vendor": "nvidia"})
    return gpus


def probe_gpus():
    if not shutil.which("nvidia-smi"):
        return []
    return parse_nvidia(run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,pci.bus_id,compute_cap", "--format=csv,noheader,nounits"], 15))


def parse_meminfo(text):
    values = {}
    for line in (text or "").splitlines():
        key, _, rest = line.partition(":")
        if rest.strip().split():
            values[key] = int(rest.split()[0])
    return {"total_gb": round(values.get("MemTotal", 0) / 1048576, 1), "available_gb": round(values.get("MemAvailable", 0) / 1048576, 1)}


def probe_ram():
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            return parse_meminfo(handle.read())
    except OSError:
        return {"total_gb": None, "available_gb": None}


def probe_cpu():
    model = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {"threads": os.cpu_count(), "model": model}


def leaves(node):
    children = node.get("children") or []
    if not children:
        return [node]
    out = []
    for child in children:
        out.extend(leaves(child))
    return out


def classify(fstype, tree):
    if fstype in ("tmpfs", "ramfs"):
        return "ram"
    if fstype and (fstype in NETWORK_FS or fstype.startswith("fuse.") and "ssh" in fstype):
        return "network"
    devices = []
    for node in (tree or {}).get("blockdevices") or []:
        devices.extend(leaves(node))
    if not devices:
        return "unknown"
    kinds = []
    for device in devices:
        transport = device.get("tran")
        if transport == "usb":
            kinds.append("usb")
        elif str(device.get("rota")).lower() in ("true", "1"):
            kinds.append("hdd")
        elif transport == "nvme" or str(device.get("name", "")).startswith("nvme"):
            kinds.append("nvme")
        else:
            kinds.append("ssd")
    return min(kinds, key=lambda kind: DISK_RANK[kind])


def probe_path(path):
    path = os.path.abspath(os.path.expanduser(path))
    probe = path
    while not os.path.exists(probe) and probe != os.path.dirname(probe):
        probe = os.path.dirname(probe)
    found = run(["findmnt", "-T", probe, "-no", "SOURCE,FSTYPE,TARGET"])
    source, fstype, target = ((found or "").split() + [None, None, None])[:3]
    if source and "[" in source:
        source = source.split("[", 1)[0]
    tree = None
    if source and source.startswith("/dev/"):
        raw = run(["lsblk", "-sJo", "NAME,ROTA,TRAN,TYPE", source])
        try:
            tree = json.loads(raw) if raw else None
        except ValueError:
            tree = None
    try:
        usage = shutil.disk_usage(probe)
        total, free = usage.total, usage.free
    except OSError:
        total = free = None
    return {"path": path, "mount": target, "fstype": fstype, "kind": classify(fstype, tree), "total_bytes": total, "free_bytes": free}


def probe(paths=()):
    return {"gpus": probe_gpus(), "ram": probe_ram(), "cpu": probe_cpu(), "disks": [probe_path(path) for path in paths]}


def summary_text(machine):
    gpus = machine.get("gpus") or []
    groups = {}
    for gpu in gpus:
        key = (gpu["name"], gpu.get("memory_mb"))
        groups.setdefault(key, []).append(gpu["index"])
    cards = "; ".join(f"{len(indices)}x {name}{f' {round(memory / 1024)} GB' if memory else ''} (GPU {', '.join(map(str, indices))})" for (name, memory), indices in groups.items()) or "no GPUs"
    ram = (machine.get("ram") or {}).get("total_gb")
    return f"{cards}; {ram} GB RAM" if ram else cards


def card_memory(machine, gpu, default=None):
    for item in machine.get("gpus") or []:
        if item["index"] == gpu:
            return item.get("memory_mb") or default
    return default


def check(name, requires, machine, gpus=None, paths=None):
    problems = []
    requires = requires or {}
    present = {item["index"]: item for item in machine.get("gpus") or []}
    wanted = list(gpus or [])
    count = requires.get("gpus")
    if count is not None and len(wanted or present) < int(count):
        problems.append(f"{name}: needs {count} GPU(s), {len(wanted or present)} available")
    missing = [gpu for gpu in wanted if present and gpu not in present]
    if missing:
        problems.append(f"{name}: GPU index {missing} not present on this machine ({sorted(present)})")
    vram = requires.get("min_vram_mb_per_gpu")
    if vram is not None:
        small = [f"GPU {gpu} {present[gpu].get('memory_mb')} MB" for gpu in (wanted or present) if gpu in present and (present[gpu].get("memory_mb") or 0) < int(vram)]
        if small:
            problems.append(f"{name}: needs {vram} MB per GPU, smaller: {', '.join(small)}")
    total_vram = requires.get("min_vram_mb_total")
    if total_vram is not None:
        have = sum(present[gpu].get("memory_mb") or 0 for gpu in (wanted or present) if gpu in present)
        if have < int(total_vram):
            problems.append(f"{name}: needs {total_vram} MB of VRAM on its GPUs, they have {have} MB")
    ram = requires.get("min_ram_gb")
    total_ram = (machine.get("ram") or {}).get("total_gb")
    if ram is not None and total_ram is not None and total_ram < float(ram):
        problems.append(f"{name}: needs {ram} GB RAM installed, the machine has {total_ram} GB")
    threads = requires.get("min_cpu_threads")
    have_threads = (machine.get("cpu") or {}).get("threads")
    if threads is not None and have_threads is not None and have_threads < int(threads):
        problems.append(f"{name}: needs {threads} CPU threads, the machine has {have_threads}")
    disks = {item["path"]: item for item in machine.get("disks") or []}
    for path in paths or []:
        disk = disks.get(os.path.abspath(os.path.expanduser(path)))
        if disk is None:
            continue
        kind = requires.get("disk")
        if kind and DISK_RANK.get(disk["kind"], -1) < DISK_RANK.get(kind, 0):
            problems.append(f"{name}: {path} is on {disk['kind']} storage, needs {kind} or faster")
        free = requires.get("min_free_disk_gb")
        if free is not None and disk.get("free_bytes") is not None and disk["free_bytes"] < float(free) * 1073741824:
            problems.append(f"{name}: needs {free} GB free at {path}, {round(disk['free_bytes'] / 1073741824, 1)} GB free")
    return problems
