import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import config_loader

config = config_loader.load(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else config["model_aliases"].get("local")
spec = config["container_runtime"]["models"][name]
if spec.get("backend") != "llamacpp":
    sys.exit(f"{name}: the smoke check only knows llama.cpp, this model uses {spec.get('backend')}")
parts = []
for item in spec.get("ulimits", []):
    parts += ["--ulimit", item]
if spec.get("ipc_host"):
    parts += ["--ipc", "host"]
for item in spec["mounts"]:
    mount = f"type=bind,src={item['source']},dst={item['target']}"
    if item.get("read_only"):
        mount += ",readonly"
    parts += ["--mount", mount]
for key, value in (spec.get("environment") or {}).items():
    parts += ["--env", f"{key}={value}"]
parts += [spec["image"]] + [str(x) for x in spec["command"]]
print(shlex.join(parts))
