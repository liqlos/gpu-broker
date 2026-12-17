#!/usr/bin/env bash
set -u
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
pi=${PI:-$root/var/pi/node_modules/.bin/pi}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
status=0
run() {
  local scenario=$1 port=$2 out=$work/$1
  mkdir -p "$out/work"
  python3 "$here/stub.py" "$port" "$scenario" "$out/requests.jsonl" &
  local stub=$!
  PYTHONPATH=$root/src python3 - "$out" "$port" <<'PY'
import sys
from pathlib import Path
import pi_agent
out = Path(sys.argv[1])
d = pi_agent.write_agent_dir(out / "agent", [], f"http://127.0.0.1:{sys.argv[2]}/v1", "m", 200000, 16000, reserve_tokens=32768)
(out / "args").write_text("\n".join(map(str, pi_agent.agent_args("PI", d, "m", "You are a test agent.", "List the files, then say done.", False, extension=d / pi_agent.EXTENSION_NAME)[1:])))
PY
  timeout 5 bash -c "until curl -s http://127.0.0.1:$port/v1/models >/dev/null; do sleep 0.1; done"
  mapfile -t args < "$out/args"
  (cd "$out/work" && PI_OFFLINE=1 timeout 120 "$pi" "${args[@]}" < /dev/null > "$out/pi.jsonl" 2> "$out/pi.err")
  kill "$stub" 2>/dev/null
  wait "$stub" 2>/dev/null
}
run threshold 18761
run overflow 18762
run target 18763
python3 - "$work" <<'PY' || status=1
import json, sys
work = sys.argv[1]
def events(name):
    return [json.loads(line) for line in open(f"{work}/{name}/pi.jsonl")]
def requests(name):
    return [json.loads(line) for line in open(f"{work}/{name}/requests.jsonl")]
ok = True
threshold = [e for e in events("threshold") if e.get("type") == "compaction_end"]
if not threshold or threshold[0]["reason"] != "threshold" or not any(r["summary"] for r in requests("threshold")):
    print("FAIL threshold: the window from X-Context-Window did not reach Pi's compaction threshold"); ok = False
else:
    print("PASS threshold: Pi compacted at the header window with a model summary")
overflow = [e for e in events("overflow") if e.get("type") == "compaction_end"]
summary = (overflow[0].get("result") or {}).get("summary", "") if overflow else ""
final = [e for e in events("overflow") if e.get("type") == "message_end" and (e.get("message") or {}).get("role") == "assistant"]
if not overflow or overflow[0]["reason"] != "overflow" or "without a model-written summary" not in summary or any(r["summary"] for r in requests("overflow")) or final[-1]["message"].get("stopReason") != "stop":
    print("FAIL overflow: the 400 did not lead to a mechanical compaction and a successful retry"); ok = False
else:
    print("PASS overflow: the 400 led to a compaction without a model call and a successful retry")
target = [e for e in events("target") if e.get("type") == "compaction_end"]
summary = (target[0].get("result") or {}).get("summary", "") if target else ""
if not target or target[0]["reason"] != "threshold" or "without a model-written summary" not in summary or any(r["summary"] for r in requests("target")):
    print("FAIL target: X-Context-Target did not lead to a compaction without a model call"); ok = False
else:
    print("PASS target: X-Context-Target led to a compaction without a model call")
sys.exit(0 if ok else 1)
PY
exit $status
