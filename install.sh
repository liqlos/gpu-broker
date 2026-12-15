#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OWNER="${GPU_BROKER_USER:-${SUDO_USER:-$(id -un)}}"
OWNER_HOME="$(getent passwd "$OWNER" | cut -d: -f6)"
as_owner() { if [ "$(id -u)" = 0 ] && [ "$OWNER" != root ]; then sudo -u "$OWNER" -H "$@"; else "$@"; fi; }
as_root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo "$@"; fi; }
missing=()
command -v python3 >/dev/null && python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || missing+=("python3 >= 3.11")
command -v docker >/dev/null || missing+=("docker")
command -v nvidia-smi >/dev/null || missing+=("NVIDIA driver (nvidia-smi)")
command -v git >/dev/null || missing+=("git")
command -v systemctl >/dev/null || missing+=("systemd")
if [ ${#missing[@]} -gt 0 ]; then
    printf 'gpu-broker: missing: %s\n' "${missing[@]}" >&2
    exit 1
fi
docker info >/dev/null 2>&1 || as_owner docker info >/dev/null 2>&1 || echo "gpu-broker: $OWNER cannot reach docker; add them to the docker group" >&2
docker info 2>/dev/null | grep -qi nvidia || echo "gpu-broker: docker has no NVIDIA runtime; install nvidia-container-toolkit for model containers" >&2

restart=0
uv_bin="$(command -v uv || true)"
[ -n "$uv_bin" ] || { [ -x "$OWNER_HOME/.local/bin/uv" ] && uv_bin="$OWNER_HOME/.local/bin/uv"; } || true
venv="$ROOT/.venv"
[ -x "$venv/bin/python" ] || as_owner python3 -m venv "$venv"
stamp="$(sha256sum "$ROOT/requirements.txt" | cut -d' ' -f1)"
if [ "$(cat "$venv/.requirements.sha256" 2>/dev/null)" != "$stamp" ]; then
    if as_owner "$venv/bin/python" -m pip --version >/dev/null 2>&1; then
        as_owner "$venv/bin/python" -m pip install -q --upgrade pip
        as_owner "$venv/bin/python" -m pip install -q -r "$ROOT/requirements.txt"
    elif [ -n "$uv_bin" ] && as_owner "$uv_bin" pip install --python "$venv/bin/python" -q -r "$ROOT/requirements.txt"; then
        :
    else
        echo "gpu-broker: $venv has no pip and uv could not install requirements; install python3-venv/pip or uv" >&2
        exit 1
    fi
    echo "$stamp" | as_owner tee "$venv/.requirements.sha256" >/dev/null
    restart=1
fi

runner="$(as_owner "$venv/bin/python" -c 'import sys; sys.path.insert(0, sys.argv[1]); import runners; sys.exit(runners.print_selected(sys.argv[2], sys.argv[1]))' "$ROOT/src" "$ROOT/config")"
pi_version="$("$venv/bin/python" -c 'import sys; sys.path.insert(0, sys.argv[1]); import pi_agent; print(pi_agent.PI_VERSION)' "$ROOT/src")"
if [ "$runner" = "pi" ]; then
    if ! command -v node >/dev/null || ! command -v npm >/dev/null; then
        echo "gpu-broker: agent_runner = \"pi\" needs Node.js 22+ and npm (or set agent_runner = \"none\" / another runner)" >&2
        exit 1
    fi
    if [ "$(as_owner "$ROOT/var/pi/node_modules/.bin/pi" --version 2>/dev/null || true)" != "$pi_version" ]; then
        as_owner mkdir -p "$ROOT/var/pi"
        if ! as_owner npm install --no-fund --no-audit --prefix "$ROOT/var/pi" "@earendil-works/pi-coding-agent@$pi_version"; then
            echo "gpu-broker: Pi $pi_version install failed; local coding agents need Node.js 22+ and npm" >&2
            exit 1
        fi
    fi
    installed="$(as_owner "$ROOT/var/pi/node_modules/.bin/pi" --version 2>/dev/null || true)"
    if [ "$installed" != "$pi_version" ]; then
        echo "gpu-broker: Pi version check failed: expected $pi_version, got ${installed:-nothing}" >&2
        exit 1
    fi
    echo "gpu-broker: Pi $pi_version ready for agent_runner = \"pi\""
elif [ "$runner" = "opencode" ]; then
    opencode_path="$(as_owner "$venv/bin/python" -c 'import sys; sys.path.insert(0, sys.argv[1]); import config_loader, runners; print(runners.executable(config_loader.load(sys.argv[2]), sys.argv[3], "opencode"))' "$ROOT/src" "$ROOT/config" "$ROOT")"
    if [ -z "$opencode_path" ] || [ ! -x "$opencode_path" ] || ! version="$("$opencode_path" --version 2>/dev/null || true)" || [ -z "$version" ]; then
        echo "gpu-broker: agent_runner = \"opencode\" needs a working OpenCode executable (set opencode_executable or install opencode)" >&2
        exit 1
    fi
    echo "gpu-broker: OpenCode $version ready for agent_runner = \"opencode\""
fi

[ -e "$ROOT/config/local" ] || as_owner mkdir -p "$ROOT/config/local"
no_model=0
if ! check="$(as_owner "$venv/bin/python" "$ROOT/src/cli.py" config check 2>&1)"; then
    if [ "$(printf '%s\n' "$check" | grep -c .)" -le 2 ] && printf '%s' "$check" | grep -q "no models defined"; then
        no_model=1
    else
        printf '%s\n' "$check" >&2
        echo "gpu-broker: fix the configuration above first" >&2
        exit 1
    fi
fi
if [ "${GPU_BROKER_STAGE_ONLY:-0}" = "1" ]; then
    echo "gpu-broker: staged (venv, runner and configuration checked; service not changed)"
    exit 0
fi

unit="$(mktemp)"
sed -e "s|@ROOT@|$ROOT|g" -e "s|@USER@|$OWNER|g" -e "s|@HOME@|$OWNER_HOME|g" "$ROOT/systemd/gpu-broker.service" > "$unit"
if ! cmp -s "$unit" /etc/systemd/system/gpu-broker.service; then
    as_root install -m 644 "$unit" /etc/systemd/system/gpu-broker.service
    as_root systemctl daemon-reload
    restart=1
fi
rm -f "$unit"
as_root systemctl enable -q gpu-broker.service
as_root loginctl enable-linger "$OWNER" 2>/dev/null || true
if [ "$no_model" = 1 ]; then
    as_root systemctl stop gpu-broker.service 2>/dev/null || true
elif [ "$restart" = 1 ] || [ "${RESTART_BROKER:-0}" = 1 ] || ! systemctl is-active --quiet gpu-broker.service; then
    as_root systemctl restart gpu-broker.service
fi

as_owner mkdir -p "$OWNER_HOME/.local/bin"
for name in gpu gpuq; do
    as_owner ln -sfn "$ROOT/bin/$name" "$OWNER_HOME/.local/bin/$name"
done
if [ "$no_model" = 1 ]; then
    echo "gpu-broker: installed, not started: no model yet. Write config/local/models/<name>.toml (docs/ENGINES.md) and config/local/aliases.toml with local = \"<name>\", then: sudo systemctl start gpu-broker"
    exit 0
fi
health_url="$(as_owner "$venv/bin/python" -c 'import sys; sys.path.insert(0, sys.argv[1]); import config_loader; c=config_loader.load(sys.argv[2]); print("http://127.0.0.1:%d/healthz" % int(c.get("port", 8096)))' "$ROOT/src" "$ROOT/config")"
for _ in $(seq 1 30); do curl -sf "$health_url" >/dev/null && break; sleep 1; done
curl -sf "$health_url" >/dev/null && echo "gpu-broker: running ($health_url); next: gpu machine, gpu status, gpu doctor" || { echo "gpu-broker: not answering at $health_url; journalctl -u gpu-broker -n 50" >&2; exit 1; }
