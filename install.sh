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
command -v systemctl >/dev/null || missing+=("systemctl")
command -v curl >/dev/null || missing+=("curl")
if [ ${#missing[@]} -gt 0 ]; then
    printf 'gpu-broker: missing: %s\n' "${missing[@]}" >&2
    exit 1
fi
if ! as_owner docker info >/dev/null 2>&1; then
    echo "gpu-broker: $OWNER cannot reach docker; add $OWNER to the docker group" >&2
    exit 1
fi
as_owner nvidia-smi -L >/dev/null 2>&1 || { echo "gpu-broker: $OWNER cannot reach the NVIDIA driver (nvidia-smi -L failed)" >&2; exit 1; }
if ! as_owner docker info 2>/dev/null | grep -qi nvidia; then
    echo "gpu-broker: docker has no NVIDIA runtime; install nvidia-container-toolkit for model containers" >&2
fi

config_input="${GPU_BROKER_CONFIG:-$ROOT/config}"
if [ -d "$config_input" ]; then
    CONFIG_PATH="$(cd "$config_input" && pwd -P)"
elif [ -f "$config_input" ]; then
    CONFIG_PATH="$(cd "$(dirname "$config_input")" && pwd -P)/$(basename "$config_input")"
else
    echo "gpu-broker: GPU_BROKER_CONFIG points to a missing path: $config_input" >&2
    exit 1
fi
export GPU_BROKER_CONFIG="$CONFIG_PATH"
default_config="$(readlink -f "$ROOT/config" 2>/dev/null || printf '%s' "$ROOT/config")"
if [ "$CONFIG_PATH" = "$default_config" ]; then
    SERVICE_ENV="$ROOT/config/local/service.env"
elif [ -e "$CONFIG_PATH/service.env" ]; then
    SERVICE_ENV="$CONFIG_PATH/service.env"
elif [ -e "$CONFIG_PATH/local/service.env" ]; then
    SERVICE_ENV="$CONFIG_PATH/local/service.env"
else
    SERVICE_ENV="$CONFIG_PATH/service.env"
fi
SERVICE_ENV="$(readlink -f "$SERVICE_ENV" 2>/dev/null || printf '%s' "$SERVICE_ENV")"
if [ -f "$SERVICE_ENV" ] && grep -Eq '^[[:space:]]*(export[[:space:]]+)?GPU_BROKER_CONFIG[[:space:]]*=' "$SERVICE_ENV"; then
    echo "gpu-broker: $SERVICE_ENV sets GPU_BROKER_CONFIG; remove it and choose the config directory through GPU_BROKER_CONFIG on the installer/service, so the checked path is the running path" >&2
    exit 1
fi

uv_bin="$(command -v uv || true)"
[ -n "$uv_bin" ] || { [ -x "$OWNER_HOME/.local/bin/uv" ] && uv_bin="$OWNER_HOME/.local/bin/uv"; } || true
stamp="$(tr -d '\r' < "$ROOT/requirements.txt" | sha256sum | cut -d' ' -f1)"
base_venv="$ROOT/.venv"
stage_venv="$ROOT/.venv.stage"
venv_ready() { [ -x "$1/bin/python" ] && [ "$(cat "$1/.requirements.sha256" 2>/dev/null || true)" = "$stamp" ]; }
venv_changed=0
if venv_ready "$base_venv"; then
    check_py="$base_venv/bin/python"
elif venv_ready "$stage_venv"; then
    check_py="$stage_venv/bin/python"
    venv_changed=1
else
    as_owner rm -rf "$stage_venv"
    if ! as_owner python3 -m venv "$stage_venv" 2>/dev/null; then
        if [ -n "$uv_bin" ]; then
            as_owner "$uv_bin" venv "$stage_venv" || { echo "gpu-broker: could not create staged .venv; install python3-venv/pip or uv" >&2; exit 1; }
        else
            echo "gpu-broker: could not create staged .venv; install python3-venv/pip or uv" >&2
            exit 1
        fi
    fi
    if as_owner "$stage_venv/bin/python" -m pip --version >/dev/null 2>&1; then
        if ! (as_owner "$stage_venv/bin/python" -m pip install -q --upgrade pip && as_owner "$stage_venv/bin/python" -m pip install -q -r "$ROOT/requirements.txt"); then
            as_owner rm -rf "$stage_venv"
            echo "gpu-broker: staged dependency install failed; live environment unchanged" >&2
            exit 1
        fi
    elif [ -n "$uv_bin" ] && as_owner "$uv_bin" pip install --python "$stage_venv/bin/python" -q -r "$ROOT/requirements.txt"; then
        :
    else
        as_owner rm -rf "$stage_venv"
        echo "gpu-broker: staged environment has no pip and uv could not install requirements; live environment unchanged" >&2
        exit 1
    fi
    echo "$stamp" | as_owner tee "$stage_venv/.requirements.sha256" >/dev/null
    check_py="$stage_venv/bin/python"
    venv_changed=1
fi

read_config_value() {
    local key=$1
    as_owner "$check_py" -c 'import sys; sys.path.insert(0, sys.argv[1]); import config_loader; c=config_loader.load(sys.argv[2]); v=c.get(sys.argv[3]); print("" if v is None else v)' "$ROOT/src" "$CONFIG_PATH" "$key"
}

runner="$(as_owner "$check_py" -c 'import sys; sys.path.insert(0, sys.argv[1]); import runners; sys.exit(runners.print_selected(sys.argv[2], sys.argv[1]))' "$ROOT/src" "$CONFIG_PATH")"
pi_version="$(as_owner "$check_py" -c 'import sys; sys.path.insert(0, sys.argv[1]); import pi_agent; print(pi_agent.PI_VERSION)' "$ROOT/src")"
pi_changed=0
validation_pi=""
if [ "$runner" = "pi" ]; then
    pi_exe="$(read_config_value pi_executable)"
    if [ -n "$pi_exe" ]; then
        resolved="$(as_owner "$check_py" -c 'import sys, os; from pathlib import Path; p=Path(sys.argv[1]).expanduser(); print(os.path.normpath(os.path.abspath(str(p if p.is_absolute() else Path(sys.argv[2])/p))))' "$pi_exe" "$ROOT")"
        if [ ! -x "$resolved" ] || [ "$(as_owner "$resolved" --version 2>/dev/null || true)" != "$pi_version" ]; then
            echo "gpu-broker: configured pi_executable is not a runnable Pi $pi_version: $resolved" >&2
            exit 1
        fi
        echo "gpu-broker: Pi $pi_version ready at $resolved"
    else
        default_pi="$ROOT/var/pi/node_modules/.bin/pi"
        staged_pi="$ROOT/var/pi.stage/node_modules/.bin/pi"
        if [ "$(as_owner "$default_pi" --version 2>/dev/null || true)" = "$pi_version" ]; then
            echo "gpu-broker: Pi $pi_version ready for agent_runner = \"pi\""
        else
            if [ -x "$staged_pi" ] && [ "$(as_owner "$staged_pi" --version 2>/dev/null || true)" = "$pi_version" ]; then
                pi_changed=1
            else
                if ! command -v node >/dev/null || ! command -v npm >/dev/null; then
                    echo "gpu-broker: agent_runner = \"pi\" needs Node.js 22+ and npm (or set pi_executable / agent_runner = \"none\")" >&2
                    exit 1
                fi
                node_major="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
                if [ "$node_major" -lt 22 ]; then
                    echo "gpu-broker: agent_runner = \"pi\" needs Node.js 22+ (found $(node --version 2>/dev/null || echo none))" >&2
                    exit 1
                fi
                as_owner rm -rf "$ROOT/var/pi.stage"
                as_owner mkdir -p "$ROOT/var/pi.stage"
                if ! as_owner npm install --no-fund --no-audit --prefix "$ROOT/var/pi.stage" "@earendil-works/pi-coding-agent@$pi_version"; then
                    as_owner rm -rf "$ROOT/var/pi.stage"
                    echo "gpu-broker: Pi $pi_version staged install failed; live installation unchanged" >&2
                    exit 1
                fi
                pi_changed=1
            fi
            installed="$(as_owner "$staged_pi" --version 2>/dev/null || true)"
            if [ "$installed" != "$pi_version" ]; then
                echo "gpu-broker: staged Pi version check failed: expected $pi_version, got ${installed:-nothing}" >&2
                exit 1
            fi
            validation_pi="$staged_pi"
            echo "gpu-broker: Pi $pi_version staged for activation"
        fi
    fi
elif [ "$runner" = "opencode" ]; then
    opencode_path="$(as_owner "$check_py" -c 'import sys; sys.path.insert(0, sys.argv[1]); import config_loader, runners; print(runners.executable(config_loader.load(sys.argv[2]), sys.argv[3], "opencode"))' "$ROOT/src" "$CONFIG_PATH" "$ROOT")"
    if [ -z "$opencode_path" ] || [ ! -x "$opencode_path" ] || ! version="$(as_owner "$opencode_path" --version 2>/dev/null || true)" || [ -z "$version" ]; then
        echo "gpu-broker: agent_runner = \"opencode\" needs a working OpenCode executable (set opencode_executable or install opencode)" >&2
        exit 1
    fi
    echo "gpu-broker: OpenCode $version ready for agent_runner = \"opencode\""
fi

tmp_config=""
cleanup_tmp() { [ -z "$tmp_config" ] || rm -f "$tmp_config"; }
trap cleanup_tmp EXIT
check_config_path="$CONFIG_PATH"
if [ -n "$validation_pi" ]; then
    tmp_config="$(as_owner mktemp)"
    as_owner "$check_py" -c 'import sys, json; sys.path.insert(0, sys.argv[1]); import config_loader; c=config_loader.load(sys.argv[2]); c["pi_executable"]=sys.argv[3]; open(sys.argv[4], "w").write(json.dumps(c))' "$ROOT/src" "$CONFIG_PATH" "$validation_pi" "$tmp_config"
    check_config_path="$tmp_config"
fi
no_model=0
if ! check="$(as_owner env GPU_BROKER_CONFIG="$check_config_path" "$check_py" "$ROOT/src/cli.py" config check 2>&1)"; then
    nonempty="$(printf '%s\n' "$check" | grep -c . || true)"
    other="$(printf '%s\n' "$check" | grep -v '^no models defined$' | grep -c . || true)"
    if [ "$nonempty" -eq 1 ] && [ "$other" -eq 0 ]; then
        no_model=1
    else
        printf '%s\n' "$check" >&2
        echo "gpu-broker: configuration check failed; live service and installed dependencies were not changed" >&2
        exit 1
    fi
fi
if [ "${GPU_BROKER_STAGE_ONLY:-0}" = "1" ]; then
    echo "gpu-broker: staged (isolated venv, runner and configuration checked; live service and active environment not changed)"
    exit 0
fi

expected_code="$(as_owner "$check_py" -c 'import sys; sys.path.insert(0, sys.argv[1]); import config_loader; print(config_loader.source_version(sys.argv[2]))' "$ROOT/src" "$ROOT")"
port_number="$(as_owner "$check_py" -c 'import sys; sys.path.insert(0, sys.argv[1]); import config_loader; print(int(config_loader.load(sys.argv[2]).get("port", 8096)))' "$ROOT/src" "$CONFIG_PATH")"
old_pid="$(systemctl show gpu-broker.service -p MainPID --value 2>/dev/null || true)"
old_active=0
[ -n "$old_pid" ] && [ "$old_pid" != "0" ] && systemctl is-active --quiet gpu-broker.service && old_active=1 || true
old_code=""
old_config=""
if [ "$old_active" = 1 ]; then
    status_probe="$(as_owner "$check_py" -c 'import sys, json, urllib.request; c=json.load(urllib.request.urlopen("http://127.0.0.1:%d/v1/status" % int(sys.argv[1]), timeout=5)); print(c.get("code_version", "")); print(c.get("config_path", ""))' "$port_number" 2>/dev/null || true)"
    old_code="$(printf '%s\n' "$status_probe" | sed -n '1p')"
    old_config="$(printf '%s\n' "$status_probe" | sed -n '2p')"
fi
unit_backup=""
unit_changed=0
unit_tmp="$(mktemp)"
sed -e "s|@ROOT@|$ROOT|g" -e "s|@USER@|$OWNER|g" -e "s|@HOME@|$OWNER_HOME|g" -e "s|@CONFIG@|$CONFIG_PATH|g" -e "s|@SERVICE_ENV@|$SERVICE_ENV|g" "$ROOT/systemd/gpu-broker.service" > "$unit_tmp"
if ! cmp -s "$unit_tmp" /etc/systemd/system/gpu-broker.service; then
    unit_changed=1
fi
restart=0
[ "$venv_changed" = 1 ] && restart=1 || true
[ "$pi_changed" = 1 ] && restart=1 || true
[ "$unit_changed" = 1 ] && restart=1 || true
if [ "$old_active" = 0 ] || [ "$old_code" != "$expected_code" ] || [ "$old_config" != "$CONFIG_PATH" ]; then
    restart=1
fi
health_url="$(as_owner "$check_py" -c 'import sys; sys.path.insert(0, sys.argv[1]); import config_loader; c=config_loader.load(sys.argv[2]); host=str(c.get("host", "127.0.0.1")); host="127.0.0.1" if host in ("0.0.0.0", "::", "") else host; host=f"[{host}]" if ":" in host and not host.startswith("[") else host; print("http://%s:%d/healthz" % (host, int(c.get("port", 8096))))' "$ROOT/src" "$CONFIG_PATH")"

venv_swapped=0
pi_swapped=0
unit_written=0
rollback_activation() {
    echo "gpu-broker: activation failed; restoring previous installation" >&2
    if [ "$unit_written" = 1 ]; then
        if [ -n "$unit_backup" ] && [ -f "$unit_backup" ] && [ -s "$unit_backup" ]; then
            as_root install -m 644 "$unit_backup" /etc/systemd/system/gpu-broker.service || true
        else
            as_root rm -f /etc/systemd/system/gpu-broker.service || true
        fi
        as_root systemctl daemon-reload || true
    fi
    if [ "$venv_swapped" = 1 ]; then
        as_owner rm -rf "$base_venv" || true
        [ -e "$ROOT/.venv.previous" ] && as_owner mv "$ROOT/.venv.previous" "$base_venv" || true
    fi
    if [ "$pi_swapped" = 1 ]; then
        as_owner rm -rf "$ROOT/var/pi" || true
        [ -e "$ROOT/var/pi.previous" ] && as_owner mv "$ROOT/var/pi.previous" "$ROOT/var/pi" || true
    fi
    if [ "$no_model" = 1 ]; then
        as_root systemctl disable --now gpu-broker.service 2>/dev/null || true
    elif [ "$old_active" = 1 ]; then
        as_root systemctl restart gpu-broker.service 2>/dev/null || true
        restored=0
        for _ in $(seq 1 30); do curl -sf "$health_url" >/dev/null && { restored=1; break; }; sleep 1; done
        if [ "$restored" = 1 ]; then
            echo "gpu-broker: previous service restored" >&2
        else
            echo "gpu-broker: WARNING previous service did not return healthy after rollback" >&2
        fi
    else
        as_root systemctl stop gpu-broker.service 2>/dev/null || true
    fi
}
if [ -f /etc/systemd/system/gpu-broker.service ]; then
    unit_backup="$(mktemp)"
    as_root cp /etc/systemd/system/gpu-broker.service "$unit_backup" || true
fi
if [ "$unit_changed" = 1 ]; then
    as_root install -m 644 "$unit_tmp" /etc/systemd/system/gpu-broker.service
    unit_written=1
    as_root systemctl daemon-reload
fi
rm -f "$unit_tmp"
if [ "$venv_changed" = 1 ]; then
    as_owner rm -rf "$ROOT/.venv.previous"
    [ -e "$base_venv" ] && as_owner mv "$base_venv" "$ROOT/.venv.previous"
    as_owner mv "$stage_venv" "$base_venv"
    venv_swapped=1
fi
if [ "$pi_changed" = 1 ]; then
    as_owner rm -rf "$ROOT/var/pi.previous"
    [ -e "$ROOT/var/pi" ] && as_owner mv "$ROOT/var/pi" "$ROOT/var/pi.previous"
    as_owner mv "$ROOT/var/pi.stage" "$ROOT/var/pi"
    pi_swapped=1
fi
as_root loginctl enable-linger "$OWNER" 2>/dev/null || true
if [ "$no_model" = 1 ]; then
    as_root systemctl disable --now gpu-broker.service 2>/dev/null || true
else
    if ! as_root systemctl enable -q gpu-broker.service; then
        rollback_activation
        rm -f "$unit_backup"
        echo "gpu-broker: failed to enable service; previous installation restored" >&2
        exit 1
    fi
    if [ "$restart" = 1 ] || ! systemctl is-active --quiet gpu-broker.service; then
        if ! as_root systemctl restart gpu-broker.service; then
            rollback_activation
            rm -f "$unit_backup"
            echo "gpu-broker: service restart failed; previous installation restored" >&2
            exit 1
        fi
    fi
    healthy=0
    for _ in $(seq 1 30); do curl -sf "$health_url" >/dev/null && { healthy=1; break; }; sleep 1; done
    if [ "$healthy" != 1 ]; then
        rollback_activation
        rm -f "$unit_backup"
        echo "gpu-broker: not answering at $health_url; journalctl -u gpu-broker -n 50" >&2
        exit 1
    fi
    probe="$(as_owner "$base_venv/bin/python" -c 'import sys, json, urllib.request; port=int(sys.argv[1]); health=json.load(urllib.request.urlopen("http://127.0.0.1:%d/healthz" % port, timeout=5)); status=json.load(urllib.request.urlopen("http://127.0.0.1:%d/v1/status" % port, timeout=10)); print(json.dumps({"health_pid": health.get("pid"), "status_pid": status.get("pid"), "code_version": status.get("code_version"), "config_path": status.get("config_path")}))' "$port_number")"
    new_pid="$(as_root systemctl show gpu-broker.service -p MainPID --value)"
    verify_probe="$(printf '%s' "$probe" | "$base_venv/bin/python" -c 'import json,sys; d=json.load(sys.stdin); print("1" if d.get("code_version")==sys.argv[1] and d.get("config_path")==sys.argv[2] and str(d.get("health_pid"))==sys.argv[3] and str(d.get("status_pid"))==sys.argv[3] and (sys.argv[4]!="1" or sys.argv[3]!=sys.argv[5]) else "0")' "$expected_code" "$CONFIG_PATH" "$new_pid" "$restart" "$old_pid")"
    if [ "$verify_probe" != "1" ]; then
        rollback_activation
        rm -f "$unit_backup"
        echo "gpu-broker: running process provenance check failed (expected code=$expected_code config=$CONFIG_PATH, probe=$probe)" >&2
        exit 1
    fi
    as_owner rm -rf "$ROOT/.venv.previous" "$ROOT/var/pi.previous"
fi
rm -f "$unit_backup"
as_owner mkdir -p "$OWNER_HOME/.local/bin"
for name in gpu gpuq; do
    as_owner ln -sfn "$ROOT/bin/$name" "$OWNER_HOME/.local/bin/$name"
done
if [ "$no_model" = 1 ]; then
    echo "gpu-broker: installed, not started: no model yet. Write config/local/models/<name>.toml (docs/ENGINES.md) and config/local/aliases.toml with local = \"<name>\", then rerun ./install.sh (or sudo systemctl enable --now gpu-broker)"
    exit 0
fi
if [ "$restart" = 1 ]; then
    echo "gpu-broker: running ($health_url; pid $old_pid -> $new_pid; code $expected_code; config $CONFIG_PATH); next: gpu machine, gpu status, gpu doctor"
else
    echo "gpu-broker: running ($health_url; pid $new_pid unchanged; code $expected_code; config $CONFIG_PATH); next: gpu machine, gpu status, gpu doctor"
fi
