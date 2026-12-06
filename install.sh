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
command -v opencode >/dev/null || [ -x "$OWNER_HOME/.opencode/bin/opencode" ] || echo "gpu-broker: OpenCode not found; local coding agents need it (curl -fsSL https://opencode.ai/install | bash)" >&2

restart=0
venv="$ROOT/.venv"
[ -x "$venv/bin/python" ] || as_owner python3 -m venv "$venv"
stamp="$(sha256sum "$ROOT/requirements.txt" | cut -d' ' -f1)"
if [ "$(cat "$venv/.requirements.sha256" 2>/dev/null)" != "$stamp" ]; then
    as_owner "$venv/bin/python" -m pip install -q --upgrade pip
    as_owner "$venv/bin/python" -m pip install -q -r "$ROOT/requirements.txt"
    echo "$stamp" | as_owner tee "$venv/.requirements.sha256" >/dev/null
    restart=1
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
for _ in $(seq 1 30); do curl -sf 127.0.0.1:8096/healthz >/dev/null && break; sleep 1; done
curl -sf 127.0.0.1:8096/healthz >/dev/null && echo "gpu-broker: running on 127.0.0.1:8096; next: gpu machine, gpu status" || { echo "gpu-broker: not answering; journalctl -u gpu-broker -n 50" >&2; exit 1; }
