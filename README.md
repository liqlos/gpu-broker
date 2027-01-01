# GPU broker

Keeps a machine's GPUs busy with useful work. Without coordination, cards sit idle between runs, a model stays loaded while nobody uses it, jobs wait for a person to start them, and two programs collide on the same card. The broker owns the cards and hands them out:

- **a local LLM** for coding agents and other clients, behind an OpenAI-compatible endpoint with the stable alias `local`, so clients never change when the model or engine does; loaded on demand, unloaded when idle or when the cards are needed elsewhere;
- **optional local coding agents** (Pi or OpenCode) that your own agent can hand tasks to, in isolated git worktrees, with MCP tools granted by an explicit profile;
- **a job queue** for all other GPU work (training, evaluation, video, images, 3D) with priority classes, preemption with checkpoints and card sharing, so the cards run the next job as soon as they are free;
- **reservations** for tools that drive the cards themselves.

Service `gpu-broker`, default port 8096, MCP at `/mcp`, CLI `gpu` and `gpuq`. The broker ships no model weights and no agent runner; configure what your machine has.

Optional [Linux power profiles](docs/CONFIG.md#power-profiles) let a local controller confirm hardware settings before admission. Foreground processes can hold an exclusive reservation across broker restarts. No controller is required on an unmanaged host.

MCP `gpu_status` reports the reservation owner in `gpu_reservations` or `runtime_maintenance`. The CLI exposes both under `gpu status` → `admission`. A safety fallback preserves exclusive ownership until exit and confirmed restoration. The existing runtime maintenance API is for tools that need exclusive hardware access. Ordinary clients use their normal leases or queue jobs.

MCP agent submission requires `task_summary` for each local or cloud agent, including each item in a group. Use `Project: Short action`, for example `High Steel: Check build queue`. Use up to 20 characters for the project or managing session and up to 64 for the whole title. Keep it on one line, omit secrets and put the full instructions in `task`.

The `display` object in `GET /v1/status` provides the current model, slot limit, loaded state and aggregate engine throughput in `generation_tps`. Each local agent has a `current_tps` and `display.agent_tps` adds the displayed values from the same sample. The engine connector reads the live token counter of the loaded engine, so the values follow a model switch without per-model settings, and an engine without a counter is measured from the replies the broker relays ([how](docs/ENGINES.md#generation-speed)). Engines that publish per-agent counters provide the agent values directly. For the others the broker splits the engine total by the time each request spent generating in the sample window: the sum is measured, the split between agents that generate at the same time is an estimate. Each rate averages the tokens generated over the elapsed sampling interval, including gaps between turns. Direct inference and cloud agents are outside that sum, so a widget shows `generation_tps` as its main number. `last_turn_tps` remains available for diagnostics.

While a two-card `autonomous-agent` job runs, `display.engines` lists Dory and Glimmer with `current_tps` measured from generation counters on the local vLLM and QEngine metrics ports (18081 and 18083). One shared interval covers both roles. Treat a missing sample as unavailable and show the sum only when both counters are current. Agent and primary-model fields retain their existing scopes.


## Requirements

- Linux with systemd (the broker service is a systemd unit); macOS is not supported for running the broker.
- NVIDIA driver (`nvidia-smi`), Docker, and the NVIDIA Container Toolkit so containers can see the GPUs; `python3` 3.11 or newer with `python3-venv` (or `uv`), `git`, `curl`.
- Docker and GPU access must work for the user that runs the service (not only root), for example:
  `docker info` and `docker run --rm --gpus all ubuntu nvidia-smi`. With a correctly configured NVIDIA runtime, `nvidia-smi` is mounted into the container; if that command fails, fix the Docker/NVIDIA runtime or group membership (the base Ubuntu image is not expected to omit the tool when the runtime is configured).
- A model available as a Docker image plus its weights (not included), or any OpenAI-compatible engine you configure.
- Optional, only for local coding agents: **Pi** needs Node.js 22+ and npm (the installer puts Pi 1.10.0 in `var/pi` and verifies that exact version) or **OpenCode** as an executable you provide. A base installation without agents needs none of Node.js, Pi, OpenCode or personal agent settings.

## Quick start from a fresh clone

These commands take a fresh Linux host from clone to a first chat reply. The model image, model path and limits are **examples**; replace them with values measured for your GPUs (see [docs/ENGINES.md](docs/ENGINES.md) and `prompts/setup.md`).

```bash
git clone https://github.com/liqlos/gpu-broker.git ~/Projects/gpu-broker
cd ~/Projects/gpu-broker
./install.sh                 # creates .venv, links gpu/gpuq, installs the systemd unit; no model yet, service not started
```

Create a local profile and a model file. Example for a llama.cpp model on two 24 GB cards (download the weights first; replace the repository/files with the model you chose):

```bash
mkdir -p config/local/models
cat > config/local/models/my-model.toml <<'EOF'
backend = "llamacpp"
container_name = "gpu-broker-llamacpp"
image = "ghcr.io/ggml-org/llama.cpp:server-cuda13"
host_port = 18070
max_context_tokens = 65536
max_concurrency = 2
kv_pool_tokens = 131072
served_model_id = "my-model"
display_name = "My model (local)"
command = ["--model", "/models/<org>/<repo>/<weights>.gguf", "--alias", "{served_model_id}", "-ngl", "99", "--split-mode", "layer", "-c", "{kv_pool_tokens}", "-np", "{max_concurrency}", "--kv-unified"]
image_tokens = 1024

[[mounts]]
type = "bind"
source = "{models_root}"
target = "/models"
read_only = true
EOF
printf 'local = "my-model"\n' > config/local/aliases.toml
```

Weights go under `<models_root>/<org>/<repo>/`; the default `models_root` is `../models` relative to the broker folder (`~/Projects/models` for the clone above), and that directory is mounted as `/models`. Thus `/models/<org>/<repo>/<weights>.gguf` in the model file is `../models/<org>/<repo>/<weights>.gguf` on the host. Prepare the Hugging Face CLI if `hf` is not installed, then download into that exact directory:

```bash
python3 -m venv ~/.local/hf-cli
~/.local/hf-cli/bin/pip install -q -U huggingface_hub
~/.local/hf-cli/bin/hf download <repo> --include "<files>" --local-dir ../models/<org>/<repo>
```

(If `hf` is already on `PATH`, use it directly; keep the destination equal to `<models_root>/<org>/<repo>`.)

```bash
gpu doctor                   # validates merged config, enabled runner (none here) and MCP servers
gpu config check             # same validation, non-zero on any problem
./install.sh                 # re-run after the model exists: validates, enables and starts the service with this absolute config path
sudo systemctl enable --now gpu-broker   # equivalent if the unit is already up to date
gpu machine                  # GPUs, RAM, disks and whether the model's requirements fit
gpu status                   # model state; the first request starts the container
curl -s 127.0.0.1:8096/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Say OK"}],"max_tokens":16}'
```

The broker refuses to start on an invalid config and lists all problems. `gpu config show` prints the effective merged configuration. For a port other than 8096, set `port` (and `public_url` if clients use another address) in `config/local/broker.toml`, restart the service, and pass `GPU_BROKER_API=http://127.0.0.1:<port>` to `gpu`/`gpuq`.

To let an AI set this up for you, paste this into your coding agent on the Linux GPU machine:

```
Set up a local LLM for my coding agents on this machine: follow https://github.com/liqlos/gpu-broker/blob/main/prompts/setup.md
```

Then, in a project where you want the local model to take work, follow the prompt printed by `gpu eval prompt`; it measures what the project's work the local model handles and writes the rules into the project's `AGENTS.md`.

## Local coding agents (optional)

Agents are disabled by default (`agent_runner = "none"`). To enable one, install it and set the runner in `config/local/broker.toml`:

```toml
agent_runner = "pi"          # or "opencode"
# pi_executable = "/path/to/pi-1.10.0"
# opencode_executable = "/path/to/opencode"
```

- **Pi**: `./install.sh` (or `gpu doctor` after installing) requires Node.js 22+ and npm, installs `@earendil-works/pi-coding-agent@1.10.0` into `var/pi`, and fails installation/validation if the executable or version cannot be confirmed.
- **OpenCode**: provide `opencode` on the service `PATH` or set `opencode_executable`; the broker verifies that it runs and reports a version.

Check with `gpu config check` / `gpu doctor`, then `gpu config reload`. MCP tools are **not inherited** from `~/.config/opencode/opencode.json`: declare servers and grant them by workspace profile in `config/local/broker.toml` (`[agent_mcp.servers]`, `[agent_mcp.profiles]`; see [docs/CONFIG.md](docs/CONFIG.md#mcp-servers-for-agents)). A workspace with no matching profile gets no project-specific or personal tools. The worktree's own `AGENTS.md` and `CLAUDE.md` are the agent's project rules. To try one local agent in a scratch git repository:

```bash
gpu agent start --workspace <scratch-repo> --test "pytest -q" "Make the smallest documented change and run the tests"
gpu agent wait <id>
```

## Commands

```bash
gpu status | top | stats --hours N | events [-f]  # state, live metrics, summary, event feed
gpu machine | resources [--as CLASS]              # hardware and whether models fit; who would yield
gpu model ls | use M | pin M | unload | check [M] # switch, pin image digest, smoke-test an engine
gpu agent start | ls | show | wait | cancel       # local coding agents (needs an enabled runner)
gpu agents | leases | raw | job | batch           # lists and the full /v1/status
gpu reserve --owner X [--gpus 0,1] [--class C] | release <id>
gpu config check | show | reload                  # validate, print merged, apply on the fly
gpu doctor [--json]                               # readiness: config, runner version, MCP servers
gpu restart --when-idle [--wait 900] | --force
gpu docs [levels | forms | acceptance]            # text for a project's AGENTS.md (guidance_path)
gpu eval [prompt | candidates | validate | task | write]   # per-project calibration into its AGENTS.md
gpuq submit | wait | ls | status | show | log | cancel | set | policy | done   # GPU job queue
```

Every command has `--help`. Liveness: `curl 127.0.0.1:8096/healthz`. Ports and addresses other than the defaults are set in the config; see [docs/CONFIG.md](docs/CONFIG.md).

## Documents

| Document | Read when |
|---|---|
| [docs/CONFIG.md](docs/CONFIG.md) | configuration layers, effective config, reloads/restarts, paths, agents, explicit MCP profiles, guidance, limits |
| [docs/QUEUE.md](docs/QUEUE.md) | submitting GPU jobs, classes, card sharing, reservation classes, queue policy |
| [docs/ENGINES.md](docs/ENGINES.md) | model files, built-in backends, connecting a new engine |
| [prompts/](prompts/) | setup and per-project evaluation prompts |

Tests in `tests/` run with a temporary config/database and fake backends; `tests/stress/` holds explicitly separated integration/stress checks that may need a real engine, real OpenCode binary or a copy of a live database (see `tests/stress/README.md`).
