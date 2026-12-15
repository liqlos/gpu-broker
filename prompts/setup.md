# Set up the GPU broker on this machine

You are a coding agent on the user's Linux machine with one or more NVIDIA GPUs. Set up the GPU broker so that this machine serves a local LLM to the user's coding agents, then hook those agents up. Work step by step, show the user what you found and what you are about to change, and ask before anything that needs `sudo`, downloads tens of gigabytes or changes their agent settings. Prefer facts you checked on the machine over assumptions.

The broker repository: https://github.com/liqlos/gpu-broker. After cloning, its `README.md` and `docs/` explain everything referred to here.

## 1. Look at the machine

Find out and summarise for the user in a few lines:

- OS and init system (the broker needs Linux with systemd);
- GPUs: model, VRAM each, driver version (`nvidia-smi`);
- RAM, CPU threads, free disk space and disk type where the broker and model weights will live (at least 20 GiB must stay free on the system disk after the download);
- Docker and whether it can run GPU containers as the user who will run the service (not only root): `docker info` and `docker run --rm --gpus all ubuntu nvidia-smi`. With a correct NVIDIA runtime, `nvidia-smi` is mounted into the container; a failure means the Docker/NVIDIA runtime or the user's docker group needs fixing, not that the Ubuntu image normally lacks the utility;
- Python 3.11 or newer with python3-venv (or uv), git, curl;
- whether the user wants local coding agents, and if so which runner: Pi (needs Node.js 22+ and npm; the broker installs pinned Pi 1.10.0) or OpenCode (install with `curl -fsSL https://opencode.ai/install | bash` or point `opencode_executable` at it). Neither is needed for the broker or the local LLM alone;
- which coding agents the user works with (Claude Code, Codex, OpenCode, others).

Install what is missing, with the user's consent.

## 2. Install the broker

Clone the repository where the user keeps projects (default `~/Projects/gpu-broker`) and run `./install.sh`. It creates the Python environment, installs the systemd service `gpu-broker` (running as the user), links `gpu` and `gpuq` into `~/.local/bin`, and installs/verifies a runner only if `agent_runner` in the effective config is already set to `pi` or `opencode`. With no model defined yet it installs the service without starting it. The base install and `gpu`/`gpuq` work without Node.js, Pi, OpenCode or a personal agent config directory.

Machine settings go in `config/local/` (ignored by git; see `docs/CONFIG.md`). Set `allowed_workspace_roots` in `config/local/broker.toml` to the folders that hold the user's projects. Keep access local unless the user asks for LAN or Tailscale.

## 3. Choose the engine and the model

The broker ships no model: you pick one for this hardware.

- Model: the strongest current open coding model with reliable tool calling that fits the VRAM in a quantisation of 4 bits or more, leaving room for context (several agents share one context pool; aim for at least 100K tokens in total). Check current model cards and benchmarks on Hugging Face rather than memory; mixture-of-experts models run fast for their size.
- Engine: llama.cpp works on any NVIDIA card and splits layers across several cards; vLLM or another engine only when the model card or measurements show a clear gain on this hardware. Supported engines and how to add one: `docs/ENGINES.md`.
- Write `config/local/models/<name>.toml` (template and `[requires]` in `docs/ENGINES.md`; engine defaults in `config/engines/`; put image tags and engine-specific flags here, not in shared files) and set `max_context_tokens` and `max_concurrency` to what the VRAM allows.
- Before the first start, set `local = "<name>"` in `config/local/aliases.toml`. Use `gpu model use <name>` to change the alias once the broker is running.

Tell the user what you chose, why, and the download size.

## 4. Download, configure and start

- Prepare the Hugging Face CLI if `hf` is missing (for example `python3 -m venv ~/.local/hf-cli && ~/.local/hf-cli/bin/pip install -U huggingface_hub`), then download the weights to `<models_root>/<org>/<repo>` (default `models_root` is `../models` relative to the broker folder): `~/.local/hf-cli/bin/hf download <repo> [--include <files>] --local-dir <models_root>/<org>/<repo>`. The model file's `/models/<org>/<repo>/...` path must match that directory. Check free space first.
- `gpu doctor` and `gpu config check`: validation covers the merged config, the selected runner (if any) and the explicit MCP servers. Fix everything it reports.
- `./install.sh` (or `sudo systemctl enable --now gpu-broker`) to enable autostart and start/restart with the checked absolute config path. The installer reads the configured port; the default is 8096. For another port set `port` and `public_url` in `config/local/broker.toml`, restart, and use `GPU_BROKER_API=http://127.0.0.1:<port>` for the CLI; to use an alternate config directory set `GPU_BROKER_CONFIG` for `./install.sh` (the installer writes that absolute path into the systemd unit) and for CLI diagnostics.
- `gpu machine` must say the model fits. The first request loads it; `gpu status` shows when it is ready.
- Check a reply, using the configured port (8096 by default; replace PORT if you changed it):

```bash
curl -s 127.0.0.1:PORT/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Write a Python function that reverses a string."}],"max_tokens":300}'
```

- llama.cpp: `gpu model check` (four parallel requests, speed profile; unloads the model while it runs and only supports llama.cpp models). Report tokens per second and the context pool from `gpu status`; tune `max_context_tokens`, `max_concurrency` and launch flags if the pool or speed is poor, and record measurements in your deployment notes or model `display_name`/comment-free description.

## 5. Optional: enable a local coding agent runner and MCP

Do this only if the user wants local agents. It is a separate step after the plain broker works.

1. Choose one runner in `config/local/broker.toml`: `agent_runner = "pi"`, `opencode`, or leave `none`. For Pi, rerun `./install.sh` or let `gpu config check` report; install Node.js 22+ and npm first. For OpenCode, install it or set `opencode_executable`.
2. `gpu config check` and `gpu doctor` must report the runner ready with the expected version before any task. A missing runner, wrong Pi version or non-runnable executable is a hard configuration error at install/check/startup, not a surprise on the first task.
3. Declare MCP tools explicitly under `[agent_mcp.servers.<name>]` and grant them in `[agent_mcp.profiles.<profile>]` sections in `config/local/broker.toml`. Paths, URLs, environment variables and the list of granted servers are deployment data; keep secrets in `config/local/service.env` or the environment. Do not rely on `~/.config/opencode/opencode.json`: the broker never reads it for agents. A profile with no servers gives the agent no MCP tools; a profile with `workspaces = ["/abs/repo-root"]` applies only when the agent's verified git repository root equals that path. Put project rules in the project's worktree `AGENTS.md`/`CLAUDE.md`.
4. Reload with `gpu config reload` (or `RESTART_BROKER=1 ./install.sh` when changing environment/unit), then prove the chain with one small local agent in a scratch git repository:

```bash
gpu agent start --workspace <scratch-repo> --test "<test command>" "<a tiny task>"
gpu agent wait <id>
```

Check the report at the `report_path` returned by the agent and the diff/tests, not only the answer text. If the user has a custom guidance file, set `guidance_path` and check `gpu docs`.

## 6. Connect the user's agents

The broker serves MCP over HTTP at `http://127.0.0.1:8096/mcp` (or the configured port) and an OpenAI-compatible endpoint at `/v1` with the model `local`.

- Claude Code: `claude mcp add --scope user --transport http gpu-broker http://127.0.0.1:8096/mcp`.
- Codex: add to `~/.codex/config.toml` a server `[mcp_servers.gpu-broker]` with `url = "http://127.0.0.1:8096/mcp"`.
- Other agents: register the same MCP URL the way their docs say, or use the OpenAI-compatible endpoint.

Offer to add a short rule to the user's global agent instructions (`~/.claude/CLAUDE.md`, `~/.codex/AGENTS.md` or their equivalent), worded for them, for example: "Local agents through the GPU broker (MCP gpu-broker) cost no cloud tokens. Call gpu_status first. Hand over work the project's AGENTS.md section 'Local model: what to delegate' says the local model handles; without that section, only small, precisely described edits with a test command. Accept by tests and the git diff, not by the agent's summary. GPU work other than the LLM goes through the broker queue (gpuq)."

## 7. Finish

Summarise for the user: hardware, chosen model and engine, measured speed and context, where things are, how to see the state (`gpu status`, `gpu top`, `gpu doctor`), and what was changed in their agent settings. State clearly which optional checks (runner, MCP, real weights, editors) were proven and which were not.

Then offer the per-project evaluation: in any project folder, their agent follows the prompt printed by `gpu eval prompt`; it measures what that project's work the local model handles and writes the rules into the project's `AGENTS.md`.
