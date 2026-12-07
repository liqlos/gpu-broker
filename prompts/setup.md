# Set up the GPU broker on this machine

You are a coding agent on the user's Linux machine with one or more NVIDIA GPUs. Set up the GPU broker so that this machine serves a local LLM to the user's coding agents, then hook those agents up. Work step by step, show the user what you found and what you are about to change, and ask before anything that needs `sudo`, downloads tens of gigabytes or changes their agent settings. Prefer facts you checked on the machine over assumptions.

The broker repository: https://github.com/liqlos/gpu-broker. After cloning, its `README.md` and `docs/` explain everything referred to here.

## 1. Look at the machine

Find out and summarise for the user in a few lines:

- OS and init system (the broker needs Linux with systemd);
- GPUs: model, VRAM each, driver version (`nvidia-smi`);
- RAM, CPU threads, free disk space and disk type where the broker and model weights will live (at least 20 GiB must stay free on the system disk after the download);
- Docker and whether it can run GPU containers (`docker run --rm --gpus all ubuntu nvidia-smi`; if not, nvidia-container-toolkit is missing);
- Python 3.11 or newer, git;
- OpenCode (`opencode --version`; local coding agents run in it; install with `curl -fsSL https://opencode.ai/install | bash`);
- which coding agents the user works with (Claude Code, Codex, OpenCode, others).

Install what is missing, with the user's consent.

## 2. Install

Clone the repository where the user keeps projects (default `~/Projects/gpu-broker`) and run `./install.sh`. It creates the Python environment, installs the systemd service `gpu-broker` (running as the user), links `gpu` and `gpuq` into `~/.local/bin`. With no model defined yet it installs the service without starting it.

Machine settings go to `config/local/` (`docs/CONFIG.md`). Set `allowed_workspace_roots` in `config/local/broker.toml` to the folders that hold the user's projects. Keep access local unless the user asks for LAN or Tailscale.

## 3. Choose the engine and the model

The broker ships no model: you pick one for this hardware.

- Model: the strongest current open coding model with reliable tool calling that fits the VRAM in a quantisation of 4 bits or more, leaving room for context (several agents share one context pool; aim for at least 100K tokens in total). Check current model cards and benchmarks on Hugging Face rather than memory; mixture-of-experts models run fast for their size.
- Engine: llama.cpp works on any NVIDIA card and splits layers across several cards; vLLM or another engine only when the model card or measurements show a clear gain on this hardware. Supported engines and how to add one: `docs/ENGINES.md`.
- Write `config/local/models/<name>.toml` (template and `[requires]` in `docs/ENGINES.md`; engine defaults in `config/engines/`) and set `max_context_tokens` and `max_concurrency` to what the VRAM allows.
- Before the first start, set `local = "<name>"` in `config/local/aliases.toml`. Use `gpu model use <name>` to change the alias once the broker is running.

Tell the user what you chose, why, and the download size.

## 4. Download and start

- Download the weights to `<models_root>/<org>/<repo>` (default `models_root` is `../models` next to the broker): `hf download <repo> [--include <files>] --local-dir <path>`. Check free space first.
- `gpu config check`, then `sudo systemctl start gpu-broker` (or `restart`).
- `gpu machine` must say the model fits. The first request loads it; `gpu status` shows when it is ready.
- Check a reply: `curl -s 127.0.0.1:8096/v1/chat/completions -H 'content-type: application/json' -d '{"model":"local","messages":[{"role":"user","content":"Write a Python function that reverses a string."}],"max_tokens":300}'`.
- llama.cpp: `gpu model check` (four parallel requests, speed profile). Report tokens per second and the context pool from `gpu status`; tune `max_context_tokens`, `max_concurrency` and engine flags if the pool or speed is poor, and record the measured speed in the model file's `display_name` or a comment-free `description` key.
- Prove the chain with one small local agent: in a scratch git repository, `gpu agent start --workspace <repo> --test "<test command>" "<a tiny task>"`, then `gpu agent wait <id>`.

## 5. Connect the user's agents

The broker serves MCP over HTTP at `http://127.0.0.1:8096/mcp` and an OpenAI-compatible endpoint at `http://127.0.0.1:8096/v1` with the model `local`.

- Claude Code: `claude mcp add --scope user --transport http gpu-broker http://127.0.0.1:8096/mcp`.
- Codex: add to `~/.codex/config.toml` a server `[mcp_servers.gpu-broker]` with `url = "http://127.0.0.1:8096/mcp"`.
- Other agents: register the same MCP URL the way their docs say, or use the OpenAI-compatible endpoint.

Offer to add a short rule to the user's global agent instructions (`~/.claude/CLAUDE.md`, `~/.codex/AGENTS.md` or their equivalent), worded for them, for example: "Local agents through the GPU broker (MCP gpu-broker) cost no cloud tokens. Call gpu_status first. Hand over work the project's AGENTS.md section 'Local model: what to delegate' says the local model handles; without that section, only small, precisely described edits with a test command. Accept by tests and the git diff, not by the agent's summary. GPU work other than the LLM goes through the broker queue (gpuq)."

## 6. Finish

Summarise for the user: hardware, chosen model and engine, measured speed and context, where things are, how to see the state (`gpu status`, `gpu top`), and what was changed in their agent settings.

Then offer the per-project evaluation: in any project folder, their agent follows the prompt printed by `gpu eval prompt`; it measures what that project's work the local model handles and writes the rules into the project's `AGENTS.md`.
