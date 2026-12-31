# Configuration and behaviour

## Where settings come from

Settings are merged in this order; later layers replace earlier ones:

| Path | Holds | Precedence |
|---|---|---|
| `config/broker.toml` | portable defaults | lowest |
| `config/local/broker.toml` | this machine, ignored by git | merged key by key over `config/broker.toml`; tables merge recursively, scalars and lists replace |
| `config/engines/<backend>.toml` | shared engine settings | base |
| `config/local/engines/<backend>.toml` | engine overrides | replaces the base engine file for that backend (include all keys you need) |
| `config/models/<name>.toml` | model definitions shipped with a profile | base |
| `config/local/models/<name>.toml` | models for this machine, ignored by git | same name replaces the base model file |
| `config/aliases.toml` | shipped aliases | base |
| `config/local/aliases.toml` | `local = "<model>"` | written by `gpu model use`, wins |
| `config/guidance.toml` | default agent guidance (`gpu docs`) | base |
| `guidance_path` key | another guidance TOML file | replaces `config/guidance.toml` |

`config/local/` is ignored by git. Relative paths resolve from the broker folder (the parent of the `config` directory); `~` expands to the service user's home. Merged config values and model specs may use `{broker_root}` (the broker folder), `{ai_root}` (its parent), `{models_root}` and `{state_dir}` placeholders; an unresolved placeholder in a model command is a validation error. `GPU_BROKER_CONFIG` points the installer, CLI and service at another config directory or JSON file. The installer resolves it to an absolute path, validates that path in an isolated staging environment (`.venv.stage` / `var/pi.stage`), writes the same path into the systemd unit as `Environment=GPU_BROKER_CONFIG=...`, and verifies after activation that the running process reports that `config_path` and the expected `code_version`. Set the same `GPU_BROKER_CONFIG` for CLI diagnostics. `service.env` is an additional `EnvironmentFile`, but it must not set `GPU_BROKER_CONFIG`; the installer rejects that so the checked configuration cannot be silently replaced.

To inspect what the broker actually loaded:

```bash
gpu config show     # merged config with resolved paths, model specs and guidance
gpu config check    # validate the merged config, runner and granted MCP servers without starting anything
gpu doctor          # human-readable readiness report for config, runner version and MCP servers
```

If the service uses another config directory, set `GPU_BROKER_CONFIG=/path/to/config` for these commands too.

## Changing model, engine, port and agent runner

| Change | Edit | Apply |
|---|---|---|
| model | add `config/local/models/<name>.toml` and point `config/local/aliases.toml` at it, or `gpu model use <name>` | `gpu config check`; `gpu config reload`; the model loads on the next request, or `gpu model unload` first to switch immediately |
| engine image or flags | `image`, `command`, `[environment]`, mounts in the model file or in `config/local/engines/<backend>.toml` | `gpu config check`; `gpu config reload`; `gpu model unload` so the next load recreates the container with the new image/command |
| port | `port` in `config/local/broker.toml` (or `public_url` if clients reach the broker through another address) | restart the broker and the service unit if a template change is involved (`gpu restart --when-idle` exits 3 if busy); for a non-default port set `GPU_BROKER_API=http://127.0.0.1:<port>` for the CLI and use the same URL in client configs. The installer reads the configured port when it checks health |
| agent runner | `agent_runner = "pi"` or `"opencode"` in `config/local/broker.toml`; optional `pi_executable`, `opencode_executable` | run `gpu config check` and `gpu doctor` (or rerun `./install.sh`, which installs/verifies Pi only when that runner is enabled); `gpu config reload` applies it to new agent tasks |
| MCP tools for agents | `[agent_mcp.servers]` and `[agent_mcp.profiles]` in `config/local/broker.toml` | `gpu config check`, `gpu config reload`; new agent tasks get the new profile |
| guidance text | edit `config/guidance.toml` or set `guidance_path` to your file | `gpu config reload`; `gpu docs` reads the same source |

`gpu model pin <model>` prints an `image = "repo@sha256:…"` line for an image already pulled from a registry; put it in the model or engine file to pin it.

## Reload and restart

`gpu config reload` validates the merged config first and leaves the old config untouched on error. These keys change only after a broker restart (`gpu restart --when-idle`, or `sudo systemctl restart gpu-broker`): `host`, `port`, `state_dir`, `broker_db_path`, `agent_unit_root`, `lan_hosts`, `gpu_queue`, `power`, `gpu_indices`, `max_agent_leases`, `model_start_timeout_seconds`, `docker_command_timeout_seconds` and `container_runtime.executable`. A reload leaves the running values of those keys in place and reports them under `restart_required`. Changes to `config/local/service.env`, environment variables and the systemd unit also need a restart. A changed model `command`, `image` or mount applies the next time that model starts (use `gpu model unload` to drop the current container). Other settings, including agent runner, MCP profiles, context limits and model aliases, apply on reload to new work.

## Power profiles

Omit `[power]` on unmanaged hosts. On Linux, configure one controller in `config/local/broker.toml`. The controller must manage exactly the cards in `gpus`, either `"all"` or a list of broker GPU indices. Every runner profile holds this set exclusively. Unrelated cards remain available. Example with a custom controller

```toml
[power]
socket = "/run/controller.sock"
gpus = [0]
default_profile = "standard"
verify = "probe"
apply_timeout_seconds = 3
heartbeat = "tick"
heartbeat_seconds = 1

[power.profiles.render]
socket = "/run/broker/render.sock"
owner = "Renderer"
apply_timeout_seconds = 6
```

The controller receives a single configured command per Unix SOCK_SEQPACKET connection and returns `ok` on success. It applies the default before a cold start, a queue job or maintenance, and restores it on exit from maintenance, including expiry. Optional `verify` checks the default on warm admission and model unload. A negative reply triggers reapplication. The controller must independently restore safe limits on heartbeat loss.

For each named profile the broker listens on a Unix stream socket in a broker-owned runtime directory. A same-user runner connects, waits for `ready`, then execs the foreground command in place. The controller receives the profile name and periodic heartbeats. After a restart the broker only resumes heartbeats. A rejected heartbeat leaves the cards reserved at safe limits until the process exits. The broker releases them after restoration and a successful telemetry sample. Removing the configuration disables new launches and hardware commands. Existing reservations still track the original process until exit.

## Paths and state

- `state_dir` (default `var`): `var/broker.sqlite3` (one backup per start, seven kept), `var/queue/<job>/`, `var/agents/` (`units/`, `reports/<id>.json` and `.patch`, `worktrees/`, `config-home/`, Pi agent directories), `var/metrics/`, `var/pi/`.
- `models_root` (default `../models`, next to the broker folder): weights at `<models_root>/<org>/<repo>`; model files mount it as `/models`.
- Overrides: `broker_db_path`, `agent_worktree_root`, `agent_unit_root`, `agent_report_root`, `agent_config_home`, `pi_agent_root`, `[gpu_queue] state_dir`.

## Behaviour

- **GPUs**: discovered automatically with `gpu_indices = "auto"` or a list of card indices. `gpu machine` shows GPUs, RAM, disks and whether each model's `[requires]` fits.
- **Context**: each loaded model has one KV pool, measured or configured. The broker hands out `1 - reserve_fraction` of it; the reserve fraction is `kv_pool_reserve_fraction`, default 0.05 (set `0.0` in the model file to hand out the whole measured pool). An agent's window defaults to the measured grantable pool divided by `max_concurrency` (before measurement, or when the engine does not report a pool, `max_context_tokens / max_concurrency`). `agent_default_context_tokens` overrides that default; the cap remains the model's `max_context_tokens`. A request runs while the running requests fit the pool and a conversation seat is free; otherwise it waits up to `inference_capacity_wait_seconds` (900 s) and then answers 409 (queued agent jobs use `agent_max_queue_wait_seconds`, default 21600 s).
- **Context ledger** (`context_ledger = true`, off by default): every conversation seat holds a fixed window of its own instead of drawing from the shared pool request by request. The window is set when the seat is taken, rounded up to `context_page_tokens` (512, the engine's KV page), and kept until the seat ends; the windows of all seats together never exceed the measured pool, so a session never loses room it was given. A local agent's window is its `context_length` (default `agent_default_context_tokens`); its seat is held for the whole run and is not reclaimed while idle, and its harness compacts at `agent_compaction_threshold` (0.85) of the window. A direct client chooses a window with the header `X-Context-Window: N` or the base URL `/ctx/N/v1` (`/ctx/N/v1/models` reports N as `context_length`); without one it gets `session_default_context_tokens` (a model file may set its own), by default the pool divided by the seats. A one-shot request without tools and without a chosen window (every batch item, each in a seat of its own) holds exactly its prompt plus reply and gives it back when it ends, so many small requests fit beside large sessions. Requests running in parallel in one session share its window: one that would overfill it waits with `limiting_factor` `seat_window_busy`. A request whose prompt plus reply exceeds its own window is a 400 `context_length_exceeded`; a new session that does not fit the free part of the pool waits in FIFO order and then answers 409 with `limiting_factor` `context_pool`; a window larger than the pool rounded down to whole pages, or than `max_context_tokens`, is refused at once with 409 `context_window_unavailable`. Windows are counted per model. With the ledger off the window header and `/ctx/N/v1` are ignored. A large window at the head of the queue is not overtaken by smaller ones. When a seat ends its window returns to the pool. `gpu_status` lists the pool, what is committed, each holder and who waits. Seats themselves stay fixed at engine start (`FLASH_MAX_SEQS`, `max_concurrency`): their recurrent state is allocated for every seat, so freeing a seat returns its context to the pool but not that memory. Run the engine with its own per-conversation cap off (QEngine `FLASH_SLOT_CAP_PCT=0`) and `max_context_tokens` at the largest single window you allow, so one session may take most of the pool.
- **Resident QEngine profiles** use `resident_only = true` in the model file. Set `requires.gpus`, `stats_url` and matching `FLASH_MAX_SEQS` and `max_concurrency` from a measured launch. Each capacity check requires the expected sequence count, a positive GPU KV pool and zero host or relinquished expert memory on every card. Missing evidence or offload blocks inference with 503 and reports zero openings. Reducing active clients cannot recover weights already placed in RAM at startup, so when an engine reports ready with offloaded weights (a card lacked free memory at load, for example right after a crash), the broker stops it, waits for its memory to be freed and starts it again through the normal start checks; waiting agents stay queued meanwhile (event `MODEL_WEIGHTS_OFFLOADED`). Only the start lock holder restarts it, and only the container it probed. For an engine adopted after a broker restart it waits until the engine's processes have left the cards. After `offload_restart_max_attempts` (3) such restarts in a row it stops trying, leaves the engine up and reports `model_state = error`; free the cards and run `gpu model unload`, and the next request starts it again. While work waits, the recovery monitor also probes a running engine that nobody is waiting on and adopts it once it is ready (event `BACKEND_RECOVERED`).
- **Exact pool without full residency.** `exact_context_pool = true` gives a QEngine model the same admission, queueing and slot reporting as `resident_only`, without the checks that every weight is in VRAM. Use it for a model that keeps some experts in host RAM. `resident_only` implies it.
- **Images.** `GET /v1/models` reports `input_modalities` for each model so clients can follow the `local` alias without a setting of their own. The value comes from the model file's command (`--vision` for QEngine, `--mmproj` for llama.cpp, `--language-model-only` for vLLM) or from an explicit `vision = true|false`. A request with an image to a text-only model gets HTTP 400 `image_input_not_supported` before anything is loaded.
- **Per-conversation state.** `seat_overhead_tokens` (default 0) is the room one conversation takes in the engine's pool besides its window, such as recurrent state plus page rounding. The broker charges it for every held seat, so one long session gets more room than many short ones and no flat reserve is needed.
- With growth enabled, the larger of each window and its guarantee counts against admission and growth. One-shot requests can use the batch reserve. During `guarantee_pass_seconds` a fitting job may pass a larger job waiting for context. After that, only requests inside the reserve may pass a growing job. Waiting agents recheck placement on admission. The ledger accepts groups up to the lease queue limit and starts each agent separately as space opens. On resident models all items in a batch enter [admission](DESIGN-context-budget.md) individually. An item waiting for a seat appears as `queued`.
- In `GET /v1/status` and the model in `gpu_status`, read `context_grants.additional_agent_slots` for default agents, `additional_compact_agent_slots` for bounded agents at `agent_min_context_tokens`, or `additional_request_slots` for one-shot requests of `minimum_request_tokens` each. These are alternative uses of the same free seats before queue priority. The budgets are `agent_admission_tokens` and `request_admission_tokens`. Each waiting entry gives its own `admission_tokens` and the remaining `shortfall_tokens`. A zero shortfall can still mean a seat or a queue turn is pending. Each real request pays for its rounded input and output window. A larger job may still wait. `seats.cap` describes the engine limit. The reported KV pool already excludes preallocated sequence state.
- **Growing agent windows** (`context_growth = true` on top of `context_ledger` with `agent_runner = "pi"`, off by default): a Pi agent no longer holds its whole `context_length`. It starts at an estimate of its first prompt plus `context_start_extra_tokens` (65536), is guaranteed `agent_guarantee_tokens` (163840) and grows while the pool has room, up to its ceiling: the caller's `context_length`, or `agent_ceiling_tokens` (409600) when it is unset. An operator can opt in to smaller ceilings for short tasks with `agent_min_context_tokens` (defaults to the guarantee, at least twice `context_headroom_tokens` and at most the guarantee). An explicit ceiling below the normal guarantee reduces that agent’s guarantee to its ceiling, rounded to a page and subject to this floor. Keep the default for long or unbounded work. An agent is admitted while the guarantees of all seats fit the pool less `batch_reserve_tokens` (65536); that limit, not a fixed count, sets how many agents run at once (7 on a 1.29M pool, 5 while the owner holds 256K), and the next one waits with `limiting_factor` `context_guarantee`. When less than two `context_headroom_tokens` (32768) remain after a prompt, the window grows by the larger of `context_grow_step_tokens` (65536) and a quarter of the window; growth above the guarantee needs `growth_free_buffer_tokens` (81920) left free afterwards and is refused while the head of the seat queue could be admitted but lacks room. Growth inside the guarantee is always allowed: if the pool is short it frees room as below and the request waits up to `guarantee_wait_seconds` (30) with `limiting_factor` `guarantee_growth`, then gets the 400 and compacts. When a waiting session lacks room, the broker first trims idle agents to their last prompt plus two headrooms (never below the guarantee), then, only if that can cover the shortfall, gives sessions above their guarantee a target: the next request that fits the target minus one headroom shrinks the window to it, and a larger one gets 400 `maximum context length is T tokens`. A session gets at most `reclaim_max_per_run` (3) targets, one per `reclaim_cooldown_seconds` (600). After a compaction the window shrinks back to the prompt plus two headrooms. Responses to the agent carry `X-Context-Window` (and `X-Context-Target`); the broker gives Pi an extension (`src/pi_context_window.js`) that sets the model window from them, a 32K compaction reserve instead of 85 %, and a compaction without a model call when the context must shrink below what a summary request would fit in. Agent windows are kept in the `seat_windows` table and restored for agents adopted after a broker restart. `gpu_status` shows each agent's guarantee, ceiling, target and forced compactions. It also shows running and waiting agents, forced compactions in the last 15 minutes, an expected start time for waiting agents (median of the last 20 agent runs divided by the running agents, times the waiting ones) and a warning when a non-agent session holds more than 35 % of the pool. A holder above its guarantee that has been idle for `seat_strike_idle_seconds` (120) loses the excess at once instead of getting a target; a second 400 for the same target cancels it; a ceiling left at the default (`agent_ceiling_tokens`) is raised to the prompt plus one headroom, up to the largest window, when a prompt is larger; a `context_length` set to anything else is a hard ceiling; an agent that no guarantee could ever fit (pool below the batch reserve plus 2048) fails when its turn comes, before its runner starts, with the reason in its job. OpenCode agents and direct clients keep fixed windows. The model's `max_context_tokens` must be at least the agent ceiling, or ceilings and guarantees are capped at it; `gpu config check` and `gpu_status` warn about a value below the guarantee; it does not stop the broker. If the pool is smaller than the guarantee plus the batch reserve, the guarantee is lowered so one agent still fits. A target set for a head that has gone is cancelled once nobody waits for room. One-shot batch requests use the batch reserve: up to `batch_reserve_tokens` of them do not count against agents' guarantees and always pass an agent that waits for its guarantee. Other sessions (the owner, tool-using clients) count fully and pass such an agent only during the first `guarantee_pass_seconds` (120) of that wait; after that the queue is strict again, so a big session cannot keep the agent out. The values come from a replay of the logged agent runs (`docs/DESIGN-context-budget.md` §15, `tools/context_replay/`). After a Pi upgrade run `tools/pi_growth_check/check.sh` (CPU only, a stub model server): it checks that Pi takes the window from the header and recovers from the 400 with a compaction without a model call. Direct sessions with tools that send no `X-Context-Window` and hold no fixed lease window grow the same way: they start at the prompt plus `context_start_extra_tokens`, are guaranteed `session_guarantee_tokens` (65536) and stop at `session_default_context_tokens`; they read no headers, so when the window cannot grow they get a 400 `context_length_exceeded`, on which OpenCode 2.5 compacts and retries.
- **Conversation seats**: `conversation_seats` defaults to the engine's `max_num_seqs` (for engines that do not report it, the model's `max_concurrency`). A conversation beyond the cap waits in FIFO order. An idle seat is reclaimed after `conversation_idle_seconds` (900 s) when `conversation_idle_busy_seconds` (180 s) has passed; one-shot requests without tools release their seat at once. `conversation_seats` is a broker setting; it does not change the engine's own slot count, so keep it at or below the engine's limit. A local agent takes its seat before its runner starts: after the lease and worktree it waits as `queued` (`waiting_capacity`, progress `waiting for an LLM seat (N ahead, M of C in use)`, lease renewed meanwhile) and launches only once the seat is its own; on 15 Dec, starting first made 15 of 27 agents sit 6-31 min with no first reply while counted as running.
- **Model lifetime**: a model loads on its first request and unloads after `model_idle_unload_seconds` (3600 s) idle or when a reservation or queue job needs its cards. Set `idle_unload_seconds = -1` on a model to disable only its idle timer. Zero still unloads immediately on an idle check. Explicit unload and GPU reservations still work. A broker restart leaves the container running.
- **Restart**: `gpu restart --when-idle [--wait 900]` waits for batches, cloud agents and requests of clients other than local agents (exit 3 on timeout); `--force` restarts immediately. With `agent_runtime = "systemd"` local agents do not hold a restart back:
  - **Running agents** keep running in their own units, including one that has finished and waits for or runs its final test: the next start adopts it and runs the test. Pi retries a request cut by the restart up to 10 times, 2 s apart at first and doubling up to 30 s, about 3.5 minutes in all.
  - **Queued agents** that had not started are kept. On a clean stop they stay `queued`. After a crash, any agent still `queued`, `acquiring` or `starting` that has no live unit goes back to the queue in its original order. Its unused worktree and branch are removed, and it takes a new lease. Members of a `gpu_agents_start` group come back as single agents.
  - **A model change.** A queued agent that asked for the default model or an alias is planned again for the model that now serves it. One that named a model which is gone fails with the reason in its report. A running agent whose model is gone moves to the new default model, with its lease, window and ceiling cut to that model's `max_context_tokens`; it keeps sending its old model name, which its lease still accepts.
  - **What is still cut.** In-flight requests of other clients, cloud agents and batches.
  - **A faster restart.** When local agents are the only load, `sudo systemctl kill --signal=SIGKILL gpu-broker` followed by `sudo systemctl start gpu-broker` is back in about 7 s. The database is in autocommit mode, so nothing is lost; a graceful stop waits about 17 s for open connections.
- **Access**: loopback and Tailscale get everything; `lan_networks` and `lan_hosts` get only `lan_open_paths` (by default healthz, status, models and chat). Anything that starts processes is never open to the LAN. `remote_hosts` lists extra host names accepted by `/mcp`.
- **Limits**: `system_disk_min_free_bytes` (20 GiB), `agent_dirty_worktrees_max` (8) and `agent_dirty_worktrees_max_bytes` (8 GiB; dirty worktrees are kept as unfinished work), `agent_test_concurrency` (2), `max_agent_leases` (64), and a model's `min_available_ram_gb` before a load.
- **Who yields**: `[resources.yield.*]` maps classes (`now`, `normal`, `background`) and requester `llm` to `preempt` or `wait`; see [QUEUE.md](QUEUE.md).
- **Process provenance and staged installs**: `/v1/status` includes the service PID, `code_version` (hash of `src/*.py`) and `config_path`, and `/healthz` includes the PID; `/v1/status` also exposes `model_state`, `admission.draining`, `gpu_reservations` and active holds. The installer stages dependency/Pi changes separately from the live `.venv`/`var/pi`, swaps them only after config checks pass, and restarts only when the unit, staged dependencies or the running process's `code_version`/`config_path` differ. A failed activation restores the previous unit/environment. `gpu doctor` validates the selected config/runner/MCP; `diagnose`-style readiness should be checked against the running status rather than treating `/healthz` as inference success.
- **Status answers from what is already known**: `GET /v1/status` runs no Docker or `nvidia-smi` command itself. Container state, GPU memory, external load and artifact checks are read in the background, once for all callers, and the last result is returned with its age (`observed_age_seconds` on each model, `null` until the first read). Reservations, agents, the queue and active requests are always live. `artifact_check_interval_seconds` (60) sets how often image and mount presence is checked.
- **Abandoned requests**: a `GET /v1/*` whose client has gone is cancelled, and a request waiting for a seat leaves the queue. Docker and `nvidia-smi` calls have a time limit; while one cannot be killed, no further one is started.
- **Background faults**: `/healthz` lists failing background work in `problems`, and `/v1/status` has the error, start time and count in `background_failures`. `database` means the integrity check at startup found damage.
- **Metrics and usage log**: `gpu top`, `gpu stats`, `/v1/metrics`, MCP `gpu_metrics`. Append-only JSON lines under `var/metrics/` (one file per kind and local day; `usage_log = false` disables; `usage_log_dir` moves it; files older than 30 days are deleted). `gpu usage` reads them without calling the broker. The usage log records usage and timing metadata, not prompt text.

## Local coding agents

Agents are disabled by default: `agent_runner = "none"`. Base installation therefore needs no Node.js, Pi, OpenCode or personal settings directory. To enable local agents, install one runner and set `agent_runner` in `config/local/broker.toml`:

- **Pi** (`agent_runner = "pi"`): requires Node.js 22+ and npm when the broker's installer is used; `./install.sh` installs `@earendil-works/pi-coding-agent@1.10.0` into `var/pi` and verifies the exact version. `pi_executable` can point at another Pi 1.10.0 binary; the broker rejects any other version at `gpu config check`, startup and `gpu doctor`.
- **OpenCode** (`agent_runner = "opencode"`): set `opencode_executable`, or have `opencode` on the service `PATH`. The broker checks that the executable runs and reports a version at `gpu config check`, startup and `gpu doctor`. OpenCode runs with an isolated XDG config home that excludes the user's `opencode` directory; provider settings are passed in `OPENCODE_CONFIG_CONTENT`.

The installer and broker refuse to continue with an enabled runner that is missing or whose version cannot be confirmed, before any agent task can start. Cloud agents always use OpenCode, run with the same isolated config home (the user `opencode` directory and Claude project files are not loaded), do not receive local MCP profiles, and require a runnable OpenCode executable when `[cloud_agents] enabled = true`. With `agent_runner = "none"`, agent API calls answer 503 `agent_runner_unavailable`.

Each local agent gets an isolated git worktree under `agent_worktree_root`, a systemd user unit `gpu-agent-<id>`, and a report written last to `agent_report_root/<id>.json` plus `<id>.patch` (the patch path is in `report_path`). `allowed_workspace_roots` limits which repositories may be used (default `~`); `start_agent` resolves the workspace through `git rev-parse --show-toplevel` to the repository root. Worktree-local rules come from the worktree root's `AGENTS.md` and `CLAUDE.md`; the broker's or home folder's rule files are not loaded into Pi. Pi uses a per-agent directory containing only `mcp.json`, `models.json` and `settings.json` (removed when the agent ends) and flags that disable sessions, skills, prompt templates, project approvals and updates. For OpenCode, `agent_external_read_dirs` lists extra directories it may read while edits there stay denied. Compaction reserves `min(context_length // 4, 24576)` tokens and keeps 20000 recent tokens; `agent_report_message_chars` (16000) is the answer tail kept in the report.

### MCP servers for agents

The broker has one explicit source for agent MCP servers: `[agent_mcp.servers]` and `[agent_mcp.profiles]` in the broker config. It never reads `~/.config/opencode/opencode.json` or any other personal agent config. If a profile grants no servers, the agent starts with an empty MCP configuration.

Example (values are examples; put real paths, URLs and environment variables in `config/local/broker.toml` or `config/local/service.env`):

```toml
[agent_mcp.servers.search]
type = "remote"
url = "http://127.0.0.1:3000/mcp"
# Optional allow-list. Only these tools are exposed; deny patterns override allow rules.
# Omit tools to expose all server tools except deny matches.
tools = ["searxng_web_search", "web_url_read"]
deny = ["agent_*"]

[agent_mcp.servers.editor]
type = "local"
command = ["/opt/tools/editor-mcp", "serve"]
environment = { TOKEN = "{env:EDITOR_TOKEN}" }
timeout_seconds = 1800

[agent_mcp.profiles.default]
servers = ["search"]

[agent_mcp.profiles.demo]
workspaces = ["/srv/projects/demo"]
servers = ["search", "editor"]
```

- A server is either remote (`url`, optional `headers`) or local (`command`, optional `environment`, `cwd`). `enabled = false` hides a server. `timeout_seconds` overrides `agent_mcp_timeout_seconds` (1800) for Pi; `{env:NAME}` in headers or environment is passed through as the runner's environment reference. `tools` is an optional allow-list and `deny` an optional list of deny patterns. If `tools` is set (even to an empty list), only those tools are exposed to agents; `deny` wins over overlapping allow patterns. With no `tools` list, all tools are exposed except those matched by `deny`. Pi enforces this through `toolExposure`; OpenCode receives per-server permission allow/deny patterns. For Pi, every `deny` pattern is also passed as `--exclude-tools mcp__<server>__<pattern>`, which removes the tool from the run; `toolExposure: hidden` alone did not stop calls on 15 Dec. A tool that another tool can call by name (MifBlender `mif_call` to `bl_run_python`) must be refused by its own server.
- A profile is selected by the agent's verified git repository root, compared case-sensitively after resolving paths against the absolute `workspaces` entries. The exact repository root gets that profile; a workspace inside an unrelated repository does not inherit it. A profile without `workspaces` is the single default for all other repositories. With no matching profile and no default, the agent gets no MCP servers. Overlapping workspace entries and more than one default profile are configuration errors.
- `gpu config check`, startup and `gpu doctor` validate runner, profile references, URLs and that local server executables exist and are executable. Old keys `agent_mcp_exclude`, `agent_tool_mcp`, `agent_web_mcp`, `agent_web_tools`, `agent_web_deny` and `agent_web_fallback_*` are rejected with a migration message pointing here.

`mcp_instructions_extra` (optional string in `config/local/broker.toml`) appends deployment-specific notes to the MCP `instructions`; the portable defaults stay independent of any model or project.

### Guidance

`gpu docs [levels|forms|acceptance]` and the MCP guidance resources read `guidance_path` when set (relative to the broker folder, or absolute), otherwise `config/guidance.toml`. A deployment can point at its own file without copying the shipped task levels and forms.

## Permissions and LAN

`lan_networks` and `lan_hosts` are matched by source address/host; `remote_hosts` extends the accepted Host headers for `/mcp`. Keep the default loopback/Tailscale-only exposure unless the LAN needs the read-only endpoints in `lan_open_paths`.
