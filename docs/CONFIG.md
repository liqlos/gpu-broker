# Configuration and behaviour

## Files

| Path | Holds |
|---|---|
| `config/broker.toml` | generic defaults: port, access, paths, agent limits, `[resources.yield.*]`, `[gpu_sharing]`, `[gpu_queue]` |
| `config/engines/<backend>.toml` | settings shared by an engine's models (image, port, ulimits, env) |
| `config/guidance.toml` | task levels, task forms and acceptance rules for local agents (`gpu docs`) |
| `config/local/` | this machine, ignored by git; same layout, wins over the defaults |
| `config/local/broker.toml` | merged key by key over `broker.toml` (tables merge, values and lists replace) |
| `config/local/models/<name>.toml` | model files ([ENGINES.md](ENGINES.md)); `enabled = false` hides one |
| `config/local/engines/*.toml` | add or replace engine files of the same name |
| `config/local/aliases.toml` | `local = "<model>"`; written by `gpu model use` |
| `config/local/service.env` | extra environment for the service, e.g. `PATH` |

Typical local keys: `allowed_workspace_roots` (default `~`), `lan_networks`, `lan_hosts`, `remote_hosts` (extra host names accepted by `/mcp`, e.g. a Tailscale name), `opencode_executable`, `[cloud_agents]`, `[gpu_sharing.profiles]`, `[gpu_queue] card_preference`.

## Commands

- `gpu config check`: validate without starting; the broker refuses to start on any problem and lists them all.
- `gpu config show`: the merged result.
- `gpu config reload`: apply live; on error the old config stays. Needs a restart: `host`, `port`, `state_dir`, `broker_db_path`, `agent_unit_root`, `lan_hosts`, `gpu_queue`, `gpu_indices`. A new model `command` applies on the next load.
- `gpu model pin <model>`: prints `image = "repo@sha256:…"` to pin an image.

## Paths

Relative paths resolve from the broker folder. `state_dir` (default `var`), `models_root` (default `../models`, weights at `<models_root>/<org>/<repo>`). Overrides: `broker_db_path`, `agent_worktree_root`, `agent_unit_root`, `agent_report_root`, `agent_config_home`, `[gpu_queue] state_dir`.

```
var/broker.sqlite3     database; a copy per start in var/backups/ (7 kept)
var/queue/<id>/        queue job: log, checkpoint/, result.md
var/agents/            units/, reports/<id>.json and .patch, worktrees/, config-home/
```

## Behaviour

- **GPUs**: found automatically (`gpu_indices = "auto"` or a list). A model's `[requires]` is checked before loading; `gpu machine` shows the fit.
- **Context**: one shared pool per loaded model, measured at start; 95 % is handed out (`kv_pool_reserve_fraction` 0.05). Agent window default = the measured pool's grantable part / `max_concurrency` once the model has been measured (before that `max_context_tokens / max_concurrency`; `agent_default_context_tokens` overrides), cap `max_context_tokens` (qengine prod: 996147 / 5 = 199229, OpenCode agents compact at 174653). With the KV pool in host RAM the pool is sized at engine start from free memory, so the window follows it. A request runs while running requests fit the pool and a seat is free; else it waits up to 15 min, then 409. Idle agents hold nothing. Conversation seats (`conversation_seats` = 5, the qengine `FLASH_MAX_SEQS`): a 6th conversation waits in a FIFO queue, an idle seat is reclaimed after 900 s, one-shot requests without tools release their seat at once; the broker sends `POST /v1/qe/session/finish` for finished sessions so the engine evicts them first. With the engine at plain LRU and `FLASH_EVICT_MIN_IDLE_S` 900, a full engine answers 503 `engine_busy_protected` and the broker requeues.
- **Model lifetime**: loaded on first request; unloaded after `model_idle_unload_seconds` (3600) idle or when a reservation or queue job needs its cards. A broker restart keeps the container.
- **Restart**: `gpu restart --when-idle [--wait 900]` waits for agents, requests and batches (exit 3 on timeout); `--force` now. Local agents run in their own units and survive; in-flight requests (clients retry), cloud agents and batches are cut.
- **Access**: loopback and Tailscale get everything; `lan_networks`/`lan_hosts` get only `lan_open_paths` (chat, models, status, healthz). Anything that starts processes is never open to the LAN.
- **Agents**: OpenCode in a git worktree under `allowed_workspace_roots`, unit `gpu-agent-<id>`, own settings in `var/agents/config-home` (the user's `~/.config/opencode` is not visible), reads the project's `AGENTS.md`. Optional web tools from the MCP server named in `agent_web_mcp` (default `searxng`, tools `agent_web_tools`). On any outcome: `var/agents/reports/<id>.json` (written last) and `<id>.patch`; path in `report_path`. The report keeps the last `agent_report_message_chars` (16000) characters of the agent's text. Compaction starts with `compaction.buffer` free: 24k tokens (a quarter of the window when that is smaller), room for the summary and its reasoning; a larger buffer took 47.5k of an earlier 124.5k window and made long agents compact 20-34 times, each time dropping the images they had read. When the summary needs more than the room left, the broker lowers its `max_tokens` to that room; OpenCode 2.4.4 reads the old key `reserved` as the same buffer. A model whose `command` has `--vision 1` is declared to OpenCode as taking images; `agent_external_read_dirs` lists folders outside the worktree an agent may reach (rendered frames, a project's main checkout); the edit tool is denied there, so the agent's changes stay in its worktree and its patch (shell commands are not confined).
- **Limits**: `system_disk_min_free_bytes` (20 GiB), `agent_dirty_worktrees_max` (8) and `_bytes` (8 GiB; dirty worktrees are kept as unfinished work), `agent_test_concurrency` (2), `min_available_ram_gb` before a model load.
- **Who yields**: `[resources.yield.*]`, classes `now`, `normal`, `background` and requester `llm` ([QUEUE.md](QUEUE.md)).
- **Metrics**: every 5 s (seats, speed, requests, agents, cache losses): `gpu top`, `gpu stats`, `/v1/metrics`, MCP `gpu_metrics`.
- **Usage log** (for tuning, append-only JSON lines in `var/metrics/`, one file per kind and local day: `requests-YYYY-MM-DD.jsonl`, `seats-...`, `engine-...`; written by a background thread, never on the request path; a write failure is logged once; no prompt text, sessions are a 12-char sha1 of the session key). Files older than today are gzipped, files older than 30 days are deleted, and the oldest are deleted when the total passes 200 MB. Config: `usage_log = false` turns it off, `usage_log_dir` moves it, `usage_snapshot_seconds` (default 60). Summary: `gpu usage [--day D | --from D --to D | --days N] [--json]` (reads the files, no broker call).
  - `requests`: `ts model client` (agent lease, direct `/v1/chat/completions`, batch) `session lease_id api stream prompt_tokens cached_tokens completion_tokens reasoning_tokens` (usage block of the engine reply; prompt tokens fall back to the broker's own count, the others are null when the engine does not report them) `max_tokens_requested max_tokens_granted window queue_wait_s` (time waiting in the broker for seat/KV room) `engine_503_retries ttft_s` (engine send to first body chunk, streams only) `total_s decode_tps` (completion tokens over first chunk to end; non-stream: over send to end) `finish_reason` (stop, tool_calls, length, error, cancelled, client_gone, unknown) `status error_code`.
  - `seats`: `ts event` (acquired, released, reclaimed after the idle limit, finish_sent to the engine) `session model held_s idle_s queue_len seats_in_use`.
  - `engine`: every 60 s while the model is `ready`: `ts model kv_pool_tokens` (from `/v1/models`), `stats` (numeric counters of `/api/stats` whose names match lookup, evict, archive, pool, slots, drafts, cache, requests and similar), `returns_kinds returns_samples mem_available`. `/api/stats` is on the engine's separate metrics port (9393 in the container), which the broker does not publish; set `stats_url = "http://127.0.0.1:PORT/api/stats"` in the model file (and publish the port) to fill `stats`, otherwise only `kv_pool_tokens` is recorded.
