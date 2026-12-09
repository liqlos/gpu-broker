# GPU job queue and reservations

All GPU work other than requests to the broker's LLM goes through the queue: training, evaluation, video, images, 3D, own model servers. A job is a shell command; the broker runs it when its cards are free, so the cards do not sit idle while the submitter is busy elsewhere.

## Commands

```bash
gpuq submit --class normal --gpus 1 --max 2h --note "what to do with the result" -- ./run.sh
gpuq wait <id>           # run in the background; exit 0 ok, 1 failed, 2 limit, 3 cancelled, 4 still running, 5 broker error
gpuq status              # cards, running jobs, why each queued job waits
gpuq ls [--all] | show <id> | log <id> [-f] | cancel <id> | set <id> --class C --deadline D --escalate-to C
gpuq done                # release cards held for this session
```

- All options go before `--`. A compound command (`&&`, pipe, redirect) or one using `$GPUQ_*`: one single-quoted string.
- `--max` is a hard limit per attempt (default 1 h; bare number = seconds). Always set it.
- `--wait` on submit waits in the same call (id on the first line).
- `--deadline <duration|HH:MM|ISO time>` says when the result is needed: `24h` counts from submission, `18:30` is the next such time, an ISO time is local unless it has an offset. The broker stores the absolute time and rejects one in the past. `--escalate-to now|normal|background` sets the highest class the deadline or aging may raise the job to (not lower than `--class`). `gpuq set <id> --deadline none` clears it.
- `--window HH:MM-HH:MM` (also `gpuq set <id> --window …`, `none` clears): local time of the machine, may wrap midnight (`22:00-06:00`), stored as `HH:MM-HH:MM`. Inside the window a `background` job needs only `window_llm_idle_seconds` (60) of LLM silence instead of `background_llm_idle_seconds`, and the wait after an LLM request that a queue job blocked (`background_after_llm_demand_seconds`) does not apply; outside it the job behaves as before. Only the effective class `background` uses the window; a job without a window is unchanged.
- `--signal-before <duration>` (with `--signal term|usr1`, default `term`, and `--total-budget <duration>`): that long before `--max` of an attempt the broker sends the job's process group SIGTERM (SIGUSR1 with `--signal usr1`), once per attempt. The job saves a checkpoint and exits. If it then exits 0 or 143 (138 after SIGUSR1: the job's shell dies of the signal), the job is requeued (`requeued_before_limit` event, `GPUQ_ATTEMPT` + 1) while the sum of its run seconds over all attempts is below the budget; once the budget is used up it ends `timed_out`. The default budget is 3 x `--max`, never above `max_runtime_seconds` (an explicit budget must lie between `--max` and that cap). A job that reaches `--max` without having received the signal, or that the systemd limit stopped, stays `timed_out`; any other exit code is a failure. Needs `--signal-before` shorter than `--max`; `--signal` and `--total-budget` are refused without it. A job that finishes its work by itself after the signal is requeued too and must exit 0 at once on its next start. `gpuq show` and the API list `signal_before_seconds`, `signal_name`, `total_budget_seconds` and `used_seconds` (run seconds over finished attempts).
- `--min-chunk <duration>` (needs `--signal-before`, at most `--max`, longer than `--signal-before`): the job may start in a gap shorter than `--max` if the gap is at least the chunk. A gap is the time until a waiting higher job could get its cards (the backfill shadow time). The attempt limit (the hard limit passed to the runner, `GPUQ_DEADLINE`) is then the length of the gap, never more than `--max`; the signal comes `--signal-before` before that limit, so the job stops at the gap end like a preemption and is requeued. Without a waiting job the limit is `--max`. `gpuq show` and the API list `class` (as submitted), `effective_class`, `due_by`, `escalate_to` and `preemptions`.
- Only `PATH`, `VIRTUAL_ENV`, `PYTHONPATH`, `HF_HOME`, `HF_HUB_CACHE`, `TRANSFORMERS_CACHE`, `TORCH_HOME`, `CONDA_PREFIX`, `LD_LIBRARY_PATH` pass through; others with `--env NAME=VALUE`.
- The job folder must be inside `allowed_workspace_roots`. Exit 5 = broker unreachable: do not take the cards outside the queue.
- Tools that reserve cards themselves (`gpu_reserve`) are not wrapped in the queue: inside a job their reservation would collide with the job's. Projects list such commands in their `AGENTS.md`.
- Resending after a dropped connection does not duplicate; a manual repeat does unless `--key` is set.

## Classes

| Class | Use when | Behaviour |
|---|---|---|
| `now` | the user said it is urgent | first; preempts preemptible jobs; not preempted by LLM requests |
| `normal` (default) | the user waits for the result | starts when cards are free and the LLM idle (unloads an LLM silent for 60 s); preempts `background` |
| `background` | optional idea | starts after 10 min of LLM silence (15 min after an LLM request it blocked); preempted by any LLM request, `normal` or `now`, then requeued |

Within a class: jobs that are due by their deadline first (earliest deadline first); then `--priority -100..100`; then the owner with less recent usage; then the earlier job. `--after <id>` waits for that job's success (its failure cancels this one). Backfill: a single-card job may take a free card while a two-card job waits only if its `--max` ends first.

Fair sharing charges an owner, not the raw project. For a job whose project starts with `agent-` the owner is the repository of the session that started the agent (the folder before `/.claude/worktrees/`, else the session folder when it differs from the job folder, else the raw project). Usage is card-seconds decayed continuously with a half-life of `usage_half_life_seconds` (24 h), and each start adds `start_penalty_gpu_seconds` (600) to its owner, decaying the same way, so one burst of submissions does not take every start in a row. The penalty is kept in memory and is zero after a broker restart.

Effective class. A job keeps the class it was submitted with; every scheduling decision (order, LLM idle wait, preemption rights and victim class, reservation class, holds) uses its effective class, recomputed each tick, and each change of a queued job's effective class writes a `promoted` event. A job with a deadline is raised one class step immediately when `now >= deadline - max - slack_seconds` (15 min) and one more step per `age_step_seconds` (1 h) after that. Without a deadline a job that has waited longer than `age_after_seconds` rises one step, then one more per `age_step_seconds`; `age_after_seconds` is 0, so aging is off. The cap is the job's `--escalate-to`, else `escalation_cap` (`normal`); `now` is reached only through the cap, and the cap never lowers the submitted class. A job with `--after` neither ages nor escalates until its parent has succeeded; from then on waiting and the escalation start (never earlier than that moment) count from the parent's end. A running job keeps the class it started with. A promoted job never preempts a running job with an earlier deadline.

Victim choice. Among the running jobs a queue job or `now` reservation may preempt, the victim is the one of the lowest class, then the one that loses least work (now minus the later of the last `$GPUQ_CHECKPOINT_MARK` modification and the start of the attempt), then the one that started last.

Rate limits. `max_llm_unloads_per_hour` (0 = unlimited) limits how often the queue unloads an LLM to start a job (each such start writes an `llm_unloaded_for_job` event); at the limit jobs of effective class below `now` that need an unload wait with `waits: LLM unload limit reached (N per hour)`, jobs that need none and `now` jobs start as usual. `max_preemptions_per_hour` (0 = unlimited) limits preemptions of background jobs by queue jobs (event `queue_preemption`); at the limit a background job is not chosen as a victim by a `normal` job, and `now` requesters ignore the limit. Both counters are rebuilt from `queue_events` when the broker starts.

Preemption limits. A job that has run less than `min_run_seconds` (600) is not chosen as a victim by a queue job or `now` reservation (`now_ignores_min_run` lifts that for class `now`); an LLM request still preempts immediately. Each preemption adds to `preemptions`; at `max_preemptions` (3) the job becomes non-preemptible and a `preemption_limit` event is written.

## A background job must

- save a checkpoint at least every 10 min to `$GPUQ_CHECKPOINT_DIR` (same folder for all attempts);
- handle SIGTERM within `$GPUQ_GRACE_SECONDS` (default 60): the whole process group gets SIGTERM, then the unit is killed;
- exit 0 at once on start when the checkpoint says the work is done;
- stop Docker containers it started itself (`trap 'docker stop …' TERM`): they are outside its cgroup.

- touch `$GPUQ_CHECKPOINT_MARK` (`$GPUQ_CHECKPOINT_DIR/.saved`) after each checkpoint: the broker reads its modification time to estimate the work a preemption would lose (optional; without it the loss counts from the start of the attempt);
- with `--signal-before`: on the signal (SIGTERM, or SIGUSR1 with `--signal usr1`, which reaches the whole process group) save a checkpoint and exit 0 or 143 within the time left, `--signal-before` minus the work needed; at `--max` the unit is killed and the job is `timed_out`. Docker containers it started itself must be stopped by the job as for SIGTERM.

`--preemptible yes|no` (default yes for `background`). After SIGTERM exit 143 is normal; a preempted job is requeued with `GPUQ_ATTEMPT` + 1. A job ending at `--max` is `timed_out` whatever its exit code.

## Start conditions

- the card is not reserved and not used by another job;
- no foreign process above `foreign_memory_mb` (1500) on it and all foreign ones below `foreign_total_memory_mb` (6000);
- the LLM has no requests, leases, agents or batches on those cards (it is unloaded first).

## Job environment and files

`CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `GPUQ_JOB_ID`, `GPUQ_JOB_NAME`, `GPUQ_PROJECT`, `GPUQ_CLASS`, `GPUQ_GPUS`, `GPUQ_DIR`, `GPUQ_ATTEMPT`, `GPUQ_CHECKPOINT_DIR`, `GPUQ_CHECKPOINT_MARK`, `GPUQ_RESULT_FILE`, `GPUQ_DEADLINE`, `GPUQ_GRACE_SECONDS`, `GPUQ_PREEMPTIBLE`.

Runs in the systemd user unit `gpuq-<id>-<attempt>.service` via `bash -l`; survives broker restarts. Files in `var/queue/<id>/` (log, checkpoint, result.md) are never deleted automatically: remove large ones yourself.

After a job ends, the session keeps its cards for `--hold` (180 s) so the next run starts at once; released early by `gpuq done`, an LLM request, a waiting job of equal or higher class from another session, or a reservation request.

## Sharing a card

Exclusive by default. A second tenant enters only if every tenant and the newcomer declared memory and agreed:

- job: `gpuq submit --vram 3G --shareable …` (`--vram` is per card and required with `--shareable`);
- known tools without flags get a measured profile from `[gpu_sharing.profiles]` by script path;
- reservation: `"shareable": true, "vram_mb": N`.

Admission: declared or measured use (whichever is larger) of current tenants + the claim + `margin_mb` (1536) ≤ card memory, and the card's average utilisation ≤ `max_util_percent` (15). A light tenant (≤ `light_vram_mb`, 2560) may enter a busy card if memory fits. Refusal: 409 `gpu_admission_busy` with a `share` explanation.

Overrun: a job exceeding its claim by `over_tolerance_mb` (512) loses sharing (`vram_over_declared` event); with a neighbour and less than `near_full_mb` (1024) free it is preempted. Reservations are never killed, only counted by actual use.

## Reservations (`gpu_reserve`)

For tools that manage the cards themselves. `reservation_class`:

- `normal` (default): held while renewed; others get 409 `gpu_admission_busy`.
- `now`: waits up to `now_reservation_wait_seconds` (120) for LLM work to drain; preempts preemptible queue jobs.
- `background`: yields. When something more important asks, the holder gets `release_by` = now + `background_reservation_grace_seconds` (120); renewals return 409 `reservation_preempted`; the holder must stop and `gpu_release` before the deadline; after it the broker takes the cards (it does not kill the process, so ignoring this leaves memory occupied). Renew at least every `grace / 2` s.

## Settings

`[gpu_queue]` queue v2: `usage_half_life_seconds` 86400, `start_penalty_gpu_seconds` 600, `slack_seconds` 900, `age_after_seconds` 0 (aging off), `age_step_seconds` 3600, `escalation_cap` `normal`, `min_run_seconds` 600, `now_ignores_min_run` false, `max_preemptions` 3 (0 = unlimited).

`[gpu_queue]` queue v2 stage 2: `window_llm_idle_seconds` 60, `max_llm_unloads_per_hour` 0 (unlimited), `max_preemptions_per_hour` 0 (unlimited). The cap `max_runtime_seconds` also limits `--total-budget`.

`[gpu_queue]`: `foreign_memory_mb` 1500, `foreign_total_memory_mb` 6000, `normal_llm_idle_seconds` 60, `background_llm_idle_seconds` 600, `background_after_llm_demand_seconds` 900, `default_max_runtime_seconds` 3600, `max_runtime_seconds` 604800, `default_grace_seconds` 60, `default_hold_seconds` 180, `reservation_ttl_seconds` 900, `card_preference` (order to try single-card jobs), `default_wake` `none`, `state_dir`.

`[gpu_sharing]`: `margin_mb` 1536, `max_util_percent` 15, `light_vram_mb` 2560, `util_samples` 5, `util_interval_seconds` 0.4, `over_tolerance_mb` 512, `near_full_mb` 1024, `use_measured_peak`, `profiles`.

Simulator: `python tools/queue_sim.py var/queue/queue.sqlite3 [--age-after S --age-step S --cap C --half-life S --penalty S]` replays recorded jobs on 2 cards under the old and the new ordering and prints waits per class (no preemption, no LLM gating, recorded run times).

HTTP (submit and change accept `deadline` and `escalate_to`; MCP `gpu_queue_submit`/`gpu_queue_update` too): `/v1/queue`, `/v1/queue/jobs`, `/v1/queue/jobs/<id>?wait_seconds=`, `/v1/queue/jobs/<id>/cancel`, `/v1/queue/holds/release`, `/v1/queue/events`, `/v1/gpu-reservations`.

## Planned: queue v2 (stages 1 and 2 are implemented, see Commands, Classes, Settings and "A background job must"; stage 3 is not)

Problems measured on 212 jobs over 11 days: background jobs almost never run (2 submitted, the LLM is rarely silent for 10 min); normal jobs of agents waited up to 5 h; fair sharing does not work for agents (each agent has its own `project`, so its usage starts at zero and it always goes first); a job that reaches `--max` loses its work; a background job is preempted by every LLM request and restarts from its checkpoint again and again.

### Principles

- Done in stage 1: effective class, `promoted` events, the escalation cap and deadline order (see Classes).

### Deadline, aging, windows

- Stage 1 has `--deadline` and aging with `expected_runtime` = `--max`. Still planned: `expected_runtime` from history per script key (like `vram_peaks`); a relative deadline of an `--after` job counted from the parent's end (now the absolute time is fixed at submit and only the escalation start waits for the parent).
- At submit the broker estimates the start and finish; if the deadline is unreachable it says so at once (`gpuq submit --dry-run` only prints the estimate).

### Fairness

- Owner usage, decay and the start penalty are done in stage 1.
- Order inside a class is a weighted sum: `w_age*age + w_fair*(1 - share) + w_size*size + w_manual*priority`, weights in `[gpu_queue.weights]`.

### Preemption

- Stage 1 has `min_run_seconds` (queue and reservation preemption only; LLM requests are not limited yet) and `max_preemptions` (the job becomes non-preemptible). Still planned: promoting the job one class at the limit.
- Done in stage 2: victim by lost work and the two hourly rate limits (see Classes). The rate limits do not yet cover preemptions by LLM requests or `now` reservations.

### Jobs that survive `--max` and gaps

- Done in stage 2: `--signal-before`, `--total-budget`, `--signal`, `--min-chunk` (see Commands).
- `--retries N` for failures (exit not 0, not 143) at most N times, with backoff.

### Configuration

- Class profiles as data in the config (`[gpu_queue.profiles.<name>]`: base class, `llm_idle_seconds`, preemptible, escalation steps, window, cap); custom profiles such as `nightly` or `deadline-soft`; `gpuq submit --profile <name>`.
- Live: `gpuq policy show|set`, `PATCH /v1/queue/policy`, reload through `reload_rules`; no broker restart.
- Notifications through ntfy: a job will miss its deadline; a job waits longer than N hours.

### Throughput

- Batching: when the LLM is already unloaded for a queue job, run all runnable jobs of the same class back to back before loading it again (today only a session's own hold does this).
- A foreign reservation with a known end gives the waiting job an ETA and removes the retry every few seconds (154 refused starts of one job came from that).
- Possible later, outside the queue: run the LLM on one card while a single-card job uses the other, if the model fits one card with enough context.

### Acceptance

- Existing `tests/test_gpu_queue.py` stay green.
- New tests: starvation (background with a deadline starts), escalation cap, no preemption cycles, `min_run_seconds`, `max_preemptions`, decay and start penalty, owner usage for agents, window, signal-before requeue (all done except starvation without a deadline and the dry-run estimate).
- Simulator: done (`tools/queue_sim.py`).

### Order of work

1. Done: owner usage and decay, effective class with deadline, aging and cap, `min_run_seconds`, `max_preemptions`, simulator.
2. Done: `--signal-before` requeue, `--min-chunk`, victim by lost work, window, LLM unload and preemption rate limits.
3. Weights and profiles through the API, `--dry-run` and ETA, ntfy warnings, `--retries`, batching.

Sources used for the design: Slurm (`PreemptExemptTime`, `GraceTime`, multifactor priority, `--signal`, `--time-min`), Kueue admission fair sharing and its start penalty, Valve and ConServe (bounded preemption latency and rate, safe preemption points), Morpheus/Rayon (deadline admission control).
