# GPU job queue and reservations

All GPU work other than requests to the broker's LLM goes through the queue: training, evaluation, video, images, 3D, own model servers. A job is a shell command; the broker runs it when its cards are free, so the cards do not sit idle while the submitter is busy elsewhere.

## Commands

```bash
gpuq submit --class normal --gpus 1 --max 2h --note "what to do with the result" -- ./run.sh
gpuq wait <id>           # run in the background; exit 0 ok, 1 failed, 2 limit, 3 cancelled, 4 still running, 5 broker error
gpuq status              # cards, running jobs, why each queued job waits
gpuq ls [--all] | show <id> | log <id> [-f] | cancel <id> | set <id> --class C
gpuq done                # release cards held for this session
```

- All options go before `--`. A compound command (`&&`, pipe, redirect) or one using `$GPUQ_*`: one single-quoted string.
- `--max` is a hard limit per attempt (default 1 h; bare number = seconds). Always set it.
- `--wait` on submit waits in the same call (id on the first line).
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

Within a class: the project with fewer card-hours in the last 24 h first, then the earlier job; `--priority -100..100` reorders. `--after <id>` waits for that job's success (its failure cancels this one). Backfill: a single-card job may take a free card while a two-card job waits only if its `--max` ends first.

## A background job must

- save a checkpoint at least every 10 min to `$GPUQ_CHECKPOINT_DIR` (same folder for all attempts);
- handle SIGTERM within `$GPUQ_GRACE_SECONDS` (default 60): the whole process group gets SIGTERM, then the unit is killed;
- exit 0 at once on start when the checkpoint says the work is done;
- stop Docker containers it started itself (`trap 'docker stop …' TERM`): they are outside its cgroup.

`--preemptible yes|no` (default yes for `background`). After SIGTERM exit 143 is normal; a preempted job is requeued with `GPUQ_ATTEMPT` + 1. A job ending at `--max` is `timed_out` whatever its exit code.

## Start conditions

- the card is not reserved and not used by another job;
- no foreign process above `foreign_memory_mb` (1500) on it and all foreign ones below `foreign_total_memory_mb` (6000);
- the LLM has no requests, leases, agents or batches on those cards (it is unloaded first).

## Job environment and files

`CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `GPUQ_JOB_ID`, `GPUQ_JOB_NAME`, `GPUQ_PROJECT`, `GPUQ_CLASS`, `GPUQ_GPUS`, `GPUQ_DIR`, `GPUQ_ATTEMPT`, `GPUQ_CHECKPOINT_DIR`, `GPUQ_RESULT_FILE`, `GPUQ_DEADLINE`, `GPUQ_GRACE_SECONDS`, `GPUQ_PREEMPTIBLE`.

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

`[gpu_queue]`: `foreign_memory_mb` 1500, `foreign_total_memory_mb` 6000, `normal_llm_idle_seconds` 60, `background_llm_idle_seconds` 600, `background_after_llm_demand_seconds` 900, `default_max_runtime_seconds` 3600, `max_runtime_seconds` 604800, `default_grace_seconds` 60, `default_hold_seconds` 180, `reservation_ttl_seconds` 900, `card_preference` (order to try single-card jobs), `default_wake` `none`, `state_dir`.

`[gpu_sharing]`: `margin_mb` 1536, `max_util_percent` 15, `light_vram_mb` 2560, `util_samples` 5, `util_interval_seconds` 0.4, `over_tolerance_mb` 512, `near_full_mb` 1024, `use_measured_peak`, `profiles`.

HTTP: `/v1/queue`, `/v1/queue/jobs`, `/v1/queue/jobs/<id>?wait_seconds=`, `/v1/queue/jobs/<id>/cancel`, `/v1/queue/holds/release`, `/v1/queue/events`, `/v1/gpu-reservations`.

## Planned: queue v2 (design, not implemented)

Problems measured on 212 jobs over 11 days: background jobs almost never run (2 submitted, the LLM is rarely silent for 10 min); normal jobs of agents waited up to 5 h; fair sharing does not work for agents (each agent has its own `project`, so its usage starts at zero and it always goes first); a job that reaches `--max` loses its work; a background job is preempted by every LLM request and restarts from its checkpoint again and again.

### Principles

- A job has a submitted class (kept as stored, for history) and an effective class computed once per tick. Every place that reads `job["class"]` (ordering, `llm_gate`, `plan_preemption`, `share_kwargs`, holds, the `blocked_by_urgent`/`top` checks in `dispatch`) reads the effective class. Each change of it is a `promoted` event.
- Escalation changes behaviour, not only order: a promoted background job gets the LLM idle time, preemption rights and reservation class of its new class.
- Escalation is capped. Default cap `normal`; `now` only if the job asks for it with `--escalate-to now` or the config allows it, because `now` drains the LLM and agents wait up to 15 min and then get 409.
- Among promoted jobs the earliest deadline goes first. A promoted job never preempts a job with an earlier deadline.

### Deadline, aging, windows

- `--deadline <duration|time>` (counted from the moment the job could start, not from submit, so `--after` waiting does not eat it). Escalation starts at `deadline - expected_runtime - slack`; `expected_runtime` comes from history per script key (like `vram_peaks`), else `--max`. Backfill still uses `--max`.
- Aging without a deadline: a job waiting longer than `age_after_seconds` rises one step per `age_step_seconds` up to the cap. A dependent job does not age while it waits for its parent.
- `--window HH:MM-HH:MM`: inside the window a background job needs only `window_llm_idle_seconds` (short) of LLM silence instead of 600 s; outside it behaves as today.
- At submit the broker estimates the start and finish; if the deadline is unreachable it says so at once (`gpuq submit --dry-run` only prints the estimate).

### Fairness

- Usage is charged to the owner (the project that started the agent), not to the agent's own project.
- Usage decays continuously with a half-life (`usage_half_life_seconds`, default 24 h) instead of a hard 24 h window.
- When a job starts, its owner gets a temporary usage penalty so a burst of submissions does not take every start in a row.
- Order inside a class is a weighted sum: `w_age*age + w_fair*(1 - share) + w_size*size + w_manual*priority`, weights in `[gpu_queue.weights]`.

### Preemption

- `min_run_seconds` (default 600): a job cannot be preempted earlier. After the grace signal it still has `grace_seconds`.
- `max_preemptions` per job (default 3): after that the job becomes non-preemptible or is promoted one class.
- The victim is the job that loses least: work since its last checkpoint (the job touches `$GPUQ_CHECKPOINT_DIR/.saved`); then lowest class; then latest start.
- Rate limits, both ways: at most `max_llm_unloads_per_hour` unloads of the LLM for queue jobs, and at most `max_preemptions_per_hour` preemptions of background jobs. A cold start of the LLM takes minutes, so switching too often wastes both sides.

### Jobs that survive `--max` and gaps

- `--signal-before 300`: SIGTERM (or `SIGUSR1` with `--signal usr1`) that many seconds before `--max`; the job saves a checkpoint and exits 0 or 143; the broker requeues it with `GPUQ_ATTEMPT` + 1 until `--total-budget` is used up. Reaching `--max` without the signal stays `timed_out`.
- `--min-chunk 20m` (job with checkpoints): it may start in a gap shorter than `--max` if the gap is at least the chunk; it stops at the gap end like a preemption.
- `--retries N` for failures (exit not 0, not 143) at most N times, with backoff.

### Configuration

- Class profiles as data in the config (`[gpu_queue.profiles.<name>]`: base class, `llm_idle_seconds`, preemptible, escalation steps, window, cap); custom profiles such as `nightly` or `deadline-soft`; `gpuq submit --profile <name>`.
- Live: `gpuq policy show|set`, `PATCH /v1/queue/policy`, reload through `reload_rules`; no broker restart.
- `gpuq set <id> --deadline|--class|--window|--priority` extends `change()`.
- Notifications through ntfy: a job will miss its deadline; a job waits longer than N hours.

### Throughput

- Batching: when the LLM is already unloaded for a queue job, run all runnable jobs of the same class back to back before loading it again (today only a session's own hold does this).
- A foreign reservation with a known end gives the waiting job an ETA and removes the retry every few seconds (154 refused starts of one job came from that).
- Possible later, outside the queue: run the LLM on one card while a single-card job uses the other, if the model fits one card with enough context.

### Acceptance

- Existing `tests/test_gpu_queue.py` stay green.
- New tests: starvation (background with a deadline starts), escalation cap, no preemption cycles, `min_run_seconds`, `max_preemptions`, decay and start penalty, owner usage for agents, window, signal-before requeue, dry-run estimate.
- Simulator: replay the 212 recorded jobs through the old and the new rules with the pure functions of `resources.py` and report waits and starvation before the new rules are switched on.

### Order of work

1. Owner usage and decay, effective class with deadline, aging and cap, `min_run_seconds`, `max_preemptions`, simulator.
2. `--signal-before` requeue, `--min-chunk`, victim by lost work, window, LLM unload rate limit.
3. Weights and profiles through the API, `--dry-run` and ETA, ntfy warnings, `--retries`, batching.

Sources used for the design: Slurm (`PreemptExemptTime`, `GraceTime`, multifactor priority, `--signal`, `--time-min`), Kueue admission fair sharing and its start penalty, Valve and ConServe (bounded preemption latency and rate, safe preemption points), Morpheus/Rayon (deadline admission control).
