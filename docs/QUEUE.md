# GPU job queue and reservations

All GPU work other than requests to the broker's LLM goes through the queue: training, evaluation, video, images, 3D, own model servers. A job is a shell command; the broker runs it when its cards are free, so the cards do not sit idle while the submitter is busy elsewhere.

## In practice

Submit the job with a class and `--max`; add `--priority` if it matters more than its neighbours. Nothing else has to be set: the queue orders, starts, preempts and requeues by itself. Optional, when it helps:

- `--deadline 24h`: the result is needed by then; the job is raised one class (up to `normal`) when it would otherwise miss it.
- `--profile nightly`: a ready set of options for work that should run at night.
- `--signal-before 300` with checkpoints: a job that does not fit `--max` in one go continues in the next attempt instead of failing.
- `--retries 2`: try again after a failure.
- `--dry-run`: shows when the job would start and finish, creates nothing.

What decides the order, in this sequence: the effective class (`now`, `normal`, `background`); inside a class, jobs due by their deadline; then priority and waiting time, with a small preference for an owner who used the cards less recently (it matters only when several owners wait in the same class and fades within about a day). What the queue never does: block a job while the cards are free, or lose a job; a job it stops is requeued.

## Commands

```bash
gpuq submit --class normal --gpus 1 --max 2h --note "what to do with the result" -- ./run.sh
gpuq wait <id>           # run in the background; exit 0 ok, 1 failed, 2 limit, 3 cancelled, 4 still running, 5 broker error
gpuq status              # cards, running jobs, why each queued job waits
gpuq ls [--all] | show <id> | log <id> [-f] | cancel <id> | set <id> --class C --deadline D --escalate-to C --retries N
gpuq submit --dry-run ...    # validate and print the estimated start and finish, queue nothing
gpuq policy show | set key=value ...   # live weights, profiles, limits (see "Policy and profiles")
gpuq done                # release cards held for this session
```

- All options go before `--`. A compound command (`&&`, pipe, redirect) or one using `$GPUQ_*`: one single-quoted string.
- `--max` is a hard limit per attempt (default 1 h; bare number = seconds). Always set it.
- `--wait` on submit waits in the same call (id on the first line).
- `--deadline <duration|HH:MM|ISO time>` says when the result is needed: `24h` counts from submission, `18:30` is the next such time, an ISO time is local unless it has an offset. The broker stores the absolute time and rejects one in the past. `--escalate-to now|normal|background` sets the highest class the deadline or aging may raise the job to (not lower than `--class`). `gpuq set <id> --deadline none` clears it. `gpuq show` and the API list `class` (as submitted), `effective_class`, `due_by`, `escalate_to` and `preemptions`.
- `--window HH:MM-HH:MM` (also `gpuq set <id> --window …`, `none` clears): local time of the machine, may wrap midnight (`22:00-06:00`), stored as `HH:MM-HH:MM`. Inside the window a `background` job needs only `window_llm_idle_seconds` (60) of LLM silence instead of `background_llm_idle_seconds`, and the wait after an LLM request that a queue job blocked (`background_after_llm_demand_seconds`) does not apply; outside it the job behaves as before. Only the effective class `background` uses the window; a job without a window is unchanged.
- `--signal-before <duration>` (with `--signal term|usr1`, default `term`, and `--total-budget <duration>`): that long before `--max` of an attempt the broker sends the job's process group SIGTERM (SIGUSR1 with `--signal usr1`), once per attempt. The job saves a checkpoint and exits. If it then exits 0 or 143 (138 after SIGUSR1: the job's shell dies of the signal), the job is requeued (`requeued_before_limit` event, `GPUQ_ATTEMPT` + 1) while the sum of its run seconds over all attempts is below the budget; once the budget is used up it ends `timed_out`. The default budget is 3 x `--max`, never above `max_runtime_seconds` (an explicit budget must lie between `--max` and that cap). A job that reaches `--max` without having received the signal, or that the systemd limit stopped, stays `timed_out`; any other exit code is a failure. Needs `--signal-before` shorter than `--max`; `--signal` and `--total-budget` are refused without it. A job that finishes its work by itself after the signal is requeued too and must exit 0 at once on its next start. `gpuq show` and the API list `signal_before_seconds`, `signal_name`, `total_budget_seconds` and `used_seconds` (run seconds over finished attempts).
- `--min-chunk <duration>` (needs `--signal-before`, at most `--max`, longer than `--signal-before`): the job may start in a gap shorter than `--max` if the gap is at least the chunk. A gap is the time until a waiting higher job could get its cards (the backfill shadow time). The attempt limit (the hard limit passed to the runner, `GPUQ_DEADLINE`) is then the length of the gap, never more than `--max`; the signal comes `--signal-before` before that limit, so the job stops at the gap end like a preemption and is requeued. Without a waiting job the limit is `--max`.
- `--profile <name>` fills the options you leave out from `[gpu_queue.profiles.<name>]` (see "Policy and profiles"); an option you give always wins, an unknown profile is refused (HTTP 422 `unknown_profile`). `gpuq show` and the API list `profile`.
- `--retries N` (0 to 10, default 0; also `gpuq set <id> --retries N`, API `retries`): when an attempt fails (exit code not 0 and not 143; not a cancel, not `timed_out`, not a dependency failure, not a failed start) and fewer than N retries were used, the job is requeued and the failed attempt's card-seconds count in the owner's usage. The wait before the next start is `retry_backoff_seconds` (60) for the first retry, then doubled (120, 240, ...); the queue shows `retry k of N ... starts after HH:MM:SS` and writes a `retry_scheduled` event; `GPUQ_ATTEMPT` counts every start. Only failures use up retries (a preemption or a requeue before the limit does not). After the last retry the job is `failed` as before.
- `--dry-run` (API `dry_run: true`): validates the same way as a real submit, prints the estimated start and finish and, with a deadline, `will_miss_deadline: true|false` (`unknown` when the estimate cannot say), and creates nothing (no job, folder or event). At a real submit with a deadline the job is queued anyway; if the estimate says the deadline will be missed the answer carries `warning`. `gpuq ls`, `status` and `show` print `eta` for queued jobs; the API has `eta` (`start`, `finish`, `unknown`, `reason`) and `will_miss_deadline`, computed at each call and not stored.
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

Within a class: jobs that are due by their deadline first (earliest deadline first); then by a score, highest first (see "Order inside a class" below): `--priority -100..100`, waiting time and a mild preference for owners with less recent usage. `--after <id>` waits for that job's success (its failure cancels this one). Backfill: a single-card job may take a free card while a two-card job waits only if its `--max` ends first.

Order inside a class. `score = w_age*age_hours + w_fair*(1 - share) + w_size*size_term + w_manual*priority`, highest first, weights from `[gpu_queue.weights]`. Defaults: `w_age` 10 per hour of waiting, `w_fair` 60, `w_size` 0, `w_manual` 1000 per priority step.

- The fair term (`w_fair*(1 - share)`) is a gentle push toward owners who have used the cards less. `share` is the owner's recent usage divided by the usage of all owners that currently have queued jobs in the same effective class. If only one owner has queued jobs in that class, the fair term is the same for everyone, so the order is priority, then waiting time. Past usage fades with the 24 h half-life (`usage_half_life_seconds`), so it matters for about a day and then disappears.
- Usage counts at most `fair_cap_gpu_seconds` (14400, four card-hours) per owner, so one long two-card batch looks like four card-hours at most and does not push the owner to the back for days.
- The fair term only reorders jobs inside one class. It never delays a job when cards are free and never blocks a start; a job that cannot start only waits for cards, the LLM or a higher class, as before.
- Waiting wins over fairness: the biggest the fair term can differ between two jobs is `w_fair` (60), and a job earns `w_age` (10) per hour, so a job that has waited more than 6 hours longer than another sorts ahead of it whatever their owners used. A priority step (1000) equals 100 hours of waiting, so priority still dominates in practice. Raise `w_fair` to make fairness stronger, set `w_manual` to 0 to ignore priorities.
- `size_term` is minus the requested card-hours (`gpus` x `--max` / 3600), so a positive `w_size` would favour small jobs. It is off by default (`w_size` 0): the term exists but is not used.

Fair sharing charges an owner, not the raw project. For a job whose project starts with `agent-` the owner is the repository of the session that started the agent (the folder before `/.claude/worktrees/`, else the session folder when it differs from the job folder, else the raw project). Usage is card-seconds decayed continuously with a half-life of `usage_half_life_seconds` (24 h), and each start adds `start_penalty_gpu_seconds` (600) to its owner, decaying the same way, so one burst of submissions does not take every start in a row. The penalty is kept in memory and is zero after a broker restart.

Effective class. A job keeps the class it was submitted with; every scheduling decision (order, LLM idle wait, preemption rights and victim class, reservation class, holds) uses its effective class, recomputed each tick, and each change of a queued job's effective class writes a `promoted` event. A job with a deadline is raised one class step immediately when `now >= deadline - max - slack_seconds` (15 min) and one more step per `age_step_seconds` (1 h) after that. Without a deadline a job that has waited longer than `age_after_seconds` rises one step, then one more per `age_step_seconds`; `age_after_seconds` is 0, so aging is off. The cap is the job's `--escalate-to`, else `escalation_cap` (`normal`); `now` is reached only through the cap, and the cap never lowers the submitted class. A job with `--after` neither ages nor escalates until its parent has succeeded; from then on waiting and the escalation start (never earlier than that moment) count from the parent's end. A running job keeps the class it started with. A promoted job never preempts a running job with an earlier deadline.

Victim choice. Among the running jobs a queue job or `now` reservation may preempt, the victim is the one of the lowest class, then the one that loses least work (now minus the later of the last `$GPUQ_CHECKPOINT_MARK` modification and the start of the attempt), then the one that started last.

Rate limits. `max_llm_unloads_per_hour` (0 = unlimited) limits how often the queue unloads an LLM to start a job (each such start writes an `llm_unloaded_for_job` event); at the limit jobs of effective class below `now` that need an unload wait with `waits: LLM unload limit reached (N per hour)`, jobs that need none and `now` jobs start as usual. `max_preemptions_per_hour` (0 = unlimited) limits preemptions of background jobs by queue jobs (event `queue_preemption`); at the limit a background job is not chosen as a victim by a `normal` job, and `now` requesters ignore the limit. Both counters are rebuilt from `queue_events` when the broker starts.

Batching (in plain words: after a job ends the cards are kept for up to two minutes for the next waiting job of the same class, so the LLM is not loaded and unloaded between jobs of one batch; anyone more important takes them at once). When a job ends and another queued job of the same effective class that can use its cards is ready (cards, count and memory fit), the broker keeps the cards reserved for `batch_linger_seconds` (120, 0 = off) instead of releasing them, as a hold named `batch:<job id>` that any such job can take (`batch_hold_started` event). The LLM therefore stays unloaded and the next job starts at once instead of waiting for the LLM idle time. The hold ends when the linger is over, when no compatible job is queued any more, or at once for an LLM request (the same way a session hold does), a reservation request of at least its class or a job of a higher class (`now` included); it never delays them.

Preemption limits. A job that has run less than `min_run_seconds` (600) is not chosen as a victim by a queue job or `now` reservation (`now_ignores_min_run` lifts that for class `now`); an LLM request still preempts immediately. Each preemption adds to `preemptions`; at `max_preemptions` (3) the job becomes non-preemptible and a `preemption_limit` event is written.

## A background job must

- save a checkpoint at least every 10 min to `$GPUQ_CHECKPOINT_DIR` (same folder for all attempts);
- handle SIGTERM within `$GPUQ_GRACE_SECONDS` (default 60): the whole process group gets SIGTERM, then the unit is killed;
- exit 0 at once on start when the checkpoint says the work is done;
- stop Docker containers it started itself (`trap 'docker stop …' TERM`): they are outside its cgroup;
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

`[gpu_queue]` ordering, escalation and preemption: `usage_half_life_seconds` 86400, `start_penalty_gpu_seconds` 600, `slack_seconds` 900, `age_after_seconds` 0 (aging off), `age_step_seconds` 3600, `escalation_cap` `normal`, `min_run_seconds` 600, `now_ignores_min_run` false, `max_preemptions` 3 (0 = unlimited).

`[gpu_queue]` windows and rate limits: `window_llm_idle_seconds` 60, `max_llm_unloads_per_hour` 0 (unlimited), `max_preemptions_per_hour` 0 (unlimited). The cap `max_runtime_seconds` also limits `--total-budget`.

`[gpu_queue]` weights, profiles, notifications and batching (all can be changed live, see "Policy and profiles"): `weights` (`w_age` 10, `w_fair` 60, `w_size` 0, `w_manual` 1000), `fair_cap_gpu_seconds` 14400, `profiles` (table, shipped: `nightly`, `deadline-soft`), `warn_enabled` false, `warn_check_seconds` 300, `warn_wait_seconds` 21600, `retry_backoff_seconds` 60, `batch_linger_seconds` 120 (0 = off), `reserve_refused_log_seconds` 300. Not live: `ntfy_url` (`https://ntfy.sh`), `ntfy_topic`, `ntfy_env_file` (unset; optional file with a `TOPIC=` line).

`[gpu_queue]`: `foreign_memory_mb` 1500, `foreign_total_memory_mb` 6000, `normal_llm_idle_seconds` 60, `background_llm_idle_seconds` 600, `background_after_llm_demand_seconds` 900, `default_max_runtime_seconds` 3600, `max_runtime_seconds` 604800, `default_grace_seconds` 60, `default_hold_seconds` 180, `reservation_ttl_seconds` 900, `card_preference` (order to try single-card jobs), `default_wake` `none`, `state_dir`.

`[gpu_sharing]`: `margin_mb` 1536, `max_util_percent` 15, `light_vram_mb` 2560, `util_samples` 5, `util_interval_seconds` 0.4, `over_tolerance_mb` 512, `near_full_mb` 1024, `use_measured_peak`, `profiles`.

Simulator: `python tools/queue_sim.py var/queue/queue.sqlite3 [--age-after S --age-step S --cap C --half-life S --penalty S]` replays recorded jobs on 2 cards under the old and the new ordering and prints waits per class (no preemption, no LLM gating, recorded run times).

HTTP (submit and change accept `deadline`, `escalate_to` and `retries`, submit also `profile` and `dry_run`; MCP `gpu_queue_submit`/`gpu_queue_update` too): `/v1/queue`, `/v1/queue/jobs`, `/v1/queue/jobs/<id>?wait_seconds=`, `/v1/queue/jobs/<id>/cancel`, `/v1/queue/holds/release`, `/v1/queue/events`, `GET` and `PATCH /v1/queue/policy` (MCP `gpu_queue_policy`), `/v1/gpu-reservations`.

## Policy and profiles

A profile is a named set of defaults, `[gpu_queue.profiles.<name>]` in `config/broker.toml`. Keys: `class`, `llm_idle_seconds` (the LLM silence a job of the profile needs, instead of the class value; inside its window the window value still applies), `preemptible`, `escalate_to`, `age_after_seconds` (aging for these jobs only), `window`, `deadline` (a duration counted from submission), `signal_before`, `retries`. `gpuq submit --profile <name>` (API `profile`) fills only the fields the submit left out; a profile `escalate_to` below an explicit class and a profile `signal_before` not shorter than `--max` are dropped instead of failing the submit. Profile changes affect new submissions (and `llm_idle_seconds`, `age_after_seconds` of queued jobs at once). Shipped profiles:

- `nightly`: `background`, window `01:00-08:00`, `signal_before` 300 s, preemptible.
- `deadline-soft`: `background`, deadline 24 h, `escalate_to` `normal`.
- `autonomous-agent`: background work that remains preemptible after the usual preemption limit. Submit with `gpuq submit --profile autonomous-agent --gpus 2 --max 8h --total-budget 8h -- ./run`. The profile sets `signal_before=300`. The command must stop its containers and checkpoint on SIGTERM. The queue retains the flag with the job across restarts. Class changes and escalation are refused for these jobs. The job status exposes `always_preemptible`.

The optional profile setting `always_preemptible=true` requires `class=background` and `preemptible=true`. Other profiles keep the existing preemption limit. Use `gpuq policy show` to inspect the profile and `gpuq show <id>` to inspect a submitted job.

Live policy. `GET /v1/queue/policy` (`gpuq policy show`, MCP `gpu_queue_policy` without arguments) returns the effective settings in groups: `weights`, `profiles`, `limits` (`max_llm_unloads_per_hour`, `max_preemptions_per_hour`, `max_preemptions`, `min_run_seconds`, `now_ignores_min_run`), `escalation` (`age_after_seconds`, `age_step_seconds`, `escalation_cap`, `slack_seconds`), `fairness` (`usage_half_life_seconds`, `start_penalty_gpu_seconds`), `llm_idle` (`normal_llm_idle_seconds`, `background_llm_idle_seconds`, `window_llm_idle_seconds`, `background_after_llm_demand_seconds`), `notify` (`warn_enabled`, `warn_check_seconds`, `warn_wait_seconds`), `retry`, `throughput`, `yield` (the who-preempts-whom table) and `override` (what was changed live). `PATCH /v1/queue/policy` takes a JSON merge patch of these keys, e.g. `{"weights": {"w_age": 2}}`; `null` resets a setting to its built-in default and removes a profile or a profile key. Unknown keys and invalid values are refused with HTTP 422 `invalid_policy` and change nothing. The change applies at once and is written to `policy.json` in the queue state dir (`var/queue`), which is read at start and wins over the TOML values until the key is reset. CLI: `gpuq policy set weights.w_age=2 profiles.nightly.window=02:00-06:00 profiles.old=none yield.normal.normal=preempt` (a value is read as JSON, else as text). Other `[gpu_queue]` settings need a restart.

Estimates. The estimate walks the queue in start order and puts each job on the cards that free first: a running job frees its cards at its start plus its attempt limit (`--max`), a held card at the hold end, a card reserved by a tool at the reservation `expires` time (a renewal moves it, so the wait reason says `until HH:MM:SS unless it is renewed`). A card used outside the broker, in maintenance or with an unknown state has no known end and makes the estimate `unknown`, as does a job that waits for a parent whose end is unknown. The finish is the start plus `--max`. It does not know about future LLM use (a background job may start later), nor that a job usually ends before `--max`.

Warnings. With `warn_enabled` true the queue checks every `warn_check_seconds` and sends one ntfy message per job and kind (kept in the job's `warned` field): `deadline` (the estimate misses the deadline) and `wait` (waiting longer than `warn_wait_seconds`). A failed send is retried at the next check. The topic comes from `ntfy_topic` in `[gpu_queue]`, else the `GPUQ_NTFY_TOPIC` environment variable (put it in `config/local/service.env`), else `TOPIC=` in the file named by `ntfy_env_file` (unset by default; if that file is readable only by root, the broker user normally needs the environment variable). No topic is stored in git.

Foreign reservations. A `reserve_refused` event is written at most once per `reserve_refused_log_seconds` (300) for a job.

## Not done / ideas

- Run the LLM on one card while a single-card job uses the other, if the model fits one card with enough context (outside the queue).
- Learned run times per script key (like `vram_peaks`) instead of `--max` for aging and estimates.
- A relative deadline of an `--after` job counted from the parent's end (the absolute time is fixed at submit; only the escalation start waits for the parent).
- Promote a job one class at `max_preemptions` instead of only making it non-preemptible; rate limits for preemptions by LLM requests and `now` reservations.
- The estimate ignores future LLM use and backfill, and treats every job as running for its full `--max`.

Sources used for the design: Slurm (`PreemptExemptTime`, `GraceTime`, multifactor priority, `--signal`, `--time-min`), Kueue admission fair sharing and its start penalty, Valve and ConServe (bounded preemption latency and rate, safe preemption points), Morpheus/Rayon (deadline admission control).
