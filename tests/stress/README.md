Integration stress of the real broker app in front of a fake QEngine (no GPU, no docker, temp config/db/ports).

    .venv/bin/python tests/stress/stress.py --minutes 22 --clients 18 --seed 7 --workdir /tmp/x
    .venv/bin/python tests/stress/stress.py --minutes 22 --clients 18 --max-leases 8 --workdir /tmp/y --broker-port 18600 --engine-port 18594
    .venv/bin/python tests/stress/stress.py --profile flight --workdir /tmp/z
    .venv/bin/python tests/stress/stress.py --profile long_wait --hold-minutes 31 --workdir /tmp/w

short: scaled timings (lease ttl 45 s, idle 40 s, queue wait 150 s). long_wait: real timings, 5 holders keep the seats for the given minutes, waiters must be served owner first then FIFO. flight: a long reply after a long wait must not be cut by lease expiry.
Exit code 1 and a list of failures when a request is lost or answered twice, seats exceed the cap, queue order breaks, finishes do not match seats taken, or anything leaks.

opencode_e2e.py drives the real OpenCode binary (temp XDG dirs, temp git repo, temp broker and fake engine, the broker's generated agent config) through scripted tool calls:

    FAKE_ENGINE_POOL=1048576 .venv/bin/python tests/stress/opencode_e2e.py <scenario> --workdir /tmp/x

Scenarios: plain, compaction (usage crosses the trigger, summary, continue), zone_ok / zone_fatal (usage just below / above the broker's window: E2E_FATAL sets the fatal step size), overflow400, shape (direct to the engine, 400 body variants), busy503 (503 with Retry-After 90 twice), cut (stream cut mid-tool-call), kill (client killed mid-stream), longwait (5 holders, --hold-minutes defaults to 35). The fake engine answers non-tagged requests from /_test/script and logs every request at /_test/reqlog.

restart_main.py starts the current broker code on a temp port against a read-only backup of a live broker.sqlite3, a fake engine and stubbed docker and agent units (no real unit, pid or worktree is touched), and serves /_test/restart with the adopted jobs and leases:

    .venv/bin/python tests/stress/fake_engine.py --port 18780 &
    .venv/bin/python tests/stress/restart_main.py --port 18781 --engine-port 18780 --workdir /tmp/rs --source-db var/broker.sqlite3
