Integration stress of the real broker app in front of a fake QEngine (no GPU, no docker, temp config/db/ports).

    .venv/bin/python tests/stress/stress.py --minutes 22 --clients 18 --seed 7 --workdir /tmp/x
    .venv/bin/python tests/stress/stress.py --minutes 22 --clients 18 --max-leases 8 --workdir /tmp/y --broker-port 18600 --engine-port 18594
    .venv/bin/python tests/stress/stress.py --profile flight --workdir /tmp/z
    .venv/bin/python tests/stress/stress.py --profile long_wait --hold-minutes 31 --workdir /tmp/w

short: scaled timings (lease ttl 45 s, idle 40 s, queue wait 150 s). long_wait: real timings, 5 holders keep the seats for the given minutes, waiters must be served owner first then FIFO. flight: a long reply after a long wait must not be cut by lease expiry.
Exit code 1 and a list of failures when a request is lost or answered twice, seats exceed the cap, queue order breaks, finishes do not match seats taken, or anything leaks.
