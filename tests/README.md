# Tests

`pytest` runs the unit and regression suite with a temporary configuration, temporary state and fake backends (see `conftest.py`); it needs no model weights, no GPU, no Docker pull, no Home Lab directories and no personal OpenCode config.

`tests/stress/` holds integration and stress checks that are deliberately not collected by `pytest`:

- `stress.py` starts the broker app against a scripted fake QEngine with temporary ports and databases;
- `opencode_e2e.py` drives a real installed OpenCode binary against the broker and a scripted engine;
- `restart_main.py` starts the current broker on a copy of a live `broker.sqlite3` to check restart adoption.

Run those explicitly with the commands in `tests/stress/README.md` when the real environment is available; report them separately from the portable unit suite.
