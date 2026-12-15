import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _test_config():
    directory = Path(tempfile.mkdtemp(prefix="gpu-broker-tests-"))
    config = directory / "config"
    shutil.copytree(ROOT / "config", config, ignore=shutil.ignore_patterns("local"))
    local = config / "local"
    (local / "models").mkdir(parents=True)
    (local / "broker.toml").write_text(f'state_dir = "{directory / "var"}"\n')
    (local / "models" / "test-model.toml").write_text(
        'backend = "llamacpp"\n'
        'container_name = "gpu-broker-test"\n'
        'image = "test-engine:1"\n'
        'host_port = 18070\n'
        'max_context_tokens = 4096\n'
        'max_concurrency = 2\n'
        'kv_pool_tokens = 8192\n'
        'served_model_id = "test-model"\n'
        'command = ["--alias", "{served_model_id}", "-c", "{kv_pool_tokens}", "-np", "{max_concurrency}"]\n'
    )
    (local / "aliases.toml").write_text('local = "test-model"\n')
    os.environ["GPU_BROKER_CONFIG"] = str(config)
    return directory


_test_dir = _test_config()
os.environ["GPU_BROKER_DB"] = str(_test_dir / "var" / "broker.sqlite3")
os.environ["_GPU_BROKER_TEST_DIR"] = str(_test_dir)
