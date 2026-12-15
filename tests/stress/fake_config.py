import shutil

MODEL = "test-model"

MODEL_TOML = '''backend = "qengine"
container_name = "gpu-broker-stress"
image = "stress-fake:1"
container_port = 8080
host_port = 18090
max_context_tokens = 1048576
max_concurrency = 5
served_model_id = "test-model"
display_name = "Stress fake (local)"
command = ["--max-ctx", "1M"]
'''


def write_config(root, config, state):
    if config.exists():
        shutil.rmtree(config)
    shutil.copytree(root / "config", config, ignore=shutil.ignore_patterns("local"))
    local = config / "local"
    (local / "models").mkdir(parents=True)
    (local / "broker.toml").write_text(f'state_dir = "{state}"\n')
    (local / "models" / f"{MODEL}.toml").write_text(MODEL_TOML)
    (local / "aliases.toml").write_text(f'local = "{MODEL}"\n')
    return config
