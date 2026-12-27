import shutil
import tempfile
import unittest
from pathlib import Path

import config_loader

BROKER = 'host = "0.0.0.0"\nport = 8096\npublic_url = "http://127.0.0.1:8096"\n[container_runtime]\nexecutable = "/usr/bin/docker"\n'
ENGINE = 'image = "img:1"\ncontainer_port = 8080\n'
MODEL = 'backend = "llamacpp"\ncontainer_name = "c1"\nhost_port = 18070\nmax_context_tokens = 1000\nmax_concurrency = 2\nkv_pool_tokens = 3000\nserved_model_id = "m1"\ncommand = ["--alias", "{served_model_id}", "-c", "{kv_pool_tokens}", "-np", "{max_concurrency}"]\n'


def write_config(root, broker=BROKER, engine=ENGINE, models=None, aliases='local = "m1"\n'):
    root = Path(root)
    (root / "engines").mkdir()
    (root / "models").mkdir()
    (root / "broker.toml").write_text(broker)
    (root / "engines" / "llamacpp.toml").write_text(engine)
    for name, body in (models if models is not None else {"m1": MODEL}).items():
        (root / "models" / f"{name}.toml").write_text(body)
    (root / "aliases.toml").write_text(aliases)


class ConfigLoaderTests(unittest.TestCase):
    def test_files_assemble_into_the_runtime_config(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory)
            config = config_loader.load_checked(directory)
        spec = config["container_runtime"]["models"]["m1"]
        self.assertEqual(spec["image"], "img:1")
        self.assertEqual(spec["command"], ["--alias", "m1", "-c", "3000", "-np", "2"])
        self.assertEqual(config["model_aliases"], {"local": "m1"})
        self.assertEqual(config["managed_models"], ["m1"])
        self.assertEqual(config["codex_model_names"], ["m1"])
        self.assertEqual(config["container_runtime"]["executable"], "/usr/bin/docker")

    def test_disabled_model_is_defined_but_not_managed(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, models={"m1": MODEL, "m2": MODEL.replace("18070", "18071").replace('"c1"', '"c2"') + "enabled = false\n"}, aliases="")
            config = config_loader.load_checked(directory)
        self.assertEqual(config["managed_models"], ["m1"])
        self.assertIn("m2", config["container_runtime"]["models"])

    def test_problems_are_listed_together(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = MODEL.replace("llamacpp", "nosuch")
            write_config(directory, models={"m1": bad, "m2": MODEL.replace('"c1"', '"c2"').replace("max_concurrency = 2", "max_concurrency = 0")}, aliases='x = "gone"\n')
            problems = config_loader.validate(config_loader.load(directory))
        text = "\n".join(problems)
        self.assertIn("backend 'nosuch'", text)
        self.assertIn("max_concurrency must be a positive integer", text)
        self.assertIn("alias x: gone", text)
        self.assertIn("same host_port", text)

    def test_unresolved_placeholder_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, models={"m1": MODEL.replace("{kv_pool_tokens}", "{nope}")})
            problems = config_loader.validate(config_loader.load(directory))
        self.assertTrue(any("nope" in item for item in problems))

    def test_missing_config_path_is_a_config_error(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "nope"
            with self.assertRaises(config_loader.ConfigError) as raised:
                config_loader.load(missing)
            self.assertIn("nope", str(raised.exception))

    def test_syntax_error_names_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker="port = \n")
            with self.assertRaises(config_loader.ConfigError) as raised:
                config_loader.load(directory)
        self.assertIn("broker.toml", str(raised.exception))

    def test_shipped_config_needs_only_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            shutil.copytree(Path(__file__).parent.parent / "config", directory, dirs_exist_ok=True, ignore=shutil.ignore_patterns("local"))
            self.assertEqual(config_loader.validate(config_loader.load(directory)), ["no models defined"])
            Path(directory, "models").mkdir(exist_ok=True)
            Path(directory, "models", "m1.toml").write_text(MODEL)
            Path(directory, "local").mkdir()
            Path(directory, "local", "aliases.toml").write_text('local = "m1"\n')
            config = config_loader.load(directory)
            self.assertEqual(config_loader.validate(config), [])
            self.assertEqual(config["model_aliases"], {"local": "m1"})


class HardwareConfigTests(unittest.TestCase):
    def test_requires_and_gpu_indices_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory)
            config = config_loader.load(directory)
        model = next(iter(config["container_runtime"]["models"].values()))
        model["requires"] = {"gpus": 2, "disk": "nvme", "min_ram_gb": 32}
        self.assertEqual(config_loader.validate(config), [])
        model["requires"] = {"gpus": 0, "disk": "floppy", "speed": 1}
        problems = config_loader.validate(config)
        self.assertEqual(len(problems), 3)
        model.pop("requires")
        for value in ("auto", [0], [0, 1, 2, 3]):
            config["gpu_indices"] = value
            self.assertEqual(config_loader.validate(config), [])
        for value in ([], [0, 0], "all", [-1]):
            config["gpu_indices"] = value
            self.assertTrue(config_loader.validate(config))

    def test_the_local_alias_target_is_the_default_model(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory)
            models = Path(directory) / "models"
            source = next(models.glob("*.toml"))
            for name in ("aaa", "zzz"):
                shutil.copy(source, models / f"{name}.toml")
            for name in ("zzz", "aaa"):
                (Path(directory) / "aliases.toml").write_text(f'local = "{name}"\n')
                config = config_loader.load(directory)
                self.assertEqual(config["codex_model_names"][0], name)
                self.assertEqual(config["managed_models"][0], name)
                self.assertEqual(len(config["codex_model_names"]), 3)

    def test_an_alias_to_a_disabled_model_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory)
            models = Path(directory) / "models"
            source = next(models.glob("*.toml"))
            (models / "off.toml").write_text("enabled = false\n" + source.read_text())
            (Path(directory) / "aliases.toml").write_text('local = "off"\n')
            problems = config_loader.validate(config_loader.load(directory))
            self.assertIn("alias local: off is disabled", problems)

    def test_exact_pool_and_seat_overhead_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory)
            config = config_loader.load(directory)
        model = next(iter(config["container_runtime"]["models"].values()))
        model.update(backend="qengine", exact_context_pool=True, seat_overhead_tokens=16384)
        self.assertEqual(config_loader.validate(config), [])
        model.update(exact_context_pool="yes", seat_overhead_tokens=-1)
        self.assertEqual(len(config_loader.validate(config)), 2)
        model.update(backend="vllm", exact_context_pool=True, seat_overhead_tokens=0)
        self.assertEqual(len(config_loader.validate(config)), 1)


class EnginesDocTests(unittest.TestCase):
    def test_documented_openai_example_is_a_valid_model_file(self):
        text = (Path(__file__).parent.parent / "docs" / "ENGINES.md").read_text(encoding="utf-8")
        example = text.split("```toml\n", 1)[1].split("```", 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, models={"mymodel": example}, aliases='local = "mymodel"\n')
            config = config_loader.load_checked(directory)
        spec = config["container_runtime"]["models"]["mymodel"]
        self.assertEqual(spec["command"], ["--model", "/models/mymodel", "--max-model-len", "65536"])
        self.assertEqual(config["model_aliases"], {"local": "mymodel"})

    def test_unknown_backend_is_named_with_the_known_ones(self):
        bad = MODEL.replace("llamacpp", "nosuch")
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, models={"m1": bad})
            problems = config_loader.validate(config_loader.load(directory))
        self.assertTrue(any("nosuch" in item and "llamacpp" in item for item in problems))


class ReloadTests(unittest.TestCase):
    def test_adding_a_controller_requires_restart_and_validates_the_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory)
            live = config_loader.load_checked(directory)
            override = Path(directory) / "local" / "broker.toml"
            override.parent.mkdir()
            override.write_text('[power]\nsocket = "/run/ctrl.sock"\ndefault_profile = "base"\ngpus = "all"\napply_timeout_seconds = 2\n')
            result = config_loader.reload_into(live, directory)
            self.assertEqual(result["restart_required"], ["power"])
            self.assertNotIn("power", live)
            override.write_text(override.read_text() + '[power.profiles.fast]\nowner = "Worker"\n')
            with self.assertRaisesRegex(config_loader.ConfigError, "power.profiles.fast.socket"):
                config_loader.reload_into(live, directory)
            self.assertNotIn("power", live)

    def test_reload_applies_a_valid_change_in_place(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory)
            live = config_loader.load_checked(directory)
            same = live
            (Path(directory) / "broker.toml").write_text("agent_lease_ttl_seconds = 77\n" + BROKER)
            (Path(directory) / "models" / "m1.toml").write_text(MODEL.replace("max_concurrency = 2", "max_concurrency = 3"))
            result = config_loader.reload_into(live, directory)
        self.assertIs(live, same)
        self.assertEqual(live["agent_lease_ttl_seconds"], 77)
        self.assertEqual(live["container_runtime"]["models"]["m1"]["max_concurrency"], 3)
        self.assertEqual(live["container_runtime"]["models"]["m1"]["command"][-1], "3")
        self.assertIn("agent_lease_ttl_seconds", result["changed"])
        self.assertEqual(result["restart_required"], [])

    def test_reload_reports_settings_that_need_a_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory)
            live = config_loader.load_checked(directory)
            (Path(directory) / "broker.toml").write_text(BROKER.replace("8096", "8097"))
            result = config_loader.reload_into(live, directory)
        self.assertEqual(result["restart_required"], ["port"])
        self.assertEqual(live["port"], 8096)

    def test_reload_keeps_restart_only_and_captured_values(self):
        extra = "max_agent_leases = 64\nmodel_start_timeout_seconds = 1200"
        original = BROKER.replace("[container_runtime]", extra + "\n[container_runtime]")
        changed = original.replace("8096", "8097").replace("max_agent_leases = 64", "max_agent_leases = 12").replace("model_start_timeout_seconds = 1200", "model_start_timeout_seconds = 50")
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker=original)
            live = config_loader.load_checked(directory)
            (Path(directory) / "broker.toml").write_text(changed)
            result = config_loader.reload_into(live, directory)
        self.assertEqual(live["port"], 8096)
        self.assertEqual(live["max_agent_leases"], 64)
        self.assertEqual(live["model_start_timeout_seconds"], 1200)
        self.assertEqual(sorted(result["restart_required"]), ["max_agent_leases", "model_start_timeout_seconds", "port"])

    def test_broker_placeholders_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            extra = 'agent_worktree_root = "{state_dir}/wt"\ncloud_agents = { enabled = false, credentials_file = "creds.json" }'
            broker = BROKER.replace("[container_runtime]", extra + "\n[container_runtime]")
            write_config(directory, broker=broker)
            config = config_loader.load_checked(directory)
        base = Path(directory).parent
        self.assertEqual(config["agent_worktree_root"], str(base / "var" / "wt"))
        self.assertEqual(config["pi_agent_root"], str(base / "var" / "agents" / "pi"))
        self.assertEqual(config["cloud_agents"]["credentials_file"], str(base / "creds.json"))

    def test_invalid_reload_leaves_the_running_config_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory)
            live = config_loader.load_checked(directory)
            before = {key: value for key, value in live.items()}
            (Path(directory) / "models" / "m1.toml").write_text(MODEL.replace("llamacpp", "nosuch"))
            with self.assertRaises(config_loader.ConfigError):
                config_loader.reload_into(live, directory)
        self.assertEqual(live, before)

    def test_removed_keys_disappear(self):
        with tempfile.TemporaryDirectory() as directory:
            write_config(directory, broker="extra = 1\n" + BROKER)
            live = config_loader.load_checked(directory)
            (Path(directory) / "broker.toml").write_text(BROKER)
            config_loader.reload_into(live, directory)
        self.assertNotIn("extra", live)


class StoragePathTests(unittest.TestCase):
    def test_state_lives_under_state_dir_and_models_root_is_substituted(self):
        base = Path("/srv/broker")
        config = config_loader.resolve_paths({"state_dir": "var", "models_root": "../models", "gpu_queue": {}}, base)
        self.assertEqual(config["broker_db_path"], "/srv/broker/var/broker.sqlite3")
        self.assertEqual(config["agent_worktree_root"], "/srv/broker/var/agents/worktrees")
        self.assertEqual(config["gpu_queue"]["state_dir"], "/srv/broker/var/queue")
        self.assertEqual(config["models_root"], "/srv/models")

    def test_mount_sources_can_use_state_dir_and_ai_root(self):
        model = MODEL + '[[mounts]]\ntype = "bind"\nsource = "{ai_root}/x"\ntarget = "/a"\n[[mounts]]\ntype = "bind"\nsource = "{state_dir}/c"\ntarget = "/b"\n'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ai" / "broker" / "config"
            root.mkdir(parents=True)
            write_config(root, models={"m1": model})
            config = config_loader.load_checked(root)
        sources = [mount["source"] for mount in config["container_runtime"]["models"]["m1"]["mounts"]]
        self.assertEqual(sources, [str(Path(directory).resolve() / "ai" / "x"), str(Path(directory).resolve() / "ai" / "broker" / "var" / "c")])

    def test_explicit_paths_win(self):
        config = config_loader.resolve_paths({"broker_db_path": "/data/b.sqlite3", "gpu_queue": {"state_dir": "/data/q"}}, Path("/srv/broker"))
        self.assertEqual(config["broker_db_path"], "/data/b.sqlite3")
        self.assertEqual(config["gpu_queue"]["state_dir"], "/data/q")
        self.assertEqual(config["agent_unit_root"], "/srv/broker/var/agents/units")


if __name__ == "__main__":
    unittest.main()
