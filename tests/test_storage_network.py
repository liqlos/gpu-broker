import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import storage
from app import client_tier, lan_path_allowed


class StorageTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ)
        patcher.start()
        os.environ.pop("GPU_BROKER_DB", None)
        self.addCleanup(patcher.stop)

    def test_database_survives_reopen_and_is_backed_up(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {"broker_db_path": str(Path(directory) / "broker.sqlite3")}
            db = storage.open_database(config)
            db.execute("CREATE TABLE t(x)")
            db.execute("INSERT INTO t VALUES (1)")
            storage.stamp_schema_version(db)
            db.close()
            db = storage.open_database(config)
            self.assertEqual(db.execute("SELECT x FROM t").fetchone()[0], 1)
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], storage.SCHEMA_VERSION)
            db.close()
            self.assertEqual(len(list((Path(directory) / "backups").glob("*.sqlite3"))), 1)

    def test_only_recent_backups_are_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broker.sqlite3"
            db = storage.open_database({"broker_db_path": str(path)})
            db.execute("CREATE TABLE t(x)")
            db.close()
            backups = path.parent / "backups"
            backups.mkdir(exist_ok=True)
            for index in range(10):
                (backups / f"broker-2026010{index % 10}-00000{index}.sqlite3").write_text("x")
            storage.backup_database(path, keep=3)
            self.assertEqual(len(list(backups.glob("*.sqlite3"))), 3)

    def test_damaged_index_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broker.sqlite3"
            db = storage.open_database({"broker_db_path": str(path)})
            db.execute("CREATE TABLE t(x)")
            db.execute("CREATE INDEX t_x ON t(x)")
            db.execute("INSERT INTO t VALUES (1)")
            self.assertIsNone(storage.database_problems(db))
            db.execute("PRAGMA writable_schema=ON")
            db.execute("DELETE FROM sqlite_master WHERE name='t_x'")
            db.execute("PRAGMA writable_schema=OFF")
            db.close()
            db = storage.open_database({"broker_db_path": str(path)})
            self.assertIsNotNone(storage.database_problems(db))
            db.close()

    def test_newer_schema_is_refused(self):
        db = storage.open_database({})
        db.execute(f"PRAGMA user_version={storage.SCHEMA_VERSION + 1}")
        with self.assertRaises(RuntimeError):
            storage.stamp_schema_version(db)

    def test_memory_database_without_path(self):
        db = storage.open_database({})
        db.execute("CREATE TABLE t(x)")


class NetworkTierTests(unittest.TestCase):
    def test_tiers(self):
        self.assertEqual(client_tier("127.0.0.1"), "local")
        self.assertEqual(client_tier("::1"), "local")
        self.assertEqual(client_tier("localhost"), "local")
        self.assertEqual(client_tier("100.64.1.2"), "local")
        self.assertEqual(client_tier("::ffff:127.0.0.1"), "local")
        self.assertIsNone(client_tier("8.8.8.8"))
        self.assertIsNone(client_tier("not-an-ip"))

    def test_lan_paths(self):
        for path in ("/v1/chat/completions", "/v1/models", "/v1/status", "/healthz"):
            self.assertTrue(lan_path_allowed(path), path)
        for path in ("/v1/queue/jobs", "/mcp/", "/mcp", "/v1/leases", "/v1/gpu-reservations", "/v1/model/unload", "/v1/batches"):
            self.assertFalse(lan_path_allowed(path), path)


if __name__ == "__main__":
    unittest.main()
