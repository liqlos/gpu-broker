import os
import sqlite3
import time
from pathlib import Path

SCHEMA_VERSION = 1
BACKUPS_KEPT = 7


def database_path(config):
    value = os.environ["GPU_BROKER_DB"] if "GPU_BROKER_DB" in os.environ else config.get("broker_db_path")
    return Path(value).expanduser() if value else None


def backup_database(path, keep=BACKUPS_KEPT):
    if not path.exists() or path.stat().st_size == 0:
        return None
    directory = path.parent / "backups"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{path.stem}-{time.strftime('%Y%m%d-%H%M%S')}.sqlite3"
    source = sqlite3.connect(str(path))
    try:
        destination = sqlite3.connect(str(target))
        try:
            source.backup(destination)
        finally:
            destination.close()
    finally:
        source.close()
    copies = sorted(directory.glob(f"{path.stem}-*.sqlite3"))
    for old in copies[:-keep] if keep > 0 else copies:
        old.unlink(missing_ok=True)
    return target


def open_database(config):
    path = database_path(config)
    if path is None:
        target = ":memory:"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        backup_database(path, int(config.get("broker_db_backups_kept", BACKUPS_KEPT)))
        target = str(path)
    db = sqlite3.connect(target, isolation_level=None, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    return db


def stamp_schema_version(db):
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        raise RuntimeError(f"Broker database schema {version} is newer than this broker supports ({SCHEMA_VERSION})")
    if version < SCHEMA_VERSION:
        db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")


def database_problems(db):
    try:
        found = [row[0] for row in db.execute("PRAGMA integrity_check(5)")]
    except sqlite3.DatabaseError as exc:
        return str(exc)
    return None if found == ["ok"] else "; ".join(found)
