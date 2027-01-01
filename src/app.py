import asyncio
from typing import Annotated, Literal, NotRequired, TypedDict
import codecs
import collections
import contextlib
import copy
import hashlib
import json
import os
import re
import ipaddress
import report_flags
import storage
import signal
import sqlite3
import subprocess
import shutil
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RUNNER_NAMES = {"pi": "Pi", "opencode": "OpenCode"}

import agent_mcp
import runners

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field
from docker_runtime import DockerRuntime, DockerRuntimeError
from batch import BatchManager
from gpu_queue import GpuQueue
import card_share
import children
import inventory
from shared import Shared, off_loop
from resources import Policy
import agent_units
import power
import config_loader
import metrics as metrics_module
import usage_log as usage_module
from engines import count_image_parts, engine_for, engine_named, llamacpp_template_body, exact_context_pool
from reasoning import default_output_tokens, normalize_reasoning_level, normalize_temperature

TASK_SUMMARY_DESCRIPTION = "Widget title in 'Project: Short action' format, e.g. 'High Steel: Check build queue'. Use the project or managing session's short name (up to 20 characters), followed by a specific action. One line, up to 64 characters total. Omit secrets and the full prompt."


class MCPAgentTask(TypedDict):
    task: str
    task_summary: Annotated[str, Field(description=TASK_SUMMARY_DESCRIPTION)]
    workspace: NotRequired[str]
    files: NotRequired[list[str]]
    test_command: NotRequired[str]


def checked_task_summary(value):
    if isinstance(value, str) and len(value.splitlines()) == 1:
        project, separator, action = value.partition(":")
        project, action = project.strip(), action.strip()
        title = f"{project}: {action}"
        if separator and 1 <= len(project) <= 20 and action and len(title) <= 64:
            return title
    raise HTTPException(422, {"code": "invalid_task_summary", "message": TASK_SUMMARY_DESCRIPTION})


ENGINE_BUSY_CODES = ("engine_busy_protected", "engine_no_room")


class EngineBusy(Exception):
    def __init__(self, code, retry_after):
        super().__init__(code)
        self.code = code
        self.retry_after = retry_after


QUEUE_LIMITS = ("conversation_seats", "context_pool", "context_guarantee", "seat_window_busy", "engine_busy_protected", "max_num_seqs", "measured_kv_capacity", "owner_priority", "lease_sequence_limit")
WAITABLE_LIMITS = ("seat_window_busy", "measured_kv_capacity", "max_num_seqs", "owner_priority", "lease_sequence_limit", "conversation_seats", "context_pool", "context_guarantee", "guarantee_growth", "engine_busy_protected")
GROWTH_DEFAULTS = {"agent_guarantee_tokens": config_loader.AGENT_GUARANTEE_TOKENS, "agent_ceiling_tokens": 409600, "session_guarantee_tokens": 65536, "batch_reserve_tokens": 65536, "context_headroom_tokens": 32768, "context_start_extra_tokens": 65536, "context_grow_step_tokens": 65536, "growth_free_buffer_tokens": 81920, "compacted_context_tokens": 32768, "reclaim_cooldown_seconds": 600, "reclaim_max_per_run": 3, "guarantee_wait_seconds": 30, "guarantee_pass_seconds": 120}
import pi_agent
from opencode_agent import agent_config, clean_config_home, cloud_agent_config, parse_events, run_facts, worker_prompt as opencode_worker_prompt


CONFIG_PATH = Path(os.environ.get("GPU_BROKER_CONFIG", ROOT / "config"))
CONFIG_BASE = CONFIG_PATH.resolve().parent if CONFIG_PATH.is_dir() else ROOT
try:
    CONFIG = config_loader.load_checked(CONFIG_PATH, base=CONFIG_BASE)
except config_loader.ConfigError as exc:
    sys.exit("Broker configuration is invalid:\n  " + "\n  ".join(exc.problems))
SOURCE_VERSION = config_loader.source_version(ROOT)


def gpu_memory_budget(total_bytes, driver_used_bytes, external_bytes, reserve_fraction=0.3):
    if total_bytes is None or driver_used_bytes is None or external_bytes is None:
        return {"known": False, "external_reserve_bytes": None, "target_llm_bytes": None, "available_llm_bytes": None}
    total_bytes = max(0, int(total_bytes))
    driver_used_bytes = max(0, int(driver_used_bytes))
    external_bytes = max(0, int(external_bytes))
    ratio = Fraction(str(reserve_fraction))
    external_reserve_bytes = (external_bytes * ratio.numerator + ratio.denominator - 1) // ratio.denominator
    target_llm_bytes = max(0, total_bytes - external_bytes - external_reserve_bytes)
    llm_and_system_used_bytes = max(0, driver_used_bytes - external_bytes)
    return {
        "known": True,
        "external_reserve_bytes": external_reserve_bytes,
        "target_llm_bytes": target_llm_bytes,
        "available_llm_bytes": max(0, target_llm_bytes - llm_and_system_used_bytes),
        "llm_and_system_used_bytes": llm_and_system_used_bytes,
    }


def retryable_acquisition_error(exc):
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    if isinstance(exc.detail, str) and exc.detail.startswith(("Managed container failed to start:", "Timed out waiting for managed container")):
        return False
    if "retryable" in detail:
        return bool(detail["retryable"])
    return bool(detail.get("retryable")) or exc.status_code == 503


class LeaseRequest(BaseModel):
    owner: str = Field(min_length=1, max_length=100)
    kind: str = Field(pattern="^(agent|video)$")
    model_name: str | None = Field(default=None, max_length=200)
    request_id: str | None = Field(default=None, pattern="^[0-9a-f]{32}$")
    requested_agents: int = Field(default=1, ge=1, le=32)
    context_length: int | None = Field(default=None, ge=1, le=1048576)
    context_mode: str = Field(default="fixed", pattern="^(fixed|remaining|share_remaining)$")
    ttl_seconds: int = Field(default=300, ge=15, le=21600)


class Renewal(BaseModel):
    ttl_seconds: int = Field(default=300, ge=15, le=21600)


class PhotoReservationRequest(BaseModel):
    owner: str = Field(min_length=1, max_length=100)
    ttl_seconds: int = Field(default=900, ge=15, le=21600)
    reservation_id: str | None = Field(default=None, pattern="^[0-9a-f]{32}$")
    # Host RAM the studio app needs free (MemAvailable) before it may start. The
    # broker unloads its own model first, then waits up to ram_wait_seconds while
    # the reservation already holds admission, so nothing else starts meanwhile.
    min_available_ram_gb: float | None = Field(default=None, ge=0, le=1024)
    ram_wait_seconds: int = Field(default=0, ge=0, le=600)
    gpus: list[int] | None = Field(default=None, min_length=1, max_length=16)
    vram_mb: int | None = Field(default=None, ge=1, le=1048576)
    shareable: bool = False
    reservation_class: Literal["now", "normal", "background"] = "normal"


def resolve_gpu_indices(configured):
    if configured != "auto":
        return configured, []
    detected = inventory.probe_gpus()
    if not detected:
        raise ValueError('gpu_indices = "auto" found no GPUs (nvidia-smi gave none); list the cards in broker.toml')
    return [gpu["index"] for gpu in detected], detected


class PhotoRamPending(HTTPException):
    """RAM is still short after one wait. The reservation stays 'starting' (admission
    closed, expiry renewed) so the caller can POST the same reservation_id again
    without a gap in which other work could start."""


class PhotoReservationReleaseRequest(BaseModel):
    owner: str = Field(min_length=1, max_length=100)


class PhotoReservationPartialRelease(BaseModel):
    owner: str | None = Field(default=None, min_length=1, max_length=100)
    gpus: list[int] | None = Field(default=None, min_length=1, max_length=16)


class RuntimeMaintenanceRequest(BaseModel):
    owner: str = Field(min_length=1, max_length=100)
    maintenance_id: str = Field(pattern="^[0-9a-f]{32}$")
    ttl_seconds: int = Field(default=180, ge=15, le=300)


class RuntimeMaintenanceRenewal(BaseModel):
    ttl_seconds: int = Field(default=180, ge=15, le=300)



class Broker:
    power = None
    gpu_index = 0
    gpu_indices = (0,)
    gpu_selector = "0"

    def __init__(self, config):
        self.config = config
        self.client = None
        self.db = storage.open_database(config)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS leases (
                id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                kind TEXT NOT NULL,
                model_name TEXT,
                requested_agents INTEGER NOT NULL,
                context_length INTEGER,
                expires REAL NOT NULL,
                state TEXT NOT NULL,
                created REAL NOT NULL,
                updated REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lease_id TEXT,
                event TEXT NOT NULL,
                payload TEXT NOT NULL,
                created REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS agent_jobs (
                id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                workspace TEXT NOT NULL,
                lease_id TEXT,
                pid INTEGER,
                state TEXT NOT NULL,
                progress TEXT,
                result TEXT,
                error TEXT,
                worktree_path TEXT,
                branch TEXT,
                created REAL NOT NULL,
                updated REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_kv_cache (
                container_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                capacity_tokens INTEGER NOT NULL,
                measured REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS photo_gpu_reservations (
                id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                expires REAL NOT NULL,
                state TEXT NOT NULL,
                created REAL NOT NULL,
                updated REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runtime_maintenance_reservations (
                id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                expires REAL NOT NULL,
                state TEXT NOT NULL,
                created REAL NOT NULL,
                updated REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS seat_windows (
                seat TEXT PRIMARY KEY,
                model_name TEXT,
                lease_id TEXT,
                state TEXT NOT NULL,
                updated REAL NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS active_runtime_maintenance_reservation ON runtime_maintenance_reservations(state) WHERE state='active';
        """)
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(agent_jobs)").fetchall()}
        for name in ("worktree_path", "branch", "unit", "spec", "request"):
            if name not in columns:
                self.db.execute(f"ALTER TABLE agent_jobs ADD COLUMN {name} TEXT")
        for name, data_type in (("idempotency_key", "TEXT"), ("request_hash", "TEXT"), ("context_length", "INTEGER"), ("task_summary", "TEXT"), ("context_mode", "TEXT NOT NULL DEFAULT 'fixed'")):
            if name not in columns:
                self.db.execute(f"ALTER TABLE agent_jobs ADD COLUMN {name} {data_type}")
        lease_columns = {row["name"] for row in self.db.execute("PRAGMA table_info(leases)").fetchall()}
        for name, data_type in (("context_mode", "TEXT NOT NULL DEFAULT 'fixed'"), ("context_grant", "INTEGER"), ("grant_page_tokens", "INTEGER")):
            if name not in lease_columns:
                self.db.execute(f"ALTER TABLE leases ADD COLUMN {name} {data_type}")
        self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS agent_jobs_idempotency_key ON agent_jobs(idempotency_key) WHERE idempotency_key IS NOT NULL")
        storage.stamp_schema_version(self.db)
        self.metrics = metrics_module.MetricsStore(self.db)
        self.note_background("database", storage.database_problems(self.db))
        self.metric_slot_previous = {}
        self.speed = metrics_module.SpeedMeter()
        self.pair_meter = metrics_module.PairMeter()
        self.lock = asyncio.Lock()
        self.model_start_lock = asyncio.Lock()
        self.calls = {}
        self.inference_reservations = {}
        self.agent_tasks = {}
        self.cloud_tasks = {}
        self.shared_lease_tasks = {}
        self.agent_processes = {}
        self.agent_leases = {}
        self.lease_client_models = {}
        self.offload_restarts = 0
        self.kv_capacity_by_instance = {}
        self.kv_capacity_by_model = {}
        self.model_cache = {}
        self.model_cache_ttl_seconds = 10.0
        self.external_snapshot = {"available": False, "external_memory_bytes": 0}
        self.external_lock = threading.Lock()
        self.photo_release_refresh_tasks = {}
        self.external_pressure_active = False
        self.external_pressure_leases = set()
        self.pressure_sampled_monotonic = 0.0
        self.pressure_telemetry_available = False
        self.pressure_refresh_lock = asyncio.Lock()
        self.budget_revision = 0
        self.external_sample_revision = 0
        self.model_state = "idle"
        self.model_ready = False
        self.ready_container_id = None
        self.startup_probe_task = None
        self.draining = False
        self.drain_owner = None
        self.last_model_activity = time.monotonic()
        self.backend_recovery_lock = asyncio.Lock()
        self.backend_recovery_state = "idle"
        self.backend_recovery_attempt = 0
        self.backend_recovery_after = 0.0
        self.capacity_changed = asyncio.Event()
        self.owner_waiting = 0
        self.max_agent_leases = int(config.get("max_agent_leases", 64))
        self.timeout = float(config.get("model_start_timeout_seconds", 300))
        runtime = config.get("container_runtime") or {}
        configured = config["gpu_indices"] if "gpu_indices" in config else [config.get("gpu_index", 0)]
        configured, self.detected_gpus = resolve_gpu_indices(configured)
        if not isinstance(configured, list) or not configured:
            raise ValueError("gpu_indices must be a non-empty list")
        self.gpu_indices = [int(item) for item in configured]
        if len(set(self.gpu_indices)) != len(self.gpu_indices) or min(self.gpu_indices) < 0:
            raise ValueError("gpu_indices must be unique non-negative integers")
        self.gpu_index = self.gpu_indices[0]
        self.gpu_selector = ",".join(map(str, self.gpu_indices))
        self._ensure_card_schema()
        self.power = power.configured(self)
        active_photo = self._active_full_photo_reservation()
        active_maintenance = self._active_runtime_maintenance()
        if active_photo and active_maintenance:
            self.draining = True
            self.drain_owner = "reservation-conflict"
        elif active_maintenance:
            self.draining = True
            self.drain_owner = self.runtime_maintenance_drain_owner(active_maintenance["id"])
        elif active_photo:
            self.draining = True
            self.drain_owner = active_photo["id"]
        self.docker = DockerRuntime(runtime.get("executable", "/usr/bin/docker"), config.get("docker_command_timeout_seconds", 30))
        self.docker_available = False
        self.runtime_error = None
        self.runtime_gpu_baseline = {}

    @property
    def shared(self):
        shared = self.__dict__.get("_shared")
        if shared is None:
            shared = self.__dict__["_shared"] = Shared()
        return shared

    def uses_docker(self):
        return getattr(self, "config", {}).get("runtime_backend") == "docker"

    def machine_paths(self):
        paths = []
        for spec in ((self.config.get("container_runtime") or {}).get("models") or {}).values():
            for mount in spec.get("mounts") or []:
                if mount.get("type", "bind") == "bind" and mount.get("source") and mount["source"] not in paths:
                    paths.append(mount["source"])
        for key in ("agent_worktree_root", "broker_db_path"):
            value = self.config.get(key)
            if value:
                path = str(Path(value).parent) if key == "broker_db_path" else value
                if path not in paths:
                    paths.append(path)
        return paths

    def probe_machine(self):
        machine = inventory.probe(self.machine_paths())
        machine["gpus"] = [gpu for gpu in machine["gpus"] if gpu["index"] in self.gpu_indices] or [{"index": gpu, "name": "unknown", "memory_mb": None} for gpu in self.gpu_indices]
        self.machine = machine
        return machine

    def card_total_mb(self, card):
        machine = self.__dict__.get("machine") or {"gpus": self.__dict__.get("detected_gpus") or []}
        return inventory.card_memory(machine, card)

    def model_paths(self, name):
        spec = ((self.config.get("container_runtime") or {}).get("models") or {}).get(name) or {}
        return [mount["source"] for mount in spec.get("mounts") or [] if mount.get("type", "bind") == "bind" and mount.get("source")]

    def model_requirement_problems(self, name, machine):
        spec = ((self.config.get("container_runtime") or {}).get("models") or {}).get(name) or {}
        return inventory.check(name, spec.get("requires"), machine, self.model_gpus(name), self.model_paths(name))

    def model_gpus(self, name):
        spec = ((self.config.get("container_runtime") or {}).get("models") or {}).get(name) or {}
        configured = spec.get("gpu_indices")
        return [int(item) for item in configured] if configured else list(self.gpu_indices)

    def scope_gpus(self):
        override = getattr(self, "scope_override", None)
        if override:
            return list(override)
        active = getattr(self, "active_model", None)
        return self.model_gpus(active) if active else list(self.gpu_indices)

    def configured_models(self):
        return list(self.config.get("codex_model_names", []))

    def lease_accepts_model(self, lease_id, model_name, requested):
        return self.canonical_model(requested) in (None, model_name, getattr(self, "lease_client_models", {}).get(lease_id))

    def canonical_model(self, name):
        aliases = self.config.get("model_aliases") or {}
        if isinstance(name, str) and name in aliases:
            return aliases[name]
        return name

    def public_context_windows(self, name):
        spec = ((self.config.get("container_runtime") or {}).get("models") or {}).get(name) or {}
        ceiling = int(spec.get("max_context_tokens") or 0)
        seats = max(1, int(spec.get("max_concurrency") or 1))
        pool = int(getattr(self, "kv_capacity_by_model", {}).get(name) or spec.get("kv_pool_tokens") or ceiling * seats)
        if not ceiling or not pool:
            return None
        limits = {"max-model-len": ceiling, "max-num-seqs": seats}
        pool = self.window_pool(name, pool)
        return {"default": self.session_default_window(limits, pool, name), "largest": self.ledger_largest(ceiling, pool), "pool": pool}

    def model_public_info(self, name):
        spec = ((self.config.get("container_runtime") or {}).get("models") or {}).get(name) or {}
        context = engine_for(spec).public_context(self, spec) if spec else None
        info = {"display_name": self.model_label(name, True), "backend": spec.get("backend"), "context_length": context, "max_concurrency": spec.get("max_concurrency")}
        vision = engine_for(spec).sees_images(spec) if spec else None
        if vision is not None:
            info["input_modalities"] = ["text", "image"] if vision else ["text"]
        return {key: value for key, value in info.items() if value is not None}

    def primary_model_name(self):
        names = self.configured_models()
        active = getattr(self, "active_model", None)
        if active in names:
            return active
        return names[0] if names else None

    def model_option(self, name, key, default=None):
        spec = (self.config.get("container_runtime") or {}).get("models", {}).get(name) or {}
        value = spec.get(key)
        return default if value is None else value

    def known_idle(self, name):
        cached = self.known_container(name)
        return cached is not None and not self.model_view(name, cached[1])["replicas"]

    async def evict_other_models(self, keep):
        if self.serving_model(keep) and all(self.known_idle(other) for other in self.configured_models() if other != keep):
            return
        async with self.model_start_lock:
            for other in self.configured_models():
                if other == keep:
                    continue
                if any(lease["model_name"] == other for lease in self.active_leases()):
                    continue
                async with self.lock:
                    for key, seat in list(self.seats.items()):
                        if seat["model"] == other and not seat.get("pinned"):
                            self.seat_drop_idle(key)
                loaded = await self.model(other)
                if loaded.get("replicas"):
                    self.model_state = "unloading"
                    await self.set_replicas(loaded, 0)
                    await self.wait_model(other, False)
                    self.model_state = "idle"

    async def unload_all_models(self):
        for name in self.configured_models():
            model = await self.model(name)
            if model.get("replicas", 0):
                self.model_state = "unloading"
                await self.set_replicas(model, 0)
                await self.wait_model(name, False)

    async def inject_backend_auth(self, request):
        if request.url.host not in ("127.0.0.1", "localhost"):
            return
        for spec in ((self.config.get("container_runtime") or {}).get("models") or {}).values():
            key_file = spec.get("api_key_file")
            if key_file and int(spec.get("host_port", -1)) == request.url.port and "authorization" not in request.headers:
                request.headers["Authorization"] = "Bearer " + Path(key_file).read_text().strip()
                return

    def model_has_vision(self, name):
        spec = ((self.config.get("container_runtime") or {}).get("models") or {}).get(name)
        return bool(spec and engine_for(spec).sees_images(spec))

    def require_supported_input(self, name, body):
        spec = ((self.config.get("container_runtime") or {}).get("models") or {}).get(name)
        if spec and engine_for(spec).sees_images(spec) is False and count_image_parts(body.get("messages")):
            message = f"{self.model_label(name, True)} does not accept images. Send text only, or remove the images from the conversation."
            raise HTTPException(400, {"error": {"message": message, "type": "invalid_request_error", "param": "messages", "code": "image_input_not_supported"}, "code": "image_input_not_supported"})

    def container_spec(self, name):
        models = (self.config.get("container_runtime") or {}).get("models") or {}
        if name not in models:
            raise HTTPException(404, f"Managed container is not configured: {name}")
        return models[name]

    async def gpu_memory_snapshot(self, gpus=None):
        gpus = list(gpus) if gpus else self.scope_gpus()
        try:
            children.refuse_while_hanging("nvidia-smi")
            process = await asyncio.create_subprocess_exec(
                "nvidia-smi",
                "-i",
                ",".join(map(str, gpus)),
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                output, _ = await children.communicate(process, "nvidia-smi", 8)
            except asyncio.TimeoutError:
                raise TimeoutError("nvidia-smi timed out")
            text = output.decode("utf-8", "replace").strip()
            if process.returncode:
                raise RuntimeError(text[-1000:])
            rows = [line.strip() for line in text.splitlines() if line.strip()]
            if len(rows) != len(gpus):
                self.runtime_gpu_error = f"Expected {len(gpus)} GPU rows from nvidia-smi, received {len(rows)}"
                return None
            names, total_bytes, used_bytes, min_free = [], 0, 0, None
            free_by_index = {}
            for position, row in enumerate(rows):
                name, total, used = [item.strip() for item in row.split(",", 2)]
                names.append(name)
                total_bytes += int(total) * 1024 * 1024
                used_bytes += int(used) * 1024 * 1024
                free = max(0, int(total) - int(used)) * 1024 * 1024
                free_by_index[gpus[position]] = free
                min_free = free if min_free is None else min(min_free, free)
            self.gpu_free_by_index = free_by_index
            self.gpu_min_free_bytes = min_free
            name = " + ".join(names)
            self.runtime_gpu_error = None
            snapshot = {"name": name, "total_bytes": total_bytes, "used_bytes": used_bytes, "free_bytes": max(0, total_bytes - used_bytes), "free_by_index": free_by_index}
            self.__dict__.setdefault("gpu_memory_known", {})[tuple(gpus)] = (time.monotonic(), snapshot)
            return snapshot
        except (OSError, TimeoutError, RuntimeError, ValueError) as exc:
            self.runtime_gpu_error = str(exc)[:1000]
            return None

    async def wait_gpu_release(self, model_name):
        baseline = self.runtime_gpu_baseline.pop(model_name, None)
        if not baseline:
            return
        previous_override = getattr(self, "scope_override", None)
        self.scope_override = baseline.get("gpus") or self.model_gpus(model_name)
        self.external_snapshot = {**self.external_snapshot, "sampled_monotonic": 0}
        try:
            await self.wait_gpu_release_scoped(baseline)
        finally:
            self.scope_override = previous_override
            self.external_snapshot = {**self.external_snapshot, "sampled_monotonic": 0}

    async def wait_gpu_release_scoped(self, baseline):
        deadline = time.monotonic() + float(self.config.get("gpu_release_timeout_seconds", 45))
        allowance = int(self.config.get("gpu_release_tolerance_bytes", 536870912))
        while time.monotonic() < deadline:
            snapshot = await self.gpu_memory_snapshot()
            external = await self.observe_external()
            if snapshot and external.get("available"):
                extra_external = max(0, int(external.get("external_memory_bytes") or 0) - baseline["external_memory_bytes"])
                if snapshot["used_bytes"] <= baseline["used_bytes"] + extra_external + allowance:
                    return
            await asyncio.sleep(2)
        snapshot = await self.gpu_memory_snapshot()
        if not snapshot:
            raise HTTPException(503, "Cannot verify GPU memory after managed container stop")
        extra_external = max(0, int(self.external_snapshot.get("external_memory_bytes") or 0) - baseline["external_memory_bytes"])
        if snapshot["used_bytes"] > baseline["used_bytes"] + extra_external + allowance:
            raise HTTPException(504, f"Managed container stopped but GPU memory did not return to its baseline: {snapshot['used_bytes']} bytes used")

    def move_adopted_agents(self, adopted):
        managed = self.config.get("managed_models", [])
        replacement = self.resolve_agent_model(None)
        moved = {}
        for agent_id, row in list(adopted.items()):
            spec = json.loads(row["spec"])
            previous = spec.get("model_name")
            if previous in managed or not replacement or replacement not in managed:
                continue
            limit = int(self.container_spec(replacement).get("max_context_tokens") or self.backend_limits({"name": replacement}).get("max-model-len") or 0)
            if limit < 2048:
                continue
            spec["model_name"] = replacement
            spec.setdefault("client_model", previous)
            spec["context_length"] = min(int(spec.get("context_length") or limit), limit)
            if spec.get("growth"):
                growth = spec["growth"]
                for name in ("ceiling", "largest", "start", "guarantee"):
                    if growth.get(name) is not None:
                        growth[name] = min(int(growth[name]), limit)
            self.db.execute("UPDATE agent_jobs SET spec=?,context_length=MIN(COALESCE(context_length,?),?) WHERE id=?", (json.dumps(spec), limit, limit, agent_id))
            if row["lease_id"]:
                self.db.execute("UPDATE leases SET model_name=?,context_length=MIN(COALESCE(context_length,?),?) WHERE id=?", (replacement, limit, limit, row["lease_id"]))
                self.db.execute("UPDATE seat_windows SET model_name=? WHERE lease_id=?", (replacement, row["lease_id"]))
                moved[row["lease_id"]] = limit
            self.job_event(agent_id, "running", f"moved from {previous} to {replacement} after the broker restarted")
            adopted[agent_id] = {**dict(row), "spec": json.dumps(spec)}
        return moved

    def fit_moved_seats(self, moved):
        for key, seat in self.seats.items():
            limit = moved.get(seat.get("lease_id"))
            if limit is None:
                continue
            seat["window"] = min(int(seat["window"]), limit)
            seat["committed"] = self.ledger_round(seat["window"])
            for name in ("ceiling", "largest", "start", "guarantee"):
                if seat.get(name) is not None:
                    seat[name] = min(int(seat[name]), limit)
            if seat.get("target") is not None:
                seat["target"] = min(int(seat["target"]), seat["window"])
            growth = self.agent_growth.get(seat.get("lease_id"))
            if growth:
                growth.update({name: seat[name] for name in ("ceiling", "largest", "start", "guarantee") if seat.get(name) is not None})
            self.seat_save(key, seat)

    def clear_unstarted_agent(self, agent_id, repo_root):
        worktree_path = Path(self.config.get("agent_worktree_root") or ROOT / "var" / "agents" / "worktrees") / agent_id
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            if worktree_path.exists():
                subprocess.run(["git", "-C", repo_root, "worktree", "remove", "--force", str(worktree_path)], capture_output=True, timeout=60)
                shutil.rmtree(worktree_path, ignore_errors=True)
            subprocess.run(["git", "-C", repo_root, "worktree", "prune"], capture_output=True, timeout=60)
            subprocess.run(["git", "-C", repo_root, "branch", "-D", f"codex-agent-{agent_id}"], capture_output=True, timeout=10)
        shutil.rmtree(self.pi_agent_dir(agent_id), ignore_errors=True)

    async def start(self):
        self.model_ready = False
        self.ready_container_id = None
        now = time.time()
        self.shutting_down = False
        rows = self.db.execute("SELECT id,state,pid,unit,spec,lease_id,workspace,request FROM agent_jobs WHERE state IN ('queued','acquiring','starting','running','cancel_requested')").fetchall()
        adopted = {}
        for row in rows:
            if row["unit"] and row["spec"] and row["state"] in ("starting", "running"):
                handle = agent_units.attach_unit(row["id"], self.agent_unit_root())
                if handle.exit_code() is not None or await handle.active():
                    adopted[row["id"]] = row
        requeued = {}
        for row in rows:
            if row["id"] in adopted or row["state"] not in ("queued", "acquiring", "starting") or not row["request"]:
                continue
            if not await agent_units.attach_unit(row["id"], self.agent_unit_root()).active():
                requeued[row["id"]] = row
        for row in rows:
            if row["id"] not in adopted and self.stop_orphan_agent_process(row["pid"], row["id"]):
                self.job_event(row["id"], "orphan_process_stopped", "broker restarted")
        moved = self.move_adopted_agents(adopted)
        for row in adopted.values():
            client_model = json.loads(row["spec"]).get("client_model")
            if client_model and row["lease_id"]:
                self.__dict__.setdefault("lease_client_models", {})[row["lease_id"]] = client_model
        keep_agents = (*adopted, *requeued)
        keep_leases = tuple(row["lease_id"] for row in adopted.values() if row["lease_id"])
        lease_filter = f" AND id NOT IN ({','.join('?' for _ in keep_leases)})" if keep_leases else ""
        agent_filter = f" AND id NOT IN ({','.join('?' for _ in keep_agents)})" if keep_agents else ""
        self.db.execute("UPDATE leases SET state='interrupted',updated=? WHERE state IN ('starting','active','evicting','expiring')" + lease_filter, (now, *keep_leases))
        if keep_leases:
            self.db.execute(f"UPDATE leases SET state='active',expires=?,updated=? WHERE id IN ({','.join('?' for _ in keep_leases)})", (now + float(self.config.get("agent_lease_ttl_seconds", 900)), now, *keep_leases))
        self.db.execute("UPDATE agent_jobs SET state='interrupted',progress='broker restarted',error='Broker restarted; saved worktree retained',updated=? WHERE state IN ('queued','acquiring','starting','running','cancel_requested')" + agent_filter, (now, *keep_agents))
        for row in rows:
            if row["id"] not in adopted and row["id"] not in requeued:
                self.job_event(row["id"], "interrupted", "broker restarted")
        self.restore_seats(set(keep_leases))
        self.fit_moved_seats(moved)
        for agent_id, row in requeued.items():
            self.clear_unstarted_agent(agent_id, row["workspace"])
            self.db.execute("UPDATE agent_jobs SET state='queued',progress='requeued after a broker restart',error=NULL,lease_id=NULL,pid=NULL,unit=NULL,spec=NULL,worktree_path=NULL,branch=NULL,updated=? WHERE id=?", (now, agent_id))
            self.job_event(agent_id, "queued", "requeued after a broker restart")
        for agent_id, row in adopted.items():
            spec = json.loads(row["spec"])
            self.job_event(agent_id, "adopted", "broker restarted; agent unit still running")
            self.agent_tasks[agent_id] = asyncio.create_task(self.run_agent(agent_id, "", row["workspace"], spec.get("model_name"), spec.get("context_length"), [], spec.get("test_command"), spec.get("reasoning_level"), adopt=spec))
        for agent_id, row in requeued.items():
            self.agent_tasks[agent_id] = asyncio.create_task(self.resume_agent(agent_id, row["workspace"], json.loads(row["request"])))
        shared = {}
        for agent_id, row in adopted.items():
            held_id = json.loads(row["spec"]).get("shared_lease_id")
            if held_id:
                shared.setdefault(held_id, []).append(agent_id)
        for held_id, task_ids in shared.items():
            monitor = asyncio.create_task(self.release_shared_lease_after_agents(held_id, task_ids))
            self.__dict__.setdefault("shared_lease_tasks", {})[held_id] = monitor
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(60, connect=5), trust_env=False, event_hooks={"request": [self.inject_backend_auth]})
        if self._active_runtime_maintenance():
            self.docker_available = False
            self.model_state = "idle"
            return
        try:
            await self.docker.info()
            self.docker_available = True
            self.runtime_error = None
            name = None
            model = None
            for candidate in self.configured_models():
                loaded = await self.model(candidate)
                if loaded.get("replicas") or name is None:
                    name, model = candidate, loaded
                if loaded.get("replicas"):
                    break
            self.active_model = name if model and model.get("replicas") else None
            reservation = self._active_full_photo_reservation()
            partial = [item for item in self._active_photo_reservations() if not self._full_reservation(item)]
            if reservation:
                self.draining = True
                self.drain_owner = reservation["id"]
                await self._unload_model_for_photo()
            else:
                for item in partial:
                    await self._unload_model_for_photo(item["gpus"])
                self.model_state = "loading" if model and model.get("replicas") and not self.model_reservation_conflicts(name) else "idle"
            if model and model.get("replicas") and not reservation and not self.model_reservation_conflicts(name):
                self.startup_probe_task = asyncio.create_task(self.reconcile_warm_model(name))
        except (OSError, TimeoutError, DockerRuntimeError) as exc:
            self.docker_available = False
            self.runtime_error = str(exc)[:1000]
            self.model_state = "error"

    async def reconcile_warm_model(self, model_name):
        try:
            async with self.model_start_lock:
                await self.wait_model(model_name, True)
        except asyncio.CancelledError:
            raise
        except (HTTPException, OSError, TimeoutError, DockerRuntimeError):
            self.model_state = "ready" if self.model_ready else "error"

    def record_external_sample(self, sample):
        now = time.monotonic()
        with self.external_lock:
            self.external_sample_revision = getattr(self, "external_sample_revision", 0) + 1
            self.external_snapshot = getattr(self, "external_snapshot", {"available": False, "external_memory_bytes": None})
            prior = (self.external_snapshot.get("available"), self.external_snapshot.get("external_memory_bytes"))
            if sample.get("available"):
                self.external_snapshot = {**sample, "sampled_monotonic": now, "sample_revision": self.external_sample_revision}
            else:
                self.external_snapshot = {**sample, "available": False, "sampled_monotonic": now, "sample_revision": self.external_sample_revision}
            current = (self.external_snapshot.get("available"), self.external_snapshot.get("external_memory_bytes"))
            if current != prior:
                self.revise_budget()
        return self.external_snapshot

    async def sample_external(self):
        task = getattr(self, "external_sample_task", None)
        if task is None or task.done():
            async def collect():
                started = time.monotonic()
                scope = self.scope_gpus()
                try:
                    self.sampling_scope = scope
                    sample = await asyncio.to_thread(self.external_gpu)
                    sample = {**sample, "gpus": scope}
                except Exception as exc:
                    sample = {"available": False, "external_busy": None, "error": str(exc)[:300], "error_code": type(exc).__name__}
                sample = {**sample, "collector_duration_ms": round((time.monotonic() - started) * 1000, 3)}
                return self.record_external_sample(sample)

            task = asyncio.create_task(collect())
            self.external_sample_task = task
        try:
            return await asyncio.shield(task)
        finally:
            if task.done() and getattr(self, "external_sample_task", None) is task:
                self.external_sample_task = None

    async def sample_metrics_once(self, now=None):
        now = time.time() if now is None else now
        agent_rates = None
        active = list(self.inference_reservations.values())
        values = {
            "requests_active": len(active),
            "reserved_tokens": sum(int(item["reserved_tokens"]) for item in active),
            "agents_running": self.db.execute("SELECT COUNT(*) FROM agent_jobs WHERE state IN ('starting','running')").fetchone()[0],
            "leases_active": self.db.execute("SELECT COUNT(*) FROM leases WHERE state IN ('starting','active')").fetchone()[0],
        }
        name = getattr(self, "active_model", None)
        if name and getattr(self, "model_ready", False):
            spec = self.container_spec(name)
            engine = engine_for(spec)
            if engine.slots_path and self.client:
                with contextlib.suppress(httpx.HTTPError, ValueError, KeyError, TypeError):
                    route = await self.route(name)
                    response = await self.client.get(route["base_url"] + engine.slots_path, timeout=3)
                    response.raise_for_status()
                    slot_values, self.metric_slot_previous = metrics_module.slot_numbers(response.json(), self.metric_slot_previous, now)
                    values.update(slot_values)
            counters = None
            if self.client:
                with contextlib.suppress(httpx.HTTPError, ValueError, KeyError, TypeError):
                    counters = await engine.read_counters(self, name, spec)
            rate, agent_rates = self.speed.sample(name, counters, values.get("generation_tps"), self.agent_leases, time.monotonic())
            values["generation_tps"] = rate
            if now - getattr(self, "metric_last_log_scan", 0) >= 60:
                since = now - getattr(self, "metric_last_log_scan", now - 60)
                self.metric_last_log_scan = now
                with contextlib.suppress(Exception):
                    text = await self.docker.run("logs", "--since", f"{int(since) + 5}s", spec["container_name"], check=False)
                    values["cache_restore_failures"] = metrics_module.count_cache_failures(text)
        self.widget_sample = (name, now, values.get("generation_tps"), agent_rates)
        self.metrics.record(values, now)
        return values

    async def sample_engine_snapshot(self):
        name = getattr(self, "active_model", None)
        if self.usage_log is None or not name or not getattr(self, "model_ready", False) or self.model_state != "ready" or not self.client:
            return
        spec = self.container_spec(name)
        route = await self.route(name)
        stats_url = spec.get("stats_url") or route["base_url"] + "/api/stats"
        stats = None
        try:
            response = await self.client.get(stats_url, timeout=2)
            if response.status_code == 200:
                stats = response.json()
        except (httpx.HTTPError, ValueError):
            pass
        entry = None
        with contextlib.suppress(httpx.HTTPError, ValueError, StopIteration, TypeError):
            response = await self.client.get(route["base_url"] + "/v1/models", timeout=2)
            served = spec.get("served_model_id", name)
            entry = next((item for item in response.json().get("data") or [] if item.get("id") == served), None)
        if stats is None and entry is None:
            return
        self.usage_emit("engine", usage_module.engine_snapshot_record(name, stats, entry))

    def note_background(self, name, error):
        failures = self.__dict__.setdefault("background_failures", {})
        previous = failures.get(name)
        if error is None:
            if failures.pop(name, None):
                print(f"Background work recovered: {name}", file=sys.stderr, flush=True)
            return
        failures[name] = {"error": error[:1000], "since": previous["since"] if previous else time.time(), "count": previous["count"] + 1 if previous else 1}
        if previous is None or previous["error"] != error[:1000]:
            print(f"Background work failed: {name}: {error[:1000]}", file=sys.stderr, flush=True)

    @contextlib.contextmanager
    def background(self, name):
        try:
            yield
        except Exception as exc:
            self.note_background(name, f"{type(exc).__name__}: {exc}")
        else:
            self.note_background(name, None)

    async def sample_pair(self, interval):
        attempt = metrics_module.autonomous_attempt(globals().get("job_queue"))
        if not attempt:
            self.pair_meter = metrics_module.PairMeter()
            return

        async def counter(port, key):
            try:
                reply = await self.client.get(f"http://127.0.0.1:{port}/metrics", timeout=1)
                reply.raise_for_status()
                return metrics_module.counter_total(reply.text, key)
            except (httpx.HTTPError, ValueError):
                return None

        endpoints = ((18081, 'vllm:generation_tokens_total'), (18083, 'qengine_generated_tokens_total'))
        totals = await asyncio.gather(*(counter(*endpoint) for endpoint in endpoints))
        self.pair_meter.sample(attempt, totals, time.monotonic(), 2 * interval)

    async def monitor_metrics(self):
        interval = float(self.config.get("metrics_interval_seconds", 5))
        if interval <= 0:
            return
        last_rollup = None
        last_snapshot = 0.0
        while True:
            if time.monotonic() - last_snapshot >= float(self.config.get("usage_snapshot_seconds", 60)):
                last_snapshot = time.monotonic()
                with self.background("engine_snapshot"):
                    await self.sample_engine_snapshot()
            with self.background("pair_sample"):
                await self.sample_pair(interval)
            with self.background("metrics_sample"):
                await self.sample_metrics_once()
            if last_rollup is None or time.monotonic() - last_rollup >= 3600:
                last_rollup = time.monotonic()
                with self.background("metrics_rollup"):
                    self.metrics.rollup()
            await asyncio.sleep(interval)

    async def monitor_external(self):
        interval = float(self.config.get("external_monitor_interval_seconds", 1))
        attribution_interval = float(self.config.get("external_attribution_interval_seconds", 5))
        last_attribution = 0.0
        while True:
            with contextlib.suppress(Exception):
                await self.expire_leases()
                self.discard_expired_results()
            if time.monotonic() - last_attribution >= attribution_interval:
                await self.sample_external()
                last_attribution = time.monotonic()
            if not self.draining and not self.docker_available and time.monotonic() - last_attribution >= attribution_interval:
                try:
                    await self.docker.info()
                    self.docker_available = True
                    self.runtime_error = None
                    self.model_state = "ready" if self.model_ready else "idle"
                except (OSError, TimeoutError, DockerRuntimeError) as exc:
                    self.runtime_error = str(exc)[:1000]
            with contextlib.suppress(Exception):
                await self.monitor_backend_recovery()
            with contextlib.suppress(Exception):
                await self.evaluate_external_pressure()
            idle_timeout = float(self.model_option(self.primary_model_name(), "idle_unload_seconds", self.config.get("model_idle_unload_seconds", 300)))
            if self.uses_docker() and idle_timeout >= 0 and not self.active_leases() and not self.agent_tasks and time.monotonic() - self.last_model_activity >= idle_timeout:
                with contextlib.suppress(Exception):
                    await self.unload_model(False, timeout=0)
            await asyncio.sleep(interval)

    async def monitor_backend_recovery(self):
        self._expire_runtime_maintenance()
        if self.draining:
            return
        if not self.uses_docker():
            return
        name = None
        demand = 0
        for candidate in self.configured_models():
            demand = self.db.execute("SELECT COUNT(*) FROM leases WHERE model_name=? AND state IN ('starting','active') AND expires>?", (candidate, time.time())).fetchone()[0]
            if demand:
                name = candidate
                break
        spec = (self.config.get("container_runtime") or {}).get("models", {}).get(name) or {}
        if not name or not spec or not engine_for(spec).fixed_limits:
            return
        if self.model_reservation_conflicts(name):
            return
        if not demand:
            self.backend_recovery_attempt = 0
            self.backend_recovery_state = "idle" if self.model_state != "error" else "error"
            return
        if self.external_pressure_active:
            self.backend_recovery_state = "recovering"
            self.model_state = "recovering"
            return
        if time.monotonic() < self.backend_recovery_after:
            return
        async with self.backend_recovery_lock:
            if time.monotonic() < self.backend_recovery_after:
                return
            container = await self.docker.inspect(spec["container_name"])
            if container and (container.get("State") or {}).get("Status") == "running":
                if self.model_ready and container.get("Id") == self.ready_container_id:
                    self.backend_recovery_attempt = 0
                    self.backend_recovery_state = "ready"
                    return
                self.backend_recovery_state = "recovering"
                self.model_state = "recovering"
                if self.model_start_lock.locked():
                    return
                try:
                    async with self.model_start_lock:
                        fresh = await self.docker.inspect(spec["container_name"])
                        if not fresh or (fresh.get("State") or {}).get("Status") != "running":
                            return
                        if self.model_ready and fresh.get("Id") == self.ready_container_id:
                            loaded = True
                        else:
                            loaded = await self.probe_model_ready(name, fresh)
                except (HTTPException, OSError, TimeoutError, DockerRuntimeError) as exc:
                    detail = exc.detail if isinstance(exc, HTTPException) and isinstance(exc.detail, dict) else {}
                    if detail.get("code") == "model_weights_offloaded" and detail.get("retryable"):
                        return
                    self.backend_recovery_attempt += 1
                    backoffs = self.config.get("backend_recovery_backoff_seconds", [2, 10, 30])
                    delay = float(backoffs[min(self.backend_recovery_attempt - 1, len(backoffs) - 1)]) if backoffs else 30.0
                    self.backend_recovery_after = time.monotonic() + max(1.0, delay)
                    final = isinstance(exc, HTTPException) and isinstance(exc.detail, dict) and exc.detail.get("retryable") is False
                    self.backend_recovery_state = "error" if final else "recovering"
                    self.model_state = self.backend_recovery_state
                    self.runtime_error = str(exc.detail if isinstance(exc, HTTPException) else exc)[:1000]
                    self.event(None, "BACKEND_RECOVERY_FAILED", model=name, attempt=self.backend_recovery_attempt, retry_after_seconds=delay, error=self.runtime_error)
                    return
                if loaded is None:
                    return
                self.backend_recovery_attempt = 0
                self.backend_recovery_after = 0.0
                self.backend_recovery_state = "ready"
                self.model_state = "ready"
                self.runtime_error = None
                self.event(None, "BACKEND_RECOVERED", model=name)
                return
            if container:
                labels = (container.get("Config") or {}).get("Labels") or {}
                if labels.get(self.config["container_runtime"]["managed_label"]) != "true":
                    self.backend_recovery_state = "error"
                    self.runtime_error = "Refused to recover a backend container not owned by the GPU broker"
                    return
            self.backend_recovery_state = "recovering"
            self.model_state = "recovering"
            try:
                async with self.model_start_lock:
                    fresh = await self.docker.inspect(spec["container_name"])
                    if fresh and (fresh.get("State") or {}).get("Status") == "running":
                        return
                    await self.set_replicas({"name": name}, 1)
                    await self.wait_model(name, True, timeout=float(self.model_option(name, "start_timeout_seconds", self.config.get("model_start_timeout_seconds", 600))))
                self.backend_recovery_attempt = 0
                self.backend_recovery_after = 0.0
                self.backend_recovery_state = "ready"
                self.model_state = "ready"
                self.runtime_error = None
                self.event(None, "BACKEND_RECOVERED", model=name)
            except (HTTPException, OSError, TimeoutError, DockerRuntimeError) as exc:
                self.backend_recovery_attempt += 1
                backoffs = self.config.get("backend_recovery_backoff_seconds", [2, 10, 30])
                delay = float(backoffs[min(self.backend_recovery_attempt - 1, len(backoffs) - 1)]) if backoffs else 30.0
                self.backend_recovery_after = time.monotonic() + max(1.0, delay)
                self.backend_recovery_state = "error" if self.backend_recovery_attempt >= int(self.config.get("backend_recovery_max_attempts", 3)) else "recovering"
                self.model_state = self.backend_recovery_state
                self.runtime_error = str(exc)[:1000]
                self.event(None, "BACKEND_RECOVERY_FAILED", model=name, attempt=self.backend_recovery_attempt, retry_after_seconds=delay, error=self.runtime_error)

    async def observe_external(self):
        with self.external_lock:
            stale = not self.external_snapshot.get("available") or tuple(self.external_snapshot.get("gpus") or ()) != tuple(self.scope_gpus()) or not self.external_snapshot.get("sampled_monotonic") or time.monotonic() - self.external_snapshot["sampled_monotonic"] > max(2.5, float(self.config.get("external_attribution_interval_seconds", 5)) * 1.5)
            snapshot = dict(self.external_snapshot)
        if stale:
            snapshot = await self.sample_external()
        return snapshot

    async def close(self):
        self.shutting_down = True
        probe = getattr(self, "startup_probe_task", None)
        if probe and not probe.done():
            probe.cancel()
            await asyncio.gather(probe, return_exceptions=True)
        shutdown_batches = [batch_id for batch_id, task in batch_manager.tasks.items() if not task.done() and not task.cancelling()]
        tasks = list(batch_manager.tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if shutdown_batches:
            now = time.time()
            interruption = json.dumps({"code": "broker_restarted"})
            for batch_id in shutdown_batches:
                self.db.execute("UPDATE inference_batch_items SET state='interrupted',error=?,updated=? WHERE batch_id=? AND state IN ('queued','running','cancelled')", (interruption, now, batch_id))
                self.db.execute("UPDATE inference_batches SET state='interrupted',updated=? WHERE id=? AND state IN ('running','cancelled')", (now, batch_id))
        processes = list(self.agent_processes.values())
        for process in processes:
            await self.terminate_agent_process(process)
        tasks = list(self.agent_tasks.values()) + list(self.cloud_tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self.config.get("unload_model_on_shutdown", False):
            for name in self.config.get("codex_model_names", []):
                with contextlib.suppress(Exception):
                    model = await self.model(name)
                    if model.get("replicas", 0):
                        await self.set_replicas(model, 0)
        if self.client:
            await self.client.aclose()
        self.db.close()

    @property
    def model_state(self):
        return self.__dict__.get("_model_state")

    @model_state.setter
    def model_state(self, value):
        previous = self.__dict__.get("_model_state")
        self.__dict__["_model_state"] = value
        if previous is not None and previous != value and "db" in self.__dict__:
            with contextlib.suppress(Exception):
                self.event(None, "MODEL_STATE", state=value, previous=previous)

    def event(self, lease_id, name, **payload):
        self.db.execute("INSERT INTO events(lease_id,event,payload,created) VALUES(?,?,?,?)", (lease_id, name, json.dumps(payload), time.time()))

    def revise_budget(self):
        self.budget_revision = getattr(self, "budget_revision", 0) + 1
        changed = getattr(self, "capacity_changed", None)
        if changed:
            self.capacity_changed = asyncio.Event()
            changed.set()

    def _ensure_card_schema(self):
        if self.__dict__.get("card_schema_ready"):
            return
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(photo_gpu_reservations)").fetchall()}
        if "runner" not in columns:
            self.db.execute("ALTER TABLE photo_gpu_reservations ADD COLUMN runner TEXT")
        if "gpus" not in columns:
            self.db.execute("ALTER TABLE photo_gpu_reservations ADD COLUMN gpus TEXT")
        if "vram_mb" not in columns:
            self.db.execute("ALTER TABLE photo_gpu_reservations ADD COLUMN vram_mb INTEGER")
        if "shareable" not in columns:
            self.db.execute("ALTER TABLE photo_gpu_reservations ADD COLUMN shareable INTEGER NOT NULL DEFAULT 0")
        if "reservation_class" not in columns:
            self.db.execute("ALTER TABLE photo_gpu_reservations ADD COLUMN reservation_class TEXT")
        if "preempt_at" not in columns:
            self.db.execute("ALTER TABLE photo_gpu_reservations ADD COLUMN preempt_at REAL")
            self.db.execute("ALTER TABLE photo_gpu_reservations ADD COLUMN preempted_by TEXT")
        self.db.execute("DROP INDEX IF EXISTS active_photo_gpu_reservation")
        self.card_schema_ready = True

    def _reservation_item(self, row):
        item = dict(row)
        raw = item.get("gpus")
        item["gpus"] = sorted(int(value) for value in json.loads(raw)) if raw else sorted(self.gpu_indices)
        item["vram_mb"] = item.get("vram_mb")
        item["shareable"] = bool(item.get("shareable"))
        if item.get("runner"):
            item["expires"] = None
        return item

    def _full_reservation(self, item):
        return set(self.gpu_indices) <= set(item["gpus"])

    def _active_photo_reservations(self):
        self._ensure_card_schema()
        rows = self.db.execute("SELECT * FROM photo_gpu_reservations WHERE state IN ('starting','active') AND (expires>? OR runner IS NOT NULL) ORDER BY created,rowid", (time.time(),)).fetchall()
        return [self._reservation_item(row) for row in rows]

    def _active_photo_reservation(self):
        rows = self._active_photo_reservations()
        return rows[-1] if rows else None

    def _active_full_photo_reservation(self):
        rows = [item for item in self._active_photo_reservations() if self._full_reservation(item)]
        return rows[-1] if rows else None

    def normalize_reservation_gpus(self, gpus):
        if gpus is None:
            return sorted(self.gpu_indices)
        if not isinstance(gpus, (list, tuple)) or not gpus or any(isinstance(value, bool) or not isinstance(value, int) for value in gpus) or len(set(gpus)) != len(gpus) or not set(gpus) <= set(self.gpu_indices):
            raise HTTPException(422, {"code": "invalid_gpus", "requested": {"gpus": gpus}, "available": {"gpus": sorted(self.gpu_indices)}, "message": "gpus must be a non-empty list of unique broker GPU indices"})
        return sorted(gpus)

    def reserved_cards(self, include_releasing=True):
        cards = {}
        for item in self._active_photo_reservations():
            for gpu in item["gpus"]:
                cards[gpu] = {"reservation_id": item["id"], "owner": item["owner"], "state": item["state"], "expires_at": item["expires"]}
        if include_releasing:
            for reservation_id, entry in getattr(self, "photo_releasing", {}).items():
                for gpu in entry["gpus"]:
                    cards.setdefault(gpu, {"reservation_id": reservation_id, "owner": entry["owner"], "state": "releasing", "expires_at": None})
        return cards

    def card_tenants(self):
        tenants = {}
        for item in self._active_photo_reservations():
            entry = {"id": item["id"], "owner": item["owner"], "state": item["state"], "vram_mb": item["vram_mb"], "shareable": item["shareable"], "full": self._full_reservation(item), "gpus": list(item["gpus"])}
            for gpu in item["gpus"]:
                tenants.setdefault(gpu, []).append(entry)
        return tenants

    async def measure_cards(self):
        sampler = getattr(self, "card_sampler", None)
        rules = card_share.settings(getattr(self, "config", {}))
        try:
            if sampler is not None:
                return await sampler()
            return await card_share.sample_cards(rules["util_samples"], rules["util_interval_seconds"])
        except Exception:
            return None

    def model_reservation_conflicts(self, model_name):
        models = (self.config.get("container_runtime") or {}).get("models") or {}
        if not model_name or model_name not in models:
            return {}
        cards = {**getattr(self, "drain_cards", {}), **self.reserved_cards()}
        return {gpu: cards[gpu] for gpu in self.model_gpus(model_name) if gpu in cards}

    def model_admission_blocked(self, model_name):
        return bool(getattr(self, "draining", False)) or bool(self.model_reservation_conflicts(model_name))

    def admission_error(self, operation, model_name=None):
        available = {"service_state": "draining"}
        conflicts = self.model_reservation_conflicts(model_name) if model_name else {}
        if conflicts:
            available["reserved_gpus"] = [{"gpu": gpu, **holder} for gpu, holder in sorted(conflicts.items())]
        return self.capacity_error("service_draining", {"operation": operation, **({"model": model_name} if model_name else {})}, available, "service_state", True, [{"action": "retry_after_drain"}])

    def _reservation_holds(self, item):
        if item is None or item["state"] not in ("starting", "active"):
            return False
        if self._full_reservation(item):
            return bool(getattr(self, "draining", False)) and self.drain_owner == item["id"]
        return True

    def _reservation_public(self, item):
        public = {"id": item["id"], "owner": item["owner"], "state": item["state"], "gpus": item["gpus"], "expires_at": item["expires"]}
        if item.get("reservation_class"):
            public["class"] = item["reservation_class"]
        if item.get("preempt_at"):
            public.update(state="preempting", release_by=item["preempt_at"], requested_by=item.get("preempted_by"))
        if item.get("vram_mb") or item.get("shareable"):
            public.update(vram_mb=item.get("vram_mb"), shareable=bool(item.get("shareable")))
        return public

    def card_states(self, models=None):
        loaded = {item.get("name"): item for item in models or []}
        cards = self.reserved_cards()
        result = []
        for gpu in sorted(self.gpu_indices):
            occupant = next((name for name in self.configured_models() if gpu in self.model_gpus(name) and (loaded.get(name) or {}).get("replicas")), None)
            result.append({"gpu": gpu, "reserved_by": cards.get(gpu), "model": occupant, "model_ready": bool((loaded.get(occupant) or {}).get("ready_replicas")) if occupant else False})
        return result

    @staticmethod
    def runtime_maintenance_drain_owner(maintenance_id):
        return f"runtime-maintenance:{maintenance_id}"

    async def prepare_gpu(self, cards, *, warm=False):
        if self.power:
            await self.power.prepare(cards, warm=warm)

    def _active_runtime_maintenance(self):
        row = self.db.execute("SELECT * FROM runtime_maintenance_reservations WHERE state='active'").fetchone()
        return dict(row) if row and (self.power or row["expires"] > time.time()) else None

    def _restore_drain_owner(self, owner):
        if self.drain_owner != owner:
            return
        runtime = self._active_runtime_maintenance()
        photo = self._active_full_photo_reservation()
        if runtime and photo:
            self.draining = True
            self.drain_owner = "reservation-conflict"
        elif runtime:
            self.draining = True
            self.drain_owner = self.runtime_maintenance_drain_owner(runtime["id"])
        elif photo:
            self.draining = True
            self.drain_owner = photo["id"]
        else:
            self.draining = False
            self.drain_owner = None
            if self.model_state in ("draining", "unloading"):
                self.model_state = "ready" if self.model_ready else "idle"

    def _invalidate_runtime_model_state(self):
        self.model_ready = False
        self.ready_container_id = None
        self.model_state = "idle"
        self.docker_available = False
        self.forget_containers()
        getattr(self, "kv_capacity_by_instance", {}).clear()
        getattr(self, "backend_snapshots", {}).clear()

    def _expire_runtime_maintenance(self):
        if self.power:
            return []
        now = time.time()
        rows = self.db.execute("SELECT id FROM runtime_maintenance_reservations WHERE state='active' AND expires<=?", (now,)).fetchall()
        for row in rows:
            self._finish_maintenance(row["id"], "expired")
        return rows

    def _finish_maintenance(self, maintenance_id, state):
        self.db.execute("UPDATE runtime_maintenance_reservations SET state=?,updated=? WHERE id=? AND state='active'", (state, time.time(), maintenance_id))
        self._invalidate_runtime_model_state()
        self._restore_drain_owner(self.runtime_maintenance_drain_owner(maintenance_id))
        return {"maintenance_id": maintenance_id, "state": state}

    def _active_batch_ids(self):
        active = set()
        tasks = getattr(globals().get("batch_manager"), "tasks", {})
        for batch_id, task in tasks.items():
            done = getattr(task, "done", None)
            if not callable(done) or not done():
                active.add(str(batch_id))
        try:
            active.update(row["id"] for row in self.db.execute("SELECT id FROM inference_batches WHERE state='running'").fetchall())
        except sqlite3.OperationalError:
            pass
        return sorted(active)

    def _active_job_ids(self):
        return [row["id"] for row in self.db.execute("SELECT id FROM agent_jobs WHERE COALESCE(owner,'')!='Codex cloud' AND state NOT IN ('completed','succeeded','failed','cancelled','preempted','interrupted') ORDER BY created").fetchall()]

    def _managed_container_names(self):
        models = (self.config.get("container_runtime") or {}).get("models") or {}
        return sorted({str(spec["container_name"]) for spec in models.values() if spec.get("container_name")})

    def _maintenance_telemetry(self):
        with self.external_lock:
            sample = dict(self.external_snapshot)
        sampled = sample.get("sampled_monotonic")
        age = max(0.0, time.monotonic() - float(sampled)) if sampled else None
        max_age = max(2.5, float(self.config.get("external_attribution_interval_seconds", 5)) * 1.5)
        external_bytes = sample.get("external_memory_bytes")
        engines = sample.get("active_engines")
        if not sample.get("available") or age is None or age > max_age:
            raise HTTPException(409, {"code": "runtime_maintenance_busy", "reason": "external_gpu_telemetry_unavailable_or_stale", "sample_age_seconds": age})
        if external_bytes is None or int(external_bytes) >= 1073741824 or not isinstance(engines, list) or engines:
            raise HTTPException(409, {"code": "runtime_maintenance_busy", "reason": "external_gpu_workload_present_or_unknown", "external_memory_bytes": external_bytes, "active_engines": engines})
        return {"available": True, "external_memory_bytes": int(external_bytes), "active_engines": engines, "sampled_age_seconds": age}

    def _runtime_maintenance_response(self, row, telemetry=None):
        result = {"maintenance_id": row["id"], "owner": row["owner"], "state": row["state"], "expires_at": row["expires"], "managed_container_names": self._managed_container_names()}
        if telemetry is not None:
            result["windows_gpu"] = telemetry
        return result

    async def acquire_runtime_maintenance(self, owner, maintenance_id, ttl_seconds=180):
        now = time.time()
        hook = getattr(self, "reservation_blocked_hook", None)
        if hook is not None:
            with contextlib.suppress(Exception):
                await hook(owner, sorted(self.gpu_indices))
        async with self.lock:
            self._expire_photo_reservation()
            self._expire_runtime_maintenance()
            row = self.db.execute("SELECT * FROM runtime_maintenance_reservations WHERE id=?", (maintenance_id,)).fetchone()
            if row is not None:
                if row["owner"] != owner:
                    raise HTTPException(409, {"code": "runtime_maintenance_owner_mismatch"})
                if row["state"] == "active" and row["expires"] > time.time() and self.drain_owner == self.runtime_maintenance_drain_owner(maintenance_id) and self.draining:
                    telemetry = self._maintenance_telemetry()
                    return self._runtime_maintenance_response(dict(row), telemetry)
                raise HTTPException(409, {"code": "runtime_maintenance_id_conflict", "state": row["state"]})
            if self.draining or self._active_photo_reservation() or self._active_runtime_maintenance():
                raise HTTPException(409, {"code": "runtime_maintenance_busy", "reason": "broker_already_draining_or_reserved"})
            telemetry = self._maintenance_telemetry()
            jobs = self._active_job_ids()
            leases = self.active_leases()
            batches = self._active_batch_ids()
            if jobs or leases or batches or self.calls or self.inference_reservations or self.agent_tasks:
                raise HTTPException(409, {"code": "runtime_maintenance_busy", "reason": "broker_work_active", "active_jobs": jobs, "active_leases": [row["id"] for row in leases], "active_batches": batches, "active_requests": len(self.calls), "reserved_requests": len(self.inference_reservations), "active_agent_tasks": list(self.agent_tasks)})
            await self.prepare_gpu(self.gpu_indices)
            now = time.time()
            self.db.execute("INSERT INTO runtime_maintenance_reservations(id,owner,expires,state,created,updated) VALUES(?,?,?,?,?,?)", (maintenance_id, owner, now + ttl_seconds, "active", now, now))
            self.draining = True
            self.drain_owner = self.runtime_maintenance_drain_owner(maintenance_id)
            row = self.db.execute("SELECT * FROM runtime_maintenance_reservations WHERE id=?", (maintenance_id,)).fetchone()
            return self._runtime_maintenance_response(dict(row), telemetry)

    async def renew_runtime_maintenance(self, maintenance_id, ttl_seconds=180):
        async with self.lock:
            self._expire_runtime_maintenance()
            row = self.db.execute("SELECT * FROM runtime_maintenance_reservations WHERE id=?", (maintenance_id,)).fetchone()
            if row is None or row["state"] != "active" or row["expires"] <= time.time():
                raise HTTPException(404, {"code": "runtime_maintenance_not_active"})
            owner_key = self.runtime_maintenance_drain_owner(maintenance_id)
            if self.drain_owner != owner_key or not self.draining:
                raise HTTPException(409, {"code": "runtime_maintenance_lost"})
            try:
                telemetry = self._maintenance_telemetry()
            except HTTPException:
                telemetry = None
            expires = time.time() + ttl_seconds
            self.db.execute("UPDATE runtime_maintenance_reservations SET expires=?,updated=? WHERE id=? AND state='active'", (expires, time.time(), maintenance_id))
            row = self.db.execute("SELECT * FROM runtime_maintenance_reservations WHERE id=?", (maintenance_id,)).fetchone()
            return self._runtime_maintenance_response(dict(row), telemetry)

    async def release_runtime_maintenance(self, maintenance_id, *, expired=False):
        async with self.lock:
            row = self.db.execute("SELECT * FROM runtime_maintenance_reservations WHERE id=?", (maintenance_id,)).fetchone()
            if row is None:
                raise HTTPException(404, {"code": "runtime_maintenance_not_found"})
            if row["state"] != "active" or (expired and row["expires"] > time.time()):
                return {"maintenance_id": maintenance_id, "state": row["state"]}
            if self.power:
                await self.power.restore()
            state = "expired" if expired else "released"
            self.db.execute("UPDATE runtime_maintenance_reservations SET state=?,updated=? WHERE id=?", (state, time.time(), maintenance_id))
            self._invalidate_runtime_model_state()
            self._restore_drain_owner(self.runtime_maintenance_drain_owner(maintenance_id))
            return {"maintenance_id": maintenance_id, "state": state}

    def background_grace_seconds(self):
        return float((getattr(self, "config", None) or {}).get("background_reservation_grace_seconds", 120))

    def _reservation_policy(self):
        queue = globals().get("job_queue")
        policy = getattr(queue, "policy", None)
        return policy if policy is not None else Policy.from_config(getattr(self, "config", None))

    def _reservation_class_of(self, reservation_id):
        row = self.db.execute("SELECT reservation_class FROM photo_gpu_reservations WHERE id=?", (reservation_id,)).fetchone() if reservation_id else None
        return (row[0] or "normal") if row is not None else None

    def _only_background_blocks(self, requester, gpus):
        cards = set(gpus)
        for gpu, tenants in self.card_tenants().items():
            if gpu in cards and any(self._reservation_class_of(tenant["id"]) != "background" for tenant in tenants):
                return False
        if getattr(self, "draining", False) and self._reservation_class_of(self.drain_owner) != "background":
            return False
        if requester == "llm" and cards & set(getattr(self, "drain_cards", {})):
            return False
        if requester not in ("now", "llm") and self._photo_reservation_busy(sorted(cards)):
            return False
        return True

    def _yield_background(self, requester, gpus, by):
        self._ensure_card_schema()
        if gpus is None or self._reservation_policy().action(requester, "background") != "preempt":
            return []
        if not self._only_background_blocks(requester, gpus):
            return []
        now = time.time()
        grace = self.background_grace_seconds()
        marked = []
        for item in self._active_photo_reservations():
            if (item.get("reservation_class") or "normal") != "background" or item.get("preempt_at") or str(item["owner"]).startswith("gpuq:"):
                continue
            if gpus is not None and not set(item["gpus"]) & set(gpus):
                continue
            self.db.execute("UPDATE photo_gpu_reservations SET preempt_at=?,preempted_by=?,updated=? WHERE id=?", (now + grace, str(by)[:100], now, item["id"]))
            self.event(None, "GPU_RESERVATION", reservation_id=item["id"], owner=item["owner"], state="preempting", release_by=now + grace, requested_by=str(by)[:100])
            marked.append({"reservation_id": item["id"], "owner": item["owner"], "gpus": item["gpus"], "release_by": now + grace})
        return marked

    def _llm_wants(self, model_name):
        if not (getattr(self, "draining", False) or self.model_reservation_conflicts(model_name)):
            return []
        models = (self.config.get("container_runtime") or {}).get("models") or {}
        if model_name not in models:
            return []
        return self._yield_background("llm", self.model_gpus(model_name), f"llm:{model_name}")

    def _expire_photo_reservation(self):
        now = time.time()
        self._ensure_card_schema()
        rows = self.db.execute("SELECT id FROM photo_gpu_reservations WHERE state IN ('starting','active') AND runner IS NULL AND expires<=?", (now,)).fetchall()
        preempted = self.db.execute("SELECT id FROM photo_gpu_reservations WHERE state IN ('starting','active') AND preempt_at IS NOT NULL AND preempt_at<=? AND expires>?", (now, now)).fetchall()
        for row in preempted:
            self.db.execute("UPDATE photo_gpu_reservations SET state='preempted',updated=? WHERE id=? AND state IN ('starting','active')", (now, row["id"]))
            self.event(None, "GPU_RESERVATION", reservation_id=row["id"], state="preempted")
        for row in rows:
            self.db.execute("UPDATE photo_gpu_reservations SET state='expired',updated=? WHERE id=? AND state IN ('starting','active')", (now, row["id"]))
            self.event(None, "GPU_RESERVATION", reservation_id=row["id"], state="expired")
        rows = list(rows) + list(preempted)
        for row in rows:
            self._restore_drain_owner(row["id"])
            getattr(self, "photo_ram_requirements", {}).pop(row["id"], None)
            getattr(self, "photo_ram_waiting", set()).discard(row["id"])
        if rows:
            self.revise_budget()
        return rows

    def _photo_reservation_busy(self, gpus=None, include_waiting=True):
        self._expire_photo_reservation()
        jobs = self.db.execute("SELECT id,lease_id,state FROM agent_jobs WHERE COALESCE(owner,'')!='Codex cloud' AND state NOT IN ('completed','succeeded','failed','cancelled','preempted','interrupted') ORDER BY created").fetchall()
        if not include_waiting:
            jobs = [row for row in jobs if row["lease_id"] and row["state"] not in ("queued", "acquiring")]
        leases = self.active_leases()
        manager = globals().get("batch_manager")
        batches = list(getattr(manager, "tasks", {})) if manager is not None else []
        calls = list(self.calls.values())
        seats = []
        if include_waiting:
            idle = float(self.config.get("conversation_idle_seconds", 900))
            moment = time.monotonic()
            seats = [key for key, seat in self.seats.items() if seat["inflight"] > 0 or moment - seat["last"] < idle]
        if gpus is not None and not set(self.gpu_indices) <= set(gpus):
            affected = {name for name in self.configured_models() if set(self.model_gpus(name)) & set(gpus)}
            default = next(iter(self.configured_models()), None)
            lease_models = {lease["id"]: lease["model_name"] for lease in leases}

            def lease_model(lease_id):
                if lease_id in lease_models:
                    return lease_models[lease_id]
                row = self.db.execute("SELECT model_name FROM leases WHERE id=?", (lease_id,)).fetchone() if lease_id else None
                return row["model_name"] if row else default

            leases = [lease for lease in leases if lease["model_name"] in affected]
            jobs = [row for row in jobs if (lease_model(row["lease_id"]) if row["lease_id"] else getattr(self, "agent_models", {}).get(row["id"], default)) in affected]
            calls = [call for call in calls if lease_model(call.get("lease_id")) in affected]
            models_of = getattr(manager, "batch_models", None)
            batches = [batch_id for batch_id in batches if not callable(models_of) or set(models_of(batch_id)) & affected]
            seats = [key for key in seats if self.seats[key]["model"] in affected]
            if jobs or leases or calls or batches or seats:
                return {"active_jobs": [row["id"] for row in jobs], "active_leases": [lease["id"] for lease in leases], "active_requests": len(calls), "active_batches": batches, "gpus": list(gpus), "affected_models": sorted(affected), **({"active_seats": seats} if seats else {})}
            return None
        if jobs or leases or calls or batches or seats:
            return {"active_jobs": [row["id"] for row in jobs], "active_leases": [lease["id"] for lease in leases], "active_requests": len(calls), "active_batches": batches, **({"active_seats": seats} if seats else {})}
        return None

    @staticmethod
    def _mem_available_gb():
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576
        return 0.0

    @staticmethod
    def _top_memory_processes(limit=5):
        """Largest resident processes: name, GB and systemd unit; never the command line (it can hold tokens)."""
        rows = []
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                with open(f"/proc/{pid}/status") as f:
                    fields = dict(line.split(":", 1) for line in f if ":" in line)
                rss_kb = int(fields.get("VmRSS", "0 kB").split()[0])
                with open(f"/proc/{pid}/cgroup") as f:
                    unit = f.read().strip().rsplit("/", 1)[-1]
            except (OSError, ValueError):
                continue
            rows.append((rss_kb, fields.get("Name", "?").strip(), unit))
        rows.sort(reverse=True)
        return [{"name": name, "rss_gb": round(rss / 1048576, 1), "unit": unit} for rss, name, unit in rows[:limit]]

    async def _wait_for_photo_ram(self, reservation_id, required_gb, wait_seconds, starting_ttl):
        if not required_gb:
            return
        self.__dict__.setdefault("photo_ram_requirements", {})[reservation_id] = float(required_gb)
        deadline = time.monotonic() + wait_seconds
        while True:
            available = self._mem_available_gb()
            if available >= required_gb:
                return
            if time.monotonic() >= deadline:
                self.__dict__.setdefault("photo_ram_waiting", set()).add(reservation_id)
                raise PhotoRamPending(409, {"code": "photo_gpu_ram_unavailable", "reservation_kept": True,
                                            "available_gb": round(available, 1), "required_gb": float(required_gb),
                                            "top_processes": self._top_memory_processes()})
            async with self.lock:
                row = self.db.execute("SELECT * FROM photo_gpu_reservations WHERE id=?", (reservation_id,)).fetchone()
                if row is None or row["state"] != "starting" or not self._reservation_holds(self._reservation_item(row)):
                    raise HTTPException(409, {"code": "photo_gpu_reservation_lost"})
                # keep the starting reservation alive while it waits
                self.db.execute("UPDATE photo_gpu_reservations SET expires=?,updated=? WHERE id=?",
                                (time.time() + starting_ttl, time.time(), reservation_id))
            await asyncio.sleep(getattr(self, "photo_ram_poll_seconds", 5))

    def current_photo_reservation(self, gpus=None):
        """Small answer for other host jobs (Unity farm): wait while this says held."""
        self._expire_photo_reservation()
        rows = self._active_photo_reservations()
        if gpus is not None:
            rows = [item for item in rows if set(item["gpus"]) & set(gpus)]
        row = rows[-1] if rows else None
        if not row:
            return {"held": False}
        return {"held": True, "state": row["state"], "owner": row["owner"], "expires_at": row["expires"],
                "required_ram_gb": getattr(self, "photo_ram_requirements", {}).get(row["id"]),
                "available_ram_gb": round(self._mem_available_gb(), 1)}

    def current_gpu_reservations(self, gpus=None):
        if gpus is not None:
            gpus = self.normalize_reservation_gpus(gpus)
        result = self.current_photo_reservation(gpus)
        rows = self._active_photo_reservations()
        cards = self.reserved_cards(include_releasing=False)
        tenants = self.card_tenants()
        return {**result, "gpus": gpus, "reservations": [self._reservation_public(item) for item in rows], "cards": {str(gpu): cards.get(gpu) for gpu in sorted(self.gpu_indices)},
                "tenants": {str(gpu): tenants.get(gpu, []) for gpu in sorted(self.gpu_indices)}}

    async def reserve_photo_gpu(self, owner, ttl_seconds=900, reservation_id=None, min_available_ram_gb=None, ram_wait_seconds=0, gpus=None, vram_mb=None, shareable=False, reservation_class="normal"):
        if reservation_class != "now":
            return await self.reserve_photo_gpu_once(owner, ttl_seconds, reservation_id, min_available_ram_gb, ram_wait_seconds, gpus, vram_mb, shareable, reservation_class)
        wanted = self.normalize_reservation_gpus(gpus)
        reservation_id = reservation_id or uuid.uuid4().hex
        limit = float(self.config.get("now_reservation_wait_seconds", 120))
        deadline = time.monotonic() + limit
        marker = {"owner": f"{owner} (now reservation)", "state": "draining"}
        try:
            while True:
                try:
                    return await self.reserve_photo_gpu_once(owner, ttl_seconds, reservation_id, min_available_ram_gb, ram_wait_seconds, wanted, vram_mb, shareable, reservation_class)
                except HTTPException as exc:
                    detail = exc.detail if isinstance(exc.detail, dict) else {}
                    release_by = max((item["release_by"] for item in detail.get("preempting") or []), default=None)
                    if release_by is not None:
                        extended = time.monotonic() + max(0.0, release_by - time.time()) + 30
                        if extended > deadline:
                            limit += extended - deadline
                            deadline = extended
                    if exc.status_code != 409 or detail.get("code") != "gpu_admission_busy" or time.monotonic() >= deadline:
                        if detail.get("code") == "gpu_admission_busy":
                            detail["waited_seconds"] = round(limit - max(0.0, deadline - time.monotonic()))
                        raise
                    if self.config.get("resources", {}).get("now_drains_llm", True):
                        drain = self.__dict__.setdefault("drain_cards", {})
                        for card in wanted:
                            drain.setdefault(card, {**marker, "reservation_waiter": reservation_id})
                    await asyncio.sleep(1.0)
        finally:
            drain = getattr(self, "drain_cards", {})
            for card in list(drain):
                if drain[card].get("reservation_waiter") == reservation_id:
                    del drain[card]

    async def reserve_photo_gpu_once(self, owner, ttl_seconds=900, reservation_id=None, min_available_ram_gb=None, ram_wait_seconds=0, gpus=None, vram_mb=None, shareable=False, reservation_class="normal", runner=None):
        gpus = self.normalize_reservation_gpus(gpus)
        shareable = bool(shareable)
        if shareable and not vram_mb:
            raise HTTPException(422, {"code": "invalid_vram", "message": "a shareable reservation must declare vram_mb, the memory it needs on each card"})
        hook = getattr(self, "reservation_blocked_hook", None)
        if hook is not None:
            with contextlib.suppress(Exception):
                await hook(owner, gpus, reservation_class)
        full = set(self.gpu_indices) <= set(gpus)
        self._ensure_card_schema()
        reservation_id = reservation_id or uuid.uuid4().hex
        measured = None
        if shareable and any(gpu in self.card_tenants() for gpu in gpus):
            measured = await self.measure_cards()
        now = time.time()
        async with self.lock:
            self._expire_photo_reservation()
            self._expire_runtime_maintenance()
            prior = self.db.execute("SELECT * FROM photo_gpu_reservations WHERE id=?", (reservation_id,)).fetchone()
            self._require_manual_reservation(prior)
            prior_item = self._reservation_item(prior) if prior is not None else None
            if prior is not None:
                if prior["owner"] != owner:
                    raise HTTPException(409, {"code": "photo_gpu_reservation_owner_mismatch"})
                if prior["state"] == "active" and self._reservation_holds(prior_item):
                    return {"reservation_id": reservation_id, "owner": owner, "state": "active", "expires_at": prior["expires"], "model_unloaded": True, "gpus": prior_item["gpus"]}
                if prior["state"] != "starting":
                    raise HTTPException(409, {"code": "photo_gpu_reservation_not_active"})
                gpus = prior_item["gpus"]
                full = self._full_reservation(prior_item)
            starting_ttl = max(int(getattr(self, "timeout", 300)), int(self.config.get("container_stop_timeout_seconds", 60))) + 60
            waiting = self.__dict__.setdefault("photo_ram_waiting", set())
            resume = prior is not None and reservation_id in waiting and self._reservation_holds(prior_item)
            if resume:
                waiting.discard(reservation_id)
                self.db.execute("UPDATE photo_gpu_reservations SET expires=?,updated=? WHERE id=?",
                                (time.time() + starting_ttl, time.time(), reservation_id))
        if resume:
            try:
                await self._wait_for_photo_ram(reservation_id, min_available_ram_gb, ram_wait_seconds, starting_ttl)
            except PhotoRamPending:
                raise
            except BaseException:
                await self.release_photo_gpu(reservation_id, failed=True)
                raise
            return await self._activate_photo_reservation(reservation_id, owner, ttl_seconds, gpus)
        async with self.lock:
            shared = None
            if getattr(self, "draining", False):
                holder = self._active_full_photo_reservation()
                joins_holder = shareable and not full and holder is not None and holder["shareable"] and self.drain_owner == holder["id"] and holder["state"] == "active"
                if not joins_holder:
                    detail = {"code": "gpu_admission_busy", "service_state": "draining"}
                    yielded = self._yield_background(reservation_class, gpus, owner)
                    if yielded:
                        detail["preempting"] = yielded
                    if holder and not full:
                        detail["held_gpus"] = [{"gpu": gpu, "reservation_id": holder["id"], "owner": holder["owner"], "state": holder["state"]} for gpu in gpus]
                    raise HTTPException(409, detail)
            held = self.reserved_cards()
            overlap = [{"gpu": gpu, **held[gpu]} for gpu in gpus if gpu in held]
            if overlap:
                releasing = [item for item in overlap if item.get("state") == "releasing"]
                admitted, share_detail = (False, {"reason": "the request does not agree to share"}) if not shareable or releasing else card_share.admit(
                    gpus, {"id": reservation_id, "owner": owner, "vram_mb": vram_mb, "shareable": shareable, "full": full}, self.card_tenants(), measured, getattr(self, "config", {}))
                if not admitted:
                    refusal = {"code": "gpu_admission_busy", "service_state": "reserved", "requested_gpus": gpus, "held_gpus": overlap}
                    yielded = self._yield_background(reservation_class, gpus, owner)
                    if yielded:
                        refusal["preempting"] = yielded
                    if shareable:
                        refusal["share"] = share_detail
                    raise HTTPException(409, refusal)
                shared = share_detail
            waiting = reservation_class != "now"
            busy = self._photo_reservation_busy(None if full else gpus, include_waiting=waiting)
            if busy:
                raise HTTPException(409, {"code": "gpu_admission_busy", **busy})
            self.db.execute("INSERT INTO photo_gpu_reservations(id,owner,expires,state,created,updated,gpus,vram_mb,shareable,runner) VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (reservation_id, owner, now + starting_ttl, "starting", now, now, None if full else json.dumps(gpus), vram_mb, int(shareable), runner))
            if full:
                self.draining = True
                self.drain_owner = reservation_id
                self.model_state = "draining"
            else:
                self.revise_budget()
            if shared is not None:
                self.__dict__.setdefault("share_admissions", {})[reservation_id] = shared
            admission_events = getattr(self, "photo_admission_events", None)
            if admission_events is None:
                admission_events = {}
                self.photo_admission_events = admission_events
            admission_finished = asyncio.Event()
            admission_events[reservation_id] = admission_finished
        try:
            try:
                if full:
                    await self._unload_model_for_photo()
                else:
                    await self._unload_model_for_photo(gpus)
            finally:
                admission_finished.set()
                admission_events.pop(reservation_id, None)
            await self._wait_for_photo_ram(reservation_id, min_available_ram_gb, ram_wait_seconds, starting_ttl)
        except PhotoRamPending:
            raise
        except BaseException:
            await self.release_photo_gpu(reservation_id, failed=True)
            raise
        result = await self._activate_photo_reservation(reservation_id, owner, ttl_seconds, gpus, runner)
        if reservation_class != "normal":
            self.db.execute("UPDATE photo_gpu_reservations SET reservation_class=? WHERE id=?", (reservation_class, reservation_id))
            result["reservation_class"] = reservation_class
        if reservation_class == "background":
            result["preemptible"] = {"grace_seconds": self.background_grace_seconds(), "renew_within_seconds": max(15, self.background_grace_seconds() / 2)}
        shared = getattr(self, "share_admissions", {}).pop(reservation_id, None)
        if shared is not None:
            result["shared"] = shared
        return result

    async def _activate_photo_reservation(self, reservation_id, owner, ttl_seconds, gpus, runner=None):
        if not runner:
            try:
                await self.prepare_gpu(gpus)
            except BaseException:
                await self.release_photo_gpu(reservation_id, failed=True)
                raise
        async with self.lock:
            row = self.db.execute("SELECT * FROM photo_gpu_reservations WHERE id=?", (reservation_id,)).fetchone()
            item = self._reservation_item(row) if row is not None else None
            if item is None or item["state"] != "starting" or not self._reservation_holds(item):
                raise HTTPException(409, {"code": "photo_gpu_reservation_lost"})
            expires = time.time() + ttl_seconds
            self.db.execute("UPDATE photo_gpu_reservations SET state='active',expires=?,updated=? WHERE id=?", (expires, time.time(), reservation_id))
        result = {"reservation_id": reservation_id, "owner": owner, "state": "active", "expires_at": expires, "model_unloaded": True, "gpus": item["gpus"]}
        if item["vram_mb"] or item["shareable"]:
            result.update(vram_mb=item["vram_mb"], shareable=item["shareable"])
        return result

    def _require_manual_reservation(self, row):
        if row and dict(row).get("runner") and row["state"] in ("starting", "active"):
            raise HTTPException(409, {"code": "runner_owns_reservation"})

    async def renew_photo_gpu(self, reservation_id, ttl_seconds=900):
        async with self.lock:
            self._expire_photo_reservation()
            self._expire_runtime_maintenance()
            row = self.db.execute("SELECT * FROM photo_gpu_reservations WHERE id=?", (reservation_id,)).fetchone()
            self._require_manual_reservation(row)
            if row is not None and (row["state"] == "preempted" or (row["state"] == "active" and row["preempt_at"])):
                raise HTTPException(409, {"code": "reservation_preempted", "reservation_id": reservation_id, "state": row["state"], "release_by": row["preempt_at"], "requested_by": row["preempted_by"],
                                          "message": "stop GPU work and release the reservation before release_by; after that the broker takes the cards back"})
            if row is None or row["state"] != "active":
                raise HTTPException(404, {"code": "photo_gpu_reservation_not_active"})
            item = self._reservation_item(row)
            if not self._reservation_holds(item):
                raise HTTPException(409, {"code": "photo_gpu_reservation_lost"})
            expires = time.time() + ttl_seconds
            self.db.execute("UPDATE photo_gpu_reservations SET expires=?,updated=? WHERE id=?", (expires, time.time(), reservation_id))
            return {"reservation_id": reservation_id, "owner": row["owner"], "state": "active", "expires_at": expires, "gpus": item["gpus"]}

    def _photo_refresh_task(self, reservation_id):
        refresh_tasks = getattr(self, "photo_release_refresh_tasks", None)
        if refresh_tasks is None:
            refresh_tasks = {}
            self.photo_release_refresh_tasks = refresh_tasks
        refresh_task = refresh_tasks.get(reservation_id)
        if refresh_task is None:
            refresh_task = asyncio.create_task(self._finish_photo_gpu_release(reservation_id))
            refresh_tasks[reservation_id] = refresh_task
        return refresh_task

    def _mark_cards_releasing(self, item, gpus):
        releasing = self.__dict__.setdefault("photo_releasing", {})
        entry = releasing.setdefault(item["id"], {"owner": item["owner"], "gpus": set()})
        entry["gpus"].update(gpus)

    async def release_photo_gpu(self, reservation_id, failed=False, owner=None, runner_exit=False):
        if runner_exit:
            sample = await self._refresh_after_release()
            if not sample.get("available"):
                raise HTTPException(503, {"code": "telemetry_unavailable", "retryable": True})
        refresh_task = None
        async with self.lock:
            row = self.db.execute("SELECT * FROM photo_gpu_reservations WHERE id=?", (reservation_id,)).fetchone()
            if not runner_exit and not failed:
                self._require_manual_reservation(row)
            if row is None:
                raise HTTPException(404, {"code": "photo_gpu_reservation_not_found"})
            if owner is not None and row["owner"] != owner:
                raise HTTPException(409, {"code": "photo_gpu_reservation_owner_mismatch"})
            if row["state"] not in ("starting", "active"):
                state = row["state"]
                refresh_task = getattr(self, "photo_release_refresh_tasks", {}).get(reservation_id)
                if refresh_task is None:
                    return {"reservation_id": reservation_id, "state": state}
            else:
                item = self._reservation_item(row)
                full = self._full_reservation(item)
                held = self.drain_owner == reservation_id if full else True
                state = "failed" if failed else "released"
                self.db.execute("UPDATE photo_gpu_reservations SET state=?,updated=? WHERE id=?", (state, time.time(), reservation_id))
                getattr(self, "photo_ram_requirements", {}).pop(reservation_id, None)
                getattr(self, "photo_ram_waiting", set()).discard(reservation_id)
                getattr(self, "share_admissions", {}).pop(reservation_id, None)
                if runner_exit:
                    self._restore_drain_owner(reservation_id)
                    self.revise_budget()
                    return {"reservation_id": reservation_id, "state": state}
                if held:
                    if not full:
                        self._mark_cards_releasing(item, item["gpus"])
                    refresh_task = self._photo_refresh_task(reservation_id)
                else:
                    return {"reservation_id": reservation_id, "state": state}
        await asyncio.shield(refresh_task)
        return {"reservation_id": reservation_id, "state": state}

    async def release_photo_gpu_cards(self, reservation_id, gpus=None, owner=None):
        if gpus is None:
            return await self.release_photo_gpu(reservation_id, owner=owner)
        gpus = self.normalize_reservation_gpus(gpus)
        self._ensure_card_schema()
        async with self.lock:
            self._expire_photo_reservation()
            row = self.db.execute("SELECT * FROM photo_gpu_reservations WHERE id=?", (reservation_id,)).fetchone()
            self._require_manual_reservation(row)
            if row is None:
                raise HTTPException(404, {"code": "photo_gpu_reservation_not_found"})
            if owner is not None and row["owner"] != owner:
                raise HTTPException(409, {"code": "photo_gpu_reservation_owner_mismatch"})
            item = self._reservation_item(row)
            remaining = [gpu for gpu in item["gpus"] if gpu not in gpus]
            active = item["state"] in ("starting", "active")
            if active:
                missing = [gpu for gpu in gpus if gpu not in item["gpus"]]
                if missing:
                    raise HTTPException(422, {"code": "gpus_not_reserved", "requested": {"gpus": gpus}, "available": {"gpus": item["gpus"]}})
                if remaining:
                    self.db.execute("UPDATE photo_gpu_reservations SET gpus=?,updated=? WHERE id=?", (json.dumps(remaining), time.time(), reservation_id))
                    self._mark_cards_releasing(item, gpus)
                    refresh_task = self._photo_refresh_task(reservation_id)
        if not active or not remaining:
            result = await self.release_photo_gpu(reservation_id, owner=owner)
            return {**result, "gpus": [], "released_gpus": item["gpus"] if active else []}
        await asyncio.shield(refresh_task)
        return {"reservation_id": reservation_id, "owner": item["owner"], "state": item["state"], "gpus": remaining, "released_gpus": gpus, "expires_at": item["expires"]}

    async def _refresh_after_release(self):
        previous_sample = getattr(self, "external_sample_task", None)
        if previous_sample is not None and not previous_sample.done():
            with contextlib.suppress(Exception):
                await asyncio.shield(previous_sample)
        return await self.sample_external()

    async def _finish_photo_gpu_release(self, reservation_id):
        try:
            admission_finished = getattr(self, "photo_admission_events", {}).get(reservation_id)
            if admission_finished is not None:
                await admission_finished.wait()
            await self._refresh_after_release()
        finally:
            async with self.lock:
                self._restore_drain_owner(reservation_id)
                getattr(self, "photo_releasing", {}).pop(reservation_id, None)
                self.revise_budget()
            tasks = getattr(self, "photo_release_refresh_tasks", {})
            current = tasks.get(reservation_id)
            if current is asyncio.current_task():
                tasks.pop(reservation_id, None)

    async def _unload_model_for_photo(self, gpus=None):
        if gpus is not None and not set(self.gpu_indices) <= set(gpus):
            return await self._unload_models_on_cards(gpus)
        if not self.configured_models() or not self.uses_docker():
            self.model_state = "idle"
            return {"unloaded": True}
        probe = getattr(self, "startup_probe_task", None)
        if probe and not probe.done():
            probe.cancel()
            await asyncio.gather(probe, return_exceptions=True)
        async with self.model_start_lock:
            await self.unload_all_models()
        self.last_model_activity = time.monotonic()
        self.revise_budget()
        self.model_state = "idle"
        return {"unloaded": True}

    async def _unload_models_on_cards(self, gpus):
        if not self.configured_models() or not self.uses_docker():
            return {"unloaded": True, "models": []}
        targets = [name for name in self.configured_models() if set(self.model_gpus(name)) & set(gpus)]
        probe = getattr(self, "startup_probe_task", None)
        if probe and not probe.done() and getattr(self, "active_model", None) in targets:
            probe.cancel()
            await asyncio.gather(probe, return_exceptions=True)
        stopped = []
        async with self.model_start_lock:
            for name in targets:
                model = await self.model(name)
                if model.get("replicas", 0):
                    self.model_state = "unloading"
                    await self.set_replicas(model, 0)
                    await self.wait_model(name, False)
                    stopped.append(name)
        if stopped:
            self.last_model_activity = time.monotonic()
            self.revise_budget()
            self.model_state = "idle"
        return {"unloaded": True, "models": stopped}

    def discard_expired_results(self):
        cutoff = time.time() - 21600
        self.db.execute("DELETE FROM agent_jobs WHERE updated<? AND state IN ('completed','succeeded','failed','cancelled','preempted','interrupted')", (cutoff,))
        self.db.execute("DELETE FROM inference_batch_items WHERE batch_id IN (SELECT id FROM inference_batches WHERE updated<? AND state!='running')", (cutoff,))
        self.db.execute("DELETE FROM inference_batches WHERE updated<? AND state!='running'", (cutoff,))
        self.db.execute("DELETE FROM leases WHERE updated<? AND state NOT IN ('starting','active','evicting','expiring') AND id NOT IN (SELECT lease_id FROM agent_jobs WHERE lease_id IS NOT NULL)", (cutoff,))
        self.db.execute("DELETE FROM photo_gpu_reservations WHERE updated<? AND state NOT IN ('starting','active')", (cutoff,))
        self.db.execute("DELETE FROM runtime_maintenance_reservations WHERE updated<? AND state!='active'", (cutoff,))
        self.db.execute("DELETE FROM events WHERE created<?", (time.time() - 60,))

    def sweep(self):
        return self.db.execute("SELECT id FROM leases WHERE state IN ('starting','active','expiring') AND expires<=?", (time.time(),)).fetchall()

    async def expire_leases(self):
        async with self.lock:
            self._expire_photo_reservation()
            self._expire_runtime_maintenance()
            for lease_key in {call["lease_id"] for task, call in self.calls.items() if not task.done()}:
                self.keep_lease_alive(lease_key)
            rows = self.db.execute("SELECT * FROM leases WHERE state IN ('starting','active','expiring') AND expires<=? ORDER BY created", (time.time(),)).fetchall()
            targets = [dict(row) for row in rows]
            ids = {row["id"] for row in targets}
            for row in targets:
                if row["state"] != "expiring":
                    self.db.execute("UPDATE leases SET state='expiring',updated=? WHERE id=?", (time.time(), row["id"]))
                    self.event(row["id"], "LEASE_EXPIRING", owner=row["owner"])
            for task, call in list(self.calls.items()):
                if call["lease_id"] in ids:
                    task.cancel()
            for lease_key in ids:
                self.seat_drop(lease_key)
                getattr(self, "agent_turn_rates", {}).pop(lease_key, None)
            jobs = self.db.execute("SELECT id,lease_id FROM agent_jobs WHERE lease_id IN ({}) AND state IN ('queued','acquiring','starting','running','cancel_requested')".format(",".join("?" for _ in ids) or "NULL"), tuple(ids)).fetchall() if ids else []
        tasks = []
        for job in jobs:
            await self.terminate_agent_process(self.agent_processes.get(job["id"]))
            task = self.agent_tasks.get(job["id"])
            if task:
                task.cancel()
                tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        deadline = time.monotonic() + float(self.config.get("lease_expiry_timeout_seconds", 20))
        while any(call["lease_id"] in ids for call in self.calls.values()) and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        async with self.lock:
            for row in targets:
                current = self.lease(row["id"])
                if current["state"] == "expiring" and not any(call["lease_id"] == row["id"] for call in self.calls.values()):
                    self.db.execute("UPDATE leases SET state='expired',updated=? WHERE id=?", (time.time(), row["id"]))
                    self.event(row["id"], "LEASE_EXPIRED", owner=row["owner"])
                    self.revise_budget()

    def lease(self, lease_id):
        row = self.db.execute("SELECT * FROM leases WHERE id=?", (lease_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Unknown GPU lease")
        return dict(row)

    def active_leases(self, kind=None):
        self.sweep()
        if kind:
            rows = self.db.execute("SELECT * FROM leases WHERE state IN ('starting','active','evicting','expiring') AND kind=? ORDER BY created", (kind,)).fetchall()
        else:
            rows = self.db.execute("SELECT * FROM leases WHERE state IN ('starting','active','evicting','expiring') ORDER BY created").fetchall()
        return [dict(row) for row in rows]

    def model_view(self, name, container):
        spec = self.container_spec(name)
        engine = engine_for(spec)
        parameters = spec.get("backend_parameters") or []
        if engine.fixed_limits:
            parameters = [
                f"--max-model-len={int(spec['max_context_tokens'])}",
                f"--max-num-seqs={int(spec['max_concurrency'])}",
            ]
        running = bool(container and (container.get("State") or {}).get("Status") == "running")
        ready = running and getattr(self, "model_ready", False) and container.get("Id") == getattr(self, "ready_container_id", None)
        return {"id": name, "name": name, "replicas": int(running), "ready_replicas": int(ready), "backend": engine.name, "backend_parameters": parameters, "max_context_tokens": spec.get("max_context_tokens"), "container": container}

    async def read_container(self, name):
        try:
            container = await self.docker.inspect(self.container_spec(name)["container_name"])
        except (OSError, TimeoutError, DockerRuntimeError) as exc:
            self.docker_available = False
            self.runtime_error = str(exc)[:1000]
            raise
        self.docker_available = True
        self.runtime_error = None
        if not self.shared.owns(("container", name)):
            return container
        previous = self.model_cache.get(name)
        if previous and (previous[1] or {}).get("Id") != (container or {}).get("Id"):
            self.kv_capacity_by_instance.clear()
            self.model_ready = False
            self.ready_container_id = None
        self.model_cache[name] = (time.monotonic(), container)
        return container

    def forget_containers(self, *names):
        cache = self.__dict__.setdefault("model_cache", {})
        if not names:
            self.shared.forget(("artifacts",))
        for name in names or ((self.config.get("container_runtime") or {}).get("models") or {}):
            cache.pop(name, None)
            self.shared.forget(("container", name), ("kv", name))

    def container_ttl(self):
        return getattr(self, "model_cache_ttl_seconds", 10.0)

    async def model(self, name):
        self.container_spec(name)
        cached = self.__dict__.setdefault("model_cache", {}).get(name)
        if cached and time.monotonic() - cached[0] < self.container_ttl():
            return self.model_view(name, cached[1])
        return self.model_view(name, await self.shared.join(("container", name), lambda: self.read_container(name)))

    def known_container(self, name):
        cached = self.__dict__.setdefault("model_cache", {}).get(name)
        if cached is None or time.monotonic() - cached[0] >= self.container_ttl():
            self.shared.fact(("container", name), self.container_ttl(), lambda: self.shared.join(("container", name), lambda: self.read_container(name)))
        return cached

    def serving_model(self, name):
        cached = self.__dict__.get("model_cache", {}).get(name)
        if not cached or not cached[1]:
            return None
        model = self.model_view(name, cached[1])
        if not model["ready_replicas"]:
            return None
        self.known_container(name)
        return model

    async def usable_model(self, name):
        return self.serving_model(name) or await self.model(name)

    async def route(self, name):
        spec = self.container_spec(name)
        return {"id": name, "backend": engine_for(spec).name, "base_url": f"http://127.0.0.1:{int(spec['host_port'])}"}

    async def missing_artifacts(self, name):
        spec = self.container_spec(name)
        report = {"image": spec.get("image"), "image_present": None, "missing_mounts": []}
        try:
            report["image_present"] = bool(await self.docker.image_exists(spec["image"]))
        except Exception as exc:
            report["image_error"] = str(exc)[:300]
        sources = [mount["source"] for mount in spec.get("mounts") or [] if mount.get("type", "bind") == "bind"]
        report["missing_mounts"] = await asyncio.to_thread(lambda: [source for source in sources if not Path(source).exists()])
        report["ready"] = report["image_present"] is not False and not report["missing_mounts"]
        return report

    async def artifact_report(self):
        result = {}
        for name in (self.config.get("container_runtime") or {}).get("models", {}):
            result[name] = await self.missing_artifacts(name)
        return result

    def known_artifacts(self):
        known = self.shared.fact(("artifacts",), float(self.config.get("artifact_check_interval_seconds", 60)), self.artifact_report)
        reports = (known or {}).get("value") or {}
        models = (self.config.get("container_runtime") or {}).get("models") or {}
        return {name: reports.get(name) or {"image": spec.get("image"), "image_present": None, "missing_mounts": [], "ready": None} for name, spec in models.items()}

    async def require_artifacts(self, name):
        report = await self.missing_artifacts(name)
        if report["ready"]:
            return
        self.model_state = "error"
        reasons = []
        if report["image_present"] is False:
            reasons.append("image_missing")
        if report["missing_mounts"]:
            reasons.append("model_files_missing")
        self.runtime_error = f"Model artifacts are not installed for {name}: " + ", ".join(reasons)
        raise HTTPException(503, {"code": "model_artifacts_missing", "reason": reasons[0], "requested": {"model": name}, "available": {"image": report["image"], "image_present": report["image_present"], "missing_mounts": report["missing_mounts"]}, "limiting_factor": "model_artifacts", "retryable": False, "alternatives": []})

    async def set_replicas(self, model, replicas):
        name = model["name"]
        spec = self.container_spec(name)
        if replicas:
            needed = spec.get("min_available_ram_gb", self.config.get("model_load_min_available_gb"))
            available = self._mem_available_gb()
            if needed and available is not None and available < float(needed):
                raise HTTPException(409, {"code": "model_ram_unavailable", "requested": {"model": name, "min_available_ram_gb": float(needed)}, "available": {"mem_available_gb": round(available, 1)}, "limiting_factor": "host_ram", "retryable": True, "alternatives": []})
            spec_requires = (((self.config.get("container_runtime") or {}).get("models") or {}).get(name) or {}).get("requires")
            if spec_requires:
                problems = self.model_requirement_problems(name, await asyncio.to_thread(self.probe_machine))
                if problems:
                    self.runtime_error = "; ".join(problems)
                    raise HTTPException(409, {"code": "model_requirements_unmet", "requested": {"model": name, "requires": spec_requires}, "problems": problems, "retryable": False})
            await self.require_artifacts(name)
            self.forget_containers(name)
            self.kv_capacity_by_instance.clear()
            self.model_state = "loading"
            self.model_ready = False
            self.ready_container_id = None
            model_gpus = self.model_gpus(name)
            self.active_model = name
            snapshot = await self.gpu_memory_snapshot(model_gpus)
            external = await self.observe_external()
            self.runtime_gpu_baseline[name] = {"used_bytes": snapshot["used_bytes"], "external_memory_bytes": int(external["external_memory_bytes"]), "gpus": model_gpus} if snapshot and external.get("available") else None
            label = self.config["container_runtime"]["managed_label"]
            await self.prepare_gpu(model_gpus)
            container = await self.docker.start_spec(name, {**spec, "gpu_device": model_gpus[0] if len(model_gpus) == 1 else model_gpus}, label)
            if (container.get("State") or {}).get("Status") != "running":
                self.model_state = "error"
                raise HTTPException(503, {"code": "model_start_failed", "requested": {"model": name}, "available": {"container_state": (container.get("State") or {}).get("Status")}, "limiting_factor": "model_startup", "retryable": False, "alternatives": []})
            return await self.model(name)
        self.model_state = "unloading"
        self.offload_restarts = 0
        self.forget_containers(name)
        self.kv_capacity_by_instance.clear()
        self.model_ready = False
        self.ready_container_id = None
        result = await self.docker.stop_and_remove(spec["container_name"], timeout=int(spec.get("stop_timeout_seconds") or self.config.get("container_stop_timeout_seconds", 60)))
        if getattr(self, "active_model", None) == name:
            self.active_model = None
        self.model_state = "idle"
        await self.prepare_gpu(self.model_gpus(name), warm=True)
        return {**model, "replicas": 0, "ready_replicas": 0, "stop_result": result}

    async def probe_model_ready(self, model_name, container):
        spec = self.container_spec(model_name)
        served_id = spec.get("served_model_id", model_name)
        base = f"http://127.0.0.1:{int(spec['host_port'])}"
        try:
            response = await self.client.get(base + "/health", timeout=3)
            if response.status_code != 200:
                return None
            models_response = await self.client.get(base + "/v1/models", timeout=3)
            models_response.raise_for_status()
            if not any(item.get("id") == served_id for item in models_response.json().get("data") or []):
                return None
            await self.kv_capacity_tokens(await self.model(model_name))
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, dict) else {}
            if detail.get("code") == "qengine_weights_offloaded":
                await self.restart_offloaded_model(model_name, container, detail)
            if detail.get("retryable") is False:
                raise
            return None
        except (httpx.HTTPError, ValueError):
            return None
        self.model_ready = True
        self.ready_container_id = container.get("Id")
        self.model_state = "ready"
        self.offload_restarts = 0
        return await self.model(model_name)

    def model_gpu_pids(self, gpus, managed_only):
        selector = ",".join(map(str, gpus)) if gpus else self.gpu_selector
        managed = self.managed_container_ids() if managed_only else ()
        result = children.run(["nvidia-smi", "-i", selector, "--query-compute-apps=pid", "--format=csv,noheader,nounits"], 6)
        if result.returncode != 0:
            raise OSError((result.stderr or result.stdout).strip()[:300])
        pids = {int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()}
        return {pid for pid in pids if self.process_container_id(pid) in managed} if managed_only else pids

    async def restart_offloaded_model(self, model_name, container, detail):
        spec = self.container_spec(model_name)
        self.model_ready = False
        self.ready_container_id = None
        self.forget_containers(model_name)
        self.kv_capacity_by_instance.clear()
        available = {key: detail.get(key) for key in ("card", "field", "mb")}
        limit = int(self.config.get("offload_restart_max_attempts", 3))
        if getattr(self, "offload_restarts", 0) >= limit:
            self.model_state = "error"
            self.runtime_error = f"the engine came up with part of its weights in host memory {self.offload_restarts} times in a row; it is left running: free the cards, then unload the model (gpu model unload) so the next request starts it again"
            raise HTTPException(503, {"code": "model_weights_offloaded", "reason": "model_weights_offloaded", "message": self.runtime_error, "available": available, "retryable": False})
        current = await self.docker.inspect(spec["container_name"])
        if not current or (container and current.get("Id") != container.get("Id")):
            raise HTTPException(503, {"code": "model_restarting", "reason": "model_restarting", "message": "the engine is already being restarted", "retryable": True})
        self.offload_restarts = getattr(self, "offload_restarts", 0) + 1
        gpus = self.model_gpus(model_name)
        pids = set() if self.runtime_gpu_baseline.get(model_name) else await asyncio.to_thread(self.model_gpu_pids, gpus, True)
        await self.docker.stop_and_remove(spec["container_name"], timeout=int(spec.get("stop_timeout_seconds") or self.config.get("container_stop_timeout_seconds", 60)))
        try:
            await self.wait_gpu_release(model_name)
            deadline = time.monotonic() + float(self.config.get("gpu_release_timeout_seconds", 45))
            while pids and await asyncio.to_thread(self.model_gpu_pids, gpus, False) & pids:
                if time.monotonic() > deadline:
                    raise HTTPException(503, "GPU memory of the stopped engine was not released")
                await asyncio.sleep(1)
        except HTTPException as exc:
            raise HTTPException(503, {"code": "gpu_memory_not_released", "reason": "gpu_memory_not_released", "message": str(exc.detail)[:500], "retryable": True}) from exc
        if getattr(self, "active_model", None) == model_name:
            self.active_model = None
        self.model_state = "recovering"
        self.event(None, "MODEL_WEIGHTS_OFFLOADED", model=model_name, container=(container or {}).get("Id"), **available)
        raise HTTPException(503, {"code": "model_weights_offloaded", "reason": "model_weights_offloaded", "message": "the engine started with part of its weights in host memory because a card lacked free memory; the broker stopped it and starts it again once the cards have room", "requested": {"model": model_name}, "available": available, "limiting_factor": "per_card_vram", "retryable": True, "alternatives": [{"action": "retry_after_model_restarts"}]})

    async def wait_model(self, model_name, ready, timeout=None):
        spec = self.container_spec(model_name)
        deadline = time.monotonic() + (timeout or float(spec.get("start_timeout_seconds") or self.timeout))
        while time.monotonic() < deadline:
            container = await self.docker.inspect(spec["container_name"])
            self.forget_containers(model_name)
            self.model_cache[model_name] = (time.monotonic(), container)
            running = bool(container and (container.get("State") or {}).get("Status") == "running")
            if ready and running:
                loaded = await self.probe_model_ready(model_name, container)
                if loaded is not None:
                    return loaded
            if not ready and not container:
                await self.wait_gpu_release(model_name)
                self.model_state = "idle"
                return {"name": model_name, "replicas": 0, "ready_replicas": 0}
            if ready and container and not running:
                logs = await self.docker.logs(spec["container_name"], tail=200)
                self.model_state = "error"
                raise HTTPException(503, {"code": "model_start_failed", "requested": {"model": model_name}, "available": {"logs": logs[-12000:]}, "limiting_factor": "model_startup", "retryable": False, "alternatives": []})
            await asyncio.sleep(2)
        container = await self.docker.inspect(spec["container_name"])
        logs = await self.docker.logs(spec["container_name"], tail=200) if container else "container absent"
        self.model_state = "error"
        raise HTTPException(504, {"code": "model_start_timeout", "requested": {"model": model_name}, "available": {"container_state": (container.get("State") or {}).get("Status") if container else "absent", "logs": logs[-12000:]}, "limiting_factor": "model_startup", "retryable": False, "alternatives": []})

    def managed_container_ids(self):
        label = (self.config.get("container_runtime") or {}).get("managed_label")
        executable = (self.config.get("container_runtime") or {}).get("executable", "/usr/bin/docker")
        result = children.run([executable, "ps", "-q", "--no-trunc", "--filter", f"label={label}=true"], 6)
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout).strip()[:300] or "docker ps failed")
        return {line.strip() for line in result.stdout.splitlines() if line.strip()}

    @staticmethod
    def process_container_id(pid):
        try:
            cgroup = Path(f"/proc/{int(pid)}/cgroup").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        match = re.search(r"(?<![0-9a-f])([0-9a-f]{64})(?![0-9a-f])", cgroup)
        return match.group(1) if match else None

    @staticmethod
    def process_name(pid, reported):
        try:
            return Path(f"/proc/{int(pid)}/comm").read_text(encoding="utf-8", errors="replace").strip() or Path(reported).name
        except OSError:
            return Path(reported).name if reported else "unknown"

    def external_gpu(self):
        gpus = getattr(self, "sampling_scope", None)
        selector = ",".join(map(str, gpus)) if gpus else self.gpu_selector
        try:
            managed = self.managed_container_ids()
            memory_result = children.run(["nvidia-smi", "-i", selector, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"], 6)
            if memory_result.returncode != 0:
                return {"available": False, "external_busy": None, "error": (memory_result.stderr or memory_result.stdout).strip()[:300], "error_code": "nvidia_smi_nonzero", "returncode": memory_result.returncode}
            mem_limit = int(self.config.get("external_process_memory_mb", 64)) * 1024 * 1024
            memory = []
            for line in memory_result.stdout.splitlines():
                parts = [item.strip() for item in line.split(",", 2)]
                if len(parts) != 3 or not parts[0].isdigit():
                    continue
                pid = int(parts[0])
                if self.process_container_id(pid) in managed:
                    continue
                used = int(parts[2]) * 1024 * 1024 if parts[2].isdigit() else mem_limit
                memory.append({"name": parts[1], "pid": pid, "process": self.process_name(pid, parts[1]), "bytes": used})
            engine = []
            try:
                engine_result = children.run(["nvidia-smi", "pmon", "-i", selector, "-c", "1", "-s", "u"], 6)
            except (OSError, subprocess.TimeoutExpired):
                engine_result = None
            if engine_result is not None and engine_result.returncode == 0:
                for line in engine_result.stdout.splitlines():
                    parts = line.split()
                    if not parts or parts[0].startswith("#") or len(parts) < 9 or not parts[1].isdigit():
                        continue
                    pid = int(parts[1])
                    values = [int(item) for item in parts[3:8] if item.isdigit()]
                    util = max(values) if values else 0
                    if util > 0 and self.process_container_id(pid) not in managed:
                        engine.append({"name": parts[-1], "pid": pid, "process": self.process_name(pid, parts[-1]), "util": float(util)})
            active_memory = [x for x in memory if x.get("bytes", 0) >= mem_limit]
            active_engine = engine
            external_bytes = sum(x.get("bytes", 0) for x in active_memory)
            fraction = float(self.config.get("external_reserve_fraction", 0.3))
            margin = int(external_bytes * fraction)
            return {"available": True, "external_busy": bool(active_memory or active_engine), "external_activity": bool(active_memory or active_engine), "external_memory_bytes": external_bytes, "external_reserve_fraction": fraction, "external_memory_with_margin_bytes": external_bytes + margin, "additional_margin_bytes": margin, "memory_threshold_mb": mem_limit // (1024 * 1024), "process_memory": active_memory, "active_engines": active_engine}
        except (OSError, RuntimeError, subprocess.TimeoutExpired, TypeError, ValueError) as exc:
            return {"available": False, "external_busy": None, "error": str(exc)[:300], "error_code": type(exc).__name__}

    async def evaluate_external_pressure(self):
        external = await self.observe_external()
        if not external.get("available"):
            self.pressure_telemetry_available = False
            return
        memory = await self.gpu_memory_snapshot()
        if not memory:
            self.pressure_telemetry_available = False
            return
        budget = gpu_memory_budget(memory["total_bytes"], memory["used_bytes"], external.get("external_memory_bytes"), self.config.get("external_reserve_fraction", 0.3))
        overcommitted = budget["target_llm_bytes"] < budget["llm_and_system_used_bytes"]
        rows = self.db.execute("SELECT id FROM leases WHERE state IN ('starting','active','evicting','expiring')").fetchall()
        pressured = {row["id"] for row in rows} if overcommitted else set()
        for lease_id in pressured - self.external_pressure_leases:
            self.event(lease_id, "EXTERNAL_GPU_PRESSURE", external_memory_bytes=int(external.get("external_memory_bytes") or 0), target_llm_bytes=budget["target_llm_bytes"], measured_llm_bytes=budget["llm_and_system_used_bytes"])
        for lease_id in self.external_pressure_leases - pressured:
            self.event(lease_id, "EXTERNAL_GPU_PRESSURE_CLEARED", external_memory_bytes=int(external.get("external_memory_bytes") or 0))
        self.external_pressure_leases = pressured
        self.external_pressure_active = overcommitted
        self.pressure_telemetry_available = True
        self.pressure_sampled_monotonic = time.monotonic()

    async def ensure_recent_pressure(self):
        age = time.monotonic() - getattr(self, "pressure_sampled_monotonic", 0)
        if age > max(2.5, float(self.config.get("external_monitor_interval_seconds", 1)) * 2):
            if not hasattr(self, "pressure_refresh_lock"):
                self.pressure_refresh_lock = asyncio.Lock()
            async with self.pressure_refresh_lock:
                age = time.monotonic() - getattr(self, "pressure_sampled_monotonic", 0)
                if age > max(2.5, float(self.config.get("external_monitor_interval_seconds", 1)) * 2):
                    await self.evaluate_external_pressure()
        if not getattr(self, "pressure_telemetry_available", True):
            raise self.capacity_error("telemetry_unavailable", {"operation": "inference"}, {"gpu_memory": "unknown"}, "gpu_memory_telemetry", True, [{"action": "retry_when_telemetry_is_available"}])

    def known_external(self):
        with self.external_lock:
            snapshot = dict(self.external_snapshot)
        sampled = snapshot.get("sampled_monotonic")
        if not sampled or time.monotonic() - sampled > max(2.5, float(self.config.get("external_attribution_interval_seconds", 5)) * 1.5):
            self.shared.fact(("external",), float(self.config.get("external_attribution_interval_seconds", 5)), self.sample_external)
        return snapshot

    def known_gpu_memory(self):
        scope = tuple(self.scope_gpus())
        known = self.__dict__.get("gpu_memory_known", {}).get(scope)
        if known is None or time.monotonic() - known[0] > 5:
            self.shared.fact(("gpu_memory", scope), 5, lambda: self.gpu_memory_snapshot(scope))
        return known or (None, None)

    def capacity_estimate(self, memory, external, age):
        if not memory or not external.get("available"):
            return []
        budget = gpu_memory_budget(memory["total_bytes"], memory["used_bytes"], external.get("external_memory_bytes"), self.config.get("external_reserve_fraction", 0.3))
        return [{"gpu": memory["name"], "total_bytes": memory["total_bytes"], "driver_used_bytes": memory["used_bytes"], "free_by_index": memory.get("free_by_index"), "external_process_bytes": int(external.get("external_memory_bytes") or 0), "external_reserve_bytes": budget["external_reserve_bytes"], "target_llm_budget_bytes": budget["target_llm_bytes"], "available_llm_budget_bytes": budget["available_llm_bytes"], "llm_and_system_used_bytes": budget["llm_and_system_used_bytes"], "external_reserve_satisfied": budget["target_llm_bytes"] >= budget["llm_and_system_used_bytes"], "measurement": "measured", "sample_age_seconds": age}]

    async def measure_capacity(self, model_name):
        lock = self.__dict__.setdefault("capacity_lock", asyncio.Lock())
        async with lock:
            previous = getattr(self, "scope_override", None)
            self.scope_override = self.model_gpus(model_name)
            try:
                await self.evaluate_external_pressure()
                external = await self.observe_external()
                memory = await self.gpu_memory_snapshot(self.model_gpus(model_name))
            finally:
                self.scope_override = previous
        return {"windows_gpu": external, "capacity_estimate": self.capacity_estimate(memory, external, 0.0)}

    async def status(self):
        self._expire_photo_reservation()
        self._expire_runtime_maintenance()
        now = time.monotonic()
        external = self.known_external()
        memory_at, memory = self.known_gpu_memory()
        model_name = self.primary_model_name()
        models = []
        instances = []
        backend_load = None
        backend_load_error = None
        for name in sorted(self.configured_models(), key=lambda item: item != model_name):
            cached = self.known_container(name)
            entry = self.model_view(name, cached[1] if cached else None)
            entry["observed_age_seconds"] = round(now - cached[0], 1) if cached else None
            if cached is None and not self.docker_available:
                entry["error"] = self.runtime_error
            models.append(entry)
            if name == model_name and entry["container"]:
                instances.append({"id": name, "model_id": name, "state": (entry["container"].get("State") or {}).get("Status"), "worker_ip": "127.0.0.1", "port": self.container_spec(name).get("host_port"), "container": entry["container"]})
        sampled = [value for value in (external.get("sampled_monotonic"), memory_at) if value]
        capacity = self.capacity_estimate(memory, external, round(max(0.0, now - min(sampled)), 1) if sampled else None)
        primary = next((item for item in models if item["name"] == model_name), None)
        kv_capacity = None
        if primary and primary.get("ready_replicas"):
            known = self.shared.fact(("kv", model_name), 5, lambda: self.kv_capacity_tokens(primary))
            kv_capacity = known["value"] if known else getattr(self, "kv_capacity_by_model", {}).get(model_name)
            backend_load_error = known["error"] if known else None
        artifacts = self.known_artifacts()
        self.seat_purge(time.monotonic())
        calls = list(self.inference_reservations.values())
        rows = [dict(row) for row in self.db.execute("SELECT id,owner,workspace,lease_id,state,progress,error,context_length,task_summary,created,updated FROM agent_jobs WHERE state NOT IN ('completed','succeeded','failed','cancelled','preempted','interrupted') ORDER BY created").fetchall()]
        agents = []
        speed = getattr(self, "agent_turn_rates", {})
        lease_counts = collections.Counter(row["lease_id"] for row in rows)
        for row in rows:
            requests = [item for item in calls if item["lease_id"] == row["lease_id"]]
            agents.append({"id": row["id"], "owner": row["owner"], "task": row["task_summary"], "last_turn_tps": speed.get(row["lease_id"]) if lease_counts[row["lease_id"]] == 1 else None, "status": self.public_job_state(row["state"]), "context_tokens": row["context_length"], "updated": row["updated"], "workspace": row["workspace"], "progress": row["progress"], "error": row["error"], "cpu_state": "running" if row["state"] in ("starting", "running", "acquiring") else row["state"], "active_inference_requests": len(requests), "inference_state": "active" if requests else "idle", "seat": self.seat_state(row["lease_id"])})
        backend = self.container_spec(model_name).get("backend", "vllm") if model_name else None
        grants = self.context_grant_snapshot(model_name, kv_capacity) if model_name else {}
        photo = self._active_photo_reservation()
        maintenance = self._active_runtime_maintenance()
        return {"artifacts": artifacts, "runtime": {"kind": self.config.get("runtime_backend", "docker"), "backend": backend, "distribution": self.config["container_runtime"].get("distribution", "native"), "available": self.docker_available, "error": self.runtime_error}, "backend_load": backend_load, "backend_load_error": backend_load_error, "backend_recovery": {"state": getattr(self, "backend_recovery_state", "idle"), "attempt": getattr(self, "backend_recovery_attempt", 0), "retry_after_monotonic": getattr(self, "backend_recovery_after", 0.0)}, "context_grants": grants, "models": models, "instances": instances, "leases": self.active_leases(), "windows_gpu": external, "managed_container_names": self._managed_container_names(), "admission": {"draining": bool(self.draining), "drain_owner_kind": "runtime_maintenance" if str(self.drain_owner or "").startswith("runtime-maintenance:") else ("photo_gpu_reservation" if self.drain_owner and self.drain_owner != "unload" else ("unload" if self.drain_owner == "unload" else None)), "photo_gpu_reservation": {"active": bool(photo), "owner": photo["owner"] if photo else None, "expires_at": photo["expires"] if photo else None, "gpus": photo["gpus"] if photo else None}, "gpu_reservations": [self._reservation_public(item) for item in self._active_photo_reservations()], "runtime_maintenance": {"active": bool(maintenance), "owner": maintenance["owner"] if maintenance else None, "expires_at": maintenance["expires"] if maintenance else None}, "active_batches": self._active_batch_ids()}, "cards": self.card_states(models), "capacity_estimate": capacity, "runtime_gpu_observation_error": getattr(self, "runtime_gpu_error", None), "external_growth_pressure": {"active": self.external_pressure_active, "affected_lease_ids": sorted(self.external_pressure_leases)}, "budget_revision": getattr(self, "budget_revision", 0), "model_state": self.model_state, "requires_profile_change": False, "seats": self.seat_summary(), "agents": agents, "queue": [{"id": row["id"], "owner": row["owner"], "task": row["task_summary"], "status": self.public_job_state(row["state"]), "context_tokens": row["context_length"], "created": row["created"]} for row in rows if row["state"] in ("queued", "acquiring")], "inference": {"active_requests": len(calls), "agent_requests": sum(1 for item in calls if item.get("lease_id") in set(self.agent_leases.values())), "agents_survive_restart": self.config.get("agent_runtime") == "systemd", "active_sequences": sum(int(item["choices"]) for item in calls), "reserved_tokens": sum(int(item["reserved_tokens"]) for item in calls)}}

    def backend_limits(self, model):
        models = (getattr(self, "config", {}).get("container_runtime") or {}).get("models") or {}
        spec = models.get(model.get("name")) or {}
        return engine_for(spec).limits(spec, model, self)

    async def kv_capacity_tokens(self, model):
        spec = self.container_spec(model["name"])
        capacity = await engine_for(spec).kv_capacity(self, model, spec)
        self.__dict__.setdefault("kv_capacity_by_model", {})[model["name"]] = capacity
        return capacity

    async def check_context_capacity(self, model, limits, existing, spec):
        context_length = int(spec.context_length or limits["max-model-len"])
        if context_length > int(limits["max-model-len"]):
            raise self.capacity_error("context_limit_exceeded", {"context_tokens": context_length}, {"max_context_tokens": int(limits["max-model-len"])}, "max_model_len", False, [{"max_context_tokens": int(limits["max-model-len"])}])
        return None

    def context_grant_snapshot(self, model_name, kv_capacity=None, page_tokens=None):
        model = self.config.get("container_runtime", {}).get("models", {}).get(model_name, {})
        ledger = self.ledger_on()
        committed = self.ledger_committed(model_name) if ledger else 0
        snapshot = {"backend": engine_for(model).name, "ledger": ledger, "physical_kv_tokens": kv_capacity, "committed_grant_tokens": committed, "reserved_request_tokens": sum(int(item["reserved_tokens"]) for item in self.inference_reservations.values()), "available_guaranteed_tokens": None if kv_capacity is None else max(0, int(kv_capacity) - committed)}
        if ledger:
            snapshot["page_tokens"] = self.ledger_page()
            snapshot["holders"] = [{"seat": key, "window_tokens": seat.get("window"), "committed_tokens": seat.get("committed", 0), "kind": "agent" if seat.get("pinned") else "session", "lease_id": seat.get("lease_id")} for key, seat in self.seats.items() if seat.get("model") == model_name]
            waiting = [item for item in self.seat_queue.values() if item.get("model") in (None, model_name)]
            snapshot["waiting"] = [{"seat": item["key"], "window_tokens": item.get("window")} for item in waiting]
            snapshot["growth"] = self.growth_on()
            if snapshot["growth"]:
                for holder in snapshot["holders"]:
                    seat = self.seats[holder["seat"]]
                    if seat.get("guarantee"):
                        holder.update(guarantee_tokens=seat["guarantee"], ceiling_tokens=seat["ceiling"], used_tokens=seat.get("used"), target_tokens=seat.get("target"), forced_compactions=seat.get("reclaims", 0) + seat.get("guarantee_misses", 0))
                snapshot["guaranteed_tokens"] = self.ledger_guaranteed(model_name)
                snapshot["guarantee_limit_tokens"] = None if kv_capacity is None else self.window_pool(model_name, kv_capacity) - self.growth_knob("batch_reserve_tokens")
                snapshot["agent_guarantee_tokens"] = self.growth_knob("agent_guarantee_tokens")
                snapshot["agent_ceiling_tokens"] = self.growth_knob("agent_ceiling_tokens")
                snapshot["seat_overhead_tokens"] = self.seat_overhead(model_name)
                if self.exact_pool(model_name):
                    overhead = self.seat_overhead(model_name)
                    windows = self.window_pool(model_name, kv_capacity or 0)
                    room = self.growing_room(kv_capacity or 0, model_name)
                    seats = min(self.seat_cap(engine_for(model).limits(model)), int(model["max_concurrency"]))
                    free = max(0, seats - len(self.seats))
                    profile = self.growth_profile(None, self.ledger_largest(model["max_context_tokens"], windows), pool=windows)
                    minimum = max(profile["guarantee"], profile["start"])
                    request_room = max(0, int(kv_capacity or 0) - sum(self.ledger_split(model_name)))
                    request_minimum = self.ledger_round(2048)
                    snapshot["agent_admission_tokens"] = room
                    snapshot["additional_agent_slots"] = min(free, room // (minimum + overhead))
                    compact = self.agent_min_context()
                    snapshot["agent_min_context_tokens"] = compact
                    snapshot["additional_compact_agent_slots"] = min(free, room // (min(compact, minimum) + overhead))
                    snapshot["request_admission_tokens"] = request_room
                    snapshot["minimum_request_tokens"] = request_minimum
                    snapshot["additional_request_slots"] = min(free, request_room // (request_minimum + overhead))
                    for row, item in zip(snapshot["waiting"], waiting):
                        needed = (item.get("budget") or 0) + overhead
                        available = room if item.get("growing") else request_room
                        row.update(admission_tokens=needed, shortfall_tokens=max(0, needed - available))
                now = time.monotonic()
                agent_keys = set(getattr(self, "agent_leases", {}).values())
                running = sum(1 for key, seat in self.seats.items() if seat.get("model") == model_name and seat.get("guarantee") and key in agent_keys)
                waiting = sum(1 for item in self.seat_queue.values() if item.get("growing") and item.get("model") in (None, model_name) and item.get("key") in agent_keys)
                runs = sorted(self.__dict__.get("_agent_runs", ()))
                snapshot["agents_running"] = running
                snapshot["agents_waiting"] = waiting
                snapshot["forced_compactions_15m"] = self.compactions_recent(now)
                snapshot["expected_start_seconds"] = int(runs[len(runs) // 2] / max(1, running) * waiting) if runs and waiting else None
                warnings = []
                if kv_capacity:
                    for holder in snapshot["holders"]:
                        seat = self.seats[holder["seat"]]
                        if not seat.get("guarantee") and not seat.get("oneshot") and int(seat.get("committed") or 0) * 100 > 35 * int(kv_capacity):
                            warnings.append(f"session {holder['seat']} holds {int(seat['committed'])} of {int(kv_capacity)} pool tokens; agents wait for room")
                warnings.extend(line.removeprefix("warning: ") for line in config_loader.growth_warnings(self.config))
                snapshot["warnings"] = warnings
        return snapshot

    def ledger_on(self):
        return bool(self.config.get("context_ledger", False))

    def ledger_page(self):
        return max(1, int(self.config.get("context_page_tokens", 512)))

    def ledger_round(self, tokens):
        page = self.ledger_page()
        return ((int(tokens) + page - 1) // page) * page

    def ledger_floor(self, tokens):
        page = self.ledger_page()
        return int(tokens) // page * page

    def ledger_largest(self, max_len, pool):
        return self.ledger_floor(min(int(max_len), int(pool)))

    def ledger_committed(self, model_name=None):
        return sum(int(seat.get("committed") or 0) + self.seat_overhead(seat.get("model")) for seat in self.seats.values() if model_name is None or seat.get("model") == model_name)

    def growth_on(self):
        return self.ledger_on() and bool(self.config.get("context_growth", False)) and self.config.get("agent_runner") == "pi"

    def growth_knob(self, name):
        return int(self.config.get(name, GROWTH_DEFAULTS[name]))

    @property
    def agent_growth(self):
        return self.__dict__.setdefault("_agent_growth", {})

    def agent_min_context(self):
        return self.ledger_round(self.config.get("agent_min_context_tokens", self.growth_knob("agent_guarantee_tokens")))

    def growth_profile(self, ceiling, largest, prompt_estimate=0, pool=None):
        explicit = bool(ceiling) and int(ceiling) != self.growth_knob("agent_ceiling_tokens")
        guarantee = self.ledger_round(self.growth_knob("agent_guarantee_tokens"))
        floor = self.agent_min_context() if explicit else guarantee
        ceiling = self.ledger_floor(min(int(largest), max(int(ceiling or self.growth_knob("agent_ceiling_tokens")), floor)))
        guarantee = min(guarantee, ceiling)
        if pool is not None:
            guarantee = max(2048, min(guarantee, self.ledger_floor(int(pool) - self.growth_knob("batch_reserve_tokens"))))
        start = min(ceiling, max(2048, self.ledger_round(int(prompt_estimate or 0) + self.growth_knob("context_start_extra_tokens"))))
        return {"guarantee": guarantee, "ceiling": ceiling, "start": start, "largest": self.ledger_floor(int(largest)), "explicit": explicit}

    def session_growth_profile(self, limits, pool, prompt_tokens, model=None):
        ceiling = self.ledger_floor(self.session_default_window(limits, pool, model))
        guarantee = min(ceiling, self.ledger_round(self.growth_knob("session_guarantee_tokens")))
        start = min(ceiling, max(guarantee, self.ledger_round(int(prompt_tokens) + self.growth_knob("context_start_extra_tokens"))))
        return {"guarantee": guarantee, "ceiling": ceiling, "start": start, "largest": ceiling, "explicit": True}

    def seat_budget(self, seat):
        return (int(seat["guarantee"]) if seat.get("guarantee") else int(seat.get("committed") or 0)) + self.seat_overhead(seat.get("model"))

    def admission_budget(self, model, tokens, guarantee):
        if guarantee is None:
            return int(tokens)
        return max(int(tokens), int(guarantee)) if self.exact_pool(model) else int(guarantee)

    def ledger_guaranteed(self, model_name=None):
        return sum(self.seat_budget(seat) for seat in self.seats.values() if model_name is None or seat.get("model") == model_name)

    def guarantee_short(self, budget, pool, model_name=None, growing=False):
        if pool is None or not budget or not self.growth_on():
            return False
        needed = int(budget) + self.seat_overhead(model_name)
        if not growing:
            return sum(self.ledger_split(model_name)) + needed > int(pool)
        return needed > self.growing_room(pool, model_name)

    def exact_pool(self, model_name):
        return exact_context_pool(self.config.get("container_runtime", {}).get("models", {}).get(model_name, {}))

    def seat_overhead(self, model_name):
        return int(self.config.get("container_runtime", {}).get("models", {}).get(model_name, {}).get("seat_overhead_tokens") or 0)

    def window_pool(self, model_name, pool):
        return max(0, int(pool) - self.seat_overhead(model_name))

    def growing_room(self, pool, model_name):
        held, batches = self.ledger_split(model_name)
        return max(0, int(pool) - held - max(batches, self.growth_knob("batch_reserve_tokens")))

    def ledger_split(self, model_name=None):
        held = batches = 0
        exact = self.exact_pool(model_name)
        for seat in self.seats.values():
            if model_name is not None and seat.get("model") != model_name:
                continue
            if seat.get("oneshot"):
                batches += self.seat_budget(seat)
            else:
                held += max(self.seat_budget(seat), int(seat.get("committed") or 0) + self.seat_overhead(seat.get("model")) if exact else 0)
        return held, batches

    def growth_frozen(self, model_name, pool, cap):
        head = next(iter(self.seat_queue.values()), None)
        if head is None or head.get("oneshot") or head.get("model") not in (None, model_name) or not head.get("window") or len(self.seats) >= cap:
            return False
        if head["rank"] != 0 and self.guarantee_short(head.get("budget") or head["window"], pool, model_name, head.get("growing", False)):
            return False
        return self.seat_short(head["window"], pool, model_name)

    def seat_set_window(self, key, seat, window, reason):
        window = self.ledger_round(window)
        previous = int(seat.get("window") or 0)
        if window == previous:
            return window
        seat["window"] = window
        seat["committed"] = window
        self.event(seat.get("lease_id"), "SEAT_WINDOW", seat=key, reason=reason, previous=previous, window=window, guarantee=seat.get("guarantee"), committed=self.ledger_committed(seat.get("model")))
        if self.usage_log is not None:
            self.usage_emit("seats", usage_module.seat_record("window", key, seat["model"], queue_len=len(self.seat_queue), seats=len(self.seats)) | {"reason": reason, "previous": previous, "window": window})
        self.seat_save(key, seat)
        if window < previous:
            self.revise_budget()
        return window

    def reclaim_room(self, model_name, need, now, exclude=None):
        if need <= 0 or not self.growth_on():
            return
        headroom = self.growth_knob("context_headroom_tokens")
        page = self.ledger_page()
        growing = [(key, seat) for key, seat in self.seats.items() if key != exclude and seat.get("guarantee") and seat.get("model") == model_name]
        idle = []
        for key, seat in growing:
            if seat["inflight"] == 0 and seat.get("target") is None and seat.get("used"):
                floor = max(int(seat["guarantee"]), self.ledger_round(int(seat["used"]) + 2 * headroom))
                idle.append((int(seat["window"]) - floor, key, seat))
        freed = 0
        for excess, key, seat in sorted(idle, key=lambda item: item[0], reverse=True):
            if freed >= need or excess < page:
                break
            self.seat_set_window(key, seat, int(seat["window"]) - excess, "trim")
            freed += excess
        pending = sum(int(seat["window"]) - int(seat["target"]) for key, seat in growing if seat.get("target") is not None)
        rest = need - freed - pending
        if rest <= 0:
            return
        floor = self.ledger_round(self.growth_knob("compacted_context_tokens") + 2 * headroom)
        cooldown = self.growth_knob("reclaim_cooldown_seconds")
        limit = self.growth_knob("reclaim_max_per_run")
        candidates = []
        for key, seat in growing:
            if seat.get("target") is None and seat.get("reclaims", 0) < limit and now - seat.get("reclaimed_at", float("-inf")) >= cooldown:
                excess = int(seat["window"]) - max(int(seat["guarantee"]), floor)
                if excess >= page:
                    candidates.append((excess, key, seat))
        if sum(item[0] for item in candidates) < rest:
            return
        step = self.growth_knob("context_grow_step_tokens")
        idle_limit = float(self.config.get("seat_strike_idle_seconds", 120))
        for excess, key, seat in sorted(candidates, key=lambda item: (item[0], now - item[2].get("last", now)), reverse=True):
            if rest <= 0:
                break
            take = min(excess, self.ledger_round(max(rest, step)))
            if seat["inflight"] == 0 and now - seat.get("last", now) >= idle_limit:
                self.seat_set_window(key, seat, int(seat["window"]) - take, "strike")
                seat["reclaims"] = seat.get("reclaims", 0) + 1
                seat["reclaimed_at"] = now
                self.note_compaction(now)
                self.seat_save(key, seat)
            else:
                seat["target"] = int(seat["window"]) - take
                seat["target_hits"] = 0
                seat["target_at"] = now
                self.event(seat.get("lease_id"), "SEAT_TARGET", seat=key, window=int(seat["window"]), target=seat["target"], reclaims=seat.get("reclaims", 0))
                self.seat_save(key, seat)
            rest -= take

    def note_compaction(self, now):
        history = self.__dict__.setdefault("_compactions", collections.deque(maxlen=512))
        history.append(now)

    def compactions_recent(self, now, window=900.0):
        return sum(1 for moment in self.__dict__.get("_compactions", ()) if now - moment <= window)

    def drop_stale_targets(self, now):
        if any(not item.get("oneshot") and not (item.get("growing") and self.guarantee_short(item.get("budget"), item.get("pool"), item.get("model"), True)) for item in self.seat_queue.values()):
            return
        if any((seat.get("waiting_since") is not None or seat.get("needs_room") is not None) and now - seat.get("last", now) < 2 * self.growth_knob("guarantee_wait_seconds") for seat in self.seats.values()):
            return
        for key, seat in self.seats.items():
            if seat.get("target") is not None:
                seat["target"] = None
                seat["target_hits"] = 0
                self.event(seat.get("lease_id"), "SEAT_TARGET_CANCELLED", seat=key, window=int(seat["window"]))
                self.seat_save(key, seat)

    def seat_resize(self, key, seat, prompt_tokens, output_tokens, pool, cap, now):
        window = int(seat["window"])
        if seat["inflight"] > 0:
            return window, None
        headroom = self.growth_knob("context_headroom_tokens")
        step_min = self.growth_knob("context_grow_step_tokens")
        if not seat.get("explicit", True) and prompt_tokens + headroom > int(seat["ceiling"]):
            seat["ceiling"] = min(int(seat.get("largest") or seat["ceiling"]), self.ledger_round(prompt_tokens + headroom))
        target = seat.get("target")
        if target is not None and prompt_tokens + headroom > target:
            seat["target_hits"] = seat.get("target_hits", 0) + 1
            if seat["target_hits"] < 2:
                return target, "target"
            seat["target"] = None
            seat["target_hits"] = 0
            seat["reclaims"] = seat.get("reclaims", 0) + 1
            seat["reclaimed_at"] = now
            self.note_compaction(now)
            self.event(seat.get("lease_id"), "SEAT_TARGET_ABANDONED", seat=key, window=window, target=target, prompt=prompt_tokens)
            target = None
        if target is not None:
            seat["target_hits"] = 0
            seat["target"] = None
            seat["reclaims"] = seat.get("reclaims", 0) + 1
            seat["reclaimed_at"] = now
            self.note_compaction(now)
            window = self.seat_set_window(key, seat, target, "target")
        used = int(seat.get("used") or 0)
        if used - prompt_tokens >= step_min and window - self.ledger_round(prompt_tokens + 2 * headroom) >= step_min:
            window = self.seat_set_window(key, seat, max(int(seat["start"]), prompt_tokens + 2 * headroom), "compacted")
        seat["used"] = prompt_tokens
        ceiling = int(seat["ceiling"])
        fits = prompt_tokens + min(output_tokens, int(self.config.get("min_clipped_output_tokens", 4096))) <= window
        if prompt_tokens + 2 * headroom <= window or window >= ceiling:
            seat.pop("waiting_since", None)
            seat.pop("needs_room", None)
            return window, None if fits else "full"
        guarantee = int(seat["guarantee"])
        want = min(ceiling, max(window + max(step_min, window // 4), self.ledger_round(prompt_tokens + 2 * headroom)))
        model_name = seat["model"]
        free = int(pool) - self.ledger_committed(model_name)
        if self.exact_pool(model_name):
            limit = max(window, guarantee) + self.ledger_floor(self.growing_room(pool, model_name))
            want = min(self.ledger_round(want), limit)
        if want > guarantee and free - (want - window) >= self.growth_knob("growth_free_buffer_tokens") and not self.growth_frozen(model_name, pool, cap):
            seat.pop("waiting_since", None)
            seat.pop("needs_room", None)
            return self.seat_set_window(key, seat, want, "grow"), None
        if window >= guarantee:
            return window, None if fits else "full"
        want = min(want, guarantee)
        if free < want - window:
            seat["needs_room"] = now
            self.reclaim_room(model_name, want - window - free, now, exclude=key)
            free = int(pool) - self.ledger_committed(model_name)
        if free >= want - window:
            seat.pop("waiting_since", None)
            seat.pop("needs_room", None)
            return self.seat_set_window(key, seat, want, "grow"), None
        if fits:
            return window, None
        since = seat.setdefault("waiting_since", now)
        if now - since < self.growth_knob("guarantee_wait_seconds"):
            return window, "wait"
        seat.pop("waiting_since", None)
        seat.pop("needs_room", None)
        seat["guarantee_misses"] = seat.get("guarantee_misses", 0) + 1
        self.note_compaction(now)
        self.event(seat.get("lease_id"), "SEAT_GUARANTEE_MISSED", seat=key, window=window, prompt=prompt_tokens)
        return window, "full"

    def seat_save(self, key, seat):
        if not seat.get("pinned"):
            return
        state = {name: seat.get(name) for name in ("window", "guarantee", "ceiling", "start", "largest", "explicit", "used", "target", "reclaims")}
        reclaimed = seat.get("reclaimed_at")
        state["reclaimed_ago"] = None if reclaimed is None else time.monotonic() - reclaimed
        self.db.execute("INSERT INTO seat_windows(seat,model_name,lease_id,state,updated) VALUES(?,?,?,?,?) ON CONFLICT(seat) DO UPDATE SET model_name=excluded.model_name,lease_id=excluded.lease_id,state=excluded.state,updated=excluded.updated", (key, seat.get("model"), seat.get("lease_id"), json.dumps(state), time.time()))

    def seat_forget(self, key):
        self.db.execute("DELETE FROM seat_windows WHERE seat=?", (key,))

    def restore_seats(self, lease_ids):
        now = time.monotonic()
        for row in self.db.execute("SELECT seat,model_name,lease_id,state FROM seat_windows").fetchall():
            if row["lease_id"] not in lease_ids:
                self.seat_forget(row["seat"])
                continue
            state = json.loads(row["state"])
            seat = {"inflight": 0, "last": now, "since": now, "model": row["model_name"], "lease_id": row["lease_id"], "pinned": True, "window": int(state["window"]), "committed": self.ledger_round(state["window"])}
            if state.get("guarantee"):
                seat.update(guarantee=int(state["guarantee"]), ceiling=int(state["ceiling"]), start=int(state["start"]), largest=int(state.get("largest") or state["ceiling"]), explicit=bool(state.get("explicit", True)), used=int(state.get("used") or 0), target=state.get("target"), reclaims=int(state.get("reclaims") or 0))
                if state.get("reclaimed_ago") is not None:
                    seat["reclaimed_at"] = now - float(state["reclaimed_ago"])
                if state.get("target") is not None:
                    seat["target_at"] = now
                self.agent_growth[row["lease_id"]] = {"guarantee": seat["guarantee"], "ceiling": seat["ceiling"], "start": seat["start"], "largest": seat["largest"], "explicit": seat["explicit"]}
            self.seats[row["seat"]] = seat
            self.event(row["lease_id"], "SEAT_RESTORED", seat=row["seat"], window=seat["window"], guarantee=seat.get("guarantee"))

    def session_default_window(self, limits, kv_capacity, model=None):
        spec = ((self.config.get("container_runtime") or {}).get("models") or {}).get(model) or {}
        configured = spec.get("session_default_context_tokens") or self.config.get("session_default_context_tokens")
        if configured:
            window = int(configured)
        else:
            page = self.ledger_page()
            window = int(kv_capacity) // self.seat_cap(limits) // page * page
        return max(2048, min(window, self.ledger_largest(limits["max-model-len"], kv_capacity)))

    def seat_window(self, lease, limits, kv_capacity, requested=None):
        if requested is not None:
            window = int(requested)
        elif lease["context_mode"] == "fixed" and lease["context_length"]:
            window = int(lease["context_length"])
        else:
            window = self.session_default_window(limits, kv_capacity, lease["model_name"])
        largest = self.ledger_largest(limits["max-model-len"], kv_capacity)
        if window < 2048 or window > largest:
            raise HTTPException(409, {"code": "context_window_unavailable", "reason": "context_window_unavailable", "requested": {"context_tokens": window}, "available": {"min_context_tokens": 2048, "max_context_tokens": largest, "kv_pool_tokens": int(kv_capacity)}, "limiting_factor": "context_pool_size", "retryable": False, "alternatives": [{"context_tokens": largest}]})
        return window

    def allocate_context_grant(self, model_name, mode, requested_context, requested_agents, limits, kv_capacity, page_tokens):
        max_context = int(limits["max-model-len"])
        if mode not in ("fixed", "remaining", "share_remaining"):
            raise HTTPException(422, "context_mode must be fixed, remaining, or share_remaining")
        if mode == "remaining" and requested_agents != 1:
            raise HTTPException(422, "remaining context allocation requires exactly one agent")
        page = max(1, int(page_tokens or 1))
        budget = self.context_grant_snapshot(model_name, kv_capacity, page)
        available = int(budget["available_guaranteed_tokens"])
        available_pages = available // page
        if mode == "fixed":
            per_agent = int(requested_context or max_context)
            if per_agent > max_context:
                raise self.capacity_error("context_limit_exceeded", {"context_tokens": per_agent}, {"max_context_tokens": max_context}, "max_model_len", False, [{"max_context_tokens": max_context}])
            committed_per_agent = ((per_agent + page - 1) // page) * page
            needed = committed_per_agent * requested_agents
            if needed > available:
                raise self.capacity_error("context_grant_unavailable", {"context_tokens_per_agent": per_agent, "agents": requested_agents, "page_rounded_tokens": needed}, {**budget, "max_context_tokens": max_context}, "guaranteed_kv_capacity", True, [{"context_mode": "remaining"}, {"context_mode": "share_remaining"}])
            return per_agent, committed_per_agent
        pages_per_agent = min(max_context // page, available_pages // requested_agents)
        per_agent = pages_per_agent * page
        if per_agent < 2048:
            raise self.capacity_error("context_grant_unavailable", {"agents": requested_agents, "context_mode": mode}, {**budget, "min_context_tokens_per_agent": 2048, "max_context_tokens": max_context}, "guaranteed_kv_capacity", True, [{"action": "retry_after_grant_release"}])
        return per_agent, per_agent

    def capacity_error(self, reason, requested, available, limiting_factor, retryable, alternatives):
        hook = getattr(self, "admission_blocked_hook", None)
        if reason == "service_draining" and hook is not None:
            with contextlib.suppress(Exception):
                hook(requested, available)
        if reason == "telemetry_unavailable" and limiting_factor == "external_vram_telemetry":
            snapshot = dict(getattr(self, "external_snapshot", {}))
            probe = {key: snapshot.get(key) for key in ("available", "error", "error_code", "returncode", "sample_revision", "collector_duration_ms")}
            sampled = snapshot.get("sampled_monotonic")
            probe["sample_age_seconds"] = round(max(0, time.monotonic() - sampled), 3) if sampled is not None else None
            available = {**available, "external_probe": probe}
            self.event(None, "EXTERNAL_GPU_TELEMETRY_UNAVAILABLE", requested=requested, limiting_factor=limiting_factor, probe=probe)
        detail = {
            "code": reason,
            "reason": reason,
            "requested": requested,
            "available": available,
            "limiting_factor": limiting_factor,
            "retryable": retryable,
            "alternatives": alternatives,
        }
        return HTTPException(409, detail, headers={"Retry-After": "5"} if retryable else None)

    @property
    def seats(self):
        return self.__dict__.setdefault("_seats", {})

    @property
    def seat_queue(self):
        return self.__dict__.setdefault("_seat_queue", OrderedDict())

    def seat_cap(self, limits):
        return max(1, int(self.config.get("conversation_seats") or limits["max-num-seqs"]))

    @property
    def usage_log(self):
        sink = self.__dict__.get("_usage_log", False)
        if sink is False:
            directory = self.config.get("usage_log_dir")
            if not directory and self.config.get("state_dir") and self.config.get("usage_log", True):
                directory = Path(self.config["state_dir"]) / "metrics"
            sink = self.__dict__["_usage_log"] = usage_module.UsageLog(directory) if directory else None
        return sink

    def usage_emit(self, kind, record):
        sink = self.usage_log
        if sink is not None:
            with contextlib.suppress(Exception):
                sink.emit(kind, record)

    def usage_seat_event(self, event, key, seat, now, idle=None):
        if self.usage_log is not None:
            self.usage_emit("seats", usage_module.seat_record(event, key, seat["model"], held_s=now - seat.get("since", now) if event != "acquired" else None, queue_len=len(self.seat_queue), seats=len(self.seats), idle_s=idle))

    def seat_purge(self, now):
        stale = float(self.config.get("seat_ticket_stale_seconds", 20))
        expired = [t for t, item in self.seat_queue.items() if now - item["seen"] > stale or item["key"] in self.seats]
        for ticket in expired:
            del self.seat_queue[ticket]
        self.drop_stale_targets(now)
        idle = float(self.config.get("conversation_idle_seconds", 900))
        if self.seat_queue:
            idle = min(idle, float(self.config.get("conversation_idle_busy_seconds", 180)))
        gone = [key for key, seat in self.seats.items() if seat["inflight"] == 0 and not seat.get("pinned") and now - seat["last"] >= idle]
        for key in gone:
            seat = self.seats.pop(key)
            self.seat_returning[key] = now
            self.event(None, "SEAT_RECLAIMED", seat=key, idle_seconds=round(now - seat["last"], 1))
            self.usage_seat_event("reclaimed", key, seat, now, idle=now - seat["last"])
            self.notify_session_end(seat["model"], key)
        if expired or gone:
            self.revise_budget()
        for key in [k for k, t in self.seat_returning.items() if now - t > 21600]:
            del self.seat_returning[key]
        self.reap_orphan_calls(now)

    def reap_orphan_calls(self, now):
        grace = float(self.config.get("orphan_call_grace_seconds", 300))
        for task, call in list(self.calls.items()):
            if task.done() and call.get("reservation_id") and now - call.get("since", now) > grace:
                self.calls.pop(task, None)
                self.event(call.get("lease_id"), "CALL_ORPHANED", call=call["call_id"])
                self.release_inference_reservation(call["reservation_id"])

    @property
    def seat_waiters(self):
        return self.__dict__.setdefault("_seat_waiters", {})

    @contextlib.contextmanager
    def seat_wait(self, key):
        ticket = f"seat:{key}"
        self.seat_waiters[ticket] = self.seat_waiters.get(ticket, 0) + 1
        try:
            yield ticket
        finally:
            self.seat_waiters[ticket] -= 1
            if not self.seat_waiters[ticket]:
                del self.seat_waiters[ticket]
                if self.seat_queue.pop(ticket, None) is not None:
                    self.revise_budget()

    def keep_lease_alive(self, lease_id):
        horizon = float(self.config.get("agent_lease_ttl_seconds", 900))
        row = self.db.execute("SELECT expires,state FROM leases WHERE id=?", (lease_id,)).fetchone()
        if row is not None and row["state"] == "active" and row["expires"] - time.time() < horizon / 2:
            self.db.execute("UPDATE leases SET expires=? WHERE id=?", (time.time() + horizon, lease_id))

    @property
    def seat_returning(self):
        return self.__dict__.setdefault("_seat_returning", {})

    def seat_short(self, tokens, pool, model_name=None):
        return pool is not None and self.ledger_committed(model_name) + int(tokens) + self.seat_overhead(model_name) > int(pool)

    def seat_blocked(self, key, ticket, cap, now, queue=True, front=False, tokens=0, pool=None, model=None, budget=None, growing=False, oneshot=False):
        self.seat_purge(now)
        if key in self.seats:
            self.seat_queue.pop(ticket, None)
            return False
        budget = self.admission_budget(model, tokens, budget)
        exact = self.exact_pool(model)
        if exact:
            cap = min(cap, int(self.container_spec(model)["max_concurrency"]))
        short = (exact or not front) and self.guarantee_short(budget, pool, model, growing)
        if not queue:
            return len(self.seats) >= cap or bool(self.seat_queue) or self.seat_short(tokens, pool, model) or short
        if ticket not in self.seat_queue:
            returning = self.seat_returning.pop(key, None) is not None
            self.seat_queue[ticket] = {"key": key, "seen": now, "rank": 0 if front else 1 if returning else 2, "window": int(tokens) if pool is not None else None, "model": model, "budget": budget, "growing": growing, "oneshot": oneshot, "since": now, "pool": pool}
            ordered = sorted(self.seat_queue.items(), key=lambda entry: entry[1]["rank"])
            self.seat_queue.clear()
            self.seat_queue.update(ordered)
        self.seat_queue[ticket]["seen"] = now
        head = next(iter(self.seat_queue))
        if (not growing or exact) and self.growth_on():
            passable = self.growth_knob("guarantee_pass_seconds")
            in_reserve = oneshot and self.ledger_split(model)[1] + budget + self.seat_overhead(model) <= self.growth_knob("batch_reserve_tokens")
            for head, item in self.seat_queue.items():
                if head == ticket or item.get("model") != model:
                    break
                expands = item.get("growing", False)
                if not (expands or exact):
                    break
                if now - item.get("since", now) >= passable and not (expands and in_reserve):
                    break
                if not self.guarantee_short(item.get("budget"), pool, model, expands):
                    break
        if head == ticket and cap == 1 and model and self.seats and self.container_spec(model)["backend"] == "openai":
            for other, seat in list(self.seats.items()):
                if seat["model"] == model and not seat.get("pinned"):
                    self.seat_drop_idle(other)
            short = (exact or not front) and self.guarantee_short(budget, pool, model, growing)
        if len(self.seats) >= cap or head != ticket or short:
            return True
        if self.seat_short(tokens, pool, model):
            if not oneshot:
                self.reclaim_room(model, self.ledger_committed(model) + int(tokens) + self.seat_overhead(model) - int(pool), now)
            return self.seat_short(tokens, pool, model)
        return False

    def seat_state(self, lease_id):
        if lease_id in self.seats:
            return "active"
        if any(item["key"] == lease_id for item in self.seat_queue.values()):
            return "queued"
        return "none"

    def seat_summary(self):
        summary = {"cap": int(self.config.get("conversation_seats") or max([int(spec.get("max_concurrency") or 1) for spec in self.config["container_runtime"].get("models", {}).values()] or [1])), "in_use": len(self.seats), "queued": len(self.seat_queue)}
        if self.ledger_on():
            summary["committed_context_tokens"] = self.ledger_committed()
        return summary

    def seat_take(self, key, ticket, model_name, lease_id, now, window=None, pinned=False, growth=None):
        self.seat_queue.pop(ticket, None)
        fresh = key not in self.seats
        seat = self.seats.setdefault(key, {"inflight": 0, "last": now, "since": now, "model": model_name, "lease_id": lease_id})
        if fresh and window is not None:
            seat["window"] = int(window)
            seat["committed"] = self.ledger_round(window)
        if fresh and growth is not None and window is not None:
            seat.update(guarantee=int(growth["guarantee"]), ceiling=int(growth["ceiling"]), start=int(growth["start"]), largest=int(growth.get("largest") or growth["ceiling"]), explicit=bool(growth.get("explicit", True)), used=0, target=None, reclaims=0)
        if pinned:
            seat["pinned"] = True
        if fresh:
            self.usage_seat_event("acquired", key, seat, now)
            self.seat_save(key, seat)
        seat["inflight"] += 1
        seat["last"] = now
        return fresh

    def seat_finished(self, key):
        seat = self.seats.get(key)
        if seat is not None:
            seat["inflight"] = max(0, seat["inflight"] - 1)
            seat["last"] = time.monotonic()

    def seat_drop(self, key):
        seat = self.seats.pop(key, None)
        if seat is not None:
            self.seat_forget(key)
            if seat.get("guarantee") and seat.get("pinned"):
                self.__dict__.setdefault("_agent_runs", collections.deque(maxlen=20)).append(max(0.0, time.monotonic() - float(seat.get("since", time.monotonic()))))
            self.event(None, "SEAT_RELEASED", seat=key)
            self.usage_seat_event("released", key, seat, time.monotonic())
            self.notify_session_end(seat["model"], key)
            self.revise_budget()

    def seat_drop_idle(self, key):
        seat = self.seats.get(key)
        if seat is not None and seat["inflight"] == 0 and not any(call["lease_id"] == key for call in self.calls.values()):
            self.seat_drop(key)

    def notify_session_end(self, model_name, key):
        async def send():
            with contextlib.suppress(Exception):
                endpoint = await self.route(model_name)
                response = await self.client.post(endpoint["base_url"] + "/v1/qe/session/finish", json={"session": key}, timeout=httpx.Timeout(5, connect=2))
                if self.usage_log is not None:
                    self.usage_emit("seats", usage_module.seat_record("finish_sent", key, model_name, queue_len=len(self.seat_queue), seats=len(self.seats)) | {"status": getattr(response, "status_code", None)})
        with contextlib.suppress(RuntimeError):
            task = asyncio.get_running_loop().create_task(send())
            self.background_notes = getattr(self, "background_notes", set())
            self.background_notes.add(task)
            task.add_done_callback(self.background_notes.discard)

    async def reserve_inference(self, lease_id, body, api, auto_output=False, counted=None, seat_key=None):
        lease = self.lease(lease_id)
        route = await self.route(lease["model_name"])
        engine = engine_named(route.get("backend"))
        if counted is not None and "prompt_tokens" in counted:
            prompt_tokens = counted["prompt_tokens"]
        else:
            prompt_tokens = await engine.count_prompt_tokens(self, route, lease, body, api)
            if counted is not None:
                counted["prompt_tokens"] = prompt_tokens
        try:
            model = await self.usable_model(lease["model_name"])
            kv_capacity = await self.kv_capacity_tokens(model)
        except (DockerRuntimeError, OSError, TimeoutError) as exc:
            raise HTTPException(503, {"code": "runtime_unavailable", "reason": "docker_control_unavailable", "requested": {"operation": "inference"}, "available": {"runtime": "temporarily_unavailable"}, "limiting_factor": "docker_control", "retryable": True, "alternatives": [{"action": "retry_after_runtime_recovers"}]}) from exc
        limits = self.backend_limits(model)
        lease_limit = int(lease["context_length"] or limits["max-model-len"])
        lease_limit = min(lease_limit, int(limits["max-model-len"]))
        ledger = self.ledger_on()
        output_value = body.get("max_output_tokens", body.get("max_completion_tokens", body.get("max_tokens")))
        try:
            output_tokens = int(output_value if output_value is not None else self.config.get("default_inference_output_tokens", 1024))
            choices = int(body.get("n", 1) or 1)
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, "Output token count and choice count must be integers") from exc
        if output_tokens < 1 or choices < 1:
            raise HTTPException(422, "Inference output token count and choice count must be positive")
        seat = seat_key or lease_id
        agent_seat = lease_id in set(getattr(self, "agent_leases", {}).values())
        held = self.seats.get(seat)
        requested_window = (counted or {}).get("seat_window")
        growth = self.agent_growth.get(lease_id) if ledger and agent_seat and seat == lease_id and self.growth_on() else None
        if growth is None and ledger and held is None and not agent_seat and requested_window is None and body.get("tools") and not (lease["context_mode"] == "fixed" and lease["context_length"]) and self.growth_on():
            growth = self.session_growth_profile(limits, self.window_pool(lease["model_name"], kv_capacity), prompt_tokens, lease["model_name"])
        if growth is not None and held is None and not growth.get("explicit", True) and prompt_tokens + self.growth_knob("context_headroom_tokens") > int(growth["ceiling"]):
            growth = dict(growth, ceiling=min(int(growth.get("largest") or growth["ceiling"]), self.ledger_round(prompt_tokens + self.growth_knob("context_headroom_tokens"))))
        if ledger:
            if held is not None and held.get("window"):
                lease_limit = int(held["window"])
            elif growth is not None:
                lease_limit = min(int(growth["ceiling"]), max(int(growth["start"]), self.ledger_round(prompt_tokens + self.growth_knob("context_start_extra_tokens"))))
            elif requested_window is None and not body.get("tools") and not agent_seat:
                lease_limit = max(2048, min(self.ledger_round(prompt_tokens + output_tokens * choices), lease_limit, self.ledger_largest(limits["max-model-len"], self.window_pool(lease["model_name"], kv_capacity))))
            else:
                lease_limit = self.seat_window(lease, limits, self.window_pool(lease["model_name"], kv_capacity), requested_window)
        elif lease["context_mode"] == "remaining":
            lease_limit = min(lease_limit, self.default_agent_context(lease["model_name"], lease_limit))
        requested_output = output_tokens
        min_clip = int(self.config.get("min_clipped_output_tokens", 4096))
        if choices > int(lease["requested_agents"]):
            raise self.capacity_error("lease_sequence_limit_exceeded", {"choices": choices}, {"lease_sequences": lease["requested_agents"]}, "lease_sequence_limit", False, [{"choices": lease["requested_agents"]}])
        async with self.lock:
            held = self.seats.get(seat)
            if ledger and held is not None and held.get("window"):
                lease_limit = int(held["window"])
            resize = None
            if ledger and self.growth_on() and self.ledger_committed(lease["model_name"]) > int(kv_capacity):
                self.reclaim_room(lease["model_name"], self.ledger_committed(lease["model_name"]) - int(kv_capacity), time.monotonic(), exclude=seat)
            growing_seat = ledger and held is not None and bool(held.get("guarantee")) and self.growth_on()
            if growing_seat:
                lease_limit, resize = self.seat_resize(seat, held, prompt_tokens, output_tokens * choices, kv_capacity, self.seat_cap(limits), time.monotonic())
            if counted is not None:
                counted["window"] = lease_limit
                if growing_seat:
                    counted["context_headers"] = {"X-Context-Window": str(int(held["window"]))} | ({"X-Context-Target": str(int(held["target"]))} if held.get("target") is not None else {})
            if auto_output:
                output_tokens = min(output_tokens, max(1, lease_limit - prompt_tokens))
            context_limit = min(lease_limit, int(limits["max-model-len"]))
            active = list(self.inference_reservations.values())
            reserved = sum(int(item["reserved_tokens"]) for item in active)
            active_sequences = sum(int(item["choices"]) for item in active)
            other_sequences = sum(int(item["choices"]) for item in active if not item.get("interactive"))
            lease_sequences = sum(int(item["choices"]) for item in active if item["lease_id"] == lease_id)
            max_sequences = int(limits["max-num-seqs"])
            interactive = lease["owner"] in self.config.get("interactive_owners", ["OpenCode owner"])
            reserved_seats = max(0, min(max_sequences - 1, int(self.config.get("interactive_reserved_seats", 0))))
            grant = int(lease.get("context_grant") or lease_limit) * int(lease["requested_agents"])
            lease_reserved = sum(int(item["reserved_tokens"]) for item in active if item["lease_id"] == lease_id)
            available_kv = max(0, kv_capacity - reserved)
            overflow_limit = min(context_limit, kv_capacity)
            min_output = min(output_tokens, min_clip)
            if choices == 1 and prompt_tokens + output_tokens > overflow_limit and overflow_limit - prompt_tokens >= min_output:
                output_tokens = overflow_limit - prompt_tokens
            admission_output = min(output_tokens, max(1, int(self.config.get("admission_output_tokens", 8192))))
            request_total = prompt_tokens + admission_output * choices
            limiting_factor = None
            ticket = (counted if counted is not None else {}).setdefault("seat_ticket", f"seat:{seat}")
            now_s = time.monotonic()
            seat_tokens = self.ledger_round(lease_limit) if ledger else 0
            seat_pool = kv_capacity if ledger else None
            seat_use = prompt_tokens + output_tokens * choices
            seat_inflight = sum(int(item.get("seat_tokens") or 0) for item in active if item.get("seat") == seat) if ledger else 0
            fresh_growth = growth if held is None else None
            seat_blocked = self.seat_blocked(seat, ticket, self.seat_cap(limits), now_s, queue=counted is not None, front=lease["owner"] == "OpenCode owner", tokens=seat_tokens, pool=seat_pool, model=lease["model_name"], budget=fresh_growth["guarantee"] if fresh_growth else None, growing=fresh_growth is not None, oneshot=ledger and held is None and requested_window is None and not body.get("tools") and not agent_seat)
            if resize == "target":
                limiting_factor = "lease_context"
            elif resize == "wait":
                limiting_factor = "guarantee_growth"
            elif prompt_tokens + min_output > overflow_limit:
                limiting_factor = "lease_context" if overflow_limit == lease_limit else "engine_context" if overflow_limit == int(limits["max-model-len"]) else "kv_pool"
            elif prompt_tokens + output_tokens > lease_limit:
                limiting_factor = "lease_context"
            elif prompt_tokens + output_tokens > int(limits["max-model-len"]):
                limiting_factor = "engine_context"
            elif not interactive and getattr(self, "owner_waiting", 0) > 0:
                limiting_factor = "owner_priority"
            elif not ledger and request_total > available_kv:
                limiting_factor = "measured_kv_capacity"
            elif lease_sequences + choices > int(lease["requested_agents"]):
                limiting_factor = "lease_sequence_limit"
            elif active_sequences + choices > max_sequences or (not interactive and other_sequences + choices > max_sequences - reserved_seats):
                limiting_factor = "max_num_seqs"
            elif seat_blocked and fresh_growth is not None and seat not in self.seats and len(self.seats) < self.seat_cap(limits) and self.guarantee_short(self.admission_budget(lease["model_name"], seat_tokens, fresh_growth["guarantee"]), seat_pool, lease["model_name"], True):
                limiting_factor = "context_guarantee"
            elif seat_blocked:
                limiting_factor = "context_pool" if seat not in self.seats and len(self.seats) < self.seat_cap(limits) and self.seat_short(seat_tokens, seat_pool, lease["model_name"]) else "conversation_seats"
            elif ledger and held is not None and seat_inflight > 0 and seat_inflight + seat_use > int(held.get("committed") or 0):
                limiting_factor = "seat_window_busy"
            if limiting_factor in ("lease_context", "engine_context", "kv_pool"):
                message = f"This model's maximum context length is {overflow_limit} tokens. However, you requested {prompt_tokens + output_tokens} tokens ({prompt_tokens} in the messages, {output_tokens} in the completion). Please reduce the length of the messages or completion."
                raise HTTPException(400, {"error": {"message": message, "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}, "code": "context_length_exceeded", "limiting_factor": limiting_factor, "requested": {"input_tokens": prompt_tokens, "output_tokens": output_tokens}, "available": {"context_tokens": overflow_limit, "lease_context_tokens": lease_limit, "kv_capacity_tokens": kv_capacity, "max_model_len": int(limits["max-model-len"])}, "retryable": False}, headers=(counted or {}).get("context_headers"))
            if limiting_factor:
                available_output = max(0, min(lease_limit - prompt_tokens, int(limits["max-model-len"]) - prompt_tokens, (lease_limit if ledger else available_kv) - prompt_tokens))
                alternatives = []
                if available_output > 0:
                    alternatives.append({"max_output_tokens": available_output})
                if limiting_factor in WAITABLE_LIMITS:
                    alternatives.append({"action": "retry_when_capacity_is_available"})
                raise self.capacity_error(
                    "inference_capacity_exceeded",
                    {"input_tokens": prompt_tokens, "output_tokens": output_tokens, "choices": choices, "total_tokens": request_total},
                {"lease_context_tokens": lease_limit, "context_grant_tokens": grant, "kv_capacity_tokens": kv_capacity, "reserved_kv_tokens": reserved, "available_kv_tokens": available_kv, **({"committed_context_tokens": self.ledger_committed(lease["model_name"]), "seat_window_tokens": seat_tokens, "seat_inflight_tokens": seat_inflight} if ledger else {}), "lease_sequences": lease["requested_agents"], "active_lease_sequences": lease_sequences, "max_num_seqs": max_sequences, "interactive_reserved_seats": 0 if interactive else reserved_seats, "active_sequences": active_sequences},
                    limiting_factor,
                    limiting_factor in WAITABLE_LIMITS,
                    alternatives,
                )
            if body.get("thinking_token_budget") and output_tokens < requested_output:
                body["thinking_token_budget"] = min(body["thinking_token_budget"], max(1, output_tokens - min(4096, output_tokens // 2)))
            if api == "responses" or "max_output_tokens" in body:
                body["max_output_tokens"] = output_tokens
            elif "max_completion_tokens" in body:
                body["max_completion_tokens"] = output_tokens
            else:
                body["max_tokens"] = output_tokens
            call_id = uuid.uuid4().hex
            fresh_seat = self.seat_take(seat, ticket, lease["model_name"], lease_id, now_s, window=lease_limit if ledger else None, pinned=ledger and agent_seat, growth=fresh_growth)
            if fresh_seat and ledger and requested_window is None and not body.get("tools") and not agent_seat:
                self.seats[seat]["oneshot"] = True
            if fresh_seat and fresh_growth is not None and counted is not None:
                self.seats[seat]["used"] = prompt_tokens
                counted["context_headers"] = {"X-Context-Window": str(int(self.seats[seat]["window"]))}
            self.inference_reservations[call_id] = {"lease_id": lease_id, "input_tokens": prompt_tokens, "output_tokens": output_tokens, "choices": choices, "reserved_tokens": request_total, "interactive": interactive, "seat": seat, "seat_tokens": seat_use, "oneshot": bool(fresh_seat and not body.get("tools") and not agent_seat)}
            self.revise_budget()
            return call_id, prompt_tokens, output_tokens, request_total

    def release_inference_reservation(self, call_id):
        item = self.inference_reservations.pop(call_id, None)
        if item is not None:
            self.speed.stop(call_id, time.monotonic())
            self.seat_finished(item.get("seat"))
            held = self.seats.get(item.get("seat"))
            if item.get("oneshot") and held is not None and held["inflight"] == 0:
                self.seat_drop(item["seat"])
            self.revise_budget()

    def check_model_capacity(self, model, capacity):
        if not capacity.get("windows_gpu", {}).get("available"):
            raise self.capacity_error("telemetry_unavailable", {"model": model["name"]}, {"external_vram": "unknown"}, "external_vram_telemetry", True, [{"action": "retry_when_telemetry_is_available"}])
        claim = int(self.container_spec(model["name"]).get("vram_claim_bytes") or 0)
        item = (capacity.get("capacity_estimate") or [None])[0]
        available = item.get("available_llm_budget_bytes") if item else None
        if available is None:
            raise self.capacity_error("telemetry_unavailable", {"vram_bytes": claim}, {"available_llm_bytes": None}, "gpu_memory_telemetry", True, [{"action": "retry_when_telemetry_is_available"}])
        spec_gpus = [int(item) for item in self.container_spec(model["name"]).get("gpu_indices") or []]
        model_gpus = spec_gpus or list(self.gpu_indices)
        per_card = claim // max(1, len(model_gpus))
        free_by_index = (item or {}).get("free_by_index") or getattr(self, "gpu_free_by_index", None)
        min_free = min(item["free_by_index"].values()) if (item or {}).get("free_by_index") else getattr(self, "gpu_min_free_bytes", None)
        if spec_gpus and free_by_index and all(index in free_by_index for index in spec_gpus):
            min_free = min(free_by_index[index] for index in spec_gpus)
        if (len(model_gpus) > 1 or spec_gpus) and min_free is not None and min_free < per_card:
            raise self.capacity_error("insufficient_vram", {"vram_bytes": claim}, {"smallest_card_free_bytes": min_free, "required_per_card_bytes": per_card}, "per_card_vram", True, [{"action": "wait_for_external_memory_to_be_released"}])
        if available < claim:
            raise self.capacity_error("insufficient_vram", {"vram_bytes": claim}, {"available_llm_bytes": available, "external_bytes": item["external_process_bytes"]}, "llm_vram_budget", True, [{"action": "wait_for_external_memory_to_be_released"}])

    async def acquire(self, spec):
        if spec.kind == "video":
            raise HTTPException(501, {"code": "unsupported_operation", "operation": "video", "message": "Video and ComfyUI workloads are not supported by this broker."})
        if not self.uses_docker():
            raise HTTPException(503, {"code": "runtime_unavailable", "requested": {"model": spec.model_name}, "available": {}, "limiting_factor": "runtime_backend", "retryable": False, "alternatives": []})
        async with self.lock:
            self._expire_photo_reservation()
            self._expire_runtime_maintenance()
            self._llm_wants(spec.model_name)
            if self.draining:
                raise self.capacity_error("service_draining", {"operation": "agent_start"}, {"service_state": "draining"}, "service_state", True, [{"action": "retry_after_drain"}])
            if self.model_reservation_conflicts(spec.model_name):
                raise self.admission_error("agent_start", spec.model_name)
        return await self.acquire_docker(spec)

    async def acquire_waiting(self, spec, timeout=900.0, abandoned=None):
        deadline = time.monotonic() + timeout
        while True:
            if abandoned is not None and abandoned.is_set():
                raise HTTPException(499, {"code": "client_disconnected"})
            changed = self.capacity_changed
            try:
                return await self.acquire(spec)
            except HTTPException as exc:
                remaining = deadline - time.monotonic()
                if not retryable_acquisition_error(exc) or remaining <= 0:
                    raise
                try:
                    await asyncio.wait_for(changed.wait(), timeout=min(5.0, max(0.5, remaining)))
                except asyncio.TimeoutError:
                    pass

    async def acquire_docker(self, spec):
        if spec.kind == "video":
            raise HTTPException(501, {"code": "unsupported_operation", "operation": "video", "message": "Video and ComfyUI workloads are not supported by this broker."})
        if spec.request_id:
            async with self.lock:
                prior = self.db.execute("SELECT id FROM leases WHERE id=?", (spec.request_id,)).fetchone()
                if prior is not None:
                    raise HTTPException(409, {"code": "lease_request_id_already_used", "request_id": spec.request_id})
        serving = self.serving_model(self.canonical_model(spec.model_name))
        if serving is None:
            external = await self.observe_external()
            if not external.get("available"):
                raise self.capacity_error("telemetry_unavailable", {"operation": "agent_start"}, {"external_vram": "unknown"}, "external_vram_telemetry", True, [{"action": "retry_when_telemetry_is_available"}])
            await self.ensure_recent_pressure()
        if self.external_pressure_active:
            raise self.capacity_error("insufficient_vram", {"operation": "agent_start"}, {"available_llm_bytes": 0}, "llm_vram_budget", True, [{"action": "wait_for_external_memory_to_be_released"}])
        model_name = self.canonical_model(spec.model_name)
        spec.model_name = model_name
        codex_models = self.config.get("codex_model_names", [])
        if not model_name or model_name not in self.config.get("managed_models", []) or (codex_models and model_name not in codex_models):
            raise HTTPException(422, {"code": "model_unavailable", "requested": {"model": model_name}, "available": {"models": codex_models}, "limiting_factor": "model_configuration", "retryable": False, "alternatives": []})
        model = serving or await self.model(model_name)
        limits = self.backend_limits(model)
        if "max-num-seqs" not in limits or "max-model-len" not in limits:
            raise self.capacity_error("model_limit_unknown", {"model": model_name}, {"engine_limits": limits}, "vllm_engine_limits", False, [])
        if not model.get("replicas"):
            await self.require_artifacts(model_name)
        context_length = int(spec.context_length or limits["max-model-len"])
        if context_length > limits["max-model-len"]:
            raise self.capacity_error("context_limit_exceeded", {"context_tokens": context_length}, {"max_context_tokens": limits["max-model-len"]}, "max_model_len", False, [{"max_context_tokens": limits["max-model-len"]}])
        requested_agents = int(spec.requested_agents)
        if requested_agents > int(limits["max-num-seqs"]):
            raise self.capacity_error("sequence_limit_exceeded", {"agents": requested_agents}, {"max_num_seqs": int(limits["max-num-seqs"])}, "max_num_seqs", False, [{"max_agents": int(limits["max-num-seqs"])}])
        if spec.context_mode == "remaining" and requested_agents != 1:
            raise HTTPException(422, "remaining context allocation requires exactly one agent")
        await self.evict_other_models(model_name)
        capacity = None if model.get("replicas") else await self.measure_capacity(model_name)
        async with self.lock:
            self._expire_photo_reservation()
            self._expire_runtime_maintenance()
            self._llm_wants(model_name)
            if getattr(self, "draining", False):
                raise self.capacity_error("service_draining", {"operation": "agent_start"}, {"service_state": "draining"}, "service_state", True, [{"action": "retry_after_drain"}])
            if self.model_reservation_conflicts(model_name):
                raise self.admission_error("agent_start", model_name)
            self.sweep()
            current = self.active_leases("agent")
            if len(current) >= self.max_agent_leases:
                raise self.capacity_error("agent_queue_full", {"agents": 1}, {"active_agents": len(current), "agent_limit": self.max_agent_leases}, "agent_queue", True, [{"action": "retry_after_capacity_is_available"}])
            if any(lease["state"] in ("evicting", "expiring") for lease in current):
                raise self.capacity_error("waiting_for_release", {"agents": 1}, {"releasing_leases": len(current)}, "lease_transition", True, [{"action": "retry_after_release"}])
            if any(lease["state"] == "starting" for lease in current):
                raise self.capacity_error("model_loading", {"model": model_name}, {"model_state": "loading"}, "model_state", True, [{"action": "retry_after_model_is_ready"}])
            if any(lease["model_name"] != model_name for lease in current):
                raise self.capacity_error("model_in_use", {"model": model_name}, {"active_models": sorted({lease["model_name"] for lease in current})}, "single_model_runtime", True, [{"action": "wait_for_active_jobs"}])
            if not current and not model.get("replicas"):
                self.check_model_capacity(model, capacity)
            if model.get("replicas"):
                await self.prepare_gpu(self.model_gpus(model_name), warm=True)
            lease_id = spec.request_id or uuid.uuid4().hex
            if spec.request_id and self.db.execute("SELECT id FROM leases WHERE id=?", (lease_id,)).fetchone() is not None:
                raise HTTPException(409, {"code": "lease_request_id_already_used", "request_id": lease_id})
            now = time.time()
            self.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated,context_mode,context_grant,grant_page_tokens) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (lease_id, spec.owner, "agent", model_name, requested_agents, context_length, now + spec.ttl_seconds, "starting", now, now, spec.context_mode, None, None))
            self.event(lease_id, "LEASE_REQUESTED", owner=spec.owner, kind="agent", model=model_name, requested_agents=requested_agents, context_length=context_length)
            self.revise_budget()
        started_model = False
        try:
            serving = self.serving_model(model_name) is not None and not self.model_start_lock.locked()
            if not serving:
                await self.model_start_lock.acquire()
            try:
                already_serving = self.serving_model(model_name) is not None
                model = await self.usable_model(model_name)
                if not model.get("ready_replicas"):
                    if not model.get("replicas"):
                        started_model = True
                        await self.set_replicas(model, 1)
                    else:
                        async with self.lock:
                            if not self.draining:
                                self.model_state = "loading"
                    await self.wait_model(model_name, True)
                    model = await self.model(model_name)
                    async with self.lock:
                        if not self.draining:
                            self.model_state = "ready"
            finally:
                if not serving:
                    self.model_start_lock.release()
            if model.get("ready_replicas"):
                if not already_serving:
                    await self.ensure_recent_pressure()
                if self.external_pressure_active:
                    raise self.capacity_error("insufficient_vram", {"model": model_name}, {"external_pressure": True}, "llm_vram_budget", True, [{"action": "wait_for_external_memory_to_be_released"}])
            else:
                measured = await self.measure_capacity(model_name)
                capacity = measured["capacity_estimate"][0] if measured["capacity_estimate"] else None
                if not capacity or not capacity["external_reserve_satisfied"]:
                    raise self.capacity_error("insufficient_vram", {"model": model_name}, {"gpu_budget": capacity}, "llm_vram_budget", True, [{"action": "wait_for_external_memory_to_be_released"}])
            external = self.known_external() if already_serving else await self.observe_external()
            if not already_serving and not external.get("available"):
                raise self.capacity_error("telemetry_unavailable", {"operation": "agent_start"}, {"external_vram": "unknown"}, "external_vram_telemetry", True, [{"action": "retry_when_telemetry_is_available"}])
            kv_capacity = None
            page_tokens = None
            async with self.lock:
                current = self.lease(lease_id)
                if current["state"] != "starting" or current["expires"] <= time.time():
                    raise self.capacity_error("lease_expired_during_start", {"lease_id": lease_id}, {"lease_state": current["state"]}, "lease_state", False, [])
                grant = context_length
                committed = None
                if kv_capacity is not None:
                    grant, committed = self.allocate_context_grant(model_name, spec.context_mode, spec.context_length, requested_agents, limits, kv_capacity, page_tokens)
                self.db.execute("UPDATE leases SET state='active',context_length=?,context_grant=?,grant_page_tokens=?,updated=? WHERE id=?", (grant, committed, page_tokens, time.time(), lease_id))
                self.event(lease_id, "LEASE_GRANTED", external_bytes=int(external.get("external_memory_bytes") or 0), context_mode=spec.context_mode, context_grant=grant, committed_context_tokens=committed, requested_agents=requested_agents)
                self.revise_budget()
            self.last_model_activity = time.monotonic()
            active_lease = self.lease(lease_id)
            return {"lease_id": lease_id, "state": "active", "kind": "agent", "model": model_name, "requested_agents": requested_agents, "context_mode": spec.context_mode, "requested_context_length": spec.context_length, "context_grant_tokens": active_lease["context_length"], "committed_context_tokens": (active_lease["context_grant"] or 0) * requested_agents, "backend_limits": limits, "windows_gpu_observation": external, "inference_url": f"{self.config['public_url']}/v1/leases/{lease_id}/chat/completions", "lease_header": "X-GPU-Lease", "expires_at": now + spec.ttl_seconds}
        except BaseException as exc:
            async with self.lock:
                current = self.lease(lease_id)
                if current["state"] in ("starting", "active"):
                    self.db.execute("UPDATE leases SET state='failed',updated=? WHERE id=?", (time.time(), lease_id))
                    self.event(lease_id, "LEASE_FAILED", kind="agent")
                    self.revise_budget()
                cancelled = current["state"] == "cancelled"
            if started_model and not cancelled:
                async with self.model_start_lock:
                    if not self.active_leases() and not self.calls:
                        with contextlib.suppress(Exception):
                            container = await self.docker.inspect(self.container_spec(model_name)["container_name"])
                            label = self.config["container_runtime"]["managed_label"]
                            if container and (container.get("Config") or {}).get("Labels", {}).get(label) == "true":
                                await self.set_replicas(await self.model(model_name), 0)
                                await self.wait_model(model_name, False)
            async with self.lock:
                update_model_state = not self.draining
            if update_model_state:
                detail = exc.detail if isinstance(exc, HTTPException) and isinstance(exc.detail, dict) else {}
                if detail.get("code") == "model_start_failed":
                    async with self.lock:
                        if not self.draining:
                            self.model_state = "error"
                else:
                    with contextlib.suppress(Exception):
                        loaded = await self.model(model_name)
                        async with self.lock:
                            if not self.draining:
                                self.model_state = "ready" if loaded.get("ready_replicas") else "idle"
            raise

    async def cancel_lease_request(self, request_id, spec):
        if not spec.request_id or spec.request_id != request_id:
            raise HTTPException(422, {"code": "lease_request_id_mismatch"})
        async with self.lock:
            row = self.db.execute("SELECT * FROM leases WHERE id=?", (request_id,)).fetchone()
            if row is not None and (row["owner"] != spec.owner or row["kind"] != spec.kind or row["model_name"] != spec.model_name):
                raise HTTPException(409, {"code": "lease_request_identity_mismatch", "request_id": request_id})
            if row is None:
                now = time.time()
                try:
                    self.db.execute("BEGIN IMMEDIATE")
                    self.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated,context_mode) VALUES(?,?,?,?,?,?,?,?,?,?,?)", (request_id, spec.owner, spec.kind, spec.model_name, spec.requested_agents, spec.context_length, now + spec.ttl_seconds, "cancelled", now, now, spec.context_mode))
                    self.event(request_id, "LEASE_REQUEST_CANCELLED", owner=spec.owner, kind=spec.kind, model=spec.model_name, before_admission=True)
                    self.db.execute("COMMIT")
                except BaseException:
                    if self.db.in_transaction:
                        with contextlib.suppress(sqlite3.Error):
                            self.db.execute("ROLLBACK")
                    raise
                self.revise_budget()
                return {"request_id": request_id, "lease_id": request_id, "owner": spec.owner, "state": "cancelled", "acknowledged": True}
            state = row["state"]
            if state == "cancelled":
                return {"request_id": request_id, "lease_id": request_id, "owner": spec.owner, "state": "cancelled", "acknowledged": True}
            if state == "released":
                return {"request_id": request_id, "lease_id": request_id, "owner": spec.owner, "state": "released", "acknowledged": True}
            if state not in ("starting", "active"):
                raise HTTPException(409, {"code": "lease_request_not_cancellable", "request_id": request_id, "state": state})
            if any(request["lease_id"] == request_id for request in self.calls.values()):
                raise HTTPException(409, "GPU lease still has in-flight requests")
            state = "cancelled" if state == "starting" else "released"
            now = time.time()
            try:
                self.db.execute("BEGIN IMMEDIATE")
                self.db.execute("UPDATE leases SET state=?,updated=? WHERE id=?", (state, now, request_id))
                self.event(request_id, "LEASE_REQUEST_CANCELLED", owner=spec.owner, kind=spec.kind, model=spec.model_name, previous_state=row["state"])
                self.db.execute("COMMIT")
            except BaseException:
                if self.db.in_transaction:
                    with contextlib.suppress(sqlite3.Error):
                        self.db.execute("ROLLBACK")
                raise
            self.revise_budget()
            if not self.active_leases():
                self.last_model_activity = time.monotonic()
            return {"request_id": request_id, "lease_id": request_id, "owner": spec.owner, "state": state, "acknowledged": True}

    async def release(self, lease_id):
        async with self.lock:
            row = self.lease(lease_id)
            if row["state"] not in ("active", "starting", "evicting", "expiring"):
                return row
            if any(request["lease_id"] == lease_id for request in self.calls.values()):
                raise HTTPException(409, "GPU lease still has in-flight requests")
            other_model_leases = [lease for lease in self.active_leases() if lease["model_name"] == row["model_name"] and lease["id"] != lease_id and lease["state"] != "expiring"] if row["model_name"] else []
            stop_model = False
            self.db.execute("UPDATE leases SET state='expiring',updated=? WHERE id=?", (time.time(), lease_id))
        async with self.lock:
            self.db.execute("UPDATE leases SET state='released',updated=? WHERE id=?", (time.time(), lease_id))
            self.event(lease_id, "LEASE_RELEASED")
            self.seat_drop(lease_id)
            getattr(self, "agent_turn_rates", {}).pop(lease_id, None)
            if not self.active_leases():
                self.last_model_activity = time.monotonic()
            self.revise_budget()
            return self.lease(lease_id)

    async def renew(self, lease_id, seconds):
        async with self.lock:
            row = self.lease(lease_id)
            if row["state"] != "active":
                raise HTTPException(409, "Lease is no longer active")
            expiry = time.time() + seconds
            self.db.execute("UPDATE leases SET expires=?,updated=? WHERE id=?", (expiry, time.time(), lease_id))
            self.event(lease_id, "LEASE_RENEWED", ttl_seconds=seconds)
            return {**self.lease(lease_id), "expires_at": expiry}

    def events_since(self, lease_id, after=0):
        if lease_id:
            rows = self.db.execute("SELECT * FROM events WHERE lease_id=? AND id>? ORDER BY id LIMIT 100", (lease_id, after)).fetchall()
        else:
            rows = self.db.execute("SELECT * FROM events WHERE id>? ORDER BY id LIMIT 100", (after,)).fetchall()
        return [{"id": r["id"], "lease_id": r["lease_id"], "event": r["event"], "payload": json.loads(r["payload"]), "created": r["created"]} for r in rows]

    async def wait_for_client_disconnect(self, request):
        state = getattr(request, "state", None)
        event = getattr(state, "codex_client_disconnect_event", None) if state is not None else None
        if event is None:
            while not await request.is_disconnected():
                await asyncio.sleep(0.05)
            return True
        while True:
            if event.is_set():
                return True
            monitor_task = getattr(state, "codex_client_disconnect_monitor", None)
            if monitor_task is None or monitor_task.done():
                monitor_task = asyncio.create_task(self.monitor_client_disconnect(request, event))
                state.codex_client_disconnect_monitor = monitor_task
            event_task = asyncio.create_task(event.wait())
            try:
                done, _ = await asyncio.wait({event_task, monitor_task}, return_when=asyncio.FIRST_COMPLETED)
                if event.is_set():
                    return True
                if monitor_task in done and not monitor_task.cancelled():
                    monitor_task.result()
                    raise RuntimeError("client disconnect monitor stopped before disconnect")
            finally:
                if not event_task.done():
                    event_task.cancel()
                with contextlib.suppress(BaseException):
                    await event_task

    async def monitor_client_disconnect(self, request, event):
        while not event.is_set():
            message = await request.receive()
            if message.get("type") == "http.disconnect":
                event.set()
                return

    def record_client_disconnect(self, lease_id, call_id, request, phase):
        state = getattr(request, "state", None) if request is not None else None
        owner = state if state is not None else request
        if owner is not None and getattr(owner, "codex_client_disconnect_recorded", False):
            return
        if owner is not None:
            owner.codex_client_disconnect_recorded = True
        self.event(lease_id, "INFERENCE_CLIENT_DISCONNECTED", call_id=call_id, phase=phase)

    async def close_client_disconnect_monitor(self, request):
        state = getattr(request, "state", None) if request is not None else None
        monitor_task = getattr(state, "codex_client_disconnect_monitor", None) if state is not None else None
        if monitor_task is not None and not monitor_task.done():
            monitor_task.cancel()
        if monitor_task is not None:
            with contextlib.suppress(BaseException):
                await monitor_task

    @staticmethod
    async def release_upstream(upstream):
        node = upstream
        for name in ("stream", "_stream", "_httpcore_stream", "_stream", "_connection"):
            node = getattr(node, name, None)
            if node is None:
                break
        count = getattr(node, "_request_count", None)
        try:
            await upstream.aclose()
        finally:
            if node is not None and getattr(getattr(node, "_state", None), "name", "") == "ACTIVE" and getattr(node, "_request_count", None) == count:
                await node._response_closed()

    @classmethod
    async def close_upstream(cls, upstream):
        closing = asyncio.ensure_future(cls.release_upstream(upstream))
        try:
            await asyncio.shield(closing)
        except BaseException:
            closing.add_done_callback(lambda task: task.cancelled() or task.exception())
            raise

    async def send_until_client_disconnect_or_headers(self, lease_id, call_id, request, client_request):
        send_task = asyncio.create_task(self.client.send(client_request, stream=True))
        disconnect_task = None
        try:
            if request is None:
                return await send_task
            disconnect_task = asyncio.create_task(self.wait_for_client_disconnect(request))
            done, _ = await asyncio.wait(
                {send_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED,
            )
            if send_task in done or send_task.done():
                return await send_task
            if disconnect_task.done():
                await disconnect_task
                if send_task.done():
                    return await send_task
                self.record_client_disconnect(lease_id, call_id, request, "upstream_headers")
                send_task.cancel()
                try:
                    response = await send_task
                except BaseException:
                    response = None
                if response is not None:
                    with contextlib.suppress(Exception):
                        await response.aclose()
                raise asyncio.CancelledError()
            return await send_task
        finally:
            if disconnect_task is not None and not disconnect_task.done():
                disconnect_task.cancel()
            if disconnect_task is not None:
                with contextlib.suppress(BaseException):
                    await disconnect_task
            if not send_task.done():
                send_task.cancel()
                with contextlib.suppress(BaseException):
                    await send_task

    async def stream_until_client_disconnect(self, lease_id, call_id, request, upstream):
        iterator = upstream.aiter_bytes().__aiter__()
        disconnect_task = None
        next_chunk_task = None
        disconnect_observed = False
        try:
            if request is None:
                async for chunk in iterator:
                    yield chunk
                return
            disconnect_task = asyncio.create_task(self.wait_for_client_disconnect(request))
            while True:
                next_chunk_task = asyncio.create_task(iterator.__anext__())
                if disconnect_observed:
                    done, _ = await asyncio.wait({next_chunk_task}, timeout=0)
                else:
                    done, _ = await asyncio.wait(
                        {next_chunk_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED,
                    )
                if next_chunk_task in done or next_chunk_task.done():
                    try:
                        chunk = await next_chunk_task
                    except StopAsyncIteration:
                        return
                    disconnect_observed = disconnect_observed or disconnect_task.done()
                    next_chunk_task = None
                    yield chunk
                    continue
                if not disconnect_observed:
                    await disconnect_task
                    if next_chunk_task.done():
                        try:
                            chunk = await next_chunk_task
                        except StopAsyncIteration:
                            return
                        disconnect_observed = True
                        next_chunk_task = None
                        yield chunk
                        continue
                self.record_client_disconnect(lease_id, call_id, request, "upstream_body")
                next_chunk_task.cancel()
                with contextlib.suppress(BaseException):
                    await next_chunk_task
                next_chunk_task = None
                raise asyncio.CancelledError()
        finally:
            if next_chunk_task is not None and not next_chunk_task.done():
                next_chunk_task.cancel()
            if next_chunk_task is not None:
                with contextlib.suppress(BaseException):
                    await next_chunk_task
            if disconnect_task is not None and not disconnect_task.done():
                disconnect_task.cancel()
            if disconnect_task is not None:
                with contextlib.suppress(BaseException):
                    await disconnect_task

    @staticmethod
    def first_frame_busy_code(held):
        lines = [line for line in b"".join(held).decode("utf-8", "replace").splitlines() if line.strip() and not line.startswith(":")]
        data = next((line for line in lines if line.startswith("data:")), None)
        if data is None:
            return False, None
        try:
            error = json.loads(data[5:].strip()).get("error")
        except (ValueError, AttributeError):
            return True, None
        code = error.get("code") if isinstance(error, dict) else None
        return True, code if isinstance(code, str) and (code.startswith("engine_busy") or code == "engine_no_room") else None

    async def peek_engine_refusal(self, source):
        iterator = source.__aiter__()
        held = []
        pending = None
        busy = None
        deadline = time.monotonic() + float(self.config.get("stream_busy_peek_seconds", 20))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if pending is None:
                pending = asyncio.ensure_future(iterator.__anext__())
            done, _ = await asyncio.wait({pending}, timeout=remaining)
            if not done:
                break
            try:
                chunk = pending.result()
            except StopAsyncIteration:
                pending = None
                break
            except BaseException:
                pending = None
                raise
            pending = None
            held.append(chunk)
            seen, busy = self.first_frame_busy_code(held)
            if seen:
                break
        if busy is not None:
            with contextlib.suppress(BaseException):
                await source.aclose()
            return busy, None

        async def rest():
            for chunk in held:
                yield chunk
            if pending is not None:
                try:
                    yield await pending
                except StopAsyncIteration:
                    return
            async for chunk in iterator:
                yield chunk

        return None, rest()

    def usage_context(self, lease_id, body, request, api, seat_key):
        if self.usage_log is None:
            return None
        try:
            model = self.lease(lease_id)["model_name"]
        except Exception:
            model = None
        client = "batch" if request is None else "direct" if seat_key else "agent"
        return {"start": time.monotonic(), "model": model, "client": client, "session": usage_module.session_hash(seat_key or lease_id), "lease_id": lease_id, "api": api, "stream": bool(body.get("stream")), "queue_wait": 0.0, "retries": 0, "status": None}

    def usage_finish(self, ctx, scanner=None, **fields):
        if ctx is None or ctx.get("done"):
            return
        ctx["done"] = True
        ctx.update(fields)
        with contextlib.suppress(Exception):
            if scanner is not None:
                scanner.close()
            record = usage_module.build_request_record(ctx, scanner)
            if record["decode_tps"] is not None and not record["error_code"] and record["finish_reason"] not in ("error", "cancelled", "client_gone") and ctx["lease_id"] in self.agent_leases.values():
                self.__dict__.setdefault("agent_turn_rates", {})[ctx["lease_id"]] = record["decode_tps"]
            self.usage_emit("requests", record)

    def usage_failure(self, ctx, exc):
        if isinstance(exc, HTTPException):
            detail = exc.detail if isinstance(exc.detail, dict) else {}
            inner = detail.get("error") if isinstance(detail.get("error"), dict) else {}
            self.usage_finish(ctx, status=exc.status_code, error_code=str(detail.get("code") or inner.get("code") or detail.get("reason") or exc.status_code))
        elif isinstance(exc, asyncio.CancelledError):
            self.usage_finish(ctx, finish_override="cancelled" if ctx and ctx.get("client") == "batch" else "client_gone")
        else:
            self.usage_finish(ctx, status=500, error_code=type(exc).__name__)

    async def proxy(self, lease_id, body, request, api="chat/completions", seat_key=None, seat_window=None):
        deadline = time.monotonic() + float(self.config.get("inference_capacity_wait_seconds", 900))
        queue_deadline = time.monotonic() + float(self.config.get("agent_max_queue_wait_seconds", 21600))
        attempt = 0
        ctx = self.usage_context(lease_id, body, request, api, seat_key)
        try:
            while True:
                try:
                    response = await self.proxy_once(lease_id, copy.deepcopy(body) if attempt else body, request, api, seat_key, deadline, ctx, seat_window)
                    if not isinstance(response, StreamingResponse):
                        self.usage_finish(ctx, status=response.status_code)
                    return response
                except EngineBusy as busy:
                    attempt += 1
                    if ctx is not None:
                        ctx["retries"] += 1
                    changed = self.capacity_changed
                    remaining = queue_deadline - time.monotonic()
                    self.keep_lease_alive(lease_id)
                    if remaining <= 0 or (request is not None and await request.is_disconnected()):
                        raise HTTPException(409, {"code": busy.code, "reason": busy.code, "requested": {"operation": "inference"}, "available": {}, "limiting_factor": "engine_busy_protected", "retryable": True, "alternatives": [{"action": "retry_when_capacity_is_available"}]}, headers={"Retry-After": "5"})
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(changed.wait(), timeout=min(max(1.0, busy.retry_after), remaining))
        except BaseException as exc:
            self.usage_failure(ctx, exc)
            raise

    async def proxy_once(self, lease_id, body, request, api, seat_key, deadline, ctx=None, seat_window=None):
        row = self.lease(lease_id)
        if row["kind"] != "agent" or row["state"] != "active":
            raise HTTPException(409, "Agent lease is not active for inference")
        task = asyncio.current_task()
        reservation_id = None
        call_id = uuid.uuid4().hex
        self.calls[task] = {"lease_id": lease_id, "call_id": call_id, "reservation_id": reservation_id}
        try:
            if self.serving_model(row["model_name"]) is None:
                external = await self.observe_external()
                if not external.get("available"):
                    raise self.capacity_error("telemetry_unavailable", {"operation": "inference"}, {"external_vram": "unknown"}, "external_vram_telemetry", True, [{"action": "retry_when_telemetry_is_available"}])
                await self.ensure_recent_pressure()
            if self.external_pressure_active:
                raise self.capacity_error("insufficient_vram", {"operation": "inference"}, {"available_llm_bytes": 0}, "llm_vram_budget", True, [{"action": "wait_for_external_memory_to_be_released"}])
            if not self.lease_accepts_model(lease_id, row["model_name"], body.get("model")):
                raise HTTPException(403, "The requested model does not match the agent lease")
            body["model"] = row["model_name"]
            self.require_supported_input(row["model_name"], body)
            engine = engine_for(self.container_spec(row["model_name"]))
            if api == "responses" and not engine.responses_api:
                raise HTTPException(501, {"code": "responses_not_supported", "message": "This backend serves /v1/chat/completions only; use the lease chat completions URL"})
            if api == "chat/completions" and engine.single_completion:
                if body.get("n") not in (None, 1):
                    raise HTTPException(422, {"code": "n_not_supported", "message": "The model backend produces one completion per request"})
                for tool in body.get("tools") or []:
                    function = tool.get("function") if isinstance(tool, dict) else None
                    if isinstance(function, dict) and function.get("strict") is True:
                        raise HTTPException(422, {"code": "strict_tools_not_supported", "message": "The model backend cannot enforce strict function arguments"})
            auto_output = api == "chat/completions" and "max_tokens" not in body and "max_completion_tokens" not in body
            if auto_output:
                body["max_tokens"] = getattr(self, "agent_output_limits", {}).get(lease_id) or default_output_tokens(self.config.get("default_inference_output_tokens", 8192), row["context_length"])
            reasoning_level = body.pop("reasoning_level", None)
            if reasoning_level is None:
                reasoning_level = getattr(self, "agent_reasoning_levels", {}).get(lease_id)
            if reasoning_level is not None:
                engine.apply_reasoning(body, reasoning_level, api, output_limited=lease_id in getattr(self, "agent_output_limits", {}))
            agent_temperature = getattr(self, "agent_temperatures", {}).get(lease_id)
            if agent_temperature is not None:
                body["temperature"] = agent_temperature
            wait_deadline = deadline
            counted = {} if seat_window is None else {"seat_window": int(seat_window)}
            owner_waiting = False
            requested_output = body.get("max_output_tokens", body.get("max_completion_tokens", body.get("max_tokens")))
            wait_started = time.monotonic()
            try:
                with self.seat_wait(seat_key or lease_id):
                    while True:
                        changed = self.capacity_changed
                        try:
                            reservation_id, input_tokens, output_tokens, reserved_tokens = await self.reserve_inference(lease_id, body, api, auto_output=auto_output and lease_id in getattr(self, "agent_output_limits", {}), counted=counted, seat_key=seat_key)
                            break
                        except HTTPException as exc:
                            detail = exc.detail if isinstance(exc.detail, dict) else {}
                            if detail.get("retryable") is False:
                                raise
                            if detail.get("limiting_factor") in QUEUE_LIMITS:
                                wait_deadline = max(wait_deadline, wait_started + float(self.config.get("agent_max_queue_wait_seconds", 21600)))
                                self.keep_lease_alive(lease_id)
                            remaining = wait_deadline - time.monotonic()
                            if request is not None and await request.is_disconnected():
                                raise
                            if exc.status_code != 409 or detail.get("limiting_factor") not in WAITABLE_LIMITS or remaining <= 0:
                                raise
                            if not owner_waiting and row["owner"] in self.config.get("interactive_owners", ["OpenCode owner"]) and detail.get("limiting_factor") == "measured_kv_capacity":
                                owner_waiting = True
                                self.owner_waiting = getattr(self, "owner_waiting", 0) + 1
                            with contextlib.suppress(asyncio.TimeoutError):
                                await asyncio.wait_for(changed.wait(), timeout=min(5.0, remaining))
            finally:
                if owner_waiting:
                    self.owner_waiting -= 1
                    self.revise_budget()
            call_id = reservation_id
            self.calls[task] = {"lease_id": lease_id, "call_id": call_id, "reservation_id": reservation_id, "since": time.monotonic()}
            if ctx is not None:
                ctx["queue_wait"] += time.monotonic() - wait_started
                ctx.update(prompt_tokens=input_tokens, max_requested=requested_output, max_granted=output_tokens, window=counted.get("window"))
        except BaseException:
            self.calls.pop(task, None)
            if reservation_id:
                self.release_inference_reservation(reservation_id)
            raise
        endpoint = {}
        upstream = None
        try:
            endpoint = await self.route(row["model_name"])
            body.pop("_broker_agent_id", None)
            matching_agents = [agent for agent, lease in self.agent_leases.items() if lease == lease_id]
            if len(matching_agents) == 1:
                engine_for(self.container_spec(row["model_name"])).tag_agent(body, matching_agents[0])
            if api == "chat/completions" and body.get("stream") and lease_id in self.agent_leases.values():
                body["stream_options"] = dict(body.get("stream_options") or {}, include_usage=True)
            suffix = "/v1/responses" if api == "responses" else "/v1/chat/completions"
            client_request = self.client.build_request("POST", endpoint["base_url"] + suffix, json=body, timeout=httpx.Timeout(1800, connect=5))
            with contextlib.suppress(AttributeError, TypeError):
                client_request.headers["X-QE-Session"] = seat_key or lease_id
            if ctx is not None:
                ctx["sent"] = time.monotonic()
            if not body.get("stream"):
                self.speed.start(reservation_id, lease_id, time.monotonic())
            try:
                upstream = await self.send_until_client_disconnect_or_headers(lease_id, call_id, request, client_request)
            except httpx.TransportError as exc:
                raise HTTPException(503, {"reason": "backend_unavailable", "requested": {"operation": "inference"}, "available": {}, "limiting_factor": "backend_connection", "retryable": True, "alternatives": [{"action": "retry"}]}, headers={"Retry-After": "5"}) from exc
            if ctx is not None:
                ctx["status"] = upstream.status_code
            if upstream.status_code >= 400:
                content = await upstream.aread()
                await upstream.aclose()
                await self.close_client_disconnect_monitor(request)
                self.calls.pop(task, None)
                self.release_inference_reservation(reservation_id)
                payload = json.loads(content) if content.startswith(b"{") else {"error": content.decode("utf-8", "replace")[:1000]}
                busy_code = ((payload.get("error") or {}).get("code") if isinstance(payload.get("error"), dict) else None) or payload.get("code")
                if upstream.status_code == 503 and busy_code in ENGINE_BUSY_CODES:
                    try:
                        retry_after = float(upstream.headers.get("retry-after", 5))
                    except ValueError:
                        retry_after = 5.0
                    raise EngineBusy(busy_code, retry_after)
                if ctx is not None:
                    ctx["error_code"] = str(busy_code or upstream.status_code)
                return JSONResponse(status_code=upstream.status_code, content=payload, headers=counted.get("context_headers"))

            source = self.stream_until_client_disconnect(lease_id, call_id, request, upstream)
            if body.get("stream") and upstream.status_code == 200:
                busy_code, source = await self.peek_engine_refusal(source)
                if busy_code is not None:
                    raise EngineBusy(busy_code, 5.0)

            async def stream():
                stream_task = asyncio.current_task()
                call = self.calls.pop(task, None)
                if call:
                    self.calls[stream_task] = call
                finished = False
                scanner = usage_module.ResponseScanner()
                interrupted = False
                try:
                    if self.lease(lease_id)["state"] != "active":
                        return
                    decoding = not body.get("stream")
                    async for chunk in source:
                        if not decoding and b"data:" in chunk:
                            decoding = True
                            self.speed.start(reservation_id, lease_id, time.monotonic())
                        scanner.feed(chunk)
                        self.speed.progress(reservation_id, scanner.generated_bytes)
                        yield chunk
                    finished = True
                except (httpx.HTTPError, OSError):
                    interrupted = True
                    if body.get("stream"):
                        error = {"error": {"code": "backend_interrupted", "message": "The model backend stopped during this stream"}}
                        yield ("event: error\ndata: " + json.dumps(error, ensure_ascii=False) + "\n\n").encode("utf-8")
                    else:
                        raise
                finally:
                    try:
                        await self.close_upstream(upstream)
                    finally:
                        state = getattr(request, "state", None) if request is not None else None
                        disconnect_event = getattr(state, "codex_client_disconnect_event", None) if state is not None else None
                        if not finished and disconnect_event is not None and disconnect_event.is_set():
                            self.record_client_disconnect(lease_id, call_id, request, "upstream_body")
                        await self.close_client_disconnect_monitor(request)
                        with contextlib.suppress(Exception):
                            scanner.close()
                            self.speed.stop(reservation_id, time.monotonic(), scanner.completion_tokens)
                        if ctx is not None:
                            gone = not finished and disconnect_event is not None and disconnect_event.is_set()
                            override = None if finished else "error" if interrupted else "client_gone" if gone else "cancelled"
                            self.usage_finish(ctx, scanner, finish_override=override, error_code="backend_interrupted" if interrupted else None)
                        self.calls.pop(stream_task, None)
                        self.release_inference_reservation(reservation_id)

            headers = {key: value for key, value in upstream.headers.items() if key.lower() in ("x-request-id", "x-ratelimit-limit", "x-ratelimit-remaining")} | (counted.get("context_headers") or {})
            return StreamingResponse(stream(), status_code=upstream.status_code, media_type=upstream.headers.get("content-type", "application/json"), headers=headers)
        except BaseException:
            if upstream is not None:
                with contextlib.suppress(Exception):
                    await self.close_upstream(upstream)
            await self.close_client_disconnect_monitor(request)
            self.calls.pop(task, None)
            self.release_inference_reservation(reservation_id)
            raise

    def agent_job(self, agent_id):
        row = self.db.execute("SELECT * FROM agent_jobs WHERE id=?", (agent_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Unknown GPU agent")
        return dict(row)

    def update_agent_job(self, agent_id, **fields):
        fields["updated"] = time.time()
        assignments = ",".join(f"{key}=?" for key in fields)
        self.db.execute(f"UPDATE agent_jobs SET {assignments} WHERE id=?", (*fields.values(), agent_id))
        row = self.agent_job(agent_id)
        self.job_event(agent_id, row["state"], row.get("progress"))

    def resolve_agent_model(self, model=None):
        names = list(self.config.get("codex_model_names") or [])
        model = self.canonical_model(model)
        if model is None:
            return next(iter(names), None)
        if not isinstance(model, str) or model not in names:
            raise HTTPException(422, {"code": "model_unavailable", "requested": {"model": model}, "available": {"models": names}, "limiting_factor": "model_configuration", "retryable": False, "alternatives": []})
        return model

    @property
    def test_slots(self):
        slots = self.__dict__.get("_test_slots")
        if slots is None:
            slots = self.__dict__["_test_slots"] = asyncio.Semaphore(max(1, int(self.config.get("agent_test_concurrency", 2))))
        return slots

    def dirty_worktrees(self, root):
        active = {row["worktree_path"] for row in self.db.execute("SELECT worktree_path FROM agent_jobs WHERE worktree_path IS NOT NULL AND state IN ('queued','acquiring','starting','running','cancel_requested')").fetchall()}
        found = []
        for path in sorted(Path(root).glob("*")):
            if not path.is_dir() or str(path) in active:
                continue
            try:
                size = int(subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True, timeout=30).stdout.split()[0])
            except Exception:
                size = 0
            try:
                modified = path.stat().st_mtime
            except OSError:
                continue
            found.append({"path": str(path), "bytes": size, "modified": modified})
        return sorted(found, key=lambda item: item["modified"])

    def check_agent_storage(self, worktree_root, dirty=True):
        floor = int(self.config.get("system_disk_min_free_bytes", 20 * 1073741824))
        free_bytes = shutil.disk_usage(worktree_root).free
        if free_bytes < floor:
            raise self.capacity_error("insufficient_workspace_disk", {"minimum_bytes": floor}, {"free_bytes": free_bytes}, "worktree_storage", False, [])
        max_count = int(self.config.get("agent_dirty_worktrees_max", 8))
        max_bytes = int(self.config.get("agent_dirty_worktrees_max_bytes", 8 * 1073741824))
        if dirty and (max_count or max_bytes):
            kept = self.dirty_worktrees(worktree_root)
            total = sum(item["bytes"] for item in kept)
            if (max_count and len(kept) >= max_count) or (max_bytes and total >= max_bytes):
                raise self.capacity_error("dirty_worktree_limit", {"kept": len(kept), "kept_bytes": total}, {"max_count": max_count, "max_bytes": max_bytes, "oldest": kept[:5]}, "worktree_storage", False, [])

    def agent_context_plan(self, model_name, limits, context_length, context_mode):
        model_context_limit = limits.get("max-model-len")
        if not model_context_limit:
            raise HTTPException(503, {"code": "model_limit_unknown", "requested": {"model": model_name}, "available": {}, "limiting_factor": "max_model_len", "retryable": False, "alternatives": []})
        if context_length is None and context_mode is None:
            context_mode = "fixed"
            context_length = min(int(model_context_limit), self.default_agent_context(model_name))
        context_mode = context_mode or ("remaining" if context_length is None else "fixed")
        if context_mode not in ("fixed", "remaining"):
            raise HTTPException(422, "Single-agent context_mode must be fixed or remaining")
        requested_context_length = context_length
        context_length = int(model_context_limit if context_length is None else context_length)
        if context_length < 2048 or context_length > model_context_limit:
            raise self.capacity_error("context_limit_exceeded", {"context_tokens": context_length}, {"max_context_tokens": model_context_limit}, "max_model_len", False, [{"max_context_tokens": model_context_limit}])
        if self.growth_on():
            context_length = self.growth_profile(context_length, model_context_limit)["ceiling"]
        pool = getattr(self, "kv_capacity_by_model", {}).get(model_name)
        if self.ledger_on() and pool:
            largest = self.ledger_largest(model_context_limit, self.window_pool(model_name, pool))
            if requested_context_length is None:
                context_length = min(context_length, largest)
            if context_length > largest:
                raise self.capacity_error("context_window_unavailable", {"context_tokens": context_length}, {"max_context_tokens": largest, "kv_pool_tokens": int(pool)}, "context_pool_size", False, [{"max_context_tokens": largest}])
        return context_length, context_mode, requested_context_length

    async def start_agent(self, owner, task_prompt, workspace, context_length=None, files=None, test_command=None, idempotency_key=None, reasoning_level=None, context_mode=None, shared_lease_id=None, temperature=None, model=None, base_ref=None, task_summary=None):
        await self.require_agent_runner()
        submitted = {"model": model, "context_length": None if shared_lease_id else context_length, "context_mode": None if shared_lease_id else context_mode}
        self._expire_photo_reservation()
        self._expire_runtime_maintenance()
        model_name = self.resolve_agent_model(model)
        self._llm_wants(model_name)
        if getattr(self, "draining", False):
            raise self.capacity_error("service_draining", {"operation": "agent_start"}, {"service_state": "draining"}, "service_state", True, [{"action": "retry_after_drain"}])
        if self.model_reservation_conflicts(model_name):
            raise self.admission_error("agent_start", model_name)
        if not model_name or model_name not in self.config.get("managed_models", []):
            raise HTTPException(503, {"code": "model_unavailable", "requested": {"model": model_name}, "available": {}, "limiting_factor": "model_configuration", "retryable": False, "alternatives": []})
        model = await self.usable_model(model_name)
        limits = self.backend_limits(model)
        model_context_limit = limits.get("max-model-len")
        context_length, context_mode, requested_context_length = self.agent_context_plan(model_name, limits, context_length, context_mode)
        reasoning_level = normalize_reasoning_level(reasoning_level, self.config.get("default_reasoning_level", "medium"))
        temperature = normalize_temperature(temperature)
        if test_command is not None and (not test_command.strip() or len(test_command) > 500 or "\n" in test_command or "\r" in test_command):
            raise HTTPException(422, "test_command must be a single nonempty command of at most 500 characters")
        root = Path(workspace).resolve()
        allowed = [Path(value).resolve() for value in self.config.get("allowed_workspace_roots", [])]
        if not root.is_dir() or not any(root == value or root.is_relative_to(value) for value in allowed):
            raise HTTPException(422, "Workspace is outside the configured agent roots")
        try:
            git_root = await off_loop(subprocess.run, ["git", "-C", str(root), "rev-parse", "--show-toplevel"], capture_output=True, text=True, timeout=8)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise HTTPException(422, "Agent workspace must be an available Git repository") from exc
        if git_root.returncode != 0 or not git_root.stdout.strip():
            raise HTTPException(422, "Agent workspace must be a Git repository")
        repo_root = str(Path(git_root.stdout.strip()).resolve())
        if not any(Path(repo_root) == value or Path(repo_root).is_relative_to(value) for value in allowed):
            raise HTTPException(422, "Agent workspace repository is outside the configured agent roots")
        base_commit = None
        if base_ref is not None:
            if not str(base_ref).strip() or len(str(base_ref)) > 200 or str(base_ref).startswith("-"):
                raise HTTPException(422, {"code": "invalid_base_ref"})
            resolved = await off_loop(subprocess.run, ["git", "-C", repo_root, "rev-parse", "--verify", "--quiet", f"{base_ref}^{{commit}}"], capture_output=True, text=True, timeout=8)
            if resolved.returncode != 0 or not resolved.stdout.strip():
                raise HTTPException(422, {"code": "invalid_base_ref", "message": f"{base_ref} is not a commit of {repo_root}"})
            base_commit = resolved.stdout.strip()
        selected_files = []
        for value in files or []:
            candidate = (root / value).resolve()
            if not candidate.is_relative_to(Path(repo_root)):
                raise HTTPException(422, f"Agent file must exist inside the Git repository: {value}")
            relative = str(candidate.relative_to(Path(repo_root)))
            if base_commit is not None:
                present = (await off_loop(subprocess.run, ["git", "-C", repo_root, "cat-file", "-e", f"{base_commit}:{relative}"], capture_output=True, timeout=8)).returncode == 0
            else:
                present = candidate.is_file()
            if not present:
                raise HTTPException(422, f"Agent file must exist inside the Git repository: {value}")
            selected_files.append(relative)
        if len(selected_files) > 20:
            raise HTTPException(422, "At most 20 agent files may be supplied")
        idempotency_key = str(idempotency_key or uuid.uuid4().hex).strip()
        if not idempotency_key or len(idempotency_key) > 200:
            raise HTTPException(422, "idempotency_key must contain 1 to 200 characters")
        request_hash = hashlib.sha256(json.dumps({"owner": owner, "task": task_prompt.strip(), "workspace": repo_root, "context_length": requested_context_length, "context_mode": context_mode, "files": selected_files, "test_command": test_command.strip() if test_command else None, "reasoning_level": reasoning_level, "temperature": temperature, **({"model": model_name} if model_name != next(iter(self.config.get("codex_model_names") or []), None) else {}), **({"base": base_commit} if base_commit else {})}, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        worktree_root = Path(self.config.get("agent_worktree_root") or ROOT / "var" / "agents" / "worktrees")
        worktree_root.mkdir(parents=True, exist_ok=True)
        await self.shared.join(("agent_storage", str(worktree_root)), lambda: off_loop(self.check_agent_storage, worktree_root))
        now = time.time()
        async with self.lock:
            self._expire_photo_reservation()
            self._expire_runtime_maintenance()
            self._llm_wants(model_name)
            if getattr(self, "draining", False):
                raise self.capacity_error("service_draining", {"operation": "agent_start"}, {"service_state": "draining"}, "service_state", True, [{"action": "retry_after_drain"}])
            if self.model_reservation_conflicts(model_name):
                raise self.admission_error("agent_start", model_name)
            existing = self.db.execute("SELECT * FROM agent_jobs WHERE idempotency_key=?", (idempotency_key,)).fetchone()
            if existing:
                row = dict(existing)
                if row.get("request_hash") != request_hash:
                    raise HTTPException(409, {"code": "idempotency_key_reused", "requested": {"idempotency_key": idempotency_key}, "available": {"job_id": row["id"]}, "limiting_factor": "idempotency_key", "retryable": False, "alternatives": [{"action": "use_a_new_idempotency_key"}]})
                return {"agent_id": row["id"], "job_id": row["id"], "state": self.public_job_state(row["state"]), "idempotency_key": idempotency_key, "deduplicated": True, "model": model_name, "context_length": row.get("context_length"), "context_mode": row.get("context_mode"), "model_context_limit": model_context_limit}
            agent_id = uuid.uuid4().hex
            request = json.dumps({**submitted, "model_name": model_name, "planned_context_length": context_length, "planned_context_mode": context_mode, "task_prompt": task_prompt.strip(), "files": selected_files, "test_command": test_command.strip() if test_command else None, "reasoning_level": reasoning_level, "temperature": temperature, "base_ref": base_commit})
            self.db.execute("INSERT INTO agent_jobs(id,owner,workspace,state,created,updated,idempotency_key,request_hash,context_length,task_summary,context_mode,request) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (agent_id, owner, repo_root, "queued", now, now, idempotency_key, request_hash, context_length, task_summary or task_prompt.strip()[:240], context_mode, request))
            self.__dict__.setdefault("agent_models", {})[agent_id] = model_name
        self.agent_tasks[agent_id] = asyncio.create_task(self.run_agent(agent_id, task_prompt.strip(), repo_root, model_name, context_length, selected_files, test_command.strip() if test_command else None, reasoning_level, context_mode, shared_lease_id, temperature, base_ref=base_commit))
        self.job_event(agent_id, "queued", "accepted")
        return {"agent_id": agent_id, "job_id": agent_id, "state": "queued", "idempotency_key": idempotency_key, "deduplicated": False, "report_path": str(self.agent_report_root() / f"{agent_id}.json"), "model": model_name, "context_length": requested_context_length, "context_mode": context_mode, "reasoning_level": reasoning_level, "temperature": temperature, "model_context_limit": model_context_limit, "workspace": repo_root, "task": task_prompt.strip()[:240], "constraints": {"max_context_tokens": model_context_limit, "max_input_files": 20, "uses_isolated_worktree": True}}

    def model_label(self, model_name, full=False):
        spec = ((self.config.get("container_runtime") or {}).get("models") or {}).get(model_name) or {}
        if spec.get("display_name"):
            return spec["display_name"]
        return f"{model_name} (local)" if full else str(model_name)

    def default_agent_context(self, model_name, fallback=None):
        configured = self.config.get("agent_default_context_tokens")
        if configured:
            share = int(configured)
        else:
            spec = self.container_spec(model_name)
            seats = max(1, int(spec.get("max_concurrency") or 1))
            measured = getattr(self, "kv_capacity_by_model", {}).get(model_name)
            if measured:
                share = min(int(spec.get("max_context_tokens") or measured), int(measured) // seats)
            else:
                share = int(spec.get("max_context_tokens") or 131072) // seats
        if self.growth_on():
            share = self.growth_knob("agent_ceiling_tokens")
        if self.ledger_on():
            share = max(2048, self.ledger_floor(share))
        return min(share, int(fallback)) if fallback else share

    async def acquire_custom_group_leases(self, owner, model_name, lengths, max_context):
        if any(not isinstance(value, int) or isinstance(value, bool) or value < 2048 or value > max_context for value in lengths):
            raise HTTPException(422, "Each custom group context must be between 2048 and the model context limit")
        if self.growth_on():
            lengths = [self.growth_profile(length, max_context)["ceiling"] for length in lengths]
        parent = await self.acquire(LeaseRequest(owner=owner, kind="agent", model_name=model_name, requested_agents=1, context_mode="remaining", ttl_seconds=int(self.config.get("agent_lease_ttl_seconds", 900))))
        parent_id = parent["lease_id"]
        try:
            row = self.lease(parent_id)
            page = int(row["grant_page_tokens"] or 1)
            committed = [((length + page - 1) // page) * page for length in lengths]
            total = sum(committed)
            if row["context_grant"] is not None and total > int(row["context_grant"]):
                raise self.capacity_error("context_grant_unavailable", {"context_lengths": lengths, "page_rounded_tokens": total}, {"available_guaranteed_tokens": row["context_grant"], "page_tokens": page}, "guaranteed_kv_capacity", True, [{"action": "use_smaller_context_lengths"}])
            child_ids = [uuid.uuid4().hex for _ in lengths]
            now = time.time()
            async with self.lock:
                if self.lease(parent_id)["state"] != "active":
                    raise HTTPException(409, "Group reservation expired before allocation")
                if len(self.active_leases("agent")) - 1 + len(lengths) > self.max_agent_leases:
                    raise self.capacity_error("agent_queue_full", {"agents": len(lengths)}, {"agent_limit": self.max_agent_leases}, "agent_queue", True, [{"action": "retry_after_capacity_is_available"}])
                self.db.execute("BEGIN IMMEDIATE")
                try:
                    self.db.execute("UPDATE leases SET state='released',context_grant=0,context_length=0,updated=? WHERE id=?", (now, parent_id))
                    for index, child_id in enumerate(child_ids):
                        self.db.execute("INSERT INTO leases(id,owner,kind,model_name,requested_agents,context_length,expires,state,created,updated,context_mode,context_grant,grant_page_tokens) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (child_id, f"{owner} group lane {index + 1}", "agent", model_name, 1, lengths[index], now + int(self.config.get("agent_lease_ttl_seconds", 900)), "active", now, now, "fixed", committed[index] if row["context_grant"] is not None else None, page))
                    self.db.execute("COMMIT")
                except BaseException:
                    self.db.execute("ROLLBACK")
                    raise
                self.revise_budget()
                self.event(parent_id, "LEASE_RELEASED", reason="custom_group_allocation")
                for index, child_id in enumerate(child_ids):
                    self.event(child_id, "LEASE_GRANTED", context_mode="fixed", context_grant=lengths[index], committed_context_tokens=0 if self.ledger_on() else committed[index], group_id=parent_id)
            return parent_id, child_ids, lengths, total
        except BaseException:
            for child_id in locals().get("child_ids", []):
                with contextlib.suppress(Exception):
                    if self.lease(child_id)["state"] == "active":
                        await self.release(child_id)
            with contextlib.suppress(Exception):
                if self.lease(parent_id)["state"] == "active":
                    await self.release(parent_id)
            raise

    async def start_agents(self, owner, tasks, workspace=None, reasoning_level=None, context_lengths=None, temperature=None, model=None):
        await self.require_agent_runner()
        self._expire_photo_reservation()
        self._expire_runtime_maintenance()
        model_name = self.resolve_agent_model(model)
        self._llm_wants(model_name)
        if getattr(self, "draining", False):
            raise self.capacity_error("service_draining", {"operation": "agents_start"}, {"service_state": "draining"}, "service_state", True, [{"action": "retry_after_drain"}])
        if self.model_reservation_conflicts(model_name):
            raise self.admission_error("agents_start", model_name)
        if not model_name:
            raise HTTPException(503, {"code": "model_unavailable"})
        model = await self.usable_model(model_name)
        limits = self.backend_limits(model)
        max_sequences = int(limits.get("max-num-seqs", 1))
        group_limit = self.max_agent_leases if self.ledger_on() else min(32, max_sequences)
        if not isinstance(tasks, list) or not 2 <= len(tasks) <= group_limit:
            raise HTTPException(422, {"code": "invalid_agent_group_size", "requested": len(tasks) if isinstance(tasks, list) else None, "available": {"max_agents": group_limit}})
        if context_lengths is not None and (not isinstance(context_lengths, list) or len(context_lengths) != len(tasks)):
            raise HTTPException(422, "context_lengths must contain one context length for each group agent")
        if context_lengths is None and self.ledger_on():
            context_lengths = [min(int(limits["max-model-len"]), self.default_agent_context(model_name))] * len(tasks)
        if context_lengths is None:
            lease = await self.acquire(LeaseRequest(owner=owner, kind="agent", model_name=model_name, requested_agents=len(tasks), context_mode="share_remaining", ttl_seconds=int(self.config.get("agent_lease_ttl_seconds", 900))))
            group_id = lease["lease_id"]
            lease_ids = [group_id] * len(tasks)
            grants = [min(int(lease["context_grant_tokens"]), self.default_agent_context(model_name, int(lease["context_grant_tokens"])))] * len(tasks)
            committed = int(lease["committed_context_tokens"])
        else:
            group_id, lease_ids, grants, committed = await self.acquire_custom_group_leases(owner, model_name, context_lengths, int(self.backend_limits(model)["max-model-len"]))
        results = []
        try:
            for index, item in enumerate(tasks):
                if not isinstance(item, dict) or not isinstance(item.get("task"), str) or not item["task"].strip():
                    raise HTTPException(422, {"code": "invalid_agent_task", "index": index})
                result = await self.start_agent(owner, item["task"], item.get("workspace") or workspace or "", grants[index], item.get("files"), item.get("test_command"), None, reasoning_level, "fixed", lease_ids[index], temperature=temperature, model=model_name if model is not None else None, task_summary=item.get("task_summary"))
                results.append(result)
            if not hasattr(self, "shared_lease_tasks"):
                self.shared_lease_tasks = {}
            monitoring = [(group_id, [item["agent_id"] for item in results])] if context_lengths is None else [(lease_ids[index], [item["agent_id"]]) for index, item in enumerate(results)]
            for held_id, task_ids in monitoring:
                monitor = asyncio.create_task(self.release_shared_lease_after_agents(held_id, task_ids))
                self.shared_lease_tasks[held_id] = monitor
                monitor.add_done_callback(lambda finished, lease_key=held_id: self.shared_lease_tasks.pop(lease_key, None) if self.shared_lease_tasks.get(lease_key) is finished else None)
            if self.ledger_on():
                committed = sum(self.seats.get(key, {}).get("committed", 0) for key in lease_ids)
            state = "queued" if all(item.get("state") == "queued" for item in results) else "running"
            return {"group_id": group_id, "state": state, "model": model_name, "context_mode": "share_remaining", "context_grant_tokens_per_agent": grants[0] if context_lengths is None else None, "context_grants_tokens": grants, "committed_context_tokens": committed, "agents": results}
        except BaseException:
            for item in results:
                await self.cancel_agent(item["agent_id"])
            for held_id in set(lease_ids):
                with contextlib.suppress(Exception):
                    await self.release(held_id)
            raise

    async def release_shared_lease_after_agents(self, lease_id, agent_ids):
        try:
            await asyncio.gather(*(self.agent_tasks[agent_id] for agent_id in agent_ids if agent_id in self.agent_tasks), return_exceptions=True)
        finally:
            with contextlib.suppress(Exception):
                lease = self.lease(lease_id)
                if lease["state"] in ("active", "starting"):
                    await self.release(lease_id)
            getattr(self, "agent_reasoning_levels", {}).pop(lease_id, None)
            getattr(self, "agent_temperatures", {}).pop(lease_id, None)
            getattr(self, "agent_output_limits", {}).pop(lease_id, None)

    def public_job_state(self, state):
        return {"queued": "waiting_capacity", "acquiring": "waiting_capacity", "starting": "running", "running": "running", "cancel_requested": "cancelling", "completed": "succeeded", "preempted": "interrupted"}.get(state, state)

    def job_event(self, job_id, state, progress=None):
        self.event(None, "AGENT_JOB_UPDATED", job_id=job_id, state=self.public_job_state(state), progress=progress)

    async def capture_agent_stream(self, stream, error_tail, output_path=None):
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while True:
            chunk = await stream.read(65536)
            text = decoder.decode(chunk, not chunk)
            error_tail[0] = (error_tail[0] + text)[-4000:]
            if isinstance(output_path, list):
                output_path.append(text)
            elif output_path is not None:
                with output_path.open("a", encoding="utf-8") as output:
                    output.write(text)
            if not chunk:
                return

    def agent_unit_root(self):
        return Path(self.config.get("agent_unit_root") or ROOT / "var" / "agents" / "units")

    def broker_root(self):
        return Path(self.config.get("_broker_root") or ROOT)

    def agent_runner(self):
        runner = self.config.get("agent_runner", "none")
        if runner == "none":
            raise RuntimeError("Local agents are disabled: set agent_runner to pi or opencode in the broker configuration")
        if runner not in RUNNER_NAMES:
            raise RuntimeError(f"Unknown agent_runner {runner!r}")
        return runner

    async def require_agent_runner(self):
        try:
            runner = self.agent_runner()
        except RuntimeError as exc:
            raise HTTPException(503, {"code": "agent_runner_unavailable", "message": str(exc), "retryable": False})
        probe = await self.shared.join(("runner", runner), lambda: off_loop(runners.probe, self.config, self.broker_root()))
        if not probe.get("available"):
            raise HTTPException(503, {"code": "agent_runner_unavailable", "runner": runner, "message": probe.get("error") or f"{RUNNER_NAMES[runner]} is unavailable", "retryable": False})
        return runner

    def agent_executable(self, runner):
        return runners.executable(self.config, self.broker_root(), runner)

    async def agent_growth_profile(self, model_name, ceiling, prompt_estimate):
        model = await self.usable_model(model_name)
        limits = self.backend_limits(model)
        pool = self.window_pool(model_name, await self.kv_capacity_tokens(model))
        if int(pool) - self.growth_knob("batch_reserve_tokens") < 2048:
            raise RuntimeError(f"the KV pool of {int(pool)} tokens is too small to guarantee any agent window beside the {self.growth_knob('batch_reserve_tokens')}-token batch reserve")
        return self.growth_profile(ceiling, self.ledger_largest(limits["max-model-len"], pool), prompt_estimate, pool)

    async def wait_agent_seat(self, agent_id, lease_id, model_name, lease_ttl, context_length=None, growth=None):
        renew_interval = float(self.config.get("agent_renew_interval_seconds", 120))
        poll = float(self.config.get("agent_seat_poll_seconds", 1))
        last_renew = time.monotonic()
        cap = None
        cap_checked = 0.0
        shown = None
        ledger = self.ledger_on()
        exact = self.exact_pool(model_name)
        window = None
        pool = None
        with self.seat_wait(lease_id) as ticket:
            while True:
                refreshed = cap is None or time.monotonic() - cap_checked >= 30 or (exact and next(iter(self.seat_queue), ticket) == ticket)
                if refreshed:
                    model = await self.usable_model(model_name)
                    limits = self.backend_limits(model)
                    if ledger:
                        try:
                            measured = await self.kv_capacity_tokens(model)
                        except HTTPException as exc:
                            if exc.status_code != 503 or (isinstance(exc.detail, dict) and exc.detail.get("retryable") is False):
                                raise
                            measured = None
                        if measured is None and exact:
                            pool = None
                        if measured is None and pool is None:
                            if shown != "waiting for the engine to report its KV pool":
                                shown = "waiting for the engine to report its KV pool"
                                self.update_agent_job(agent_id, state="queued", progress=shown)
                            if time.monotonic() - last_renew >= renew_interval:
                                await self.renew(lease_id, lease_ttl)
                                last_renew = time.monotonic()
                            await asyncio.sleep(poll)
                            continue
                        if measured is not None:
                            pool = measured
                            window = int(growth["start"]) if growth else self.seat_window(self.lease(lease_id), limits, self.window_pool(model_name, pool), context_length)
                    cap = self.seat_cap(limits)
                    cap_checked = time.monotonic()
                async with self.lock:
                    now = time.monotonic()
                    changed = self.capacity_changed
                    tokens = self.ledger_round(window) if ledger else 0
                    if not self.seat_blocked(lease_id, ticket, cap, now, tokens=tokens, pool=pool, model=model_name, budget=growth["guarantee"] if growth else None, growing=bool(growth)):
                        if exact and not refreshed:
                            cap = None
                            continue
                        self.seat_take(lease_id, ticket, model_name, lease_id, now, window=window, pinned=ledger, growth=growth)
                        self.seat_finished(lease_id)
                        self.revise_budget()
                        break
                    ahead = list(self.seat_queue).index(ticket) if ticket in self.seat_queue else 0
                progress = f"waiting for an LLM seat ({ahead} ahead, {len(self.seats)} of {cap} in use"
                if exact and growth:
                    needed = self.admission_budget(model_name, tokens, growth["guarantee"]) + self.seat_overhead(model_name)
                    available = self.growing_room(pool, model_name)
                    progress += f", needs {needed} tokens, {available} available after guarantees and batch reserve"
                elif ledger:
                    progress += f", {self.ledger_committed(model_name)} of {pool} context tokens committed, this agent needs {tokens}"
                    if growth:
                        progress += f", guarantees {self.ledger_guaranteed(model_name)} of {pool - self.growth_knob('batch_reserve_tokens')} taken, this agent needs {growth['guarantee']}"
                progress += ")"
                if progress != shown:
                    self.update_agent_job(agent_id, state="queued", progress=progress)
                    shown = progress
                if time.monotonic() - last_renew >= renew_interval:
                    await self.renew(lease_id, lease_ttl)
                    last_renew = time.monotonic()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(changed.wait(), timeout=poll)
        if shown is not None:
            self.update_agent_job(agent_id, state="starting", progress="LLM seat granted, starting the agent")

    def pi_agent_dir(self, agent_id):
        return Path(self.config.get("pi_agent_root") or ROOT / "var" / "agents" / "pi") / agent_id

    async def terminate_agent_process(self, process):
        if not process or process.returncode is not None:
            return
        if isinstance(process, agent_units.UnitProcess):
            if not getattr(self, "shutting_down", False):
                await process.terminate()
            return
        try:
            self.signal_process_group(process.pid, signal.SIGTERM)
            await asyncio.wait_for(process.wait(), timeout=5)
        except (OSError, asyncio.TimeoutError):
            if not self.signal_process_group(process.pid, signal.SIGKILL):
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(process.wait(), timeout=5)

    @staticmethod
    def signal_process_group(pid, sig):
        try:
            group = os.getpgid(int(pid))
            if group == os.getpgrp():
                return False
            os.killpg(group, sig)
            return True
        except (ProcessLookupError, PermissionError, OSError):
            return False

    async def run_agent_git_command(self, agent_id, args):
        process = await asyncio.create_subprocess_exec("git", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, start_new_session=True)
        self.agent_processes[agent_id] = process
        timeout = float(self.config.get("agent_worktree_timeout_seconds", 1800))
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            await self.terminate_agent_process(process)
            raise TimeoutError(f"Git worktree command timed out after {timeout:g} seconds; terminated checkout process tree") from exc
        except asyncio.CancelledError:
            await self.terminate_agent_process(process)
            raise
        finally:
            if self.agent_processes.get(agent_id) is process:
                self.agent_processes.pop(agent_id, None)
        if process.returncode != 0:
            message = (stderr or stdout).decode("utf-8", "replace")[-2000:]
            raise RuntimeError(message or "Git worktree setup failed")

    async def create_agent_worktree(self, agent_id, repo_root, worktree_path, branch, base="HEAD"):
        sparse_paths = None
        sparse_by_workspace = self.config.get("agent_worktree_sparse_paths_by_workspace") or {}
        for workspace, paths in sparse_by_workspace.items():
            if str(Path(workspace).resolve()) == str(Path(repo_root).resolve()):
                if not isinstance(paths, list) or not paths or any(not isinstance(path, str) or not path.strip() or Path(path).is_absolute() or ".." in Path(path).parts for path in paths):
                    raise RuntimeError("Configured sparse worktree paths must be nonempty relative paths")
                sparse_paths = paths
                break
        add_args = ["-C", repo_root, "worktree", "add"]
        if sparse_paths:
            add_args.append("--no-checkout")
        add_args.extend(["-b", branch, str(worktree_path), base])
        await self.run_agent_git_command(agent_id, add_args)
        if sparse_paths:
            await self.run_agent_git_command(agent_id, ["-C", str(worktree_path), "sparse-checkout", "init", "--cone"])
            await self.run_agent_git_command(agent_id, ["-C", str(worktree_path), "sparse-checkout", "set", "--cone", "--", *sparse_paths])
            await self.run_agent_git_command(agent_id, ["-C", str(worktree_path), "checkout", "HEAD"])

    def stop_orphan_agent_process(self, pid, agent_id):
        if not pid or int(pid) <= 0:
            return False
        try:
            command_line = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            if agent_id not in command_line or not ("opencode" in command_line.lower() and "--title" in command_line or "--agent-dir" in command_line or "codex-broker-check" in command_line):
                return False
            return self.signal_process_group(int(pid), signal.SIGKILL)
        except (OSError, ValueError):
            return False

    async def resume_agent(self, agent_id, workspace, request):
        try:
            model_name = self.resolve_agent_model(request.get("model"))
            if not model_name or model_name not in self.config.get("managed_models", []):
                raise HTTPException(503, {"code": "model_unavailable", "requested": {"model": request.get("model")}, "available": {}, "limiting_factor": "model_configuration", "retryable": False, "alternatives": []})
            context_length, context_mode, _ = self.agent_context_plan(model_name, self.backend_limits({"name": model_name}), request.get("context_length"), request.get("context_mode"))
        except (HTTPException, KeyError, TypeError, ValueError) as exc:
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            self.update_agent_job(agent_id, state="failed", progress="could not requeue this agent after the broker restarted", error=f"The configured models changed and this queued agent no longer fits them: {detail}"[:1000])
            with contextlib.suppress(Exception):
                self.write_agent_report(agent_id, None, workspace, None, request.get("files") or [])
            self.agent_tasks.pop(agent_id, None)
            return
        self.__dict__.setdefault("agent_models", {})[agent_id] = model_name
        self.update_agent_job(agent_id, context_length=context_length, context_mode=context_mode)
        await self.run_agent(agent_id, request["task_prompt"], workspace, model_name, context_length, request.get("files") or [], request.get("test_command"), request.get("reasoning_level"), context_mode, None, request.get("temperature"), base_ref=request.get("base_ref"))

    async def run_agent(self, agent_id, task_prompt, repo_root, model_name, context_length, selected_files, test_command, reasoning_level, context_mode="fixed", shared_lease_id=None, temperature=None, adopt=None, base_ref=None):
        lease_id = None
        detached = False
        process = None
        worktree_path = None
        branch = None
        capture_tasks = []
        error_tail = [""]
        lease_ttl = int(self.config.get("agent_lease_ttl_seconds", 300))
        queued_at = time.monotonic()
        held = False
        try:
            use_units = adopt is not None or self.config.get("agent_runtime") == "systemd"
            if adopt is None:
                self.update_agent_job(agent_id, state="acquiring", progress="requesting GPU lease")
                if shared_lease_id:
                    lease = self.lease(shared_lease_id)
                    if lease["state"] != "active" or lease["model_name"] != model_name:
                        raise HTTPException(409, "Shared group lease is not active for this model")
                else:
                    while True:
                        changed = self.capacity_changed
                        head = self.db.execute("SELECT id FROM agent_jobs WHERE COALESCE(owner,'')!='Codex cloud' AND state IN ('queued','acquiring') AND lease_id IS NULL ORDER BY created,id LIMIT 1").fetchone()
                        if head and head["id"] != agent_id:
                            self.update_agent_job(agent_id, state="queued", progress="waiting for earlier agent")
                            try:
                                await asyncio.wait_for(changed.wait(), timeout=float(self.config.get("agent_queue_retry_seconds", 5)))
                            except asyncio.TimeoutError:
                                pass
                            self.update_agent_job(agent_id, state="acquiring", progress="retrying GPU lease")
                            continue
                        try:
                            lease = await self.acquire(LeaseRequest(owner=f"Codex agent {agent_id[:8]}", kind="agent", model_name=model_name, requested_agents=1, context_length=context_length if context_mode == "fixed" else None, context_mode=context_mode, ttl_seconds=lease_ttl))
                            break
                        except HTTPException as exc:
                            detail = exc.detail if isinstance(exc.detail, dict) else {}
                            retryable = retryable_acquisition_error(exc)
                            queue_limit = float(self.config.get("agent_max_queue_wait_seconds", 21600))
                            if not self.uses_docker() or not retryable or time.monotonic() - queued_at >= queue_limit:
                                raise
                            progress = detail.get("reason") or "waiting_for_broker_capacity"
                            self.update_agent_job(agent_id, state="queued", progress=f"waiting for broker capacity: {progress}")
                            try:
                                await asyncio.wait_for(changed.wait(), timeout=min(float(self.config.get("agent_queue_retry_seconds", 5)), max(0.5, queue_limit - (time.monotonic() - queued_at))))
                            except asyncio.TimeoutError:
                                pass
                            self.update_agent_job(agent_id, state="acquiring", progress="retrying GPU lease")
                lease_id = shared_lease_id or lease["lease_id"]
                context_length = int(context_length if shared_lease_id else (lease.get("context_grant_tokens") or lease.get("context_length") or context_length))
                if context_mode == "remaining" and not shared_lease_id:
                    context_length = min(context_length, self.default_agent_context(model_name, context_length))
                self.update_agent_job(agent_id, context_length=context_length)
                if not hasattr(self, "agent_reasoning_levels"):
                    self.agent_reasoning_levels = {}
                self.agent_reasoning_levels[lease_id] = reasoning_level
                if temperature is not None:
                    if not hasattr(self, "agent_temperatures"):
                        self.agent_temperatures = {}
                    self.agent_temperatures[lease_id] = temperature
                self.agent_leases[agent_id] = lease_id
                worktree_path = Path(self.config.get("agent_worktree_root") or ROOT / "var" / "agents" / "worktrees") / agent_id
                worktree_path.parent.mkdir(parents=True, exist_ok=True)
                branch = f"codex-agent-{agent_id}"
                self.update_agent_job(agent_id, lease_id=lease_id, state="starting", progress="creating isolated git worktree", worktree_path=str(worktree_path), branch=branch)
                await self.create_agent_worktree(agent_id, repo_root, worktree_path, branch, base_ref or "HEAD")
                runner = self.agent_runner()
                executable = self.agent_executable(runner)
                if not executable or not Path(executable).is_file():
                    raise RuntimeError(f"{RUNNER_NAMES[runner]} executable is unavailable")
                output_path = []
                output_limit = default_output_tokens(self.config.get("default_inference_output_tokens", 16384), context_length)
                if runner == "pi" and self.ledger_on():
                    output_limit = pi_agent.compaction_plan(context_length, output_limit, self.config.get("agent_compaction_threshold", pi_agent.COMPACTION_THRESHOLD))["output_tokens"]
                if not hasattr(self, "agent_output_limits"):
                    self.agent_output_limits = {}
                self.agent_output_limits[lease_id] = output_limit
                base_url = f"{self.config['public_url'].rstrip('/')}/v1/leases/{lease_id}"
                ask_mode = task_prompt.startswith("[ask] ")
                task_text = task_prompt[6:].strip() if ask_mode else task_prompt
                label = self.model_label(model_name)
                granted_servers = agent_mcp.granted(self.config, repo_root, self.broker_root())
                web_tool_names = [f"mcp__{entry['name']}__{tool}" for entry in granted_servers for tool in entry.get("tools") or []] if runner == "pi" else [f"{entry['name']}_{tool}" for entry in granted_servers for tool in entry.get("tools") or []]
                web_hint = f" For current information on the internet use the web tools ({', '.join(web_tool_names)}); do not fetch search engines with curl." if web_tool_names else ""
                instructions = f"You are a local {label} coding subagent in an isolated Git worktree. Complete only the assigned task. Do not launch another agent or start GPU jobs on your own; per-worktree project tools required by the task or the project's rules may start and stop their own instances as those rules direct. Give a concise summary of changes and checks.{web_hint} Task: " + task_text
                agent_env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
                growth = None
                if runner == "pi":
                    vision = self.model_has_vision(model_name)
                    worker_prompt = opencode_worker_prompt(vision)
                    contexts = pi_agent.context_files(worktree_path)
                    if self.growth_on() and (not shared_lease_id or lease_id not in self.seats):
                        growth = await self.agent_growth_profile(model_name, context_length, pi_agent.prompt_estimate(worker_prompt, instructions, [*contexts, *(worktree_path / value for value in selected_files)]))
                        self.agent_growth[lease_id] = growth
                        output_limit = min(output_limit, self.growth_knob("context_headroom_tokens"))
                        self.agent_output_limits[lease_id] = output_limit
                    agent_dir = pi_agent.write_agent_dir(self.pi_agent_dir(agent_id), granted_servers, base_url, model_name, growth["start"] if growth else context_length, output_limit, display_name=self.model_label(model_name, True), vision=vision, timeout_seconds=int(self.config.get("agent_mcp_timeout_seconds", 1800)), reasoning_level=reasoning_level, compaction_threshold=self.config.get("agent_compaction_threshold", pi_agent.COMPACTION_THRESHOLD) if self.ledger_on() else None, reserve_tokens=self.growth_knob("context_headroom_tokens") if growth else None)
                    brief = pi_agent.write_brief(agent_dir, instructions)
                    args = pi_agent.agent_args(executable, agent_dir, model_name, worker_prompt, pi_agent.START_MESSAGE, ask_mode, [*contexts, brief], [worktree_path / value for value in selected_files], pi_agent.excluded_tools(granted_servers), extension=agent_dir / pi_agent.EXTENSION_NAME if growth else None)
                    agent_env["PI_OFFLINE"] = "1"
                    agent_env.pop("PI_CODING_AGENT_DIR", None)
                else:
                    args = [executable, "run", "--standalone", "--format", "json", "--model", f"local-broker/{model_name}", "--agent", "broker-worker", "--title", agent_id]
                    for value in selected_files:
                        args.extend(["--file", str(worktree_path / value)])
                    args.extend(["--", instructions])
                    agent_env["XDG_CONFIG_HOME"] = str(clean_config_home(self.config.get("agent_config_home") or self.broker_root() / "var" / "agents" / "config-home"))
                    agent_env["OPENCODE_DISABLE_CLAUDE_CODE"] = "1"
                    agent_env["OPENCODE_CONFIG_CONTENT"] = json.dumps(agent_config(base_url, model_name, context_length, output_limit, ask_mode, (), servers=granted_servers, display_name=self.model_label(model_name, True), vision=self.model_has_vision(model_name), read_dirs=self.config.get("agent_external_read_dirs", ())))
                spec = {"lease_id": lease_id, "label": label, "worktree_path": str(worktree_path), "branch": branch, "model_name": model_name, "context_length": context_length, "reasoning_level": reasoning_level, "temperature": temperature, "output_limit": output_limit, "shared_lease_id": shared_lease_id, "test_command": test_command, "repo_root": repo_root, "runner": runner, "started_at": time.time(), "growth": growth}
                if not shared_lease_id or self.ledger_on():
                    await self.wait_agent_seat(agent_id, lease_id, model_name, lease_ttl, context_length, growth=growth)
                    spec["started_at"] = time.time()
            else:
                spec = adopt
                lease_id = spec["lease_id"]
                label = spec["label"]
                runner = spec.get("runner", "opencode")
                worktree_path = Path(spec["worktree_path"])
                branch = spec["branch"]
                context_length = spec["context_length"]
                shared_lease_id = spec.get("shared_lease_id")
                test_command = spec.get("test_command")
                self.agent_reasoning_levels = getattr(self, "agent_reasoning_levels", {})
                self.agent_reasoning_levels[lease_id] = spec.get("reasoning_level")
                if spec.get("temperature") is not None:
                    self.__dict__.setdefault("agent_temperatures", {})[lease_id] = spec["temperature"]
                self.__dict__.setdefault("agent_output_limits", {})[lease_id] = spec["output_limit"]
                if spec.get("growth") and lease_id not in self.agent_growth:
                    self.agent_growth[lease_id] = spec["growth"]
                self.agent_leases[agent_id] = lease_id
                self.update_agent_job(agent_id, state="running", progress=f"{RUNNER_NAMES[runner]} {label} agent adopted after broker restart")
            if use_units:
                detached = True
                if adopt is None:
                    self.update_agent_job(agent_id, unit=agent_units.unit_name(agent_id), spec=json.dumps(spec))
                    process = await agent_units.launch_unit(agent_id, self.agent_unit_root(), args, str(worktree_path), agent_env, float(self.config.get("agent_max_runtime_seconds", 21600)))
                    self.update_agent_job(agent_id, pid=process.pid, state="running", progress=f"{RUNNER_NAMES[runner]} {label} agent running", unit=process.unit, spec=json.dumps(spec))
                else:
                    process = agent_units.attach_unit(agent_id, self.agent_unit_root())
                self.agent_processes[agent_id] = process
                max_runtime = float(self.config.get("agent_max_runtime_seconds", 21600))
                renew_interval = float(self.config.get("agent_renew_interval_seconds", 120))
                last_renew = 0.0
                while await process.poll() is None:
                    if time.time() - float(spec["started_at"]) > max_runtime:
                        raise TimeoutError("Agent runtime limit reached")
                    if time.monotonic() - last_renew >= renew_interval:
                        await self.renew(lease_id, lease_ttl)
                        last_renew = time.monotonic()
                    await asyncio.sleep(2)
                return_code = process.returncode
                out_text, err_text = process.output()
                output_path = [out_text]
                error_tail[0] = (out_text + err_text)[-4000:]
                if not shared_lease_id:
                    self.seat_drop_idle(lease_id)
            else:
                process = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, cwd=str(worktree_path), env=agent_env, start_new_session=True)
                self.agent_processes[agent_id] = process
                self.update_agent_job(agent_id, pid=process.pid, state="running", progress=f"{RUNNER_NAMES[runner]} {label} agent running")
                capture_tasks = [asyncio.create_task(self.capture_agent_stream(process.stdout, error_tail, output_path)), asyncio.create_task(self.capture_agent_stream(process.stderr, error_tail))]
                waiter = asyncio.create_task(process.wait())
                max_runtime = float(self.config.get("agent_max_runtime_seconds", 21600))
                started = time.monotonic()
                while not waiter.done():
                    remaining = max_runtime - (time.monotonic() - started)
                    if remaining <= 0:
                        raise TimeoutError("Agent runtime limit reached")
                    done, _ = await asyncio.wait({waiter}, timeout=min(float(self.config.get("agent_renew_interval_seconds", 120)), remaining))
                    if done:
                        break
                    await self.renew(lease_id, lease_ttl)
                return_code = await waiter
                await asyncio.gather(*capture_tasks)
                if not shared_lease_id:
                    self.seat_drop_idle(lease_id)
            result, event_error = parse_events("".join(output_path))
            row = self.lease(lease_id)
            test_error = None
            if return_code == 0 and result and not event_error and test_command and (row["state"] == "active" or (adopt is not None and row["state"] == "released")):
                if self.test_slots.locked() and not shared_lease_id:
                    with contextlib.suppress(Exception):
                        await self.release(lease_id)
                await self.test_slots.acquire()
                try:
                    check = await asyncio.create_subprocess_exec("bash", "-c", test_command, "codex-broker-check", agent_id, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, cwd=str(worktree_path), start_new_session=True)
                except BaseException:
                    self.test_slots.release()
                    raise
                process = check
                self.agent_processes[agent_id] = check
                try:
                    self.update_agent_job(agent_id, pid=check.pid)
                    check_stdout, check_stderr = await asyncio.wait_for(check.communicate(), timeout=300)
                    output = (check_stdout + check_stderr).decode("utf-8", "replace")[-1500:]
                    test_error = f"Final test failed (exit {check.returncode}): {output}" if check.returncode else None
                    result += f"\n\nFinal test: {'passed' if check.returncode == 0 else 'failed'} — {test_command}"
                except asyncio.TimeoutError:
                    await self.terminate_agent_process(check)
                    test_error = "Final test timed out after 300 seconds"
                finally:
                    self.test_slots.release()
            if self.agent_job(agent_id)["state"] == "cancel_requested":
                self.update_agent_job(agent_id, state="cancelled", progress="cancelled", result=result, error=None)
            elif return_code == 0 and result and not test_error and not event_error:
                self.update_agent_job(agent_id, state="completed", progress=f"{RUNNER_NAMES[runner]} {label} agent finished", result=result, error=None)
            elif row["state"] in ("evicting", "evicted"):
                self.update_agent_job(agent_id, state="preempted", progress="owner preempted this agent", result="GPU lease was force-preempted by the owner. Stop this task and continue without the local GPU.\n\n" + result)
            else:
                reason = event_error or (f"{RUNNER_NAMES[runner]} produced no answer" if not result else error_tail[0] or f"{RUNNER_NAMES[runner]} exit code {return_code}")
                reason = test_error or reason
                self.update_agent_job(agent_id, state="failed", progress=f"{RUNNER_NAMES[runner]} {label} agent exited with an error", result=result, error=reason[:1000])
        except asyncio.CancelledError:
            if detached and getattr(self, "shutting_down", False):
                raise
            if getattr(self, "shutting_down", False) and process is None and self.agent_job(agent_id).get("request") and self.agent_job(agent_id)["state"] != "cancel_requested":
                held = True
                self.update_agent_job(agent_id, state="queued", progress="waiting for the broker to restart")
                raise
            await self.terminate_agent_process(process)
            row = self.lease(lease_id) if lease_id else None
            state = "preempted" if row and row["state"] in ("evicting", "evicted") else "failed" if row and row["state"] in ("expiring", "expired") else "cancelled"
            message = "GPU lease expired before this agent finished" if state == "failed" else state
            self.update_agent_job(agent_id, state=state, progress=message, error=message if state == "failed" else None)
            raise
        except BaseException as exc:
            await self.terminate_agent_process(process)
            if isinstance(exc, HTTPException):
                self.update_agent_job(agent_id, state="failed", progress="local agent failed", error=str(exc.detail)[:10000])
            else:
                trace = "".join(traceback.format_exception(exc))
                print(f"local agent {agent_id} failed:\n{trace}", file=sys.stderr, flush=True)
                self.update_agent_job(agent_id, state="failed", progress="local agent failed", error=f"{exc}\n\n{trace[-6000:]}"[:10000])
        finally:
            if detached and getattr(self, "shutting_down", False):
                self.agent_processes.pop(agent_id, None)
                self.agent_tasks.pop(agent_id, None)
            else:
                for task in capture_tasks:
                    if not task.done():
                        task.cancel()
                if capture_tasks:
                    await asyncio.gather(*capture_tasks, return_exceptions=True)
                self.agent_processes.pop(agent_id, None)
                self.agent_leases.pop(agent_id, None)
                shutil.rmtree(self.pi_agent_dir(agent_id), ignore_errors=True)
                if lease_id and not shared_lease_id:
                    getattr(self, "agent_reasoning_levels", {}).pop(lease_id, None)
                    getattr(self, "agent_temperatures", {}).pop(lease_id, None)
                    getattr(self, "agent_output_limits", {}).pop(lease_id, None)
                if lease_id:
                    self.agent_growth.pop(lease_id, None)
                    getattr(self, "lease_client_models", {}).pop(lease_id, None)
                if lease_id and not shared_lease_id:
                    self.seat_drop_idle(lease_id)
                    with contextlib.suppress(Exception):
                        row = self.lease(lease_id)
                        if row["state"] in ("active", "starting"):
                            await self.release(lease_id)
                if not held:
                    with contextlib.suppress(Exception):
                        await off_loop(self.write_agent_report, agent_id, worktree_path, repo_root, branch, selected_files, self.agent_job(agent_id))
                if worktree_path and worktree_path.is_dir() and branch:
                    with contextlib.suppress(Exception):
                        status = await off_loop(subprocess.run, ["git", "-C", str(worktree_path), "status", "--porcelain"], capture_output=True, text=True, timeout=30)
                        if status.returncode == 0 and not status.stdout.strip():
                            removed = await off_loop(subprocess.run, ["git", "-C", repo_root, "worktree", "remove", str(worktree_path)], capture_output=True, text=True, timeout=60)
                            if removed.returncode == 0:
                                await off_loop(subprocess.run, ["git", "-C", repo_root, "branch", "-d", branch], capture_output=True, text=True, timeout=10)
                                self.update_agent_job(agent_id, worktree_path=None, branch=None)
                self.agent_tasks.pop(agent_id, None)

    def cloud_settings(self):
        cloud = self.config.get("cloud_agents")
        if not cloud or not cloud.get("enabled", True):
            raise HTTPException(503, "Cloud agents are not configured")
        return cloud

    def cloud_api_key(self, cloud):
        try:
            entries = json.loads(Path(cloud["credentials_file"]).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, KeyError) as exc:
            raise HTTPException(503, "Cloud agent credentials are unavailable") from exc
        for entry in entries:
            if entry.get("integrationID") == cloud["provider"] and entry.get("active") and (entry.get("value") or {}).get("key"):
                return entry["value"]["key"]
        raise HTTPException(503, "Cloud agent API key is unavailable")

    async def start_cloud_agent(self, owner, task_prompt, workspace, files=None, test_command=None, idempotency_key=None, worktree=False, task_summary=None):
        cloud = self.cloud_settings()
        self.cloud_api_key(cloud)
        if test_command is not None and (not test_command.strip() or len(test_command) > 500 or "\n" in test_command or "\r" in test_command):
            raise HTTPException(422, "test_command must be a single nonempty command of at most 500 characters")
        root = Path(workspace).resolve()
        allowed = [Path(value).resolve() for value in self.config.get("allowed_workspace_roots", [])]
        if not root.is_dir() or not any(root == value or root.is_relative_to(value) for value in allowed):
            raise HTTPException(422, "Workspace is outside the configured agent roots")
        repo_root = str(root)
        if worktree:
            try:
                git_root = await off_loop(subprocess.run, ["git", "-C", str(root), "rev-parse", "--show-toplevel"], capture_output=True, text=True, timeout=8)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise HTTPException(422, "Agent workspace must be an available Git repository") from exc
            if git_root.returncode != 0 or not git_root.stdout.strip():
                raise HTTPException(422, "Worktree isolation requires the workspace to be a Git repository")
            repo_root = str(Path(git_root.stdout.strip()).resolve())
            if not any(Path(repo_root) == value or Path(repo_root).is_relative_to(value) for value in allowed):
                raise HTTPException(422, "Agent workspace repository is outside the configured agent roots")
        files_root = Path(repo_root) if worktree else root
        selected_files = []
        for value in files or []:
            candidate = (root / value).resolve()
            if not candidate.is_file() or not candidate.is_relative_to(files_root):
                raise HTTPException(422, f"Agent file must exist inside the workspace: {value}")
            selected_files.append(str(candidate.relative_to(files_root)))
        if len(selected_files) > 20:
            raise HTTPException(422, "At most 20 agent files may be supplied")
        idempotency_key = str(idempotency_key or uuid.uuid4().hex).strip()
        if not idempotency_key or len(idempotency_key) > 200:
            raise HTTPException(422, "idempotency_key must contain 1 to 200 characters")
        request_hash = hashlib.sha256(json.dumps({"owner": owner, "backend": "cloud", "worktree": bool(worktree), "task": task_prompt.strip(), "workspace": repo_root, "files": selected_files, "test_command": test_command.strip() if test_command else None}, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if worktree:
            worktree_root = Path(self.config.get("agent_worktree_root") or ROOT / "var" / "agents" / "worktrees")
            worktree_root.mkdir(parents=True, exist_ok=True)
            await off_loop(self.check_agent_storage, worktree_root, False)
        now = time.time()
        async with self.lock:
            existing = self.db.execute("SELECT * FROM agent_jobs WHERE idempotency_key=?", (idempotency_key,)).fetchone()
            if existing:
                row = dict(existing)
                if row.get("request_hash") != request_hash:
                    raise HTTPException(409, {"code": "idempotency_key_reused", "requested": {"idempotency_key": idempotency_key}, "available": {"job_id": row["id"]}, "limiting_factor": "idempotency_key", "retryable": False, "alternatives": [{"action": "use_a_new_idempotency_key"}]})
                return {"agent_id": row["id"], "job_id": row["id"], "state": self.public_job_state(row["state"]), "idempotency_key": idempotency_key, "deduplicated": True, "backend": "cloud", "model": cloud["model"]}
            agent_id = uuid.uuid4().hex
            context = int(cloud.get("context_tokens", 1048576))
            self.db.execute("INSERT INTO agent_jobs(id,owner,workspace,state,created,updated,idempotency_key,request_hash,context_length,task_summary,context_mode,progress) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (agent_id, owner, repo_root, "queued", now, now, idempotency_key, request_hash, context, task_summary or "[cloud] " + task_prompt.strip()[:232], "fixed", "waiting for cloud slot"))
        if not hasattr(self, "cloud_slots"):
            self.cloud_slots = asyncio.Semaphore(int(cloud.get("max_parallel", 20)))
        self.cloud_tasks[agent_id] = asyncio.create_task(self.run_cloud_agent(agent_id, task_prompt.strip(), repo_root, selected_files, test_command.strip() if test_command else None, bool(worktree)))
        self.job_event(agent_id, "queued", "accepted")
        return {"agent_id": agent_id, "job_id": agent_id, "state": "queued", "idempotency_key": idempotency_key, "deduplicated": False, "backend": "cloud", "model": cloud["model"], "workspace": repo_root, "task": task_prompt.strip()[:240], "constraints": {"max_input_files": 20, "uses_isolated_worktree": bool(worktree), "max_parallel": int(cloud.get("max_parallel", 20))}}

    async def run_cloud_agent(self, agent_id, task_prompt, repo_root, selected_files, test_command, use_worktree):
        process = None
        worktree_path = None
        branch = None
        capture_tasks = []
        error_tail = [""]
        try:
            cloud = self.cloud_settings()
            async with self.cloud_slots:
                self.update_agent_job(agent_id, state="starting", progress="cloud slot acquired")
                api_key = self.cloud_api_key(cloud)
                if use_worktree:
                    worktree_path = Path(self.config.get("agent_worktree_root") or ROOT / "var" / "agents" / "worktrees") / agent_id
                    worktree_path.parent.mkdir(parents=True, exist_ok=True)
                    branch = f"cloud-agent-{agent_id}"
                    self.update_agent_job(agent_id, state="starting", progress="creating isolated git worktree", worktree_path=str(worktree_path), branch=branch)
                    await self.create_agent_worktree(agent_id, repo_root, worktree_path, branch)
                    run_dir = worktree_path
                else:
                    self.update_agent_job(agent_id, state="starting", progress="starting OpenCode in the workspace")
                    run_dir = Path(repo_root)
                executable = runners.executable(self.config, self.broker_root(), "opencode")
                if not executable or not Path(executable).is_file():
                    raise RuntimeError("OpenCode executable is unavailable")
                output_path = []
                ask_mode = task_prompt.startswith("[ask] ")
                task_text = task_prompt[6:].strip() if ask_mode else task_prompt
                instructions = f"You are a fast cloud coding subagent ({cloud['model']}) working in {'an isolated Git worktree' if use_worktree else 'the shared project directory; other agents may edit it at the same time, so touch only what your task needs'}. Complete only the assigned task. Do not launch another agent. Give a concise summary of changes and checks. Task: " + task_text
                args = [executable, "run", "--standalone", "--format", "json", "--model", f"{cloud['provider']}/{cloud['model']}", "--agent", "cloud-worker", "--title", agent_id]
                for value in selected_files:
                    args.extend(["--file", str(run_dir / value)])
                args.extend(["--", instructions])
                agent_env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
                agent_env["XDG_CONFIG_HOME"] = str(clean_config_home(self.config.get("agent_config_home") or self.broker_root() / "var" / "agents" / "config-home"))
                agent_env["OPENCODE_DISABLE_CLAUDE_CODE"] = "1"
                agent_env["OPENCODE_CONFIG_CONTENT"] = json.dumps(cloud_agent_config(cloud, api_key, ask_mode))
                process = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, cwd=str(run_dir), env=agent_env, start_new_session=True)
                self.agent_processes[agent_id] = process
                self.update_agent_job(agent_id, pid=process.pid, state="running", progress="OpenCode cloud agent running")
                capture_tasks = [asyncio.create_task(self.capture_agent_stream(process.stdout, error_tail, output_path)), asyncio.create_task(self.capture_agent_stream(process.stderr, error_tail))]
                waiter = asyncio.create_task(process.wait())
                max_runtime = float(cloud.get("max_runtime_seconds", 3600))
                done, _ = await asyncio.wait({waiter}, timeout=max_runtime)
                if not done:
                    raise TimeoutError("Agent runtime limit reached")
                return_code = await waiter
                await asyncio.gather(*capture_tasks)
                result, event_error = parse_events("".join(output_path))
                test_error = None
                if return_code == 0 and result and not event_error and test_command:
                    await self.test_slots.acquire()
                    try:
                        check = await asyncio.create_subprocess_exec("bash", "-c", test_command, "codex-broker-check", agent_id, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, cwd=str(run_dir), start_new_session=True)
                    except BaseException:
                        self.test_slots.release()
                        raise
                    process = check
                    self.agent_processes[agent_id] = check
                    self.update_agent_job(agent_id, pid=check.pid)
                    try:
                        check_stdout, check_stderr = await asyncio.wait_for(check.communicate(), timeout=300)
                        output = (check_stdout + check_stderr).decode("utf-8", "replace")[-1500:]
                        test_error = f"Final test failed (exit {check.returncode}): {output}" if check.returncode else None
                        result += f"\n\nFinal test: {'passed' if check.returncode == 0 else 'failed'} — {test_command}"
                    except asyncio.TimeoutError:
                        await self.terminate_agent_process(check)
                        test_error = "Final test timed out after 300 seconds"
                    finally:
                        self.test_slots.release()
                if self.agent_job(agent_id)["state"] == "cancel_requested":
                    self.update_agent_job(agent_id, state="cancelled", progress="cancelled", result=result, error=None)
                elif return_code == 0 and result and not test_error and not event_error:
                    self.update_agent_job(agent_id, state="completed", progress="OpenCode cloud agent finished", result=result, error=None)
                else:
                    reason = test_error or event_error or ("OpenCode produced no answer" if not result else error_tail[0] or f"OpenCode exit code {return_code}")
                    self.update_agent_job(agent_id, state="failed", progress="OpenCode cloud agent exited with an error", result=result, error=reason[:1000])
        except asyncio.CancelledError:
            await self.terminate_agent_process(process)
            self.update_agent_job(agent_id, state="cancelled", progress="cancelled")
            raise
        except BaseException as exc:
            await self.terminate_agent_process(process)
            self.update_agent_job(agent_id, state="failed", progress="OpenCode cloud agent failed", error=str(exc)[:10000])
        finally:
            for task in capture_tasks:
                if not task.done():
                    task.cancel()
            if capture_tasks:
                await asyncio.gather(*capture_tasks, return_exceptions=True)
            self.agent_processes.pop(agent_id, None)
            if worktree_path and worktree_path.is_dir() and branch:
                with contextlib.suppress(Exception):
                    status = await off_loop(subprocess.run, ["git", "-C", str(worktree_path), "status", "--porcelain"], capture_output=True, text=True, timeout=30)
                    if status.returncode == 0 and not status.stdout.strip():
                        removed = await off_loop(subprocess.run, ["git", "-C", repo_root, "worktree", "remove", str(worktree_path)], capture_output=True, text=True, timeout=60)
                        if removed.returncode == 0:
                            await off_loop(subprocess.run, ["git", "-C", repo_root, "branch", "-d", branch], capture_output=True, text=True, timeout=10)
                            self.update_agent_job(agent_id, worktree_path=None, branch=None)
            self.cloud_tasks.pop(agent_id, None)

    async def poll_agent(self, agent_id, wait_seconds=0, full_result=False):
        if wait_seconds < 0 or wait_seconds > 30:
            raise HTTPException(422, "wait_seconds must be between 0 and 30")
        row = self.agent_job(agent_id)
        terminal = ("completed", "failed", "cancelled", "preempted", "interrupted")
        deadline = time.monotonic() + wait_seconds
        while wait_seconds and row["state"] not in terminal and time.monotonic() < deadline:
            await asyncio.sleep(min(1, deadline - time.monotonic()))
            row = self.agent_job(agent_id)
        limit = int(self.config.get("agent_poll_result_chars", 3000))
        result_text = row["result"]
        truncated = bool(result_text) and not full_result and len(result_text) > limit
        if truncated:
            result_text = result_text[-limit:]
        return {"job_id": row["id"], "agent_id": row["id"], "state": self.public_job_state(row["state"]), "raw_state": row["state"], "progress": row["progress"], "result": result_text, "result_truncated": truncated, "diff": await self.shared.join(("agent_diff", agent_id), lambda: off_loop(self.agent_diff, row)), "tests": row["result"][row["result"].rindex("Final test:"):][:500] if row["result"] and "Final test:" in row["result"] else None, "report_path": str(self.agent_report_root() / f"{row['id']}.json"), "error": row["error"], "worktree_path": row["worktree_path"], "branch": row["branch"], "owner": row["owner"], "task": row.get("task_summary"), "context_length": row.get("context_length"), "created": row["created"], "updated": row["updated"]}

    def agent_report_root(self):
        return Path(self.config.get("agent_report_root") or ROOT / "var" / "agents" / "reports")

    def write_agent_report(self, agent_id, worktree_path, repo_root, branch, allowed_files=None, row=None):
        root = self.agent_report_root()
        root.mkdir(parents=True, exist_ok=True)
        row = row or self.agent_job(agent_id)
        report = {"agent_id": agent_id, "state": self.public_job_state(row["state"]), "raw_state": row["state"], "error": row["error"], "progress": row["progress"], "branch": branch, "worktree_path": str(worktree_path) if worktree_path else None, "workspace": repo_root, "head": None, "commits": None, "diff_stat": None, "patch": None, "tests": None, "last_message": None, "finished": time.time()}
        result = row.get("result") or ""
        if "Final test:" in result:
            report["tests"] = result[result.rindex("Final test:"):][:500]
        report["last_message"] = result.split("\n\nFinal test:")[0][-int(self.config.get("agent_report_message_chars", 16000)):] or None
        if worktree_path and Path(worktree_path).is_dir():
            def git(*args, timeout=30):
                done = subprocess.run(["git", "-C", str(worktree_path), *args], capture_output=True, text=True, timeout=timeout)
                return done.stdout if done.returncode == 0 else None
            with contextlib.suppress(Exception):
                report["head"] = (git("rev-parse", "--short", "HEAD") or "").strip() or None
                report["commits"] = (git("log", "-5", "--format=%h %s") or "").strip() or None
                git("add", "-A", "-N")
                report["diff_stat"] = (git("diff", "HEAD", "--stat") or "").strip()[-3000:] or None
                patch = git("diff", "HEAD", "--binary", timeout=60)
                if patch:
                    patch_path = root / f"{agent_id}.patch"
                    patch_path.write_text(patch)
                    report["patch"] = str(patch_path)
                    report["flags"] = report_flags.flags(patch, allowed_files)
                    report["suspicious"] = bool(report["flags"])
        events = self.agent_unit_root() / agent_id / "out"
        with contextlib.suppress(OSError, ValueError):
            if events.is_file():
                report.update(run_facts(events.read_text(errors="replace")))
        temporary = root / f"{agent_id}.json.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=1))
        temporary.replace(root / f"{agent_id}.json")

    def agent_diff(self, row):
        worktree = row.get("worktree_path")
        if not worktree or not Path(worktree).is_dir():
            return None
        try:
            result = subprocess.run(["git", "-C", worktree, "diff", "--stat"], capture_output=True, text=True, timeout=10)
            return result.stdout[-4000:] if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    async def wait_events(self, after_cursor=0, wait_seconds=20):
        if after_cursor < 0 or wait_seconds < 0 or wait_seconds > 30:
            raise HTTPException(422, "after_cursor must be nonnegative and wait_seconds must be between 0 and 30")
        deadline = time.monotonic() + wait_seconds
        while True:
            events = self.events_since(None, after_cursor)
            if events or time.monotonic() >= deadline:
                return {"events": events, "cursor": events[-1]["id"] if events else after_cursor}
            await asyncio.sleep(min(0.2, deadline - time.monotonic()))

    async def unload_model(self, force=False, timeout=300):
        async with self.lock:
            self._expire_photo_reservation()
            self._expire_runtime_maintenance()
            reservation = self._active_full_photo_reservation()
            if reservation:
                return {"state": "busy", "unloaded": False, "photo_gpu_reservation": reservation["id"]}
            if self.draining:
                return {"state": "busy", "unloaded": False, "drain_owner": self.drain_owner}
            previous_state = self.model_state
            self.draining = True
            self.drain_owner = "unload"
            self.model_state = "draining"
        try:
            if force:
                rows = self.db.execute("SELECT id FROM agent_jobs WHERE COALESCE(owner,'')!='Codex cloud' AND state NOT IN ('completed','failed','cancelled','preempted','interrupted')").fetchall()
                for row in rows:
                    await self.cancel_agent(row["id"])
                for task in list(batch_manager.tasks.values()):
                    task.cancel()
                if batch_manager.tasks:
                    await asyncio.gather(*list(batch_manager.tasks.values()), return_exceptions=True)
            deadline = time.monotonic() + max(0, timeout) if not force else time.monotonic()
            while True:
                rows = self.db.execute("SELECT id FROM agent_jobs WHERE COALESCE(owner,'')!='Codex cloud' AND state NOT IN ('completed','failed','cancelled','preempted','interrupted')").fetchall()
                leases = self.active_leases()
                if not rows and not leases and not self.calls and not batch_manager.tasks:
                    break
                if time.monotonic() >= deadline:
                    return {"state": "busy", "unloaded": False, "active_jobs": [row["id"] for row in rows], "active_leases": [lease["id"] for lease in leases], "active_batches": list(batch_manager.tasks), "active_requests": len(self.calls)}
                await asyncio.sleep(0.2)
            if not self.configured_models() or not self.uses_docker():
                self.model_state = "idle"
                return {"state": "idle", "unloaded": True}
            probe = getattr(self, "startup_probe_task", None)
            if probe and not probe.done():
                probe.cancel()
                await asyncio.gather(probe, return_exceptions=True)
            async with self.model_start_lock:
                await self.unload_all_models()
                self.model_state = "idle"
            self.last_model_activity = time.monotonic()
            self.revise_budget()
            return {"state": "idle", "unloaded": True, "force": force}
        finally:
            async with self.lock:
                if self.drain_owner == "unload":
                    self.draining = False
                    self.drain_owner = None
                    if self.model_state == "draining":
                        self.model_state = previous_state
                    elif self.model_state == "unloading":
                        self.model_state = "ready" if self.model_ready else "error"

    async def cancel_agent(self, agent_id):
        row = self.agent_job(agent_id)
        if row["state"] in ("completed", "failed", "cancelled", "preempted", "interrupted"):
            return {"agent_id": agent_id, "state": row["state"]}
        self.update_agent_job(agent_id, state="cancel_requested", progress="cancelling")
        lease_id = row["lease_id"]
        if lease_id:
            for request_task, call in list(self.calls.items()):
                if call["lease_id"] == lease_id:
                    request_task.cancel()
        await self.terminate_agent_process(self.agent_processes.get(agent_id))
        deadline = time.monotonic() + 20
        while lease_id and any(call["lease_id"] == lease_id for call in self.calls.values()) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        task = self.agent_tasks.get(agent_id) or self.cloud_tasks.get(agent_id)
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return {"agent_id": agent_id, "state": self.agent_job(agent_id)["state"]}


broker = Broker(CONFIG)
batch_manager = BatchManager(broker, LeaseRequest)
job_queue = GpuQueue(broker, CONFIG)
def hardware_facts():
    try:
        machine = broker.probe_machine()
    except Exception:
        machine = {"gpus": [{"index": gpu, "name": "GPU", "memory_mb": None} for gpu in broker.gpu_indices], "ram": {}}
    name = next(iter(broker.configured_models()), None) or "the configured model"
    spec = ((CONFIG.get("container_runtime") or {}).get("models") or {}).get(name) or {}
    gpus = broker.model_gpus(name) if spec else list(broker.gpu_indices)
    where = "all cards" if set(gpus) >= set(broker.gpu_indices) else "GPU " + ", ".join(map(str, gpus))
    return {"machine": inventory.summary_text(machine), "model": name, "label": spec.get("display_name") or name, "backend": spec.get("backend") or "its engine",
            "where": where, "seats": spec.get("max_concurrency") or "several", "context": spec.get("max_context_tokens") or "the model limit", "agent_window": broker.default_agent_context(name) if spec.get("max_context_tokens") else "a share of the pool", "ledger": broker.ledger_on(), "growth": broker.growth_on(), "guarantee": broker.growth_knob("agent_guarantee_tokens"), "start_extra": broker.growth_knob("context_start_extra_tokens"), "min_context": broker.agent_min_context()}


def _mcp_instructions(hardware, extra=""):
    instructions = (
        f"Local GPU broker of the owner's machine ({hardware['machine']}). Clients should address the model by the stable alias `local` (GET /v1/models lists it with resolves_to, display_name, backend and {'context_length, the window a session gets by default, and max_context_length, the largest one it can ask for' if hardware.get('ledger') else 'context_length, the largest window one session can get'}); the broker maps it to whatever model runs on the cards, so a new engine or model needs no client changes. It serves {hardware['model']} by default: {hardware['label']} "
        f"on {hardware['backend']}, {hardware['where']}, up to {hardware['seats']} requests decoded at once. "
        "Call gpu_status or read broker://live for speed and the usable context pool. All seats are shared; when all are busy, new requests wait in order. Repeated prefixes "
        "come from the prompt cache, so reuse the same system prompt and history across turns. Call gpu_status first; it shows "
        "whether the model is loaded, starting or idle and, per card, which model occupies it and who reserved it. Use local coding agents only where the project's instructions or the user ask for them (otherwise you may propose them in one line); then use gpu_agent_start or gpu_agents_start (configured runner in a Git "
        "worktree). Use gpu_batch_submit for independent prompts, cloud_agent_start only when the user asks for cloud agents. "
        "Reasoning: reasoning_level off, low, medium or xhigh (high and max are aliases of xhigh; the default is medium). Sampling: leave temperature unset unless an override is intended; the engine and model file own the recommended sampling. "
        + (
            "Context is a ledger over one pool per loaded model: every session holds a window of its own and the windows together never exceed the pool. "
            f"A local agent's window grows: it starts at its prompt plus {hardware['start_extra']} tokens, normally has {hardware['guarantee']} tokens guaranteed, and grows in steps while the pool has room, up to its ceiling. When a waiting session needs room, an agent above its guarantee compacts at its next turn. "
            f"context_length is only that ceiling (default {hardware['agent_window']}). Leave it unset for normal work. For bounded short tasks a smaller ceiling also lowers the guarantee down to {hardware.get('min_context', hardware['guarantee'])} tokens. Read additional_agent_slots for defaults or additional_compact_agent_slots for the smallest window. Shared seat and context limits change as jobs run, so do not plan around an agent count: "
            "where local agents are in use, submit every task that is ready and does not touch the files or decisions of running or queued ones (chain or merge the ones that do), give tasks on the critical path first, stop submitting while about 6 finished results (a starting value) wait for your review, and treat a queue wait as normal rather than cancelling or restarting. gpu_status shows how many agents run and wait. "
            f"A direct client picks its window with the header X-Context-Window: N or the base URL /ctx/N/v1 (whose /models reports N as the window); without one, a session with tools starts at its prompt plus {hardware['start_extra']} tokens and grows up to the window GET /v1/models reports as context_length (a 400 context_length_exceeded means compact and retry), and a request without tools gets a window sized to its prompt and reply. "
            "A request whose prompt plus reply exceeds its own window gets HTTP 400 context_length_exceeded (OpenAI format); when only the reply does not fit, max_tokens is lowered to the room left. "
            if hardware.get("growth") else
            "Context is a ledger over one pool per loaded model: every session and agent holds a fixed window of its own, set when it takes a seat and kept until it ends, and the windows together never exceed the pool. "
            f"Agents get {hardware['agent_window']} tokens by default; pass context_length (2048 up to {hardware['context']}) for another size (a larger window holds a seat's share of the pool for the whole run), and the agent's harness compacts its history at that window. "
            "A direct client picks its window with the header X-Context-Window: N or the base URL /ctx/N/v1 (whose /models reports N as the window); without one, a session with tools gets the window GET /v1/models reports as context_length, and a request without tools a window sized to its prompt and reply. "
            "gpu_status shows the pool, what is committed and who holds it. A request whose prompt plus reply exceeds its own window gets HTTP 400 context_length_exceeded (OpenAI format); when only the reply does not fit, max_tokens is lowered to the room left. "
            "When the free pool or the seats are short, a new session waits in order, then answers 409 (limiting_factor context_pool or conversation_seats); a window larger than the whole pool is refused at once. "
            if hardware.get("ledger") else
            "Context is one shared pool per loaded model (measured at start; the broker hands out its configured share). "
            f"Agents get a window of {hardware['agent_window']} tokens by default (pass context_length up to {hardware['context']} for more). A request whose prompt plus reply exceeds its window or the pool "
            "gets HTTP 400 context_length_exceeded (OpenAI format); when only the reply does not fit its window, max_tokens is lowered to the room left. When the pool or seats are busy, the request waits, then answers 409. "
        )
        + "Tools that manage their own reservation reserve GPU cards with gpu_reserve (some cards or all; disjoint "
        "reservations may run at once): it unloads the models on those cards and is refused while work runs on them; while a card is reserved, requests for a model on it wait or get a retryable 409. Renew with gpu_reservation_renew and give cards "
        "back with gpu_release. Do not unload models, reserve cards for others or cancel jobs you did not start. "
        "Settings per task type, task templates (prompt agent_task, forms F1-F5) and acceptance rules for local agents are in the resources broker://guidance/levels and broker://guidance/acceptance; measured speed, seats and pool in broker://live."
    )
    instructions += (
        " GPU job queue: non-LLM GPU work (training, evaluation, video, image or 3D generation, own model servers) goes "
        "through the queue rather than gpu_reserve: submit a shell command with the gpuq CLI or gpu_queue_submit; it runs in a systemd user unit with CUDA_VISIBLE_DEVICES set when its cards are free. Classes: now (urgent; preempts background jobs), normal (the user waits; default), background (runs when cards are not needed; preempted and requeued when higher-priority work needs the cards; resume from GPUQ_CHECKPOINT_DIR). "
        "When a job ends the cards stay held for the same session for hold_seconds (180 by default) so a quick follow-up starts at once. Run `gpuq wait <id>` in the background to retrieve the result. "
        "All gpuq options go before `--`; pass a compound command or one using $GPUQ_* as one single-quoted string. --max is a hard limit per attempt (default 1h; a bare number is seconds), so always set it. "
        "If the queue is unreachable do not fall back to gpu_reserve. A job may write a short summary to GPUQ_RESULT_FILE. gpu_queue_status shows cards, running and queued jobs with the reason each waits."
    )
    if extra:
        instructions += " " + str(extra).strip()
    return instructions

HARDWARE = hardware_facts()
MCP_INSTRUCTIONS = _mcp_instructions(HARDWARE, CONFIG.get("mcp_instructions_extra", ""))
import guidance

GUIDANCE_DIR = CONFIG_PATH if CONFIG_PATH.is_dir() else ROOT / "config"


def current_guidance():
    return CONFIG.get("guidance") or guidance.load(GUIDANCE_DIR)


mcp = FastMCP(
    "Codex local AI agents",
    instructions=MCP_INSTRUCTIONS,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[
            "127.0.0.1:*",
            "localhost:*",
            "[::1]:*",
            *[f"{host}:*" for host in [*CONFIG.get("lan_hosts", []), *CONFIG.get("remote_hosts", [])]],
        ],
        allowed_origins=[
            "http://127.0.0.1:*",
            "http://localhost:*",
            "http://[::1]:*",
            *[f"http://{host}:*" for host in [*CONFIG.get("lan_hosts", []), *CONFIG.get("remote_hosts", [])]],
        ],
    ),
)
mcp.settings.streamable_http_path = "/"


@mcp.resource("broker://guidance/levels")
def guidance_levels() -> str:
    """Task type to reasoning level, window and temperature for local agents."""
    return guidance.levels_text(current_guidance(), broker.growth_on())


@mcp.resource("broker://guidance/acceptance")
def guidance_acceptance() -> str:
    """How to accept a local agent's work."""
    return guidance.acceptance_text(current_guidance())


@mcp.resource("broker://live")
def live_numbers() -> str:
    """Current model, seats, context pool and measured speed."""
    spec = next(iter(((CONFIG.get("container_runtime") or {}).get("models") or {}).values()), {})
    return guidance.live_text(broker.metrics.latest(), broker.metrics.summary(24), spec.get("served_model_id") or "unknown", spec.get("max_concurrency"), spec.get("kv_pool_tokens") or spec.get("max_context_tokens"))


@mcp.prompt()
def agent_task(form: str, task: str, files: str = "", test_command: str = "") -> str:
    """Task text for a local agent in form F1 (full) or F5 (tests first)."""
    try:
        return guidance.render_task(current_guidance(), form, task, [item.strip() for item in files.split(",") if item.strip()], test_command or None)
    except KeyError:
        raise ValueError(f"unknown form {form!r}; available: {sorted((current_guidance().get('forms') or {}))}")


@mcp.tool()
async def gpu_metrics(hours: float = 24):
    """Numbers from the broker sampler (every 5 s): latest values and a summary over the last hours (default 24): generation_tps (total tokens per second over busy slots), slots_busy, slot_context_tokens, prompt_cache_hit (share of prompt tokens served from the prompt cache), requests_active, reserved_tokens, agents_running, cache_restore_failures (prompt cache lost, whole prompt recomputed). Use it to compare engine settings before and after, not to poll."""
    return {"latest": broker.metrics.latest(), "hours": hours, "summary": broker.metrics.summary(hours)}


@mcp.tool()
async def gpu_status():
    """Show live models, engine limits, GPU memory and reservations, agents, queue and requests. When service_state is draining, check gpu_reservations and runtime_maintenance. Wait for release or use the queue. Check model.context_grants. On resident profiles with window growth, additional_agent_slots, additional_compact_agent_slots and additional_request_slots give alternative counts of default agents, short agents and minimum one-shot requests sharing the same seats. Larger windows and queue priority affect admission."""
    status = await broker.status()
    name = broker.primary_model_name()
    model = next((item for item in status["models"] if item["name"] == name), None)
    limits = broker.backend_limits(model) if model else {}
    active = list(broker.inference_reservations.values())
    reserved_tokens = sum(int(item["reserved_tokens"]) for item in active)
    active_sequences = sum(int(item["choices"]) for item in active)
    grants = status["context_grants"]
    kv_capacity = grants.get("physical_kv_tokens")
    kv_error = status.get("backend_load_error")
    jobs = [dict(row) for row in broker.db.execute("SELECT id,owner,workspace,lease_id,state,progress,error,context_length,context_mode,task_summary,created,updated FROM agent_jobs WHERE state NOT IN ('completed','succeeded','failed','cancelled','preempted','interrupted') ORDER BY created").fetchall()]
    capacity = status["capacity_estimate"][0] if status["capacity_estimate"] else None
    model_state = status.get("model_state", "unknown")
    if model and model.get("ready_replicas") and model_state == "idle":
        model_state = "ready"
    if model and not model.get("replicas") and model_state == "ready":
        model_state = "idle"
    agents = []
    for row in jobs:
        requests = [item for item in active if item["lease_id"] == row["lease_id"]]
        agents.append({"id": row["id"], "owner": row["owner"], "task": row["task_summary"], "status": broker.public_job_state(row["state"]), "context_tokens": row["context_length"], "context_mode": row["context_mode"], "updated": row["updated"], "workspace": row["workspace"], "progress": row["progress"], "error": row["error"], "cpu_state": "running" if row["state"] in ("starting", "running", "acquiring") else row["state"], "active_inference_requests": len(requests), "inference_state": "active" if requests else "idle", "seat": broker.seat_state(row["lease_id"])})
    return {
        "service_state": "draining" if broker.draining else model_state,
        "runtime_maintenance": status["admission"]["runtime_maintenance"],
        "mcp": {"available": True, "path": "/mcp"},
        "agent_runner": broker.config.get("agent_runner", "none"),
        "docker": {"available": status["runtime"]["available"], "runtime": status["runtime"]["distribution"]},
        "artifacts": status.get("artifacts", {}),
        "model": {"name": name, "state": model_state, "loaded": bool(model and model.get("ready_replicas")), "backend": status["runtime"].get("backend"), "artifact": broker.container_spec(name)["image"] if name else None, "image": broker.container_spec(name)["image"] if name else None, "max_context_tokens": limits.get("max-model-len"), "active_sequences": active_sequences, "max_sequences": limits.get("max-num-seqs"), "kv_capacity_tokens": kv_capacity, "kv_reserved_tokens": grants.get("committed_grant_tokens", reserved_tokens), "kv_available_tokens": grants.get("available_guaranteed_tokens", max(0, kv_capacity - reserved_tokens) if kv_capacity is not None else None), "context_grants": grants, "kv_measurement": "measured" if kv_capacity is not None else "unknown", "kv_error": kv_error},
        "available_models": [{"name": item["name"], "backend": item.get("backend"), "loaded": bool(item.get("ready_replicas")), "starting": bool(item.get("replicas")) and not item.get("ready_replicas"), "max_context_tokens": item.get("max_context_tokens"), "gpus": broker.model_gpus(item["name"]), "reserved_gpus": sorted(broker.model_reservation_conflicts(item["name"])), "note": "pick with the model parameter of agent and batch tools or the model field of /v1/chat/completions"} for item in status["models"]],
        "cards": status.get("cards", broker.card_states(status["models"])),
        "gpu_reservations": status.get("admission", {}).get("gpu_reservations", []),
        "gpu": {"name": capacity.get("gpu") if capacity else None, "total_bytes": capacity.get("total_bytes") if capacity else None, "used_bytes": capacity.get("driver_used_bytes") if capacity else None, "external_bytes": capacity.get("external_process_bytes") if capacity else None, "external_reserve_bytes": capacity.get("external_reserve_bytes") if capacity else None, "target_llm_bytes": capacity.get("target_llm_budget_bytes") if capacity else None, "available_llm_bytes": capacity.get("available_llm_budget_bytes") if capacity else None, "measurement": capacity.get("measurement", "unknown") if capacity else "unknown", "sample_age_seconds": capacity.get("sample_age_seconds") if capacity else None, "external_observation_available": status["windows_gpu"].get("available", False), "revision": status["budget_revision"]},
        "agents": agents,
        "queue": [{"id": row["id"], "owner": row["owner"], "task": row["task_summary"], "status": broker.public_job_state(row["state"]), "context_tokens": row["context_length"], "created": row["created"]} for row in jobs if row["state"] in ("queued", "acquiring")],
        "inference": {"active_requests": len(active), "active_sequences": active_sequences, "reserved_tokens": reserved_tokens},
        "external_pressure": status["external_growth_pressure"]["active"],
        "budget_revision": status["budget_revision"],
        "profile_change_required": status["requires_profile_change"],
        "runtime_gpu_observation_error": status.get("runtime_gpu_observation_error"),
    }


@mcp.tool()
async def gpu_agent_start(task: str, workspace: str, task_summary: Annotated[str, Field(description=TASK_SUMMARY_DESCRIPTION)], context_length: int | None = None, files: list[str] | None = None, test_command: str | None = None, idempotency_key: str | None = None, reasoning_level: str | None = None, context_mode: str | None = None, temperature: float | None = None, model: str | None = None):
    """Start a local coding agent with the configured agent runner in an isolated Git worktree. Use it only where the project's instructions or the user ask for local agents. With growth enabled, omit context_length for normal work. Pass a smaller ceiling down to model.context_grants.agent_min_context_tokens only for known short tasks. The guaranteed window never exceeds that ceiling. model defaults to the alias local (see gpu_status for its context limit). context_mode is fixed or remaining; without growth, omitted context_length gives the default window, one seat's share of the pool (gpu_status shows the pool). With a fixed context ledger, context_length is the agent's own fixed window: it is held from the agent's first call until it ends, other sessions cannot use it, the agent's harness compacts its history at about 85% of it, and a window larger than the pool is refused; leave it unset unless the task clearly needs more. Set reasoning_level to off, low, medium, or xhigh; default is medium, high and max are aliases for xhigh. off disables thinking; low, medium and xhigh select the model's low, high and xhigh reasoning effort (the broker does not cap thinking length). temperature (0 to 2) overrides sampling for every model call of the agent when set. All seats are shared: up to max_concurrency requests (gpu_status) decode at once, the rest wait, so independent agents can run in parallel. Prefix task with [ask] for a read-only answer. Use idempotency_key for safe retries; poll or cancel by job_id."""
    if not task.strip() or len(task) > 30000:
        raise HTTPException(422, "task must contain 1 to 30000 characters")
    return await broker.start_agent("Codex", task, workspace, context_length, files, test_command, idempotency_key, reasoning_level, context_mode, temperature=temperature, model=model, task_summary=checked_task_summary(task_summary))


@mcp.tool()
async def cloud_agent_start(task: str, workspace: str, task_summary: Annotated[str, Field(description=TASK_SUMMARY_DESCRIPTION)], files: list[str] | None = None, test_command: str | None = None, idempotency_key: str | None = None, worktree: bool = False):
    """Start a configured cloud coding agent and return its agent_id immediately. Only call this when the user explicitly asks for cloud agents. For several agents call it once per task; up to 20 run at once and the rest wait with state waiting_capacity. Poll each with gpu_agent_poll(agent_id, wait_seconds=20) until the state is succeeded, failed, cancelled, or interrupted; the final answer is in result. By default the agent edits workspace directly like a native subagent, so give parallel agents disjoint files. Set worktree=true for an isolated Git worktree and branch (workspace must be a Git repository); a worktree with changes is kept and its branch and diff are reported by poll. Prefix task with [ask] for a read-only agent. files lists up to 20 paths to attach, relative to workspace. test_command, one line of at most 500 characters, runs after the agent finishes and fails the job if it exits nonzero. idempotency_key makes retries safe. Write self-contained tasks: the agent sees only the task text and the workspace."""
    if not task.strip() or len(task) > 30000:
        raise HTTPException(422, "task must contain 1 to 30000 characters")
    return await broker.start_cloud_agent("Codex cloud", task, workspace, files, test_command, idempotency_key, worktree, task_summary=checked_task_summary(task_summary))


@mcp.tool()
async def gpu_agents_start(tasks: list[MCPAgentTask], workspace: str | None = None, reasoning_level: str | None = None, context_lengths: list[int] | None = None, temperature: float | None = None, model: str | None = None):
    """Queue independent coding agents on one model (default local). Use it only where the project's instructions or the user ask for local agents. With the context ledger a group can exceed the number of hardware seats. Each job starts as soon as its own window fits and a seat is free. With growth enabled, omit context_lengths to use the default ceiling. For short tasks use individual ceilings down to model.context_grants.agent_min_context_tokens. Smaller ceilings can reduce the guarantee. With fixed windows, lengths range from 2048 to the model context_length in gpu_status. See model.context_grants in gpu_status for live occupancy. Each item requires task and task_summary. The summary is a short widget title in 'Project: Short action' format. Each item can also set workspace, files, and test_command. reasoning_level (off, low, medium, xhigh, default medium) and optional temperature (0 to 2) apply to all of them."""
    tasks = [item | {"task_summary": checked_task_summary(item.get("task_summary"))} for item in tasks]
    return await broker.start_agents("Codex", tasks, workspace, reasoning_level, context_lengths, temperature, model)


@mcp.tool()
async def gpu_agent_poll(agent_id: str, wait_seconds: int = 20, full_result: bool = False):
    """Poll a local or cloud coding agent for progress, diff summary, tests, and its current state. Final states: succeeded, failed, cancelled, interrupted. waiting_capacity means the agent is queued for a GPU or cloud slot. result is only the last 3000 characters unless full_result is true. When a local agent ends in any final state, the broker writes <agent_report_root>/<agent_id>.json (state, error, branch, head, recent commits, diff stat, last message, tests, patch path) and, if the worktree has uncommitted changes, <agent_id>.patch next to it; the json appears last, so waiting for that file (report_path in this result) replaces polling."""
    return await broker.poll_agent(agent_id, wait_seconds, full_result)


@mcp.tool()
async def gpu_agent_cancel(agent_id: str):
    """Cancel a coding agent, local or cloud, and release its resources. Cancel only agents you started."""
    return await broker.cancel_agent(agent_id)


@mcp.tool()
async def gpu_job_get(job_id: str, wait_seconds: int = 0):
    """Get a job's state, progress, worktree diff summary, test result, and errors."""
    return await broker.poll_agent(job_id, wait_seconds)


@mcp.tool()
async def gpu_wait_events(after_cursor: int = 0, wait_seconds: int = 20):
    """Wait for job and service events after a cursor; returns the next cursor."""
    return await broker.wait_events(after_cursor, wait_seconds)


@mcp.tool()
async def gpu_model_unload(force: bool = False, wait_seconds: int = 300):
    """Gracefully stop new admissions, finish active agent work, and unload the loaded model. Set force only to cancel broker-owned jobs."""
    if wait_seconds < 0 or wait_seconds > 3600:
        raise HTTPException(422, "wait_seconds must be between 0 and 3600")
    return await broker.unload_model(force, wait_seconds)


@mcp.tool()
async def gpu_batch_submit(items: list[dict], idempotency_key: str | None = None):
    """Submit up to 32 independent inference items without coding worktrees. Each item may set model (default: the alias local), max_tokens up to 32768, reasoning_level to off, low, medium, or xhigh (low, medium and xhigh select the model's low, high and xhigh effort; off disables thinking), and temperature from 0 to 2. The default output budget is default_inference_output_tokens from the broker config, with medium reasoning by default. All seats are shared: up to max_concurrency items decode at once."""
    return await batch_manager.submit("Codex", items, idempotency_key)


@mcp.tool()
async def gpu_reserve(owner: str, gpus: list[int] | None = None, ttl_seconds: int = 900, reservation_id: str | None = None, vram_mb: int | None = None, shareable: bool = False, reservation_class: Literal["now", "normal", "background"] = "normal"):
    """Reserve GPU cards for a tool that manages its own reservation (see the exceptions list in the instructions); ordinary GPU jobs go through gpu_queue_submit instead. gpus lists card indices (gpu_status shows them); omit it for all cards. Models on those cards are unloaded first; the call is refused with 409 gpu_admission_busy while agents, batches or requests run on a model using those cards, or another reservation holds one of them (the answer names the card and holder). Disjoint reservations may be active at once; a model on a free card keeps working. shareable with vram_mb (MiB needed on each card) lets the reservation share a card with other shareable tenants when the memory fits with a margin and the card is nearly idle (QUEUE.md, "Sharing a card"); the default is exclusive. ttl_seconds 15 to 21600; renew before it ends. Pass the same 32-hex reservation_id to retry safely. Returns reservation_id, state, gpus and expires_at. reservation_class: now waits up to two minutes for its cards and preempts lower classes; background holds cards only until someone with priority needs them: the refusal they get lists the holder under preempting, its renew then answers 409 reservation_preempted with release_by, and after that deadline (background_reservation_grace_seconds, default 120) the broker takes the cards back, so a background holder renews at least every grace/2 seconds and stops its GPU work as soon as renew says preempted."""
    if not owner.strip() or len(owner) > 100:
        raise HTTPException(422, "owner must contain 1 to 100 characters")
    if not 15 <= int(ttl_seconds) <= 21600:
        raise HTTPException(422, "ttl_seconds must be between 15 and 21600")
    if reservation_id is not None and not re.fullmatch(r"[0-9a-f]{32}", reservation_id):
        raise HTTPException(422, {"code": "invalid_reservation_id"})
    if vram_mb is not None and not 1 <= int(vram_mb) <= 1048576:
        raise HTTPException(422, {"code": "invalid_vram"})
    share = {"vram_mb": int(vram_mb), "shareable": True} if shareable and vram_mb else ({"vram_mb": int(vram_mb)} if vram_mb else {})
    if shareable and not vram_mb:
        raise HTTPException(422, {"code": "invalid_vram", "message": "a shareable reservation must declare vram_mb"})
    return await broker.reserve_photo_gpu(owner, int(ttl_seconds), reservation_id, gpus=gpus, reservation_class=reservation_class, **share)


@mcp.tool()
async def gpu_reservation_renew(reservation_id: str, ttl_seconds: int = 900):
    """Extend an active GPU reservation by ttl_seconds (15 to 21600) from now."""
    if not 15 <= int(ttl_seconds) <= 21600:
        raise HTTPException(422, "ttl_seconds must be between 15 and 21600")
    return await broker.renew_photo_gpu(reservation_id, int(ttl_seconds))


@mcp.tool()
async def gpu_release(reservation_id: str, gpus: list[int] | None = None, owner: str | None = None):
    """Release a GPU reservation. With gpus, give back only those cards and keep the rest; when no card remains, or gpus is omitted, the whole reservation is released. Models on freed cards start again on demand. owner, when given, must match the reservation."""
    return await broker.release_photo_gpu_cards(reservation_id, gpus, owner)


@mcp.tool()
async def gpu_batch_get(batch_id: str):
    """Get partial results and individual errors for an inference batch."""
    return batch_manager.snapshot(batch_id)


@mcp.tool()
async def gpu_batch_retry_failed(batch_id: str, item_ids: list[str] | None = None):
    """Retry failed or interrupted batch items. Items truncated by their output budget are retried with twice the token budget, up to 32768."""
    return await batch_manager.retry_failed(batch_id, item_ids)


@mcp.tool()
async def gpu_queue_submit(command: str, cwd: str, job_class: str = "normal", gpus: int = 1, gpu_ids: list[int] | None = None, max_runtime: str = "1h", name: str | None = None, project: str | None = None, session_id: str | None = None, note: str | None = None, preemptible: bool | None = None, grace_seconds: int | None = None, hold_seconds: int | None = None, wake: str = "none", after: str | None = None, env: dict | None = None, idempotency_key: str | None = None, vram: str | None = None, shareable: bool | None = None, deadline: str | None = None, escalate_to: str | None = None, window: str | None = None, signal_before: str | None = None, signal: str | None = None, total_budget: str | None = None, min_chunk: str | None = None, profile: str | None = None, retries: int | None = None, dry_run: bool | None = None):
    """Queue a non-LLM GPU job: a bash command run in cwd (a login shell) when its cards are free. job_class is now, normal or background (see the server instructions). gpus is how many cards (1 up to the number of broker cards); gpu_ids picks exact cards. max_runtime like 30m or 2h is a hard limit. session_id is the Claude session to resume with the result ($CLAUDE_CODE_SESSION_ID; the gpuq CLI fills it). env adds NAME=VALUE pairs; PATH is not inherited here, so give full paths or env.PATH. after makes it wait for another job to succeed. vram (like 3G) is the memory needed on each card; shareable=true with vram lets the job share a card with another shareable tenant when memory fits with a margin and the card is nearly idle; with neither vram nor shareable the broker applies the measured sharing profile of a known generator script (gpu_sharing.profiles), and shareable=false keeps the job exclusive. deadline (a duration like 24h counted from now, a time like 18:30 or an ISO time) makes the job rise one class step per hour once it is due to start (deadline minus max_runtime minus 15 min), up to escalate_to (default normal; now only if asked). window (HH:MM-HH:MM local time) lets a background job start after a short LLM silence inside it. signal_before (like 5m) sends SIGTERM (signal usr1: SIGUSR1) that long before max_runtime so the job saves a checkpoint and exits 0 or 143; it is then requeued until total_budget (default 3 x max_runtime) is used up; min_chunk (needs signal_before) lets it start in a gap of at least that length. profile names a [gpu_queue.profiles] entry (nightly, deadline-soft, see gpu_queue_policy) that fills the fields you leave unset; retries (0-10) requeues a failed job with a doubling backoff; dry_run=true creates nothing and returns the estimated start and finish and will_miss_deadline. Returns the job with its id, log_path, result_path, eta and, when a deadline is set and will be missed, a warning."""
    spec = {"command": command, "cwd": cwd, "class": job_class, "max_runtime": max_runtime, "name": name, "project": project, "session_id": session_id, "note": note, "preemptible": preemptible, "grace": grace_seconds, "hold": hold_seconds, "wake": wake, "after": after, "env": env, "idempotency_key": idempotency_key, "vram": vram, "shareable": shareable, "deadline": deadline, "escalate_to": escalate_to, "window": window, "signal_before": signal_before, "signal": signal, "total_budget": total_budget, "min_chunk": min_chunk, "profile": profile, "retries": retries, "dry_run": dry_run}
    if gpu_ids:
        spec["gpu_ids"] = gpu_ids
    else:
        spec["gpus"] = gpus
    return await job_queue.submit({key: value for key, value in spec.items() if value is not None})


@mcp.tool()
async def gpu_queue_status():
    """Cards (free, used by a queue job, held for a follow-up, reserved by someone, or used outside the broker), running jobs, queued jobs in start order with the reason each waits, and the last jobs."""
    return await job_queue.summary()


@mcp.tool()
async def gpu_queue_job(job_id: str, wait_seconds: int = 0, log_lines: int = 40):
    """One queue job with result file and log tail; wait_seconds (up to 3600) blocks until it ends."""
    if wait_seconds:
        return await job_queue.wait(job_id, wait_seconds)
    return job_queue.public(job_queue.require(job_id), log_lines=log_lines)


@mcp.tool()
async def gpu_queue_cancel(job_id: str):
    """Cancel a queue job you submitted: a queued one is dropped, a running one gets SIGTERM and SIGKILL after its grace."""
    return await job_queue.cancel(job_id)


@mcp.tool()
async def gpu_queue_update(job_id: str, job_class: str | None = None, priority: int | None = None, max_runtime: str | None = None, note: str | None = None, preemptible: bool | None = None, deadline: str | None = None, escalate_to: str | None = None, window: str | None = None, retries: int | None = None):
    """Change the class, priority (-100..100 inside a class), limit (queued jobs only), note, preemptibility, deadline (duration, time of day, ISO time or none), escalation cap or retries (0-10) of a queue job; window is HH:MM-HH:MM local time or none."""
    return await job_queue.change(job_id, {"class": job_class, "priority": priority, "max_runtime": max_runtime, "note": note, "preemptible": preemptible, "deadline": deadline, "escalate_to": escalate_to, "window": window, "retries": retries})


@mcp.tool()
async def gpu_queue_policy(patch: dict | None = None):
    """Show the live queue policy (weights, profiles, limits, escalation, fairness, llm_idle, notify, retry, throughput, yield table), or change it with a JSON merge patch such as {"weights": {"w_age": 2}} or {"profiles": {"nightly": {"window": "02:00-06:00"}}}; null resets a value to its default (removes a profile). The change is validated, applied at once and kept across broker restarts; unknown keys are refused."""
    if patch is None:
        return job_queue.policy_view()
    return job_queue.change_policy(patch)


@asynccontextmanager
async def lifespan(app):
    await broker.start()
    await batch_manager.recover()
    await job_queue.start()
    monitor_task = asyncio.create_task(broker.monitor_external())
    metrics_task = asyncio.create_task(broker.monitor_metrics())
    try:
        async with power.profiles(broker), mcp.session_manager.run():
            yield
    finally:
        monitor_task.cancel()
        metrics_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await monitor_task
        with contextlib.suppress(asyncio.CancelledError):
            await metrics_task
        await job_queue.close()
        await broker.close()


app = FastAPI(title="Codex Local AI Agents", version="0.2.0", lifespan=lifespan)
app.mount("/mcp", mcp.streamable_http_app())


TAILSCALE_NETWORKS = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
LAN_NETWORKS = ()
LAN_OPEN_PATHS = frozenset()


def apply_network_config(config):
    global LAN_NETWORKS, LAN_OPEN_PATHS
    LAN_NETWORKS = tuple(ipaddress.ip_network(net) for net in config.get("lan_networks", []))
    LAN_OPEN_PATHS = frozenset(config.get("lan_open_paths", ["/healthz", "/v1/status", "/v1/models", "/v1/chat/completions"]))


apply_network_config(CONFIG)


def client_tier(host):
    if host == "localhost":
        return "local"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if address.is_loopback or any(address in network for network in TAILSCALE_NETWORKS):
        return "local"
    if any(address in network for network in LAN_NETWORKS):
        return "lan"
    return None


def trusted_client(host):
    return client_tier(host) is not None


def lan_path_allowed(path):
    return path in LAN_OPEN_PATHS


class TrustedNetworkMiddleware:
    def __init__(self, app):
        self.app = app

    async def answer_while_connected(self, scope, receive, send):
        inbox = asyncio.Queue()

        async def watch():
            while True:
                message = await receive()
                inbox.put_nowait(message)
                if message.get("type") == "http.disconnect":
                    return

        answer = asyncio.ensure_future(self.app(scope, inbox.get, send))
        watcher = asyncio.ensure_future(watch())
        try:
            await asyncio.wait({answer, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if answer.done():
                await answer
        finally:
            for task in (answer, watcher):
                task.cancel()
            await asyncio.gather(answer, watcher, return_exceptions=True)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            client = scope.get("client")
            tier = client_tier(client[0]) if client else "local"
            if tier is None:
                response = JSONResponse({"detail": "Loopback, Tailscale and configured LAN access only"}, status_code=403)
                await response(scope, receive, send)
                return
            if tier == "lan" and not lan_path_allowed(scope.get("path", "")):
                response = JSONResponse({"detail": "This endpoint can run commands and is open to loopback and Tailscale only; the home network may use /v1/chat/completions, /v1/models, /v1/status and /healthz"}, status_code=403)
                await response(scope, receive, send)
                return
            state = scope.setdefault("state", {})
            event = asyncio.Event()
            state["codex_client_disconnect_event"] = event

            async def receive_with_disconnect_event():
                message = await receive()
                if message.get("type") == "http.disconnect":
                    event.set()
                return message

            if scope.get("method") == "GET" and scope.get("path", "").startswith("/v1/"):
                await self.answer_while_connected(scope, receive_with_disconnect_event, send)
                return
            await self.app(scope, receive_with_disconnect_event, send)
            return
        await self.app(scope, receive, send)


app.add_middleware(TrustedNetworkMiddleware)


@app.get("/healthz")
async def health():
    return {"status": "ok", "pid": os.getpid(), "problems": sorted(getattr(broker, "background_failures", {}))}


@app.get("/v1/status")
async def status():
    data = await broker.status()
    name = broker.primary_model_name()
    model = next((item for item in data["models"] if item["name"] == name), {})
    spec = broker.container_spec(name) if name else {}
    sampled_model, sampled_at, tps, agent_rates = getattr(broker, "widget_sample", (None, 0, None, None))
    interval = float(CONFIG.get("metrics_interval_seconds", 5))
    age = time.time() - sampled_at
    same_model = sampled_model == name
    agent_tps = None
    if same_model and age <= 2 * interval and agent_rates is not None:
        agent_tps = 0
        for agent in data["agents"]:
            if agent["owner"] != "Codex cloud":
                agent["current_tps"] = agent_rates.get(agent["id"], 0)
                agent_tps += agent["current_tps"]
    data["display"] = {
        "model": name,
        "label": spec.get("display_name") or name,
        "slot_limit": spec.get("max_concurrency"),
        "loaded": bool(model.get("ready_replicas")),
        "generation_tps": tps if same_model and age <= 3 * interval else None,
        "agent_tps": agent_tps,
    }
    attempt = metrics_module.autonomous_attempt(globals().get("job_queue"))
    if attempt:
        data["display"]["engines"] = broker.pair_meter.display(attempt, time.monotonic(), 2 * interval)
    data.update({"code_version": SOURCE_VERSION, "config_path": str(CONFIG_PATH.resolve()), "pid": os.getpid(), "background_failures": getattr(broker, "background_failures", {})})
    return data


@app.post("/v1/config/reload")
async def config_reload():
    try:
        result = config_loader.reload_into(CONFIG, CONFIG_PATH)
        job_queue.reload_rules(CONFIG)
        if "agent_test_concurrency" in result["changed"]:
            broker.__dict__.pop("_test_slots", None)
    except config_loader.ConfigError as exc:
        raise HTTPException(422, {"code": "invalid_config", "problems": exc.problems, "message": "The running configuration was not changed"}) from exc
    apply_network_config(CONFIG)
    broker.forget_containers()
    getattr(broker, "kv_capacity_by_instance", {}).clear()
    getattr(broker, "kv_capacity_by_model", {}).clear()
    getattr(broker, "backend_snapshots", {}).clear()
    global HARDWARE, MCP_INSTRUCTIONS
    HARDWARE = await asyncio.to_thread(hardware_facts)
    MCP_INSTRUCTIONS = _mcp_instructions(HARDWARE, CONFIG.get("mcp_instructions_extra", ""))
    mcp._mcp_server.instructions = MCP_INSTRUCTIONS
    return result


@app.get("/v1/metrics")
async def metrics_summary(hours: float = 24):
    return {"latest": broker.metrics.latest(), "hours": hours, "summary": broker.metrics.summary(hours)}


@app.get("/v1/docs")
async def docs_view():
    data = current_guidance()
    return {"markdown": guidance.markdown(data, broker.growth_on()), "guidance": data}


@app.get("/v1/resources")
async def resources_view(requester: str | None = None):
    if requester is not None and requester not in ("now", "normal", "background", "llm"):
        raise HTTPException(422, {"code": "invalid_requester", "allowed": ["now", "normal", "background", "llm"]})
    return job_queue.resources(requester)


@app.get("/v1/machine")
async def machine_view():
    machine = await asyncio.to_thread(broker.probe_machine)
    models = {name: broker.model_requirement_problems(name, machine) for name in broker.configured_models()}
    return {"summary": inventory.summary_text(machine), "machine": machine, "managed_gpus": list(broker.gpu_indices), "models": {name: {"gpus": broker.model_gpus(name), "fits": not problems, "problems": problems} for name, problems in models.items()}}


@app.post("/v1/runtime-maintenance")
async def runtime_maintenance_acquire(spec: RuntimeMaintenanceRequest):
    return await broker.acquire_runtime_maintenance(spec.owner, spec.maintenance_id, spec.ttl_seconds)


@app.post("/v1/runtime-maintenance/{maintenance_id}/renew")
async def runtime_maintenance_renew(maintenance_id: str, spec: RuntimeMaintenanceRenewal):
    if not re.fullmatch(r"[0-9a-f]{32}", maintenance_id):
        raise HTTPException(422, {"code": "invalid_runtime_maintenance_id"})
    return await broker.renew_runtime_maintenance(maintenance_id, spec.ttl_seconds)


@app.delete("/v1/runtime-maintenance/{maintenance_id}")
async def runtime_maintenance_release(maintenance_id: str):
    if not re.fullmatch(r"[0-9a-f]{32}", maintenance_id):
        raise HTTPException(422, {"code": "invalid_runtime_maintenance_id"})
    return await broker.release_runtime_maintenance(maintenance_id)


@app.post("/v1/leases")
async def acquire(spec: LeaseRequest):
    try:
        return await broker.acquire(spec)
    except (DockerRuntimeError, OSError, TimeoutError) as exc:
        print(f"Lease acquisition runtime failure: {type(exc).__name__}: {str(exc)[:1000]}", file=sys.stderr, flush=True)
        broker.model_state = "idle"
        raise HTTPException(503, {"code": "runtime_unavailable", "reason": "docker_control_unavailable", "requested": {"operation": "agent_start"}, "available": {"runtime": "temporarily_unavailable"}, "limiting_factor": "docker_control", "retryable": True, "alternatives": [{"action": "retry_after_runtime_recovers"}]}) from exc


@app.post("/v1/lease-requests/{request_id}/cancel")
async def cancel_lease_request(request_id: str, spec: LeaseRequest):
    return await broker.cancel_lease_request(request_id, spec)


@app.post("/v1/leases/{lease_id}/renew")
async def renew(lease_id: str, spec: Renewal):
    return await broker.renew(lease_id, spec.ttl_seconds)


@app.delete("/v1/leases/{lease_id}")
async def release(lease_id: str):
    return await broker.release(lease_id)


@app.get("/v1/leases/{lease_id}/events")
async def lease_events(lease_id: str, after: int = 0):
    broker.lease(lease_id)
    return {"events": broker.events_since(lease_id, after)}


@app.exception_handler(StarletteHTTPException)
async def openai_error_handler(request, exc):
    if isinstance(exc.detail, dict) and isinstance(exc.detail.get("error"), dict):
        return JSONResponse(exc.detail, status_code=exc.status_code, headers=getattr(exc, "headers", None))
    return await http_exception_handler(request, exc)


@app.post("/v1/leases/{lease_id}/chat/completions")
async def chat_completions(lease_id: str, body: dict, request: Request):
    return await broker.proxy(lease_id, body, request)


def public_model_entry(name, window=None):
    info = broker.model_public_info(name)
    windows = broker.public_context_windows(name) if broker.ledger_on() else None
    if windows:
        info["context_length"] = int(window or windows["default"])
        info["max_model_len"] = info["context_length"]
        info["max_context_length"] = windows["largest"]
    return info


def requested_window(request, value=None):
    if not broker.ledger_on():
        return None
    if value is None:
        value = (getattr(request, "headers", None) or {}).get("x-context-window")
    if value in (None, ""):
        return None
    try:
        window = int(str(value).strip())
    except ValueError:
        raise HTTPException(422, {"code": "invalid_context_window", "message": "the context window is a whole number of tokens, for example /ctx/100000/v1 or X-Context-Window: 100000"}) from None
    if window < 2048:
        raise HTTPException(422, {"code": "invalid_context_window", "message": "the context window is at least 2048 tokens"})
    return window


@app.get("/v1/models")
async def local_models():
    return models_listing(None)


def models_listing(window):
    names = broker.config.get("codex_model_names", [])
    entries = [{"id": alias, "object": "model", "created": 0, "owned_by": "local-broker", "resolves_to": target, **public_model_entry(target, window)} for alias, target in (broker.config.get("model_aliases") or {}).items() if target in names]
    entries += [{"id": name, "object": "model", "created": 0, "owned_by": "local-broker", **public_model_entry(name, window)} for name in names]
    return {"object": "list", "data": entries}


@app.get("/ctx/{tokens}/v1/models")
async def window_models(tokens: str):
    return models_listing(requested_window(None, tokens))


@app.post("/ctx/{tokens}/v1/chat/completions")
async def window_chat_completions(tokens: str, body: dict, request: Request):
    return await chat_completions_with_window(body, request, requested_window(request, tokens))


SESSION_HEADERS = ("x-session-affinity", "x-session-id", "x-conversation-id", "x-opencode-session")
SESSION_BODY_KEYS = ("session_id", "conversation_id", "prompt_cache_key", "user")


def session_key(request, body):
    headers = getattr(request, "headers", None) or {}
    for name in SESSION_HEADERS:
        value = headers.get(name)
        if value:
            return "session:" + str(value)[:128]
    for name in SESSION_BODY_KEYS:
        value = body.get(name)
        if isinstance(value, str) and value:
            return "session:" + value[:128]
    messages = [m for m in body.get("messages") or [] if isinstance(m, dict)]
    first_system = next((m.get("content") for m in messages if m.get("role") in ("system", "developer")), None)
    first_user = next((m.get("content") for m in messages if m.get("role") == "user"), None)
    digest = hashlib.sha1()
    for part in (first_system, first_user):
        digest.update(hashlib.sha1(json.dumps(part, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8", "replace")).digest())
    digest = digest.hexdigest()
    return "session:" + digest[:24]


@app.post("/v1/chat/completions")
async def local_chat_completions(body: dict, request: Request):
    return await chat_completions_with_window(body, request, requested_window(request))


async def chat_completions_with_window(body, request, window):
    model_name = broker.canonical_model(body.get("model"))
    if isinstance(model_name, str):
        body["model"] = model_name
        broker.require_supported_input(model_name, body)
    effort = body.get("reasoning_level", body.get("reasoning_effort"))
    if effort == "none":
        effort = "off"
    body["reasoning_level"] = normalize_reasoning_level(effort, (((broker.config.get("container_runtime") or {}).get("models") or {}).get(model_name) or {}).get("default_reasoning_level", broker.config.get("default_reasoning_level", "medium")))
    owner = "OpenCode owner" if request is not None and request.headers.get("x-broker-seat", "").lower() == "owner" else "OpenAI-compatible client"
    lease_request = LeaseRequest(owner=owner, kind="agent", model_name=model_name, context_mode="remaining", ttl_seconds=1800)
    seat = session_key(request, body)
    abandoned = getattr(getattr(request, "state", None), "codex_client_disconnect_event", None) or asyncio.Event()
    if not body.get("stream"):
        watcher = asyncio.ensure_future(broker.wait_for_client_disconnect(request)) if hasattr(request, "receive") else None
        try:
            lease = await broker.acquire_waiting(lease_request, abandoned=abandoned)
        finally:
            if watcher is not None:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
        return await run_with_lease(lease["lease_id"], body, request, seat, window)
    task = asyncio.ensure_future(broker.acquire_waiting(lease_request, abandoned=abandoned))
    await asyncio.wait({task}, timeout=2.0)
    if task.done():
        lease = task.result()
        return await run_with_lease(lease["lease_id"], body, request, seat, window)

    def sse(payload):
        return ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")

    def progress(text):
        return (": " + text.strip().replace("\n", " ") + "\n\n").encode("utf-8")

    def error_frame(exc):
        detail = exc.detail
        if isinstance(detail, dict) and isinstance(detail.get("error"), dict):
            return sse({"error": detail["error"]})
        message = detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False)
        code = detail.get("code") or detail.get("reason") if isinstance(detail, dict) else None
        return sse({"error": {"message": message, "type": "server_error" if exc.status_code >= 500 else "invalid_request_error", "code": str(code or exc.status_code)}})

    async def loading_stream():
        started = time.monotonic()
        lease_id = None
        try:
            yield progress(f"[broker] Loading model {model_name} onto the GPUs. A cold start can take up to 5 minutes; the request is not lost.\n")
            while not task.done():
                await asyncio.wait({task}, timeout=10)
                if not task.done():
                    elapsed = int(time.monotonic() - started)
                    yield progress(f"[broker] loading… {elapsed // 60}:{elapsed % 60:02d}, state: {broker.model_state}\n")
            try:
                lease_id = task.result()["lease_id"]
                elapsed = int(time.monotonic() - started)
                yield progress(f"[broker] model ready after {elapsed // 60}:{elapsed % 60:02d}, generating the answer.")
                response = await broker.proxy(lease_id, body, request, seat_key=seat, seat_window=window)
            except HTTPException as exc:
                yield error_frame(exc)
                yield b"data: [DONE]\n\n"
                return
            if isinstance(response, StreamingResponse):
                async for chunk in response.body_iterator:
                    yield chunk
            else:
                raw = bytes(response.body)
                try:
                    payload = json.loads(raw)
                except ValueError:
                    payload = None
                if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
                    yield sse({"error": payload["error"]})
                else:
                    yield sse({"error": {"message": raw.decode("utf-8", "replace")[:1000], "type": "server_error" if response.status_code >= 500 else "invalid_request_error", "code": str(response.status_code)}})
                yield b"data: [DONE]\n\n"
        finally:
            if lease_id is not None:
                await asyncio.shield(broker.release(lease_id))
            elif task.done():
                if not task.cancelled() and task.exception() is None:
                    await asyncio.shield(broker.release(task.result()["lease_id"]))
            else:
                abandoned.set()
                task.add_done_callback(lambda finished: finished.cancelled() or finished.exception() or asyncio.ensure_future(broker.release(finished.result()["lease_id"])))

    return StreamingResponse(loading_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def run_with_lease(lease_id, body, request, seat_key=None, seat_window=None):
    try:
        response = await broker.proxy(lease_id, body, request, seat_key=seat_key, seat_window=seat_window)
        if isinstance(response, StreamingResponse):
            upstream_iterator = response.body_iterator

            async def stream():
                try:
                    async for chunk in upstream_iterator:
                        yield chunk
                finally:
                    await asyncio.shield(broker.release(lease_id))

            response.body_iterator = stream()
            return response
        await broker.release(lease_id)
        return response
    except BaseException:
        await asyncio.shield(broker.release(lease_id))
        raise


@app.post("/v1/batches")
async def batch_submit(body: dict):
    items = body.get("items")
    if not isinstance(items, list):
        raise HTTPException(422, {"code": "invalid_batch_items"})
    return await batch_manager.submit("HTTP", items, body.get("idempotency_key"))


@app.get("/v1/batches/{batch_id}")
async def batch_get(batch_id: str):
    return batch_manager.snapshot(batch_id)


@app.post("/v1/batches/{batch_id}/retry")
async def batch_retry(batch_id: str, body: dict):
    item_ids = body.get("item_ids")
    if item_ids is not None and (not isinstance(item_ids, list) or any(not isinstance(item_id, str) for item_id in item_ids)):
        raise HTTPException(422, {"code": "invalid_batch_item_ids"})
    return await batch_manager.retry_failed(batch_id, item_ids)


@app.post("/v1/queue/jobs")
async def queue_submit(body: dict):
    return await job_queue.submit(body)


@app.get("/v1/queue")
async def queue_summary():
    return await job_queue.summary()


@app.get("/v1/queue/jobs")
async def queue_list(state: str = "active", limit: int = 50, project: str | None = None, session_id: str | None = None):
    return job_queue.list_jobs(state, max(1, min(limit, 500)), project, session_id)


@app.get("/v1/queue/jobs/{job_id}")
async def queue_job(job_id: str, wait_seconds: int = 0, log_lines: int = 0):
    if wait_seconds:
        return await job_queue.wait(job_id, wait_seconds)
    return job_queue.public(job_queue.require(job_id), log_lines=max(0, min(log_lines, 2000)))


@app.post("/v1/queue/jobs/{job_id}")
async def queue_change(job_id: str, body: dict):
    return await job_queue.change(job_id, body)


@app.post("/v1/queue/jobs/{job_id}/cancel")
async def queue_cancel(job_id: str):
    return await job_queue.cancel(job_id)


@app.post("/v1/queue/holds/release")
async def queue_release_hold(body: dict):
    session_id = body.get("session_id")
    if not session_id:
        raise HTTPException(422, {"code": "session_id_required"})
    return await job_queue.release_session_hold(session_id)


@app.get("/v1/queue/policy")
async def queue_policy():
    return job_queue.policy_view()


@app.patch("/v1/queue/policy")
async def queue_policy_patch(body: dict):
    return job_queue.change_policy(body)


@app.get("/v1/queue/events")
async def queue_events(after: int = 0, job_id: str | None = None):
    return job_queue.events_since(after, job_id)


@app.get("/v1/events")
async def events(after_cursor: int = 0, wait_seconds: int = 20):
    return await broker.wait_events(after_cursor, wait_seconds)


@app.get("/v1/agent-jobs/{job_id}")
async def agent_job(job_id: str, wait_seconds: int = 0, full_result: bool = False):
    return await broker.poll_agent(job_id, wait_seconds, full_result)


class AgentStartRequest(BaseModel):
    task: str = Field(min_length=1, max_length=30000)
    workspace: str
    context_length: int | None = None
    files: list[str] | None = None
    test_command: str | None = None
    idempotency_key: str | None = None
    reasoning_level: str | None = None
    context_mode: str | None = None
    temperature: float | None = None
    model: str | None = None
    owner: str = Field(default="Codex", min_length=1, max_length=100)
    base_ref: str | None = Field(default=None, min_length=1, max_length=200)


@app.post("/v1/agent-jobs")
async def agent_job_start(spec: AgentStartRequest):
    if not spec.task.strip():
        raise HTTPException(422, "task must contain 1 to 30000 characters")
    return await broker.start_agent(spec.owner, spec.task, spec.workspace, spec.context_length, spec.files, spec.test_command, spec.idempotency_key, spec.reasoning_level, spec.context_mode, temperature=spec.temperature, model=spec.model, base_ref=spec.base_ref)


@app.post("/v1/agent-jobs/{job_id}/cancel")
async def agent_job_cancel(job_id: str):
    return await broker.cancel_agent(job_id)


@app.post("/v1/model/unload")
async def model_unload(body: dict):
    wait_seconds = int(body.get("wait_seconds", 300))
    if wait_seconds < 0 or wait_seconds > 3600:
        raise HTTPException(422, "wait_seconds must be between 0 and 3600")
    return await broker.unload_model(bool(body.get("force", False)), wait_seconds)


@app.post("/v1/photo-gpu-reservations")
@app.post("/v1/gpu-reservations")
async def photo_gpu_reservation(spec: PhotoReservationRequest, request: Request):
    reservation = None
    try:
        if await request.is_disconnected():
            raise HTTPException(499, {"code": "photo_gpu_request_disconnected"})
        reservation = await broker.reserve_photo_gpu(spec.owner, spec.ttl_seconds, spec.reservation_id,
                                                     spec.min_available_ram_gb, spec.ram_wait_seconds, gpus=spec.gpus,
                                                     vram_mb=spec.vram_mb, shareable=spec.shareable, reservation_class=spec.reservation_class)
        if await request.is_disconnected():
            raise HTTPException(499, {"code": "photo_gpu_request_disconnected"})
        broker.event(None, "GPU_RESERVATION", reservation_id=reservation["reservation_id"], owner=spec.owner, state="active", gpus=reservation.get("gpus"))
        return reservation
    except BaseException:
        if reservation is not None:
            await asyncio.shield(broker.release_photo_gpu(reservation["reservation_id"], failed=True))
        raise


def parse_gpu_query(value):
    if value is None:
        return None
    try:
        return [int(item) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise HTTPException(422, {"code": "invalid_gpus", "requested": {"gpus": value}}) from exc


@app.get("/v1/photo-gpu-reservations/current")
@app.get("/v1/gpu-reservations/current")
async def photo_gpu_reservation_current(gpus: str | None = None):
    return broker.current_gpu_reservations(parse_gpu_query(gpus))


@app.post("/v1/photo-gpu-reservations/{reservation_id}/renew")
@app.post("/v1/gpu-reservations/{reservation_id}/renew")
async def photo_gpu_reservation_renew(reservation_id: str, spec: Renewal):
    return await broker.renew_photo_gpu(reservation_id, spec.ttl_seconds)


@app.post("/v1/photo-gpu-reservations/{reservation_id}/release")
@app.post("/v1/gpu-reservations/{reservation_id}/release")
async def photo_gpu_reservation_partial_release(reservation_id: str, spec: PhotoReservationPartialRelease | None = None):
    spec = spec or PhotoReservationPartialRelease()
    result = await broker.release_photo_gpu_cards(reservation_id, spec.gpus, spec.owner)
    broker.event(None, "GPU_RESERVATION", reservation_id=reservation_id, state="released", gpus=spec.gpus)
    return result


@app.delete("/v1/photo-gpu-reservations/{reservation_id}")
@app.delete("/v1/gpu-reservations/{reservation_id}")
async def photo_gpu_reservation_release(reservation_id: str, spec: PhotoReservationReleaseRequest | None = None):
    result = await broker.release_photo_gpu(reservation_id, owner=spec.owner if spec is not None else None)
    broker.event(None, "GPU_RESERVATION", reservation_id=reservation_id, state="released")
    return result


@app.api_route("/v1/leases/{lease_id}/comfyui/{path:path}", methods=["GET", "POST", "DELETE"], include_in_schema=False)
async def unsupported_video_proxy(lease_id: str, path: str):
    raise HTTPException(501, {"code": "unsupported_operation", "operation": "video", "message": "This broker serves coding agents only."})


@app.api_route("/v1/video-queue/{owner}", methods=["GET", "POST", "DELETE"], include_in_schema=False)
async def unsupported_video_queue(owner: str):
    raise HTTPException(501, {"code": "unsupported_operation", "operation": "video_queue", "message": "This broker serves coding agents only."})


@app.get("/v1/agents/{lease_id}/models")
async def agent_models(lease_id: str):
    row = broker.lease(lease_id)
    if row["kind"] != "agent" or row["state"] != "active":
        raise HTTPException(409, "GPU lease is not active for inference")
    return {"object": "list", "data": [{"id": row["model_name"], "object": "model", "created": 0, "owned_by": "local-broker"}]}


@app.post("/v1/agents/{lease_id}/responses")
async def agent_responses(lease_id: str, body: dict, request: Request):
    return await broker.proxy(lease_id, body, request, "responses")


if __name__ == "__main__":
    uvicorn.run(app, host=CONFIG.get("host", "127.0.0.1"), port=int(CONFIG.get("port", 8096)), access_log=False, log_level="error", timeout_graceful_shutdown=30)
