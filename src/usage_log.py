import datetime
import gzip
import hashlib
import os
import shutil
import json
import logging
import queue
import re
import threading
import time
from pathlib import Path

log = logging.getLogger("usage_log")

KINDS = ("requests", "seats", "engine")
KEEP_DAYS = 30
TOTAL_CAP_BYTES = 200 * 1024 * 1024
MAINTENANCE_SECONDS = 3600
FILE_NAME = re.compile(r"^(requests|seats|engine)-(\d{4}-\d{2}-\d{2})\.jsonl(\.gz)?$")
SNAPSHOT_KEY = re.compile(r"lookup|evict|archive|mem_avail|pool|slots_|draft|cache_src|conversations|prompt_tokens|cached_tokens|prefill_tokens|gen_tokens|requests|tok_s|pauses|backfills", re.I)
SNAPSHOT_MAX_KEYS = 120
FINISH_REASONS = ("stop", "tool_calls", "length")
FINISH = re.compile(rb'"finish_reason"\s*:\s*"([A-Za-z_]+)"')
ERROR_CODE = re.compile(r"[A-Za-z0-9_.\-]{1,128}")


def session_hash(key):
    return hashlib.sha1(str(key).encode("utf-8", "replace")).hexdigest()[:12]


def day_of(ts):
    return time.strftime("%Y-%m-%d", time.localtime(ts))


class UsageLog:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.queue = queue.SimpleQueue()
        self.thread = None
        self.lock = threading.Lock()
        self.failed = False
        self.written = 0
        self.keep_days = KEEP_DAYS
        self.cap_bytes = TOTAL_CAP_BYTES
        self.last_maintenance = 0.0

    def emit(self, kind, record):
        if self.thread is None:
            with self.lock:
                if self.thread is None:
                    self.thread = threading.Thread(target=self.run, name="usage-log", daemon=True)
                    self.thread.start()
        self.queue.put((kind, record))

    def run(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            try:
                self.write(*item)
            except Exception as exc:
                if not self.failed:
                    self.failed = True
                    log.error("usage log write failed (further failures are not logged): %s", exc)
            finally:
                self.written += 1

    def maintain(self, now=None):
        now = time.time() if now is None else now
        today = day_of(now)
        oldest = day_of(now - self.keep_days * 86400)
        files = []
        for path in self.directory.iterdir():
            match = FILE_NAME.match(path.name)
            if not match:
                continue
            day = match.group(2)
            if day < oldest:
                path.unlink(missing_ok=True)
                continue
            if day < today and not match.group(3):
                target = path.with_name(path.name + ".gz")
                temporary = Path(str(target) + ".tmp")
                if target.exists():
                    shutil.copyfile(target, temporary)
                else:
                    temporary.unlink(missing_ok=True)
                with open(path, "rb") as source, gzip.open(temporary, "ab") as sink:
                    shutil.copyfileobj(source, sink)
                os.replace(temporary, target)
                path.unlink()
                path = target
            files.append((day, path))
        files = sorted(set(files))
        total = sum(path.stat().st_size for _, path in files)
        for day, path in files:
            if total <= self.cap_bytes or day >= today:
                break
            total -= path.stat().st_size
            path.unlink(missing_ok=True)

    def write(self, kind, record):
        self.directory.mkdir(parents=True, exist_ok=True)
        if time.monotonic() - self.last_maintenance >= MAINTENANCE_SECONDS:
            self.last_maintenance = time.monotonic()
            try:
                self.maintain()
            except Exception as exc:
                log.warning("usage log maintenance failed: %s", exc)
        path = self.directory / f"{kind}-{day_of(record.get('ts') or time.time())}.jsonl"
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line)

    def flush(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while self.thread is not None and not self.queue.empty() and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.02)


GENERATED_TEXT = re.compile(rb'"(?:content|reasoning_content|reasoning|text|arguments|delta)"\s*:\s*"((?:[^"\\]|\\.)*)"')
RESPONSES_EVENT = re.compile(rb'"type"\s*:\s*"response\.')
RESPONSES_DELTA = re.compile(rb'"type"\s*:\s*"response\.[a-z_.]+\.delta"')


def generated_bytes(payload):
    if RESPONSES_EVENT.search(payload) and not RESPONSES_DELTA.search(payload):
        return 0
    total = 0
    for text in GENERATED_TEXT.findall(payload):
        if b"\\" in text:
            try:
                text = json.loads(b'"' + text + b'"').encode("utf-8", "replace")
            except ValueError:
                pass
        total += len(text)
    return total


class ResponseScanner:
    def __init__(self):
        self.generated_bytes = 0
        self.prompt_tokens = None
        self.cached_tokens = None
        self.completion_tokens = None
        self.reasoning_tokens = None
        self.finish_reason = None
        self.error_code = None
        self.first_chunk = None
        self.mode = None
        self.pending = b""
        self.body = bytearray()

    def feed(self, chunk, now=None):
        if not chunk:
            return
        if self.first_chunk is None:
            self.first_chunk = time.monotonic() if now is None else now
        if self.mode is None:
            stripped = chunk.lstrip()
            if not stripped:
                return
            self.mode = "json" if stripped[:1] == b"{" else "sse"
        if self.mode == "json":
            if len(self.body) < 4 * 1024 * 1024:
                self.body += chunk
            return
        self.pending += chunk
        *lines, self.pending = self.pending.split(b"\n")
        if len(self.pending) > 1024 * 1024:
            self.pending = b""
        for line in lines:
            self.line(line)

    def line(self, line):
        if not line.startswith(b"data:"):
            return
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            return
        if b'"error"' in payload and self.error_code is None:
            try:
                code = error_code_of(json.loads(payload))
            except ValueError:
                code = None
            if code is not None:
                self.error_code = code
        self.generated_bytes += generated_bytes(payload)
        match = FINISH.search(payload)
        if match:
            self.finish_reason = match.group(1).decode()
        if b'"usage"' in payload and b'"usage":null' not in payload.replace(b" ", b""):
            with_usage = None
            try:
                with_usage = json.loads(payload)
            except ValueError:
                return
            self.usage(with_usage)

    def usage(self, obj):
        if not isinstance(obj, dict):
            return
        usage = obj.get("usage")
        if not isinstance(usage, dict) and isinstance(obj.get("response"), dict):
            usage = obj["response"].get("usage")
        if not isinstance(usage, dict):
            return
        self.prompt_tokens = first_number(usage.get("prompt_tokens"), usage.get("input_tokens"), self.prompt_tokens)
        self.completion_tokens = first_number(usage.get("completion_tokens"), usage.get("output_tokens"), self.completion_tokens)
        prompt_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
        if isinstance(prompt_details, dict):
            self.cached_tokens = first_number(prompt_details.get("cached_tokens"), self.cached_tokens)
        if isinstance(completion_details, dict):
            self.reasoning_tokens = first_number(completion_details.get("reasoning_tokens"), self.reasoning_tokens)

    def close(self):
        if self.mode == "json" and self.body:
            try:
                obj = json.loads(bytes(self.body))
            except ValueError:
                return
            self.usage(obj)
            choices = obj.get("choices") if isinstance(obj, dict) else None
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                self.finish_reason = choices[0].get("finish_reason") or self.finish_reason
            code = error_code_of(obj)
            if code is not None:
                self.error_code = code
            elif isinstance(obj, dict) and obj.get("status") == "incomplete":
                self.finish_reason = "length"
        elif self.mode == "sse" and self.pending:
            self.line(self.pending)
            self.pending = b""


def error_code_value(value):
    if isinstance(value, str) and ERROR_CODE.fullmatch(value):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None


def error_code_of(obj):
    if not isinstance(obj, dict):
        return None
    if obj.get("type") == "error":
        code = error_code_value(obj.get("code"))
        if code is None:
            error = obj.get("error")
            if isinstance(error, dict):
                code = error_code_value(error.get("code"))
        return code or "error"
    error = obj.get("error")
    if not isinstance(error, dict):
        response = obj.get("response")
        error = response.get("error") if isinstance(response, dict) else None
    if isinstance(error, dict):
        return error_code_value(error.get("code")) or "error"
    return None


def first_number(*values):
    for value in values:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    return None


def build_request_record(ctx, scanner=None, end=None):
    end = time.monotonic() if end is None else end
    start = ctx["start"]
    sent = ctx.get("sent")
    total = max(0.0, end - start)
    prompt = ctx.get("prompt_tokens")
    cached = completion = reasoning = None
    if scanner is not None:
        prompt = scanner.prompt_tokens if scanner.prompt_tokens is not None else prompt
        cached = scanner.cached_tokens
        completion = scanner.completion_tokens
        reasoning = scanner.reasoning_tokens
    first = scanner.first_chunk if scanner is not None else None
    streamed = bool(ctx.get("stream"))
    ttft = round(first - sent, 3) if streamed and first is not None and sent is not None else None
    decode_tps = None
    if completion and sent is not None:
        began = first if streamed and first is not None else sent
        span = end - began
        if span > 0.05:
            decode_tps = round(completion / span, 2)
    status = ctx.get("status")
    error_code = ctx.get("error_code") or (scanner.error_code if scanner is not None else None)
    finish = ctx.get("finish_override")
    if finish is None:
        finish = scanner.finish_reason if scanner is not None else None
        if error_code or (status is not None and status >= 400):
            finish = "error"
        elif finish not in FINISH_REASONS:
            finish = finish or "unknown"
    return {
        "ts": round(time.time(), 3),
        "model": ctx.get("model"),
        "client": ctx.get("client"),
        "session": ctx.get("session"),
        "lease_id": ctx.get("lease_id"),
        "api": ctx.get("api"),
        "stream": streamed,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "max_tokens_requested": ctx.get("max_requested"),
        "max_tokens_granted": ctx.get("max_granted"),
        "window": ctx.get("window"),
        "queue_wait_s": round(ctx.get("queue_wait", 0.0), 3),
        "engine_503_retries": ctx.get("retries", 0),
        "ttft_s": ttft,
        "total_s": round(total, 3),
        "decode_tps": decode_tps,
        "finish_reason": finish,
        "status": status,
        "error_code": error_code,
    }


def seat_record(event, key, model, held_s=None, queue_len=0, seats=0, idle_s=None):
    record = {"ts": round(time.time(), 3), "event": event, "session": session_hash(key), "model": model, "queue_len": queue_len, "seats_in_use": seats}
    if held_s is not None:
        record["held_s"] = round(held_s, 1)
    if idle_s is not None:
        record["idle_s"] = round(idle_s, 1)
    return record


def flatten_numbers(value, prefix="", depth=0, out=None):
    out = {} if out is None else out
    if depth > 4:
        return out
    if isinstance(value, bool):
        return out
    if isinstance(value, (int, float)):
        out[prefix] = value
    elif isinstance(value, dict):
        for key, item in value.items():
            flatten_numbers(item, f"{prefix}.{key}" if prefix else str(key), depth + 1, out)
    elif isinstance(value, list) and prefix and len(value) > 0 and not all(isinstance(item, (int, float)) for item in value):
        out[prefix + ".count"] = len(value)
    return out


def engine_snapshot_record(model, stats=None, models_entry=None, now=None):
    record = {"ts": round(time.time() if now is None else now, 3), "model": model}
    if isinstance(models_entry, dict):
        pool = models_entry.get("kv_pool_tokens_now") or models_entry.get("kv_pool_tokens")
        if pool is not None:
            record["kv_pool_tokens"] = pool
    if isinstance(stats, dict):
        flat = flatten_numbers({key: value for key, value in stats.items() if key not in ("history", "recent", "jobs", "ended", "time")})
        picked = {key: round(value, 3) if isinstance(value, float) else value for key, value in flat.items() if SNAPSHOT_KEY.search(key)}
        for key in sorted(picked)[:SNAPSHOT_MAX_KEYS]:
            record.setdefault("stats", {})[key] = picked[key]
        returns = stats.get("returns")
        if isinstance(returns, dict):
            record["returns_kinds"] = len(returns)
            record["returns_samples"] = sum(int(item.get("n", 0)) for item in returns.values() if isinstance(item, dict))
        memory = stats.get("host_memory")
        if isinstance(memory, dict):
            available = next((value for key, value in flatten_numbers(memory).items() if "avail" in key.lower()), None)
            if available is not None:
                record["mem_available"] = available
    return record


def read_records(directory, kind, start, end):
    directory = Path(directory)
    day = start
    while day <= end:
        for suffix, opener in ((".jsonl", open), (".jsonl.gz", gzip.open)):
            path = directory / f"{kind}-{day.isoformat()}{suffix}"
            if path.exists():
                with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        try:
                            item = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(item, dict):
                            yield item
        day += datetime.timedelta(days=1)


def percentile(values, share):
    values = sorted(value for value in values if value is not None)
    if not values:
        return None
    index = (len(values) - 1) * share
    low = int(index)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (index - low)


def summarise(directory, start, end):
    requests = list(read_records(directory, "requests", start, end))
    seats = list(read_records(directory, "seats", start, end))
    engine = list(read_records(directory, "engine", start, end))
    total_prompt = sum(item.get("prompt_tokens") or 0 for item in requests)
    cached_known = [item for item in requests if item.get("cached_tokens") is not None]
    cached = sum(item["cached_tokens"] for item in cached_known)
    cached_base = sum(item.get("prompt_tokens") or 0 for item in cached_known)
    errors = {}
    finishes = {}
    for item in requests:
        finishes[item.get("finish_reason") or "unknown"] = finishes.get(item.get("finish_reason") or "unknown", 0) + 1
        if item.get("error_code") or (item.get("status") or 200) >= 400:
            code = str(item.get("error_code") or item.get("status"))
            errors[code] = errors.get(code, 0) + 1
    clients = {}
    for item in requests:
        clients[item.get("client") or "unknown"] = clients.get(item.get("client") or "unknown", 0) + 1
    held = [item["held_s"] for item in seats if item.get("event") in ("released", "reclaimed") and item.get("held_s") is not None]
    by_event = {}
    for item in seats:
        by_event[item.get("event")] = by_event.get(item.get("event"), 0) + 1
    column = lambda name: [item.get(name) for item in requests]
    return {
        "from": start.isoformat(),
        "to": end.isoformat(),
        "requests": len(requests),
        "clients": clients,
        "prompt_tokens": total_prompt,
        "completion_tokens": sum(item.get("completion_tokens") or 0 for item in requests),
        "cached_tokens": cached,
        "cache_hit_share": round(cached / cached_base, 4) if cached_base else None,
        "cache_reported_requests": len(cached_known),
        "queue_wait_s": {"p50": percentile(column("queue_wait_s"), 0.5), "p90": percentile(column("queue_wait_s"), 0.9)},
        "engine_503_retries": sum(item.get("engine_503_retries") or 0 for item in requests),
        "ttft_s": {"p50": percentile(column("ttft_s"), 0.5), "p90": percentile(column("ttft_s"), 0.9)},
        "decode_tps_p50": percentile(column("decode_tps"), 0.5),
        "finish_reasons": finishes,
        "errors": errors,
        "seat_events": by_event,
        "seat_hold_s": {"p50": percentile(held, 0.5), "p90": percentile(held, 0.9), "max": max(held) if held else None},
        "seat_reclaims": by_event.get("reclaimed", 0),
        "engine_snapshots": len(engine),
        "last_engine_snapshot": engine[-1] if engine else None,
    }


def format_summary(data):
    def number(value, digits=2):
        return "-" if value is None else f"{value:.{digits}f}"

    share = data["cache_hit_share"]
    lines = [
        f"period {data['from']} .. {data['to']}",
        f"requests {data['requests']}  clients {json.dumps(data['clients'], sort_keys=True)}",
        f"tokens in {data['prompt_tokens']}  out {data['completion_tokens']}  cached {data['cached_tokens']}  cache hit share {'-' if share is None else f'{share * 100:.1f}%'} ({data['cache_reported_requests']} requests reported it)",
        f"queue wait s  p50 {number(data['queue_wait_s']['p50'])}  p90 {number(data['queue_wait_s']['p90'])}",
        f"engine 503 retries {data['engine_503_retries']}",
        f"ttft s  p50 {number(data['ttft_s']['p50'])}  p90 {number(data['ttft_s']['p90'])}",
        f"decode tok/s p50 {number(data['decode_tps_p50'], 1)}",
        f"finish {json.dumps(data['finish_reasons'], sort_keys=True)}",
        f"errors by code {json.dumps(data['errors'], sort_keys=True)}",
        f"seat events {json.dumps(data['seat_events'], sort_keys=True)}  reclaims {data['seat_reclaims']}",
        f"seat hold s  p50 {number(data['seat_hold_s']['p50'], 1)}  p90 {number(data['seat_hold_s']['p90'], 1)}  max {number(data['seat_hold_s']['max'], 1)}",
        f"engine snapshots {data['engine_snapshots']}",
    ]
    return "\n".join(lines)
