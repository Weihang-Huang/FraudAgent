"""Durable caches and process locks used by the experiment runner.

The cache layer is deliberately small and boring: every artifact is either a
JSON file written atomically, or an append-only JSONL journal with a repaired
tail.  Nothing here knows about fraud, datasets or prompts, which makes it easy
to test independently of the pipeline.
"""
import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from typing import Any, Optional

from filelock import FileLock, Timeout


CACHE_FORMAT = 1

# One request at a time, across all threads and all experiment processes.
_PROCESS_THREAD_LOCK = threading.Lock()


def request_lock_path():
    override = os.environ.get("FRAUDAGENT_LLM_LOCK")
    if override:
        return os.path.abspath(override)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    return os.path.join(root, "cache", "llm_request.lock")


def _ensure_parent(path):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def file_sha256(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def object_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def atomic_write_json(path: str, obj: Any) -> None:
    _ensure_parent(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: str, text: str) -> None:
    _ensure_parent(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _repair_tail(path: str) -> None:
    """Drop a torn final line left by a hard kill (no trailing newline)."""
    if not os.path.exists(path):
        return
    with open(path, "rb+") as fh:
        data = fh.read()
        if not data:
            return
        if not data.endswith(b"\n"):
            cut = data.rfind(b"\n")
            fh.seek(0)
            fh.truncate(cut + 1 if cut >= 0 else 0)
            fh.flush()
            os.fsync(fh.fileno())


def load_jsonl(path: str):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


class JsonlCache:
    """Append-only key/value cache with fsync and torn-tail repair."""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        _ensure_parent(path)
        _repair_tail(path)
        self._records = {}
        for rec in load_jsonl(path):
            key = rec.get("key")
            if key is not None and key not in self._records:
                self._records[key] = rec
        self._fh = open(path, "a", encoding="utf-8")

    def __contains__(self, key):
        return key in self._records

    def __len__(self):
        return len(self._records)

    def get(self, key):
        return self._records.get(key)

    def reload(self):
        """Merge records written by another process since the last read."""
        with self._lock:
            for rec in load_jsonl(self.path):
                key = rec.get("key")
                if key is not None and key not in self._records:
                    self._records[key] = rec

    def put(self, key: str, value: dict) -> None:
        rec = {"key": key, **value}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._records[key] = rec

    def close(self):
        with self._lock:
            self._fh.close()


class CachedBackend:
    """Wrap an LLM backend and replay identical requests from disk.

    The cache key is the exact request: provider/model, temperature, token cap,
    seed, system prompt and every message in the conversation.  A hit is
    therefore safe even if the process died in the middle of a case: the agent
    can be re-run from the beginning and every prior turn is replayed without a
    network call.
    """

    def __init__(self, backend, path: str, serialise: bool = True,
                 max_concurrency: Optional[int] = None):
        self.backend = backend
        self.path = path
        self.cache = JsonlCache(path)
        self.hits = 0
        self.misses = 0
        self._stats_lock = threading.Lock()
        # max_concurrency > 1: allow parallel provider requests bounded by a
        # semaphore (single process).  Otherwise keep the strict global lock.
        self._sem = threading.Semaphore(max_concurrency) if max_concurrency else None
        self.serialise = (serialise and self._sem is None
                          and not os.environ.get("FRAUDAGENT_DISABLE_LLM_LOCK"))
        lock_path = request_lock_path()
        _ensure_parent(lock_path)
        self._request_lock = FileLock(lock_path) if self.serialise else None

    @property
    def name(self):
        return getattr(self.backend, "name", self.backend.__class__.__name__)

    @property
    def max_tokens(self):
        return getattr(self.backend, "max_tokens", None)

    @property
    def temperature(self):
        return getattr(self.backend, "temperature", None)

    def _key(self, system: str, messages: list) -> str:
        payload = {
            "cache_format": CACHE_FORMAT,
            "backend": self.name,
            "system": system,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": getattr(self.backend, "seed", None),
        }
        return object_sha256(payload)

    def chat(self, system: str, messages: list):
        from .llm import Reply

        key = self._key(system, messages)

        # Fast path: this process may already have the response in memory.
        rec = self.cache.get(key)
        if rec is not None:
            with self._stats_lock:
                self.hits += 1
            return Reply(rec.get("text", ""), int(rec.get("tokens_in", 0)),
                         int(rec.get("tokens_out", 0)))

        if not self.serialise and self._sem is None:
            reply = self.backend.chat(system, messages)
            with self._stats_lock:
                self.misses += 1
            self.cache.put(key, {
                "backend": self.name,
                "model": getattr(self.backend, "model", None),
                "text": reply.text,
                "tokens_in": int(getattr(reply, "tokens_in", 0)),
                "tokens_out": int(getattr(reply, "tokens_out", 0)),
                "billed": True,
                "ts": datetime.now(timezone.utc).isoformat(),
            })
            return reply

        if self._sem is not None:
            # bounded parallelism: several provider requests in flight, cache
            # writes remain serialised by JsonlCache's own lock.
            with self._sem:
                rec = self.cache.get(key)
                if rec is not None:
                    with self._stats_lock:
                        self.hits += 1
                    return Reply(rec.get("text", ""), int(rec.get("tokens_in", 0)),
                                 int(rec.get("tokens_out", 0)))
                reply = self.backend.chat(system, messages)
                with self._stats_lock:
                    self.misses += 1
                self.cache.put(key, {
                    "backend": self.name,
                    "model": getattr(self.backend, "model", None),
                    "text": reply.text,
                    "tokens_in": int(getattr(reply, "tokens_in", 0)),
                    "tokens_out": int(getattr(reply, "tokens_out", 0)),
                    "billed": True,
                    "ts": datetime.now(timezone.utc).isoformat(),
                })
                return reply

        # Strict one-request-at-a-time across threads and processes.  Re-check
        # after acquiring the lock: another worker/process may have just
        # written the same request while we were waiting.
        with _PROCESS_THREAD_LOCK:
            with self._request_lock:
                self.cache.reload()
                rec = self.cache.get(key)
                if rec is not None:
                    with self._stats_lock:
                        self.hits += 1
                    return Reply(rec.get("text", ""), int(rec.get("tokens_in", 0)),
                                 int(rec.get("tokens_out", 0)))

                reply = self.backend.chat(system, messages)
                with self._stats_lock:
                    self.misses += 1
                self.cache.put(key, {
                    "backend": self.name,
                    "model": getattr(self.backend, "model", None),
                    "text": reply.text,
                    "tokens_in": int(getattr(reply, "tokens_in", 0)),
                    "tokens_out": int(getattr(reply, "tokens_out", 0)),
                    "billed": True,
                    "ts": datetime.now(timezone.utc).isoformat(),
                })
                return reply

    def stats(self):
        with self._stats_lock:
            return {"llm_cache_hits": self.hits, "llm_cache_misses": self.misses,
                    "api_calls_billed": self.misses, "api_calls_replayed": self.hits}

    def close(self):
        self.cache.close()


class RunLock:
    """A single-writer lock for one --out directory."""

    def __init__(self, path: str, timeout: float = 0.0):
        self.path = path
        self.timeout = timeout
        self._lock: Optional[FileLock] = None

    def __enter__(self):
        _ensure_parent(self.path)
        self._lock = FileLock(self.path, timeout=self.timeout)
        try:
            self._lock.acquire()
        except Timeout as exc:
            raise RuntimeError(
                f"another run is already using this output directory: {self.path}"
            ) from exc
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._lock is not None:
            self._lock.release()
            self._lock = None
        return False
