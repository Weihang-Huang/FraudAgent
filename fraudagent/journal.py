"""Durable, append-only journal of per-case predictions.

Every completed band case is written as one JSON line and flushed to disk
(fsync) before the worker moves on.  A crash, a killed process or a provider
quota stop therefore loses at most the cases that were still in flight.

The journal is the source of truth for resume: ``run_experiment`` reconstructs
completed predictions from it and never calls the model again for those cases.
"""
import json
import os
import threading


class Journal:
    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        self._keys = set()
        self._repair_tail()
        self._fh = open(path, "a", encoding="utf-8")
        self._load_keys()

    def _repair_tail(self):
        """Drop a torn final line left by a hard kill (no trailing newline)."""
        if not os.path.exists(self.path):
            return
        with open(self.path, "rb+") as fh:
            data = fh.read()
            if not data:
                return
            if not data.endswith(b"\n"):
                cut = data.rfind(b"\n")
                fh.seek(0)
                fh.truncate(cut + 1 if cut >= 0 else 0)
                fh.flush()
                os.fsync(fh.fileno())

    def _load_keys(self):
        for rec in load_records(self.path):
            key = rec.get("key")
            if key is not None:
                self._keys.add(key)

    def __contains__(self, key):
        return key in self._keys

    def __len__(self):
        return len(self._keys)

    def append(self, record):
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._keys.add(record["key"])

    def close(self):
        with self._lock:
            self._fh.close()


def load_records(path):
    """All complete records; malformed / torn lines are skipped."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event"):
                continue
            out.append(rec)
    return out


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
