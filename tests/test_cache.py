import json
import os

import pytest

from fraudagent.cache import (CachedBackend, JsonlCache, RunLock, atomic_write_json,
                              file_sha256, read_json)
from fraudagent.llm import Reply


class FakeBackend:
    name = "fake:model"
    model = "model"
    temperature = 0.0
    max_tokens = 100
    seed = 7

    def __init__(self):
        self.calls = 0

    def chat(self, system, messages):
        self.calls += 1
        return Reply(f"reply-{self.calls}", tokens_in=11, tokens_out=7)


def test_file_sha256_and_atomic_json(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("hello", encoding="utf-8")
    assert file_sha256(str(p)) == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    out = tmp_path / "nested" / "x.json"
    atomic_write_json(str(out), {"a": 1})
    assert read_json(str(out)) == {"a": 1}


def test_jsonl_cache_repairs_torn_tail(tmp_path):
    path = tmp_path / "cache.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"key": "a", "value": 1}) + "\n")
        fh.write('{"key": "torn"')
    cache = JsonlCache(str(path))
    cache.put("b", {"value": 2})
    cache.close()
    cache = JsonlCache(str(path))
    assert cache.get("a")["value"] == 1
    assert cache.get("b")["value"] == 2
    assert len(cache) == 2
    cache.close()


def test_cached_backend_replays_after_restart(tmp_path):
    path = str(tmp_path / "llm.jsonl")
    inner = FakeBackend()
    backend = CachedBackend(inner, path, serialise=False)
    first = backend.chat("sys", [{"role": "user", "content": "hello"}])
    second = backend.chat("sys", [{"role": "user", "content": "hello"}])
    assert inner.calls == 1
    assert first.text == second.text == "reply-1"
    assert second.tokens_in == 11 and second.tokens_out == 7
    assert backend.stats()["api_calls_billed"] == 1
    assert backend.stats()["api_calls_replayed"] == 1
    backend.close()

    inner2 = FakeBackend()
    backend2 = CachedBackend(inner2, path, serialise=False)
    third = backend2.chat("sys", [{"role": "user", "content": "hello"}])
    assert inner2.calls == 0
    assert third.text == "reply-1"
    backend2.close()


def test_cached_backend_key_includes_messages(tmp_path):
    inner = FakeBackend()
    backend = CachedBackend(inner, str(tmp_path / "llm.jsonl"), serialise=False)
    backend.chat("sys", [{"role": "user", "content": "a"}])
    backend.chat("sys", [{"role": "user", "content": "b"}])
    assert inner.calls == 2
    backend.close()


def test_cached_backend_serialises_concurrent_identical_requests(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("FRAUDAGENT_LLM_LOCK", str(tmp_path / "request.lock"))
    path = str(tmp_path / "llm.jsonl")
    inner = FakeBackend()
    backends = [CachedBackend(inner, path) for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        replies = list(ex.map(
            lambda b: b.chat("sys", [{"role": "user", "content": "same"}]),
            backends,
        ))
    assert inner.calls == 1
    assert [r.text for r in replies] == ["reply-1"] * 4
    for b in backends:
        b.close()


def test_run_lock_is_exclusive(tmp_path):
    path = str(tmp_path / "run.lock")
    with RunLock(path):
        with pytest.raises(RuntimeError):
            RunLock(path).__enter__()
    with RunLock(path):
        pass
