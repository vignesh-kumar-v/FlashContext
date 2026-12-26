"""Unit tests for backend Wave 1 hardening fixes."""

from __future__ import annotations

import json
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
from fastapi.testclient import TestClient

from backend import celery_app as celery_mod
from backend import config, embeddings, llm, main, tasks


# ── config.py ────────────────────────────────────────────────────────

def test_validate_session_id_accepts_valid():
    assert config.validate_session_id("default") == "default"
    assert config.validate_session_id("abc_123-XYZ") == "abc_123-XYZ"
    assert config.validate_session_id("a" * 64) == "a" * 64


@pytest.mark.parametrize(
    "bad_id",
    ["", "a" * 65, "../etc", "foo bar", "a:b", "a/b", "a$b", None, 123],
)
def test_validate_session_id_rejects_invalid(bad_id):
    with pytest.raises(ValueError):
        config.validate_session_id(bad_id)  # type: ignore[arg-type]


def test_collection_name_validates_session_id():
    assert config.collection_name("s1") == f"{config.COLLECTION_PREFIX}_s1"
    with pytest.raises(ValueError):
        config.collection_name("bad/id")


def test_env_int_and_float_log_warning_on_invalid(monkeypatch, caplog):
    monkeypatch.setenv("TEST_BAD_INT", "nope")
    monkeypatch.setenv("TEST_BAD_FLOAT", "still-nope")
    with caplog.at_level(logging.WARNING, logger="backend.config"):
        assert config._env_int("TEST_BAD_INT", 42) == 42
        assert config._env_float("TEST_BAD_FLOAT", 1.5) == 1.5
    assert "TEST_BAD_INT" in caplog.text
    assert "TEST_BAD_FLOAT" in caplog.text


# ── celery_app.py ────────────────────────────────────────────────────

def test_celery_time_limits_and_worker_lost():
    conf = celery_mod.celery_app.conf
    assert conf.task_soft_time_limit == 600
    assert conf.task_time_limit == 660
    assert conf.task_reject_on_worker_lost is True


# ── HTTP validation & error handling (main.py) ───────────────────────

def test_query_request_validation():
    client = TestClient(main.app)

    r_ws = client.post("/query", json={"query": "   \t\n  ", "session_id": "s1"})
    assert r_ws.status_code == 422

    r_long = client.post("/query", json={"query": "x" * 4001, "session_id": "s1"})
    assert r_long.status_code == 422

    r_bad_sid = client.post("/query", json={"query": "hello", "session_id": "bad/id"})
    assert r_bad_sid.status_code == 422


def test_delete_session_invalid_and_storage_error(monkeypatch):
    client = TestClient(main.app)

    r_bad = client.delete("/sessions/bad!id")
    assert r_bad.status_code == 422

    def boom(_sid: str) -> bool:
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(main, "delete_session_collection", boom)
    r_err = client.delete("/sessions/s1")
    assert r_err.status_code == 503


def test_delete_sessions_bulk_caps_and_reports_failed(monkeypatch):
    client = TestClient(main.app)

    r_too_many = client.post(
        "/sessions/delete",
        json={"session_ids": [f"s{i}" for i in range(101)]},
    )
    assert r_too_many.status_code == 422

    r_bad_sid = client.post("/sessions/delete", json={"session_ids": ["ok", "bad:id"]})
    assert r_bad_sid.status_code == 422

    def fake_delete(sid: str) -> bool:
        if sid == "s1":
            return True
        if sid == "s2":
            return False
        raise RuntimeError("boom")

    monkeypatch.setattr(main, "delete_session_collection", fake_delete)
    r = client.post("/sessions/delete", json={"session_ids": ["s1", "s2", "s3"]})
    assert r.status_code == 200
    assert r.json() == {"deleted": ["s1"], "missing": ["s2"], "failed": ["s3"]}


# ── WebSocket (main.py) ──────────────────────────────────────────────

def test_ws_rejects_non_dict_payload():
    client = TestClient(main.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json(["not", "a", "dict"])
        msg = ws.receive_json()
        assert msg["status"] == "ERROR"


def test_ws_rejects_invalid_session_id():
    client = TestClient(main.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "query", "query": "hi", "session_id": "bad/session"})
        msg = ws.receive_json()
        assert msg["status"] == "ERROR"


def test_ws_query_subscribes_by_task_id(monkeypatch):
    subscribed: list[str] = []
    dispatched: dict = {}

    class FakePubSub:
        async def subscribe(self, channel: str):
            subscribed.append(channel)

        async def get_message(self, ignore_subscribe_messages=True, timeout=1.0):
            return {
                "type": "message",
                "data": json.dumps({"done": True, "answer": "ok", "sources": []}),
            }

        async def unsubscribe(self):
            pass

        async def aclose(self):
            pass

    class FakeRedis:
        def pubsub(self):
            return FakePubSub()

        async def aclose(self):
            pass

    def fake_apply_async(*, args, kwargs, task_id):
        dispatched["args"] = args
        dispatched["kwargs"] = kwargs
        dispatched["task_id"] = task_id
        return SimpleNamespace(id=task_id)

    monkeypatch.setattr(main.redis_lib, "from_url", lambda _url: FakeRedis())
    monkeypatch.setattr(main.run_rag_query, "apply_async", fake_apply_async)

    client = TestClient(main.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "query", "query": "attention", "session_id": "sess-1"})
        pending = ws.receive_json()
        done = ws.receive_json()

    assert pending["status"] == "PENDING"
    task_id = pending["task_id"]
    assert dispatched["task_id"] == task_id
    assert dispatched["kwargs"] == {"session_id": "sess-1"}
    assert subscribed == [f"stream:{task_id}"]
    assert done["status"] == "SUCCESS"
    assert done["result"]["answer"] == "ok"


def test_ws_stream_idle_timeout(monkeypatch):
    class NeverPubSub:
        async def subscribe(self, _channel: str):
            pass

        async def get_message(self, ignore_subscribe_messages=True, timeout=1.0):
            return None

        async def unsubscribe(self):
            pass

        async def aclose(self):
            pass

    class FakeRedis:
        def pubsub(self):
            return NeverPubSub()

        async def aclose(self):
            pass

    class FakeAsyncResult:
        def __init__(self, *_args, **_kwargs):
            self.state = "PENDING"
            self.info = None

    monkeypatch.setattr(main, "LLM_TIMEOUT", -30)  # idle_timeout == 0
    monkeypatch.setattr(main, "AsyncResult", FakeAsyncResult)
    monkeypatch.setattr(main.redis_lib, "from_url", lambda _url: FakeRedis())
    monkeypatch.setattr(
        main.run_rag_query,
        "apply_async",
        lambda *, args, kwargs, task_id: SimpleNamespace(id=task_id),
    )

    client = TestClient(main.app)
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "query", "query": "hang", "session_id": "sess-1"})
        pending = ws.receive_json()
        timeout_msg = ws.receive_json()

    assert pending["status"] == "PENDING"
    assert timeout_msg["status"] == "FAILURE"
    assert "timed out" in timeout_msg["result"]["error"].lower()


# ── tasks.py ─────────────────────────────────────────────────────────

def test_tasks_redis_client_reused(monkeypatch):
    pool_calls = 0

    def fake_pool_from_url(_url):
        nonlocal pool_calls
        pool_calls += 1
        return MagicMock()

    monkeypatch.setattr(tasks, "_redis_pool", None)
    monkeypatch.setattr(tasks, "_redis_client", None)
    monkeypatch.setattr(tasks.redis.ConnectionPool, "from_url", fake_pool_from_url)
    monkeypatch.setattr(tasks.redis, "Redis", lambda connection_pool: object())

    c1 = tasks._get_redis()
    c2 = tasks._get_redis()
    assert c1 is c2
    assert pool_calls == 1


def test_run_rag_query_publishes_to_task_id(monkeypatch):
    published: list[tuple[str, dict]] = []

    class FakeRedis:
        def publish(self, channel: str, payload: str):
            published.append((channel, json.loads(payload)))

    monkeypatch.setattr(tasks, "_get_redis", lambda: FakeRedis())
    monkeypatch.setattr(tasks.run_rag_query, "update_state", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        tasks,
        "search_qdrant",
        lambda _q, session_id="default": [{"reranker": "none", "text": "ctx"}],
    )
    monkeypatch.setattr(tasks, "format_sources", lambda _chunks: [])
    monkeypatch.setattr(tasks, "build_prompt", lambda _q, _c: "prompt")
    monkeypatch.setattr(tasks, "generate_response_stream", lambda _p: iter(["hi", "!"]))
    monkeypatch.setattr(tasks, "detect_topic_shift", lambda _c: False)

    tasks.run_rag_query.push_request(id="task-xyz")
    try:
        result = tasks.run_rag_query.run("hello", session_id="sess-9")
    finally:
        tasks.run_rag_query.pop_request()

    assert result["status"] == "completed"
    assert result["answer"] == "hi!"
    assert published
    assert all(ch == "stream:task-xyz" for ch, _ in published)


# ── llm.py ───────────────────────────────────────────────────────────

class _FakeStreamResp:
    def __init__(self, lines, iter_exc=None):
        self._lines = lines
        self._iter_exc = iter_exc
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.closed = True
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self):
        for line in self._lines:
            yield line
        if self._iter_exc is not None:
            raise self._iter_exc


def test_generate_stream_retries_and_uses_tuple_timeout(monkeypatch):
    calls: list[dict] = []
    resp = _FakeStreamResp(
        [b'{"response":"hi"}', b'{"done":true}']
    )

    def fake_post(_url, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise requests.ConnectionError("transient")
        return resp

    monkeypatch.setattr(llm.requests, "post", fake_post)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

    tokens = list(llm.generate_stream("p", timeout=30, retries=3))
    assert tokens == ["hi"]
    assert len(calls) == 2
    assert calls[0]["timeout"] == (10, 30)
    assert resp.closed is True


def test_generate_stream_raises_on_ndjson_error(monkeypatch):
    resp = _FakeStreamResp([b'{"error":"model not found"}'])
    monkeypatch.setattr(llm.requests, "post", lambda _u, **_kw: resp)

    with pytest.raises(llm.LLMError, match="model not found"):
        list(llm.generate_stream("p", retries=3))
    assert resp.closed is True


def test_generate_stream_wraps_iter_lines_error_without_retry(monkeypatch):
    calls = 0
    resp = _FakeStreamResp(
        [b'{"response":"part"}'],
        iter_exc=requests.ReadTimeout("stream stalled"),
    )

    def fake_post(_url, **_kw):
        nonlocal calls
        calls += 1
        return resp

    monkeypatch.setattr(llm.requests, "post", fake_post)

    gen = llm.generate_stream("p", retries=3)
    assert next(gen) == "part"
    with pytest.raises(llm.LLMError, match="stream stalled"):
        next(gen)
    assert calls == 1
    assert resp.closed is True


# ── embeddings.py ────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", [[[]], [[[]]], [[[], [[1.0]]]], [[]]])
def test_normalise_hf_result_rejects_empty_nested(bad):
    with pytest.raises(ValueError):
        embeddings._normalise_hf_result(bad, 1)


def test_ollama_embeddings_warns_on_hf_model_and_reuses_session(caplog):
    with caplog.at_level(logging.WARNING, logger="backend.embeddings"):
        provider = embeddings.OllamaEmbeddings(
            model="sentence-transformers/all-MiniLM-L6-v2",
            base_url="http://localhost:11434",
        )
    assert isinstance(provider._session, requests.Session)
    assert "Hugging Face" in caplog.text


def test_embedding_provider_dim_is_thread_safe():
    calls = 0

    class CountingProvider(embeddings.EmbeddingProvider):
        def _embed(self, texts: list[str]) -> list[list[float]]:
            nonlocal calls
            calls += 1
            time.sleep(0.05)
            return [[0.0, 1.0, 2.0] for _ in texts]

    provider = CountingProvider(model="test")
    results: list[int] = []

    def worker():
        results.append(provider.dim)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == [3, 3, 3, 3, 3]
    assert calls == 1
