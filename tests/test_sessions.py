"""Tests for single and bulk session deletion."""

from fastapi.testclient import TestClient

from backend import main
from backend.retrieval import delete_session_collection, list_session_collections


class FakeQdrant:
    def __init__(self, existing: set[str]):
        self.existing = set(existing)
        self.deleted_calls: list[str] = []

    def collection_exists(self, name: str) -> bool:
        return name in self.existing

    def delete_collection(self, name: str) -> None:
        self.existing.discard(name)
        self.deleted_calls.append(name)


def test_delete_session_collection_existing():
    client = FakeQdrant({"papers_abc"})
    assert delete_session_collection("abc", client=client) is True
    assert client.deleted_calls == ["papers_abc"]
    assert "papers_abc" not in client.existing


def test_delete_session_collection_missing():
    client = FakeQdrant(set())
    assert delete_session_collection("missing", client=client) is False
    assert client.deleted_calls == []


def test_api_delete_single_session(monkeypatch):
    existing = {"s1"}

    def fake_delete(session_id: str) -> bool:
        if session_id in existing:
            existing.remove(session_id)
            return True
        return False

    monkeypatch.setattr(main, "delete_session_collection", fake_delete)
    client = TestClient(main.app)

    r1 = client.delete("/sessions/s1")
    assert r1.status_code == 200
    assert r1.json() == {"deleted": ["s1"], "missing": [], "failed": []}

    r2 = client.delete("/sessions/s1")
    assert r2.status_code == 200
    assert r2.json() == {"deleted": [], "missing": ["s1"], "failed": []}


def test_api_delete_sessions_bulk(monkeypatch):
    existing = {"s1", "s2"}

    def fake_delete(session_id: str) -> bool:
        if session_id in existing:
            existing.remove(session_id)
            return True
        return False

    monkeypatch.setattr(main, "delete_session_collection", fake_delete)
    client = TestClient(main.app)

    resp = client.post(
        "/sessions/delete",
        json={"session_ids": ["s1", "s1", "s2", "s3"]},
    )
    assert resp.status_code == 200
    assert resp.json() == {"deleted": ["s1", "s2"], "missing": ["s3"], "failed": []}


def test_list_session_collections_filters_and_sorts():
    class Col:
        def __init__(self, name):
            self.name = name

    class ColList:
        def __init__(self, names):
            self.collections = [Col(n) for n in names]

    class ColInfo:
        def __init__(self, points_count):
            self.points_count = points_count

    class FakeListQdrant:
        def get_collections(self):
            return ColList(["papers_beta", "other_col", "papers_alpha", "papers_bad/id"])

        def get_collection(self, name):
            return ColInfo({"papers_alpha": 42, "papers_beta": 100}[name])

        def scroll(self, collection_name, limit=1, with_payload=True, with_vectors=False):
            class Rec:
                def __init__(self, title):
                    self.payload = {"title": title}

            titles = {
                "papers_alpha": "Attention Is All You Need",
                "papers_beta": "Retrieval-Augmented Generation",
            }
            return [Rec(titles[collection_name])], None

    result = list_session_collections(client=FakeListQdrant())
    assert result == [
        {
            "session_id": "alpha",
            "points_count": 42,
            "title": "Attention Is All You Need",
        },
        {
            "session_id": "beta",
            "points_count": 100,
            "title": "Retrieval-Augmented Generation",
        },
    ]


def test_api_list_sessions_ok_and_error(monkeypatch):
    monkeypatch.setattr(
        main,
        "list_session_collections",
        lambda: [{"session_id": "abc123", "points_count": 55, "title": "Paper Title"}],
    )
    client = TestClient(main.app)
    resp = client.get("/sessions")
    assert resp.status_code == 200
    assert resp.json() == [
        {"session_id": "abc123", "points_count": 55, "title": "Paper Title"}
    ]

    def boom():
        raise RuntimeError("qdrant offline")

    monkeypatch.setattr(main, "list_session_collections", boom)
    err = client.get("/sessions")
    assert err.status_code == 503
