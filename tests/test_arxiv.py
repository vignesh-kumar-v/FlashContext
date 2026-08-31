"""ArXiv client: rate-limit backoff and result blending."""

import pytest
import requests

import fetch_and_index
from fetch_and_index import _arxiv_get, fetch_papers


class FakeResponse:
    def __init__(self, status_code, text="<feed/>", headers=None):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(fetch_and_index.time, "sleep", lambda *_: None)


def test_arxiv_get_retries_past_429(monkeypatch):
    """A 429 must back off and retry, not abort the whole indexing run."""
    calls = {"n": 0}

    def flaky(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            return FakeResponse(429)
        return FakeResponse(200, "<feed>ok</feed>")

    monkeypatch.setattr(fetch_and_index.requests, "get", flaky)
    assert _arxiv_get({}) == "<feed>ok</feed>"
    assert calls["n"] == 3


def test_arxiv_get_honours_retry_after(monkeypatch):
    waits = []
    monkeypatch.setattr(fetch_and_index.time, "sleep", lambda s: waits.append(s))

    calls = {"n": 0}

    def flaky(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResponse(429, headers={"Retry-After": "17"})
        return FakeResponse(200, "<feed/>")

    monkeypatch.setattr(fetch_and_index.requests, "get", flaky)
    _arxiv_get({})
    assert waits[0] == 17.0


def test_arxiv_get_retries_server_errors(monkeypatch):
    calls = {"n": 0}

    def flaky(*_args, **_kwargs):
        calls["n"] += 1
        return FakeResponse(503 if calls["n"] == 1 else 200, "<feed/>")

    monkeypatch.setattr(fetch_and_index.requests, "get", flaky)
    _arxiv_get({})
    assert calls["n"] == 2


def test_arxiv_get_gives_up_with_clear_error(monkeypatch):
    monkeypatch.setattr(
        fetch_and_index.requests, "get", lambda *a, **k: FakeResponse(429)
    )
    with pytest.raises(RuntimeError, match="ArXiv API unavailable"):
        _arxiv_get({})


def test_arxiv_get_sends_user_agent(monkeypatch):
    seen = {}

    def capture(*_args, **kwargs):
        seen.update(kwargs.get("headers") or {})
        return FakeResponse(200, "<feed/>")

    monkeypatch.setattr(fetch_and_index.requests, "get", capture)
    _arxiv_get({})
    assert "FlashContext" in seen.get("User-Agent", "")


def test_fetch_papers_survives_recency_search_failure(monkeypatch):
    """A 429 on the second search must not discard the first search's results."""
    def half_broken(keywords, sort_by, sort_order, limit, progress_callback=None):
        if sort_by == "relevance":
            return [{"paperId": f"r{i}", "title": f"R{i}"} for i in range(20)]
        raise RuntimeError("ArXiv API unavailable after 5 attempts")

    monkeypatch.setattr(fetch_and_index, "_arxiv_search", half_broken)
    papers = fetch_papers("kw")
    assert len(papers) == 20
    assert all(p["paperId"].startswith("r") for p in papers)


def test_fetch_papers_propagates_total_arxiv_outage(monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("ArXiv API unavailable after 5 attempts")

    monkeypatch.setattr(fetch_and_index, "_arxiv_search", broken)
    with pytest.raises(RuntimeError):
        fetch_papers("kw")


def test_fetch_papers_dedupes_across_both_sorts(monkeypatch):
    """A paper appearing in both the relevance and recency queries is kept once."""
    def fake_search(keywords, sort_by, sort_order, limit, progress_callback=None):
        if sort_by == "relevance":
            return [{"paperId": f"r{i}", "title": f"R{i}"} for i in range(30)]
        return [{"paperId": "r0", "title": "R0"}] + [
            {"paperId": f"n{i}", "title": f"N{i}"} for i in range(10)
        ]

    monkeypatch.setattr(fetch_and_index, "_arxiv_search", fake_search)
    papers = fetch_papers("kw")
    ids = [p["paperId"] for p in papers]
    assert len(ids) == len(set(ids)), "duplicate papers across sort orders"
    assert "n0" in ids, "recent slice should still contribute"
