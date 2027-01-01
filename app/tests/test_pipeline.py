"""Network-free unit tests: storage, ingest walk, candidates, ranking, output."""

from __future__ import annotations

import json
import logging
import pathlib
import re
import sqlite3
import time
from datetime import UTC, datetime

import httpx
import numpy as np
import pytest
import sqlite_vec

from discover_app.article import is_article as _is_article
from discover_app.auth import feed_token
from discover_app.config import Settings
from discover_app.db import connection, get_meta, init_db
from discover_app.html_text import card_summary, first_image, page_meta, strip_html
from discover_app.importers import (
    opml_feed_count,
    parse_bookmarks_html,
    parse_url_list,
    store_imports,
)
from discover_app.pipeline import candidates as candidates_mod
from discover_app.pipeline import enrich as enrich_mod
from discover_app.pipeline import feeds as feeds_mod
from discover_app.pipeline import ingest
from discover_app.pipeline import miniflux_key as mf_key_mod
from discover_app.pipeline.candidates import gather_candidates, is_ad, prune_candidates
from discover_app.pipeline.cycle import run_cycle
from discover_app.pipeline.embedding import _embed_pending, embed_pending_signals
from discover_app.pipeline.enrich import enrich_feed, fetch_meta
from discover_app.pipeline.feedback import (
    capture_candidate,
    detect_saved,
    facet_query,
    latest_facets,
    mirror_facet_tags,
    push_local_saves,
    record_feedback,
    record_rating,
)
from discover_app.pipeline.feeds import pending_domains, sync_feeds
from discover_app.pipeline.miniflux_key import ensure_miniflux_token
from discover_app.pipeline.output import render_markdown
from discover_app.pipeline.profile import rebuild_profile
from discover_app.pipeline.rank import build_feed, mmr_select
from discover_app.pipeline.readable import check_page as _check_page
from discover_app.topics import IAB_TIER1, list_topics, selected_topics, set_topic
from discover_app.urls import norm_url


def _settings(tmp_path, **overrides) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path,
        embed_dim=4,
        linkwarden_token="test-token",  # noqa: S106 - dummy value, tests never hit the network
        **overrides,
    )


def _add_candidate(
    conn: sqlite3.Connection, cid: int, url: str, title: str, vec: list[float]
) -> None:
    blob = sqlite_vec.serialize_float32(vec)
    conn.execute(
        "INSERT INTO candidates(id, source, url, title, snippet, embedded, embedding) "
        "VALUES(?, 'hackernews', ?, ?, '', 1, ?)",
        (cid, url, title, blob),
    )
    conn.execute("INSERT INTO vec_candidates(rowid, embedding) VALUES(?, ?)", (cid, blob))


def _add_centroid(conn: sqlite3.Connection, vec: list[float]) -> None:
    conn.execute(
        "INSERT INTO profile(kind, vector) VALUES('centroid', ?)",
        (sqlite_vec.serialize_float32(vec),),
    )


@pytest.fixture(autouse=True)
def _pages_readable(monkeypatch):
    """Feed builds check each story's page; tests never fetch one, and every
    page counts as readable unless a test says otherwise."""
    from discover_app import article
    from discover_app.pipeline import originals, readable

    async def readable_page(settings, url, title, llm):
        return readable.PageCheck(True, None)

    monkeypatch.setattr(readable, "check_page", readable_page)

    async def no_page(settings, url, title, llm):
        return None  # no test fetches a story's page to look for its original

    monkeypatch.setattr(originals, "_page", no_page)

    article._cache.clear()

    async def judged_article(llm, title, text):
        return True  # no test asks a real chat model what a page is

    monkeypatch.setattr(article, "is_article", judged_article)


class _FakeRerankLLM:
    """LLM double for build_feed: returns a canned chat response."""

    def __init__(self, response: str) -> None:
        self.response = response

    async def chat(self, messages, temperature: float = 0.0, **kwargs) -> str:
        return self.response

    async def aclose(self) -> None:
        pass


def test_init_db_creates_tables(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        names = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    assert {"links", "candidates", "profile", "feed_items", "meta"} <= names
    assert "vec_links" in names
    assert "vec_candidates" in names


class _FakeLinkwarden:
    """Serves fixed newest-first pages keyed by cursor, like the real API."""

    def __init__(self, pages: dict[int | None, list[dict]]) -> None:
        self.pages = pages
        self.calls: list[int | None] = []

    async def fetch_links(self, cursor: int | None = None) -> list[dict]:
        self.calls.append(cursor)
        return self.pages.get(cursor, [])

    async def aclose(self) -> None:
        pass


def _link(link_id: int) -> dict:
    return {"id": link_id, "url": f"https://example.com/{link_id}", "tags": []}


class _FakeLLM:
    async def aclose(self) -> None:
        pass


async def _run_ingest(settings, fake, monkeypatch) -> int:
    monkeypatch.setattr(ingest, "LinkwardenClient", lambda s: fake)
    monkeypatch.setattr(ingest, "LLMClient", lambda s: _FakeLLM())

    async def _noop_embed(settings, llm):
        return 0

    monkeypatch.setattr(ingest, "embed_pending_links", _noop_embed)
    return await ingest.ingest_links(settings)


async def test_ingest_backfill_walks_all_pages(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    init_db(settings)
    fake = _FakeLinkwarden(
        {None: [_link(6), _link(5)], 5: [_link(4), _link(3)], 3: [_link(2)], 2: []}
    )
    new = await _run_ingest(settings, fake, monkeypatch)
    assert new == 5
    assert fake.calls == [None, 5, 3, 2]  # walked to the empty page
    with connection(settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM links").fetchone()[0] == 5
        assert get_meta(conn, "linkwarden_backfill_done") == "1"


async def test_ingest_stops_early_once_backfilled(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    init_db(settings)
    fake = _FakeLinkwarden({None: [_link(2), _link(1)], 1: []})
    await _run_ingest(settings, fake, monkeypatch)

    # Next poll: one new save on top; page 2 is all-known, so the walk stops there.
    fake2 = _FakeLinkwarden({None: [_link(3), _link(2)], 2: [_link(1)], 1: []})
    new = await _run_ingest(settings, fake2, monkeypatch)
    assert new == 1
    assert fake2.calls == [None, 2]  # no third request for the empty page

    # Quiet poll: all-known first page, single request.
    fake3 = _FakeLinkwarden({None: [_link(3), _link(2)], 2: [_link(1)], 1: []})
    assert await _run_ingest(settings, fake3, monkeypatch) == 0
    assert fake3.calls == [None]


async def test_ingest_skips_duplicate_urls(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    init_db(settings)
    dup = _link(4)
    dup["url"] = "https://example.com/6"  # same URL saved twice, different ids
    fake = _FakeLinkwarden({None: [_link(6), _link(5)], 5: [dup], 4: []})
    new = await _run_ingest(settings, fake, monkeypatch)
    assert new == 2  # the duplicate is not mirrored and not counted
    with connection(settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM links").fetchone()[0] == 2
        assert get_meta(conn, "linkwarden_backfill_done") == "1"


async def test_ingest_stops_on_stuck_cursor(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    init_db(settings)
    page = [_link(2), _link(1)]
    fake = _FakeLinkwarden({None: page, 1: page})  # cursor ignored: same page again
    new = await _run_ingest(settings, fake, monkeypatch)
    assert new == 2
    assert fake.calls == [None, 1]  # bailed instead of looping forever


class _FakeLinkwardenWriter:
    """Write-side double: records create/get/update calls, serves one link."""

    def __init__(self, link: dict | None = None) -> None:
        self.created: list[dict] = []
        self.updated: list[dict] = []
        self.link = link or {"id": 4711, "url": "https://ex.com/a", "tags": []}

    async def create_link(self, url, name, collection_id, tags=None):
        self.created.append(
            {"url": url, "name": name, "collection_id": collection_id, "tags": tags or []}
        )
        return {"id": 4711, "url": url}

    async def get_link(self, link_id):
        return dict(self.link)

    async def update_link(self, link):
        self.updated.append(link)
        return link

    async def aclose(self) -> None:
        pass


def test_record_feedback_valid_and_invalid(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
    record_feedback(settings, 1, "interest", "up")
    record_feedback(settings, 1, "mood", "sad")
    with connection(settings) as conn:
        rows = conn.execute(
            "SELECT candidate_id, url, axis, value, embedding FROM feedback ORDER BY id"
        ).fetchall()
    assert [(r["axis"], r["value"]) for r in rows] == [("interest", "up"), ("mood", "sad")]
    assert all(r["url"] == "ex.com/a" and r["embedding"] is not None for r in rows)
    with pytest.raises(ValueError):
        record_feedback(settings, 1, "interest", "happy")  # wrong value for axis
    with pytest.raises(ValueError):
        record_feedback(settings, 1, "saved", "explicit")  # saved is not an API axis
    with pytest.raises(LookupError):
        record_feedback(settings, 999, "interest", "up")


async def test_capture_creates_link_and_is_idempotent(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
    fake = _FakeLinkwardenWriter()
    first = await capture_candidate(settings, 1, linkwarden=fake)
    assert first == {"status": "saved", "linkwarden_id": 4711}
    assert fake.created[0]["collection_id"] == settings.linkwarden_collection_id
    second = await capture_candidate(settings, 1, linkwarden=fake)
    assert second == {"status": "already_saved"}
    assert len(fake.created) == 1  # no duplicate create
    with pytest.raises(LookupError):
        await capture_candidate(settings, 999, linkwarden=fake)


async def test_capture_skips_already_bookmarked_url(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
        # the same page is already bookmarked under a URL variant
        conn.execute("INSERT INTO links(id, url, embedded) VALUES(1, 'http://www.ex.com/a/', 1)")
    fake = _FakeLinkwardenWriter()
    assert await capture_candidate(settings, 1, linkwarden=fake) == {"status": "already_saved"}
    assert fake.created == []


def test_detect_saved_matches_served_items_once(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/served", "served", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/unserved", "unserved", [0, 1.0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, '', 't1')"
        )
    # user saved the served item (URL variant) plus something never served
    assert detect_saved(settings, ["https://www.ex.com/served/", "https://other.com/x"]) == 1
    with connection(settings) as conn:
        row = conn.execute("SELECT candidate_id, value FROM feedback WHERE axis='saved'").fetchone()
    assert (row["candidate_id"], row["value"]) == (1, "implicit")
    # the next poll ingesting the same URL must not double-count
    assert detect_saved(settings, ["https://ex.com/served"]) == 0
    assert detect_saved(settings, []) == 0


def test_feedback_survives_candidate_prune(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/old", "old item", [1.0, 0, 0, 0])
        conn.execute("UPDATE candidates SET fetched_at = '2000-01-01 00:00:00' WHERE id = 1")
    record_feedback(settings, 1, "interest", "up")
    assert prune_candidates(settings) == 1
    with connection(settings) as conn:
        row = conn.execute("SELECT candidate_id, url, embedding FROM feedback").fetchone()
    assert row["candidate_id"] is None  # FK set null on prune
    assert row["url"] == "ex.com/old" and row["embedding"] is not None  # signal survives


async def test_capture_failure_writes_nothing_locally(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])

    class _DeadWriter(_FakeLinkwardenWriter):
        async def create_link(self, url, name, collection_id, tags=None):
            raise RuntimeError("linkwarden down")

    with pytest.raises(RuntimeError):
        await capture_candidate(settings, 1, linkwarden=_DeadWriter())
    with connection(settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 0  # retry-safe


async def test_capture_race_creates_single_saved_event(tmp_path):
    import asyncio

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])

    class _SlowWriter(_FakeLinkwardenWriter):
        async def create_link(self, url, name, collection_id, tags=None):
            await asyncio.sleep(0.01)  # widen the race window across the await
            return await super().create_link(url, name, collection_id, tags)

    fake = _SlowWriter()
    results = await asyncio.gather(
        capture_candidate(settings, 1, linkwarden=fake),
        capture_candidate(settings, 1, linkwarden=fake),
    )
    assert sorted(r["status"] for r in results) == ["already_saved", "saved"]
    assert len(fake.created) == 1  # the capture lock stopped the double POST
    with connection(settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM feedback WHERE axis='saved'").fetchone()[0] == 1


def test_feedback_endpoints_error_mapping(tmp_path, monkeypatch):
    import httpx
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())  # no context manager: lifespan (scheduler) not run

    assert client.post("/feed/1/interest", json={"value": "up"}).status_code == 200
    assert client.post("/feed/1/interest", json={"value": "sideways"}).status_code == 422
    assert client.post("/feed/999/mood", json={"value": "happy"}).status_code == 404

    async def _lw_down(settings, candidate_id, section):
        raise httpx.ConnectError("no route to linkwarden")

    monkeypatch.setattr(app_mod, "capture_candidate", _lw_down)
    resp = client.post("/feed/1/save")
    assert resp.status_code == 502
    assert "Linkwarden" in resp.json()["detail"]


def test_latest_facets_latest_click_wins(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
    record_feedback(settings, 1, "interest", "up")
    record_feedback(settings, 1, "mood", "happy")
    record_feedback(settings, 1, "interest", "down")  # user changed their mind
    assert latest_facets(settings, "ex.com/a") == {"interest": "down", "mood": "happy"}


async def test_mirror_facet_tags_replaces_only_facets(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
        # the page is mirrored in Linkwarden as link 42 (URL variant)
        conn.execute("INSERT INTO links(id, url, embedded) VALUES(42, 'http://www.ex.com/a/', 1)")
    record_feedback(settings, 1, "interest", "up")
    record_feedback(settings, 1, "mood", "sad")
    fake = _FakeLinkwardenWriter(
        link={
            "id": 42,
            "url": "http://www.ex.com/a/",
            "tags": [
                {"name": "python"},
                {"name": "interest:low"},
                {"name": "mood:happy"},
            ],
        }
    )
    assert await mirror_facet_tags(settings, "ex.com/a", linkwarden=fake) is True
    tags = [t["name"] for t in fake.updated[0]["tags"]]
    assert "python" in tags  # non-facet tag untouched
    assert set(tags) & {"interest:high", "mood:sad"} == {"interest:high", "mood:sad"}
    assert "interest:low" not in tags and "mood:happy" not in tags  # stale facets replaced


async def test_mirror_facet_tags_without_link_or_on_failure(tmp_path):
    import httpx

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
    record_feedback(settings, 1, "mood", "happy")
    # not in Linkwarden -> False, no client interaction needed
    assert await mirror_facet_tags(settings, "ex.com/a") is False

    class _DeadMirror(_FakeLinkwardenWriter):
        async def get_link(self, link_id):
            raise httpx.ConnectError("down")

    with connection(settings) as conn:
        conn.execute("INSERT INTO links(id, url, embedded) VALUES(42, 'https://ex.com/a', 1)")
    # Linkwarden down -> False (logged), never raised: SQLite already has the row
    assert await mirror_facet_tags(settings, "ex.com/a", linkwarden=_DeadMirror()) is False

    class _DeadUpdate(_FakeLinkwardenWriter):
        async def update_link(self, link):
            raise httpx.HTTPStatusError("400", request=None, response=None)

    # fetch ok but the PUT fails -> False, nothing recorded as updated
    dead_update = _DeadUpdate(link={"id": 42, "url": "https://ex.com/a", "tags": None})
    assert await mirror_facet_tags(settings, "ex.com/a", linkwarden=dead_update) is False
    assert dead_update.updated == []
    # "tags": null from the API must not crash the mirror (handled as empty)


async def test_capture_applies_prior_facets_as_tags(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
    record_feedback(settings, 1, "interest", "up")
    record_feedback(settings, 1, "mood", "happy")
    fake = _FakeLinkwardenWriter()
    result = await capture_candidate(settings, 1, linkwarden=fake)
    assert result["status"] == "saved"
    assert sorted(fake.created[0]["tags"]) == ["interest:high", "mood:happy"]


def test_facet_query_window_and_latest_wins(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/happy", "happy item", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/flip", "flipped item", [0, 1.0, 0, 0])
        _add_candidate(conn, 3, "https://ex.com/old", "old item", [0, 0, 1.0, 0])
    record_feedback(settings, 1, "mood", "happy")
    record_feedback(settings, 2, "mood", "happy")
    record_feedback(settings, 2, "mood", "sad")  # latest wins: no longer happy
    record_feedback(settings, 3, "mood", "happy")
    with connection(settings) as conn:
        conn.execute(  # push item 3's event outside the window
            "UPDATE feedback SET created_at = '2000-01-01 00:00:00' WHERE candidate_id = 3"
        )
    found = facet_query(settings, "mood", "happy", days=7)
    assert [f["title"] for f in found] == ["happy item"]
    with pytest.raises(ValueError):
        facet_query(settings, "mood", "angry", days=7)


def test_ui_and_facet_endpoints(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "Tricky <script> title", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "javascript:alert(1)", "hostile feed entry", [0, 1.0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, 'because & why', 't1'), "
            "(1, 'curated', 2, 0.5, '', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
    record_feedback(settings, 1, "mood", "happy")
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())

    page = client.get("/ui")
    assert page.status_code == 200
    assert "&lt;script&gt;" in page.text  # titles are escaped
    assert 'id="c1"' in page.text
    assert 'href="javascript:' not in page.text  # non-http(s) schemes never render live
    assert 'href="#"' in page.text  # candidate 2's javascript: URL was neutralized

    facet = client.get("/feed", params={"mood": "happy"}).json()
    assert facet["count"] == 1 and facet["items"][0]["section"] == "facet"
    assert client.get("/feed", params={"mood": "happy", "interest": "up"}).status_code == 422
    assert client.get("/feed", params={"interest": "sideways"}).status_code == 422
    assert client.get("/feed", params={"mood": ""}).status_code == 422  # empty is not a facet
    assert client.get("/feed", params={"mood": "happy", "days": 0}).status_code == 422

    # feedback on an item with no Linkwarden mirror reports mirrored: false
    resp = client.post("/feed/1/interest", json={"value": "up"}).json()
    assert resp["status"] == "recorded" and resp["mirrored"] is False


def test_digest_links_to_ui_page(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO candidates(id, source, url, title, snippet) "
            "VALUES(1, 'hackernews', 'https://example.com', 'Hello World', 'snip')"
        )
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, '', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
    out = render_markdown(settings)
    assert "[rate](http://localhost:8000/ui#c1)" in out


def _add_link_vec(conn: sqlite3.Connection, link_id: int, url: str, vec: list[float]) -> None:
    blob = sqlite_vec.serialize_float32(vec)
    conn.execute(
        "INSERT INTO links(id, url, embedded, embedding) VALUES(?, ?, 1, ?)", (link_id, url, blob)
    )


def test_reweight_saved_signal_boosts_nearest_centroid(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        # two clearly separated interest clusters -> k-means finds both
        for i in range(3):
            _add_link_vec(conn, 100 + i, f"https://a.example/{i}", [1.0, 0.01 * i, 0, 0])
            _add_link_vec(conn, 200 + i, f"https://b.example/{i}", [0.01 * i, 1.0, 0, 0])
        # a saved suggestion and a thumbs-up, both in cluster A's region
        _add_candidate(conn, 1, "https://c.example/saved", "saved item", [0.99, 0.05, 0, 0])
        _add_candidate(conn, 2, "https://c.example/up", "liked item", [0.98, 0.06, 0, 0])
    settings2 = _settings(tmp_path, profile_clusters=2)
    with connection(settings2) as conn:
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value, embedding) "
            "SELECT id, url, 'saved', 'explicit', embedding FROM candidates WHERE id = 1"
        )
    record_feedback(settings2, 2, "interest", "up")
    assert rebuild_profile(settings2) == 2
    with connection(settings2) as conn:
        rows = conn.execute("SELECT weight, vector FROM profile ORDER BY weight DESC").fetchall()
    assert rows[0]["weight"] > rows[1]["weight"]  # cluster A got the signal
    # pin the calculus: base 1.0 + saved 1.0 + up 1.0, fresh events (decay ~ 1)
    assert abs(rows[0]["weight"] - 3.0) < 0.01
    assert rows[1]["weight"] == 1.0  # untouched cluster keeps base weight
    # the boosted centroid is the one pointing at cluster A's region
    top_vec = np.frombuffer(rows[0]["vector"], dtype=np.float32)
    assert top_vec[0] > top_vec[1]


def test_reweight_floor_decay_and_exclusions(tmp_path):
    settings = _settings(tmp_path, profile_clusters=1)
    init_db(settings)
    with connection(settings) as conn:
        _add_link_vec(conn, 1, "https://a.example/1", [1.0, 0, 0, 0])
        for i in range(9):  # nine distinct down-voted pages, same region
            _add_candidate(conn, 10 + i, f"https://d.example/{i}", f"d{i}", [0.9, 0.1, 0, 0])
    for i in range(9):
        record_feedback(settings, 10 + i, "interest", "down")
    rebuild_profile(settings)
    with connection(settings) as conn:
        weight = conn.execute("SELECT weight FROM profile").fetchone()[0]
    assert weight == 0.25  # 1 - 9 would go negative; the floor holds

    # mood events and NULL-embedding rows never contribute; ancient events decay to ~0
    with connection(settings) as conn:
        conn.execute("DELETE FROM feedback")
        _add_candidate(conn, 30, "https://m.example/x", "mood item", [0.9, 0, 0.1, 0])
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value, embedding) "
            "VALUES(NULL, 'no.embed/x', 'saved', 'implicit', NULL)"
        )
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value, embedding, created_at) "
            "SELECT id, url, 'saved', 'explicit', embedding, '2000-01-01 00:00:00' "
            "FROM candidates WHERE id = 30"
        )
    record_feedback(settings, 30, "mood", "happy")
    rebuild_profile(settings)
    with connection(settings) as conn:
        weight = conn.execute("SELECT weight FROM profile").fetchone()[0]
    assert abs(weight - 1.0) < 0.01  # 26-year-old save decayed away; mood/NULL ignored


def test_reweight_latest_interest_wins(tmp_path):
    settings = _settings(tmp_path, profile_clusters=1)
    init_db(settings)
    with connection(settings) as conn:
        _add_link_vec(conn, 1, "https://a.example/1", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://a.example/2", "item", [0.9, 0.1, 0, 0])
    record_feedback(settings, 2, "interest", "up")
    record_feedback(settings, 2, "interest", "down")  # changed their mind
    rebuild_profile(settings)
    with connection(settings) as conn:
        weight = conn.execute("SELECT weight FROM profile").fetchone()[0]
    assert weight == 0.25  # 1 - 1 = 0 -> floored; only the latest (down) event counted


def test_knn_pool_scales_by_centroid_weight(tmp_path):
    from discover_app.pipeline.rank import _knn_pool

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        # two orthogonal centroids, one twice the weight of the other
        conn.execute(
            "INSERT INTO profile(kind, weight, vector) VALUES('centroid', 2.0, ?)",
            (sqlite_vec.serialize_float32([1.0, 0, 0, 0]),),
        )
        conn.execute(
            "INSERT INTO profile(kind, weight, vector) VALUES('centroid', 1.0, ?)",
            (sqlite_vec.serialize_float32([0, 1.0, 0, 0]),),
        )
        # one candidate perfectly aligned with each centroid
        _add_candidate(conn, 1, "https://a.example/1", "strong cluster", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://b.example/1", "weak cluster", [0, 1.0, 0, 0])
        pool = _knn_pool(conn, settings)
    # both have raw cosine sim 1.0; weights split them: 1.0 vs 0.75
    assert pool[1] > pool[2]
    assert abs(pool[1] - 1.0) < 1e-5 and abs(pool[2] - 0.75) < 1e-5


def test_healthz_reports_saved_events(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value) "
            "VALUES(NULL, 'x/1', 'saved', 'implicit'), (NULL, 'x/2', 'mood', 'happy')"
        )
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())
    body = client.get("/healthz").json()
    assert body["saved_events"] == 1  # mood events don't count


def test_weight_column_migration_for_cleanup_era_dbs(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        conn.execute("ALTER TABLE profile DROP COLUMN weight")  # simulate a post-#5 DB
    init_db(settings)  # migration re-adds it
    with connection(settings) as conn:
        conn.execute("INSERT INTO profile(kind, vector) VALUES('centroid', x'00000000')")
        weight = conn.execute("SELECT weight FROM profile").fetchone()[0]
    assert weight == 1.0


def test_choose_arm_explore_and_exploit():
    import random

    from discover_app.pipeline.broad import choose_arm

    stats = {"Science": (10, 8), "Travel": (10, 1)}
    exploit = random.Random(1)  # noqa: S311 - deterministic test rng
    # epsilon 0: always the best Laplace rate (Science: 9/12 vs Travel: 2/12)
    assert choose_arm(["Science", "Travel"], stats, 0.0, exploit) == "Science"
    # never-served arm gets the optimistic 1/2 prior and beats a proven loser
    assert choose_arm(["Travel", "Pets"], stats, 0.0, exploit) == "Pets"
    # epsilon 1: pure exploration — over many draws both arms appear
    explorer = random.Random(2)  # noqa: S311 - deterministic test rng
    seen = {choose_arm(["Science", "Travel"], stats, 1.0, explorer) for _ in range(50)}
    assert seen == {"Science", "Travel"}


async def test_build_feed_two_sections(tmp_path):
    settings = _settings(tmp_path, feed_size=10, broad_ratio=0.3)
    init_db(settings)
    set_topic(settings, "Science", True)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_candidate(conn, 1, "https://hn.example/a", "curated one", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://hn.example/b", "curated two", [0.9, 0.1, 0, 0])
        for i in range(4):
            _add_candidate(conn, 10 + i, f"https://sx.example/{i}", f"sx {i}", [0, 1.0, 0, 0])
            conn.execute(
                "UPDATE candidates SET source='searxng', topic='Science' WHERE id=?", (10 + i,)
            )
    wrote = await build_feed(settings, _FakeRerankLLM("garbage"))
    with connection(settings) as conn:
        curated = conn.execute(
            "SELECT candidate_id FROM feed_items WHERE section='curated' ORDER BY rank"
        ).fetchall()
        broad = conn.execute(
            "SELECT candidate_id, reason FROM feed_items WHERE section='broad' ORDER BY rank"
        ).fetchall()
    assert wrote == len(curated) + len(broad)
    assert len(broad) == 3  # round(10 * 0.3) slots, filled newest-first
    assert all(row["reason"] == "exploring: Science" for row in broad)
    assert {row[0] for row in curated} == {1, 2}  # searxng never curated
    assert {row[0] for row in broad} <= {10, 11, 12, 13}


async def test_broad_slots_skipped_without_material(tmp_path):
    settings = _settings(tmp_path, feed_size=10, broad_ratio=0.3)
    init_db(settings)
    set_topic(settings, "Science", True)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_candidate(conn, 1, "https://hn.example/a", "curated one", [1.0, 0, 0, 0])
        _add_candidate(conn, 10, "https://sx.example/0", "only sx item", [0, 1.0, 0, 0])
        conn.execute("UPDATE candidates SET source='searxng', topic='Science' WHERE id=10")
    await build_feed(settings, _FakeRerankLLM("garbage"))
    with connection(settings) as conn:
        broad_count = conn.execute(
            "SELECT COUNT(*) FROM feed_items WHERE section='broad'"
        ).fetchone()[0]
    assert broad_count == 1  # 3 slots, 1 candidate: short section, no filler


def test_arm_stats_one_reward_per_item_latest_interest_wins(tmp_path):
    from discover_app.pipeline.broad import arm_stats

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        for cid, topic in ((1, "Science"), (2, "Science"), (3, "Travel")):
            _add_candidate(conn, cid, f"https://sx.example/{cid}", f"sx {cid}", [0, 1.0, 0, 0])
            conn.execute("UPDATE candidates SET source='searxng', topic=? WHERE id=?", (topic, cid))
            conn.execute(
                "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
                "VALUES(0, 'broad', ?, 0.0, '', ?)",
                (cid, f"t{cid}"),
            )
        # candidate 1: saved AND two up-clicks — still exactly one reward
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value) "
            "VALUES(1, 'https://sx.example/1', 'saved', 'implicit')"
        )
        for _ in range(2):
            conn.execute(
                "INSERT INTO feedback(candidate_id, url, axis, value) "
                "VALUES(1, 'https://sx.example/1', 'interest', 'up')"
            )
        # candidate 2: up then down — only the latest opinion counts, no reward
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value) "
            "VALUES(2, 'https://sx.example/2', 'interest', 'up')"
        )
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value) "
            "VALUES(2, 'https://sx.example/2', 'interest', 'down')"
        )
        stats = arm_stats(conn)
    assert stats["Science"] == (2, 1)
    assert stats["Travel"] == (1, 0)


def test_arm_stats_counts_a_read_story_as_a_small_reward(tmp_path):
    from discover_app.pipeline.broad import arm_stats
    from discover_app.pipeline.feedback import record_open

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        for cid in (1, 2, 3, 4):
            _add_candidate(conn, cid, f"https://sx.example/{cid}", f"sx {cid}", [0, 1.0, 0, 0])
            conn.execute(
                "UPDATE candidates SET source='searxng', topic='Science' WHERE id=?", (cid,)
            )
            _serve(conn, cid, "broad")
    for cid in (1, 2, 3):
        record_open(settings, cid, "broad")
    record_feedback(settings, 2, "interest", "down")  # a vote overrides the read
    record_feedback(settings, 3, "interest", "up")  # counts 1, not 1.1
    with connection(settings) as conn:
        assert arm_stats(conn, 0.1) == {"Science": (4, 1.1)}
        assert arm_stats(conn) == {"Science": (4, 1.0)}


def test_pick_broad_items_excludes_served_and_saved(tmp_path):
    import random

    from discover_app.pipeline.broad import pick_broad_items

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        for cid in (1, 2, 3):
            _add_candidate(conn, cid, f"https://sx.example/{cid}", f"sx {cid}", [0, 1.0, 0, 0])
            conn.execute(
                "UPDATE candidates SET source='searxng', topic='Science' WHERE id=?", (cid,)
            )
        # 1 was served in a prior cycle (any section); 2 is an own bookmark
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'broad', 1, 0.0, '', 't1')"
        )
        conn.execute("INSERT INTO links(id, url) VALUES(1, 'https://sx.example/2')")
        rng = random.Random(1)  # noqa: S311 - deterministic test rng
        picks = pick_broad_items(conn, settings, ["Science"], slots=3, rng=rng)
    assert [p["id"] for p in picks] == [3]


async def test_broad_ratio_one_keeps_a_curated_slot(tmp_path):
    settings = _settings(tmp_path, feed_size=4, broad_ratio=1.0)
    init_db(settings)
    set_topic(settings, "Science", True)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_candidate(conn, 1, "https://hn.example/a", "curated one", [1.0, 0, 0, 0])
        for i in range(4):
            _add_candidate(conn, 10 + i, f"https://sx.example/{i}", f"sx {i}", [0, 1.0, 0, 0])
            conn.execute(
                "UPDATE candidates SET source='searxng', topic='Science' WHERE id=?", (10 + i,)
            )
    wrote = await build_feed(settings, _FakeRerankLLM("garbage"))
    with connection(settings) as conn:
        sections = dict(conn.execute("SELECT section, COUNT(*) FROM feed_items GROUP BY section"))
    assert sections["curated"] == 1  # the cap: curated never drops to zero slots
    assert sections["broad"] == 3  # feed_size - 1, not feed_size
    assert wrote == 4


def test_detect_saved_counts_broad_section(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://sx.example/served", "broad item", [0, 1.0, 0, 0])
        conn.execute("UPDATE candidates SET source='searxng', topic='Science' WHERE id=1")
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'broad', 1, 0.0, 'exploring: Science', 't1')"
        )
    # a broad-served item saved to Linkwarden is the bandit's reward signal
    assert detect_saved(settings, ["https://sx.example/served"]) == 1


def test_min_cosine_gate_keeps_offprofile_signals_out(tmp_path):
    settings = _settings(tmp_path, profile_clusters=1)
    init_db(settings)
    with connection(settings) as conn:
        blob = sqlite_vec.serialize_float32([1.0, 0, 0, 0])
        conn.execute(
            "INSERT INTO links(id, url, embedded, embedding) "
            "VALUES(1, 'https://a.example/1', 1, ?)",
            (blob,),
        )
        # off-profile broad feedback: orthogonal to the only interest cluster
        _add_candidate(conn, 2, "https://sx.example/x", "broad save", [0, 0, 1.0, 0])
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value, embedding) "
            "SELECT id, url, 'saved', 'implicit', embedding FROM candidates WHERE id = 2"
        )
    rebuild_profile(settings)
    with connection(settings) as conn:
        weight = conn.execute("SELECT weight FROM profile").fetchone()[0]
    assert weight == 1.0  # gated: the off-profile save never touched the cluster


def test_intra_list_diversity_bounds():
    from discover_app.pipeline.rank import _intra_list_diversity

    a = np.array([1.0, 0, 0, 0], dtype=np.float32)
    b = np.array([0, 1.0, 0, 0], dtype=np.float32)
    assert _intra_list_diversity([a, a]) == pytest.approx(0.0)  # identical: no diversity
    assert _intra_list_diversity([a, b]) == pytest.approx(1.0)  # orthogonal: max diversity
    assert _intra_list_diversity([a]) == 0.0  # degenerate list


def test_norm_url_identity_variants():
    canonical = norm_url("https://example.com/post/1")
    # scheme, www, trailing slash, fragment, and tracking params are identity-neutral
    assert norm_url("http://example.com/post/1") == canonical
    assert norm_url("https://www.example.com/post/1/") == canonical
    assert norm_url("https://example.com/post/1#section") == canonical
    assert norm_url("https://example.com/post/1?utm_source=rss&utm_medium=feed") == canonical
    assert norm_url("https://example.com/post/1?fbclid=abc123") == canonical
    # real query params still distinguish pages
    assert norm_url("https://example.com/post/1?page=2") != canonical
    assert norm_url("https://example.com/post/1?page=2&utm_source=x") == norm_url(
        "https://example.com/post/1?page=2"
    )


def test_mmr_prefers_relevance_then_diversity():
    a = np.array([1.0, 0.0], dtype=np.float32)
    a_dup = np.array([0.99, 0.01], dtype=np.float32)  # near-duplicate of a
    b = np.array([0.0, 1.0], dtype=np.float32)  # orthogonal, less relevant
    order = mmr_select([0.9, 0.85, 0.6], [a, a_dup, b], k=2, lam=0.5)
    assert order[0] == 0  # most relevant first
    assert order[1] == 2  # diversify away from the near-duplicate


def test_is_ad_matches_default_patterns():
    patterns = Settings(_env_file=None).ad_filter_patterns
    assert is_ad("Anzeige: DJI-Gimbal zum Bestpreis bei Amazon", patterns)
    assert is_ad("Neues Notebook im Test [Advertorial]", patterns)
    assert is_ad("Sponsored: The future of observability", patterns)
    assert not is_ad("Die Anzeigetafel der Bundesliga wird digital", patterns)
    assert not is_ad(None, patterns)
    assert not is_ad("Plain tech news", [])


async def test_build_feed_llm_rerank_and_exclusions(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0.0, 0.0, 0.0])
        _add_candidate(conn, 1, "https://new.example/a", "Fresh relevant piece", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://new.example/b", "Anzeige: some deal", [0.9, 0.1, 0, 0])
        _add_candidate(conn, 3, "https://saved.example/x", "Already bookmarked", [0.95, 0, 0.1, 0])
        # the user already saved candidate 3's URL (trailing slash must not matter)
        conn.execute(
            "INSERT INTO links(id, url, embedded) VALUES(1, 'https://saved.example/x/', 1)"
        )
    # items reach the LLM ordered by similarity: candidate 1 is index 0, the ad index 1
    llm = _FakeRerankLLM('[{"i": 0, "score": 0.9, "why": "matches"}, {"i": 1, "score": 0}]')
    wrote = await build_feed(settings, llm)
    assert wrote == 1  # ad zeroed out, bookmarked URL excluded
    with connection(settings) as conn:
        rows = conn.execute(
            "SELECT candidate_id, reason FROM feed_items WHERE section = 'curated'"
        ).fetchall()
    assert [(r["candidate_id"], r["reason"]) for r in rows] == [(1, "matches")]


async def test_build_feed_falls_back_to_similarity_on_bad_llm(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0.0, 0.0, 0.0])
        _add_candidate(conn, 1, "https://ex.com/a", "closest", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/b", "farther", [0.5, 0.5, 0, 0])
    wrote = await build_feed(settings, _FakeRerankLLM("I refuse to emit JSON"))
    # fallback ranks by similarity; the least-similar item must survive
    # normalization (the 0-score drop is reserved for LLM-zeroed ads)
    assert wrote == 2
    with connection(settings) as conn:
        top = conn.execute(
            "SELECT candidate_id FROM feed_items WHERE section = 'curated' ORDER BY rank"
        ).fetchone()
    assert top["candidate_id"] == 1


async def test_build_feed_excludes_previously_served(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0.0, 0.0, 0.0])
        _add_candidate(conn, 1, "https://ex.com/a", "day one item", [1.0, 0, 0, 0])
    assert await build_feed(settings, _FakeRerankLLM("garbage")) == 1
    with connection(settings) as conn:
        _add_candidate(conn, 2, "https://ex.com/b", "day two item", [0.9, 0.1, 0, 0])
    assert await build_feed(settings, _FakeRerankLLM("garbage")) == 1
    with connection(settings) as conn:
        latest = conn.execute(
            "SELECT candidate_id FROM feed_items WHERE cycle_ts = "
            "(SELECT value FROM meta WHERE key = 'last_cycle_ts')"
        ).fetchall()
    assert [r["candidate_id"] for r in latest] == [2]  # day-one item not repeated


async def test_gather_candidates_survives_failing_source(tmp_path, monkeypatch):
    settings = _settings(tmp_path, miniflux_token="mf")  # noqa: S106 - dummy
    init_db(settings)

    class _DeadSource:
        def __init__(self, s) -> None:
            pass

        async def fetch(self):
            raise RuntimeError("boom")

        async def aclose(self) -> None:
            pass

    class _GoodSource(_DeadSource):
        async def fetch(self):
            return [
                {"source": "miniflux", "url": "https://ok.example/1", "title": "fine"},
                {"source": "miniflux", "url": "https://ok.example/2", "title": "Anzeige: deal"},
            ]

    async def _noop_embed(settings, llm):
        return 0

    monkeypatch.setattr(candidates_mod, "HackerNewsClient", _DeadSource)
    monkeypatch.setattr(candidates_mod, "MinifluxClient", _GoodSource)
    monkeypatch.setattr(candidates_mod, "embed_pending_candidates", _noop_embed)
    new = await gather_candidates(settings, _FakeRerankLLM(""))
    assert new == 1  # good source ingested minus the ad; dead source tolerated
    with connection(settings) as conn:
        urls = [r[0] for r in conn.execute("SELECT url FROM candidates")]
    assert urls == ["https://ok.example/1"]


def test_topics_seed_select_and_unknown(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    topics = list_topics(settings)
    assert len(topics) == len(IAB_TIER1)
    assert all(not t["selected"] for t in topics)  # nothing selected by default
    set_topic(settings, "Science", True)
    set_topic(settings, "Travel", True)
    assert selected_topics(settings) == ["Science", "Travel"]
    set_topic(settings, "Science", False)
    assert selected_topics(settings) == ["Travel"]
    with pytest.raises(LookupError):
        set_topic(settings, "Astrology", True)  # not in the taxonomy
    init_db(settings)  # re-seed is idempotent and keeps selections
    assert selected_topics(settings) == ["Travel"]


async def test_gather_searxng_gated_on_selected_topics(tmp_path, monkeypatch):
    settings = _settings(tmp_path, searxng_url="http://searxng:8080")
    init_db(settings)

    class _Quiet:
        def __init__(self, s) -> None:
            pass

        async def fetch(self):
            return []

        async def aclose(self) -> None:
            pass

    class _FakeSearxng(_Quiet):
        calls: list[list[str]] = []

        async def fetch(self, topics):
            _FakeSearxng.calls.append(topics)
            return [
                {
                    "source": "searxng",
                    "url": f"https://sx.example/{t}",
                    "title": f"about {t}",
                    "topic": t,
                }
                for t in topics
            ]

    async def _noop_embed(settings, llm):
        return 0

    monkeypatch.setattr(candidates_mod, "HackerNewsClient", _Quiet)
    monkeypatch.setattr(candidates_mod, "MinifluxClient", _Quiet)
    monkeypatch.setattr(candidates_mod, "SearxngClient", _FakeSearxng)
    monkeypatch.setattr(candidates_mod, "embed_pending_candidates", _noop_embed)

    # no topics selected -> searxng never queried
    assert await gather_candidates(settings, _FakeRerankLLM("")) == 0
    assert _FakeSearxng.calls == []

    set_topic(settings, "Science", True)
    assert await gather_candidates(settings, _FakeRerankLLM("")) == 1
    assert _FakeSearxng.calls == [["Science"]]
    with connection(settings) as conn:
        row = conn.execute("SELECT source, topic FROM candidates").fetchone()
    assert (row["source"], row["topic"]) == ("searxng", "Science")


def test_topic_endpoints_and_ui_picker(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())

    listing = client.get("/topics").json()
    assert len(listing) == len(IAB_TIER1) and not any(t["selected"] for t in listing)
    assert client.post("/topics/Science", json={"selected": True}).json()["selected"] is True
    assert client.post("/topics/Astrology", json={"selected": True}).status_code == 404
    page = client.get("/ui").text
    assert "Exploring topics (1 selected)" in page
    assert 'data-name="Science" checked' in page


async def test_searxng_candidates_never_enter_curated_feed(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    set_topic(settings, "Science", True)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_candidate(conn, 1, "https://hn.example/a", "profile match", [1.0, 0, 0, 0])
        # a searxng candidate PERFECTLY aligned with the profile — the
        # strongest possible curated-leak bait
        _add_candidate(conn, 2, "https://sx.example/a", "searxng item", [1.0, 0, 0, 0])
        conn.execute("UPDATE candidates SET source = 'searxng', topic = 'Science' WHERE id = 2")
    assert await build_feed(settings, _FakeRerankLLM("garbage")) >= 1
    with connection(settings) as conn:
        curated = [
            row[0]
            for row in conn.execute("SELECT candidate_id FROM feed_items WHERE section = 'curated'")
        ]
    assert 1 in curated and 2 not in curated  # sources are per-section


async def test_searxng_client_per_topic_fault_tolerance(tmp_path):
    import httpx

    from discover_app.clients.searxng import SearxngClient

    def handler(request: httpx.Request) -> httpx.Response:
        query = dict(request.url.params)
        assert query["categories"] == "news" and query["format"] == "json"
        if query["q"] == "Science":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"url": "https://sx.example/1", "title": "ok", "content": "c" * 900},
                        {"title": "no url — skipped"},
                    ]
                },
            )
        if query["q"] == "Travel":
            return httpx.Response(200, text="<html>not json</html>")
        return httpx.Response(500)

    client = SearxngClient(_settings(tmp_path))
    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://searxng.test"
    )
    items = await client.fetch(["Science", "Travel", "Sports"])
    await client.aclose()
    # one good topic survives two broken ones; url-less rows skipped
    assert [i["url"] for i in items] == ["https://sx.example/1"]
    assert items[0]["topic"] == "Science" and len(items[0]["snippet"]) == 500


def test_topic_name_with_ampersand_roundtrip(tmp_path, monkeypatch):
    from urllib.parse import quote

    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())
    name = "Law, Government & Politics"
    resp = client.post(f"/topics/{quote(name, safe='')}", json={"selected": True})
    assert resp.status_code == 200 and resp.json()["name"] == name
    assert selected_topics(settings) == [name]


def test_candidates_topic_column_migration(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        conn.execute(
            "ALTER TABLE candidates DROP COLUMN topic"
        )  # simulate a DB from before the topic column
    init_db(settings)  # migration re-adds it
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
        assert conn.execute("SELECT topic FROM candidates").fetchone()[0] is None


async def test_ingest_skips_without_token(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path, embed_dim=4, linkwarden_token="")
    init_db(settings)
    assert await ingest.ingest_links(settings) == 0
    with connection(settings) as conn:
        # a token-less poll must not mark the backfill as done
        assert get_meta(conn, "linkwarden_backfill_done") is None


def test_render_markdown_empty(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    assert "No items yet" in render_markdown(settings)


def test_render_markdown_with_item(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO candidates(id, source, url, title, snippet) "
            "VALUES(1, 'hackernews', 'https://example.com', 'Hello World', 'snip')"
        )
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, 'relevant because', '2026-06-20T00:00:00+00:00')"
        )
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('last_cycle_ts', '2026-06-20T00:00:00+00:00')"
        )
    out = render_markdown(settings)
    assert "Hello World" in out
    assert "https://example.com" in out
    assert "relevant because" in out


class _FakeEmbedLLM:
    """LLM double that returns deterministic vectors or raises."""

    def __init__(self, dim: int = 4, fail_batch: int | None = None) -> None:
        self.dim = dim
        self.fail_batch = fail_batch
        self.call_count = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        if self.fail_batch and self.call_count == self.fail_batch:
            raise RuntimeError("embed failed")
        return [[1.0 if i == j else 0.0 for j in range(self.dim)] for i, _ in enumerate(texts)]

    async def aclose(self) -> None:
        pass


def test_settings_rejects_batch_budget_below_document_cap(tmp_path) -> None:
    with pytest.raises(ValueError, match="embed_max_batch_chars"):
        _settings(tmp_path, embed_max_chars=101, embed_max_batch_chars=100)


async def test_embed_pending_truncates_oversized_documents(tmp_path) -> None:
    settings = _settings(tmp_path, embed_max_chars=20, embed_max_batch_chars=65536)
    init_db(settings)
    with connection(settings) as conn:
        conn.execute("INSERT INTO links(id, url, embedded) VALUES(1, 'http://ok.example/', 0)")
        conn.execute(
            "INSERT INTO links(id, url, text_content, embedded) "
            "VALUES(2, 'http://big.example/', ?, 0)",
            ("x" * 5000,),
        )
        conn.execute("INSERT INTO links(id, url, embedded) VALUES(3, 'http://ok2.example/', 0)")
    llm = _FakeEmbedLLM(4)
    done = await _embed_pending("links", "vec_links", "COALESCE(text_content,'')", settings, llm)
    assert done == 3
    with connection(settings) as conn:
        embedded = conn.execute("SELECT COUNT(*) FROM links WHERE embedded = 1").fetchone()[0]
    assert embedded == 3  # oversized doc was truncated and embedded successfully


async def test_embed_pending_uses_char_budget_for_batch_size(tmp_path) -> None:
    # Use a text_expr that produces 20-char text per row.
    # With batch_budget=35, only 1 row per batch (20+20=40 > 35).
    # 6 rows -> 6 batches.
    settings = _settings(tmp_path, embed_max_chars=35, embed_max_batch_chars=35)
    init_db(settings)
    with connection(settings) as conn:
        for i in range(6):
            conn.execute(
                "INSERT INTO links(id, url, text_content, embedded) VALUES(?, ?, ?, 0)",
                (i, f"http://e.example/{i}", f"text-{i}" * 3),
            )
    llm = _FakeEmbedLLM(4)
    await _embed_pending(
        "links",
        "vec_links",
        "COALESCE(text_content,'')",
        settings,
        llm,
    )
    assert llm.call_count == 6  # 18 chars each, budget 35 => 1 per batch


async def test_embed_pending_continues_after_batch_failure(tmp_path) -> None:
    # Use a text_expr that produces 20-char text per row.
    # With batch_budget=45, only 2 rows per batch (40 chars).
    # 6 rows -> 3 batches (2+2+2); fail_batch=2 skips rows 2-3.
    settings = _settings(tmp_path, embed_max_chars=45, embed_max_batch_chars=45)
    init_db(settings)
    with connection(settings) as conn:
        for i in range(6):
            conn.execute(
                "INSERT INTO links(id, url, text_content, embedded) VALUES(?, ?, ?, 0)",
                (i, f"http://e.example/{i}", f"text-{i}" * 3),
            )
    llm = _FakeEmbedLLM(4, fail_batch=2)
    done = await _embed_pending(
        "links",
        "vec_links",
        "COALESCE(text_content,'')",
        settings,
        llm,
    )
    assert done == 4  # batch 0 (rows 0-1) + batch 2 (rows 4-5) = 4 rows
    with connection(settings) as conn:
        embedded = conn.execute("SELECT COUNT(*) FROM links WHERE embedded = 1").fetchone()[0]
    assert embedded == 4


async def test_embed_pending_full_backfill_with_oversized_mixed(tmp_path) -> None:
    """Regression test: a full Linkwarden backfill with mixed normal + oversized docs."""
    settings = _settings(
        tmp_path,
        embed_max_chars=1024,
        embed_max_batch_chars=8192,
    )
    init_db(settings)
    with connection(settings) as conn:
        for i in range(666):
            text = ("x" * 20000) if i % 100 == 0 else f"article {i}"
            conn.execute(
                "INSERT INTO links(id, url, text_content, embedded) VALUES(?, ?, ?, 0)",
                (i, f"http://e.example/{i}", text),
            )
    llm = _FakeEmbedLLM(4)
    done = await _embed_pending("links", "vec_links", "COALESCE(text_content,'')", settings, llm)
    assert done == 666  # all 666 embedded despite some 20K-char docs


async def test_embed_pending_batch_budget_below_doc_length(tmp_path) -> None:
    """Regression: batch budget smaller than a single doc must not infinite-loop.

    ``embed_max_batch_chars``=100 with a 500-char row should still succeed
    because the per-doc cap truncated it to 20 chars at this point.
    """
    settings = _settings(tmp_path, embed_max_chars=20, embed_max_batch_chars=100)
    init_db(settings)
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO links(id, url, text_content, embedded) "
            "VALUES(1, 'http://e.example/', ?, 0)",
            ("x" * 5000,),
        )
        conn.execute(
            "INSERT INTO links(id, url, text_content, embedded) "
            "VALUES(2, 'http://e2.example/', 'short', 0)",
        )
    llm = _FakeEmbedLLM(4)
    done = await _embed_pending("links", "vec_links", "COALESCE(text_content,'')", settings, llm)
    assert done == 2


# ── run-cycle status tests ──────────────────────────────────────────────────


class _QuietSource:
    async def fetch(self):
        return []

    async def aclose(self) -> None:
        pass


async def _noop_embed(*a, **k):
    return 0


async def test_run_cycle_succeeds_with_clean_stages(tmp_path, monkeypatch):
    """All stages pass → status "cycle complete", empty errors."""
    settings = _settings(tmp_path, embed_max_chars=20, embed_max_batch_chars=100)
    init_db(settings)
    monkeypatch.setattr(ingest, "LinkwardenClient", lambda s: _FakeLinkwarden({}))
    monkeypatch.setattr(ingest, "LLMClient", lambda s: _FakeLLM())
    monkeypatch.setattr(ingest, "embed_pending_links", _noop_embed)
    monkeypatch.setattr(candidates_mod, "HackerNewsClient", lambda s: _QuietSource())
    monkeypatch.setattr(candidates_mod, "MinifluxClient", lambda s: _QuietSource())
    monkeypatch.setattr(candidates_mod, "embed_pending_candidates", _noop_embed)
    result = await run_cycle(settings)
    assert result["status"] == "cycle complete"
    assert result["errors"] == []


async def test_run_cycle_reports_ingest_failure(tmp_path, monkeypatch):
    """Ingest raises → status "cycle degraded" with errors=["ingest"]."""
    settings = _settings(tmp_path, embed_max_chars=20, embed_max_batch_chars=100)
    init_db(settings)

    async def _fail_ingest(*a, **k):
        raise RuntimeError("linkwarden unreachable")

    monkeypatch.setattr("discover_app.pipeline.cycle.ingest_links", _fail_ingest)
    monkeypatch.setattr(candidates_mod, "HackerNewsClient", lambda s: _QuietSource())
    monkeypatch.setattr(candidates_mod, "MinifluxClient", lambda s: _QuietSource())
    monkeypatch.setattr(candidates_mod, "embed_pending_candidates", _noop_embed)
    result = await run_cycle(settings)
    assert result["status"] == "cycle degraded"
    assert result["errors"] == ["ingest"]


async def test_run_cycle_reports_gather_candidates_failure(tmp_path, monkeypatch):
    """gather_candidates raises → status "cycle degraded" with errors=["gather_candidates"]."""
    settings = _settings(tmp_path, embed_max_chars=20, embed_max_batch_chars=100)
    init_db(settings)
    monkeypatch.setattr(ingest, "LinkwardenClient", lambda s: _FakeLinkwarden({}))
    monkeypatch.setattr(ingest, "LLMClient", lambda s: _FakeLLM())
    monkeypatch.setattr(ingest, "embed_pending_links", _noop_embed)

    async def _fail_gather(*a, **k):
        raise RuntimeError("api down")

    monkeypatch.setattr("discover_app.pipeline.cycle.gather_candidates", _fail_gather)
    result = await run_cycle(settings)
    assert result["status"] == "cycle degraded"
    assert result["errors"] == ["gather_candidates"]


async def test_run_cycle_reports_multiple_failures(tmp_path, monkeypatch):
    """Both ingest and gather fail → errors list contains both."""
    settings = _settings(tmp_path, embed_max_chars=20, embed_max_batch_chars=100)
    init_db(settings)

    async def _fail_ingest(*a, **k):
        raise RuntimeError("ingest boom")

    async def _fail_candidates(*a, **k):
        raise RuntimeError("gather boom")

    monkeypatch.setattr("discover_app.pipeline.cycle.ingest_links", _fail_ingest)
    monkeypatch.setattr("discover_app.pipeline.cycle.gather_candidates", _fail_candidates)
    result = await run_cycle(settings)
    assert result["status"] == "cycle degraded"
    assert set(result["errors"]) == {"ingest", "gather_candidates"}


async def test_run_cycle_reports_profile_rebuild_failure(tmp_path, monkeypatch):
    """rebuild_profile raises → status "cycle degraded" with errors=["rebuild_profile"]."""
    settings = _settings(tmp_path, embed_max_chars=20, embed_max_batch_chars=100)
    init_db(settings)
    monkeypatch.setattr(ingest, "LinkwardenClient", lambda s: _FakeLinkwarden({}))
    monkeypatch.setattr(ingest, "LLMClient", lambda s: _FakeLLM())
    monkeypatch.setattr(ingest, "embed_pending_links", _noop_embed)
    monkeypatch.setattr(candidates_mod, "HackerNewsClient", lambda s: _QuietSource())
    monkeypatch.setattr(candidates_mod, "MinifluxClient", lambda s: _QuietSource())
    monkeypatch.setattr(candidates_mod, "embed_pending_candidates", _noop_embed)

    def _bad_rebuild(s):
        raise RuntimeError("k-means failed")

    monkeypatch.setattr("discover_app.pipeline.cycle.rebuild_profile", _bad_rebuild)
    result = await run_cycle(settings)
    assert result["status"] == "cycle degraded"
    assert result["errors"] == ["rebuild_profile"]


async def test_run_cycle_reports_build_feed_failure(tmp_path, monkeypatch):
    """build_feed raises → status "cycle degraded" with errors=["build_feed"]."""
    settings = _settings(tmp_path, embed_max_chars=20, embed_max_batch_chars=100)
    init_db(settings)
    monkeypatch.setattr(ingest, "LinkwardenClient", lambda s: _FakeLinkwarden({}))
    monkeypatch.setattr(ingest, "LLMClient", lambda s: _FakeLLM())
    monkeypatch.setattr(ingest, "embed_pending_links", _noop_embed)
    monkeypatch.setattr(candidates_mod, "HackerNewsClient", lambda s: _QuietSource())
    monkeypatch.setattr(candidates_mod, "MinifluxClient", lambda s: _QuietSource())
    monkeypatch.setattr(candidates_mod, "embed_pending_candidates", _noop_embed)

    async def _fail_build_feed(*a, **k):
        raise RuntimeError("rerank failed")

    monkeypatch.setattr("discover_app.pipeline.cycle.build_feed", _fail_build_feed)
    result = await run_cycle(settings)
    assert result["status"] == "cycle degraded"
    assert result["errors"] == ["build_feed"]


async def test_run_cycle_via_http_endpoint(tmp_path, monkeypatch):
    """POST /admin/run-cycle returns the proper response model."""
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path, embed_max_chars=20, embed_max_batch_chars=100)
    init_db(settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.pipeline.cycle.get_settings", lambda: settings)
    monkeypatch.setattr(ingest, "LinkwardenClient", lambda s: _FakeLinkwarden({}))
    monkeypatch.setattr(ingest, "LLMClient", lambda s: _FakeLLM())
    monkeypatch.setattr(ingest, "embed_pending_links", _noop_embed)
    monkeypatch.setattr(candidates_mod, "HackerNewsClient", lambda s: _QuietSource())
    monkeypatch.setattr(candidates_mod, "MinifluxClient", lambda s: _QuietSource())
    monkeypatch.setattr(candidates_mod, "embed_pending_candidates", _noop_embed)

    client = TestClient(app_mod.create_app())
    resp = client.post("/admin/run-cycle")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("cycle complete", "cycle degraded")
    assert isinstance(body["errors"], list)


# ── Rating tests ────────────────────────────────────────────────────────────


def test_record_rating_valid_values(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
    # First rating is "changed"
    value, changed = record_rating(settings, 1, 0.5)
    assert value == 0.5 and changed is True
    with connection(settings) as conn:
        row = conn.execute("SELECT value FROM ratings").fetchone()
    assert row["value"] == 0.5

    # Same value again is idempotent ("existing")
    value, changed = record_rating(settings, 1, 0.5)
    assert value == 0.5 and changed is False

    # Different value is a new row (idempotent on URL+value, not on candidate_id)
    value, changed = record_rating(settings, 1, 1.0)
    assert value == 1.0 and changed is True
    with connection(settings) as conn:
        count = conn.execute("SELECT COUNT(*) FROM ratings WHERE candidate_id = 1").fetchone()[0]
    assert count == 2  # two distinct values


def test_record_rating_rejects_invalid_values(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
    for bad_val in [0.3, 0.7, -0.1, 1.1, -1.5]:
        with pytest.raises(ValueError):
            record_rating(settings, 1, bad_val)


def test_record_rating_unknown_candidate(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with pytest.raises(LookupError):
        record_rating(settings, 999, 0.5)


async def test_rating_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())

    # Valid rating
    resp = client.post("/feed/1/rating", json={"value": "0.5"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "recorded"
    assert body["value"] == 0.5 and body["changed"] is True

    # Same rating again → existing
    resp = client.post("/feed/1/rating", json={"value": "0.5"})
    assert resp.json()["status"] == "existing" and resp.json()["changed"] is False

    # Different value → recorded
    resp = client.post("/feed/1/rating", json={"value": "1.0"})
    assert resp.json()["changed"] is True

    # Invalid value → 422
    assert client.post("/feed/1/rating", json={"value": "0.3"}).status_code == 422

    # Unknown candidate → 404
    assert client.post("/feed/999/rating", json={"value": "0.5"}).status_code == 404


def test_rating_in_profile_recompute(tmp_path):
    settings = _settings(tmp_path, profile_clusters=1)
    init_db(settings)
    with connection(settings) as conn:
        _add_link_vec(conn, 1, "https://a.example/1", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://b.example/1", "rated item", [0.9, 0.1, 0, 0])
    record_rating(settings, 2, 1.0)  # strong positive
    rebuild_profile(settings)
    with connection(settings) as conn:
        weight = conn.execute("SELECT weight FROM profile").fetchone()[0]
    # base 1.0 + rating 2.0 (1.0 maps to base 2.0) = 3.0
    assert abs(weight - 3.0) < 0.01


def test_negative_rating_downweights_centroid(tmp_path):
    settings = _settings(tmp_path, profile_clusters=1)
    init_db(settings)
    with connection(settings) as conn:
        _add_link_vec(conn, 1, "https://a.example/1", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://b.example/1", "neg rated", [0.9, 0.1, 0, 0])
    record_rating(settings, 2, -1.0)  # strongly negative → base -2.0
    rebuild_profile(settings)
    with connection(settings) as conn:
        weight = conn.execute("SELECT weight FROM profile").fetchone()[0]
    # base 1.0 + rating -2.0 = -1.0 → floored to 0.25
    assert weight == 0.25


def test_healthz_reports_ratings_count(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "an item", [1.0, 0, 0, 0])
    record_rating(settings, 1, 0.5)
    record_rating(settings, 1, 1.0)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())
    body = client.get("/healthz").json()
    assert body["ratings_count"] == 2


def test_ui_cards_image_summary_and_restored_state(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "Saved and upvoted", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/b", "Downvoted", [0, 1.0, 0, 0])
        _add_candidate(conn, 3, "https://ex.com/c", "Hostile image", [0, 0, 1.0, 0])
        conn.execute(
            "UPDATE candidates SET image_url = 'https://img.ex.com/a.jpg', "
            "snippet = '<![CDATA[<p>Short</p>]]>', description = 'A page description "
            "that is long enough to beat the thin feed snippet on the card.' WHERE id = 1"
        )
        conn.execute("UPDATE candidates SET image_url = 'javascript:alert(1)' WHERE id = 3")
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, 'because & why', 't1'), "
            "(1, 'curated', 2, 0.5, '', 't1'), (2, 'curated', 3, 0.4, '', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value) "
            "VALUES(1, 'ex.com/a', 'saved', 'true')"
        )
        conn.execute(
            "INSERT INTO saves(url, url_key, title, section) "
            "VALUES('https://ex.com/a', 'ex.com/a', 'Saved and upvoted', 'curated')"
        )
    record_feedback(settings, 1, "interest", "down")
    record_feedback(settings, 1, "interest", "up")  # latest vote wins
    record_feedback(settings, 2, "interest", "down")
    record_rating(settings, 1, 0.5)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())

    page = client.get("/ui").text
    # only save / up / down remain
    assert "rating" not in page and "mood" not in page and "score" not in page
    assert 'src="https://img.ex.com/a.jpg"' in page and 'referrerpolicy="no-referrer"' in page
    assert "javascript:" not in page  # non-http image URLs never render
    assert "A page description that is long enough" in page  # thin snippet replaced
    assert "because &amp; why" in page
    card1 = page[page.index('id="c1"') : page.index('id="c2"')]
    assert 'aria-label="Saved"' in card1 and 'class="vote on"' in card1
    card2 = page[page.index('id="c2"') : page.index('id="c3"')]
    assert "data-down" in card2  # downvoted card stays collapsed after reload

    item = client.get("/feed").json()["items"][0]
    assert item["image_url"] == "https://img.ex.com/a.jpg"
    assert item["summary"].startswith("A page description")
    assert item["snippet"] == "Short"  # CDATA/markup stripped from the API too


# ── feed sync ───────────────────────────────────────────────────


def _add_links(settings, urls: list[str]) -> None:
    with connection(settings) as conn:
        for i, url in enumerate(urls, start=1):
            conn.execute("INSERT INTO links(id, url) VALUES(?, ?)", (i, url))


def _status_error(status: int, text: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://miniflux.test/")
    return httpx.HTTPStatusError(
        text, request=request, response=httpx.Response(status, text=text, request=request)
    )


class _FakeMiniflux:
    """Miniflux double: per-site discovery results and a create_feed log."""

    def __init__(self, discovered: dict, create_errors: dict | None = None) -> None:
        self.discovered = discovered
        self.create_errors = create_errors or {}
        self.created: list[tuple[str, int]] = []

    async def first_category_id(self) -> int:
        return 7

    async def discover(self, url: str):
        result = self.discovered[url]
        if isinstance(result, Exception):
            raise result
        return result

    async def create_feed(self, feed_url: str, category_id: int) -> int:
        if feed_url in self.create_errors:
            raise self.create_errors[feed_url]
        self.created.append((feed_url, category_id))
        return len(self.created)

    async def aclose(self) -> None:
        pass


def test_pending_domains_threshold_exclusion_and_tried(tmp_path):
    settings = _settings(tmp_path, feed_sync_exclude=["github.com"])
    init_db(settings)
    _add_links(
        settings,
        [
            "https://www.golem.de/a",
            "https://golem.de/b",
            "https://GOLEM.de/c",
            "https://heise.de/a",
            "https://heise.de/b",
            "https://github.com/x",
            "https://github.com/y",
            "https://once.example/a",
            "https://tried.example/a",
            "https://tried.example/b",
        ],
    )
    with connection(settings) as conn:
        conn.execute("INSERT INTO feed_domains(domain, status) VALUES('tried.example', 'no_feed')")
    # www./case-insensitive merge, ranked by count, excluded/single/tried skipped
    assert pending_domains(settings) == ["golem.de", "heise.de"]
    assert pending_domains(_settings(tmp_path, feed_sync_per_cycle=1)) == ["golem.de"]


async def test_sync_feeds_records_each_outcome(tmp_path, monkeypatch):
    settings = _settings(tmp_path, miniflux_token="mf-token")  # noqa: S106 - dummy
    init_db(settings)
    _add_links(settings, [f"https://{d}/{i}" for d in "abcde" for i in range(2)])
    fake = _FakeMiniflux(
        {
            "https://a": [{"url": "https://a/feed", "title": "A", "type": "rss"}],
            "https://b": [],
            "https://c": _status_error(500, "site unreachable"),
            "https://d": [{"url": "https://d/feed", "title": "D", "type": "atom"}],
            "https://e": [{"url": "https://e/feed", "title": "E", "type": "rss"}],
        },
        create_errors={
            "https://d/feed": _status_error(400, '{"error_message":"This feed already exists."}'),
            "https://e/feed": _status_error(500, "unparsable feed"),
        },
    )
    monkeypatch.setattr(feeds_mod, "MinifluxClient", lambda s: fake)
    assert await sync_feeds(settings) == 2
    assert fake.created == [("https://a/feed", 7)]
    with connection(settings) as conn:
        rows = dict(conn.execute("SELECT domain, status FROM feed_domains").fetchall())
    assert rows == {
        "a": "subscribed",
        "b": "no_feed",
        "c": "no_feed",
        "d": "subscribed",
        "e": "failed",
    }
    # every domain is remembered, so the next cycle does no discovery at all
    assert pending_domains(settings) == []


async def test_sync_feeds_transport_error_records_nothing(tmp_path, monkeypatch):
    settings = _settings(tmp_path, miniflux_token="mf-token")  # noqa: S106 - dummy
    init_db(settings)
    _add_links(settings, ["https://a/1", "https://a/2"])
    fake = _FakeMiniflux({"https://a": httpx.ConnectError("miniflux down")})
    monkeypatch.setattr(feeds_mod, "MinifluxClient", lambda s: fake)
    with pytest.raises(httpx.ConnectError):
        await sync_feeds(settings)
    assert pending_domains(settings) == ["a"]  # retried next cycle


async def test_sync_feeds_timeout_is_recorded_not_fatal(tmp_path, monkeypatch):
    """A slow site must not abort the sync and head the list every cycle."""
    settings = _settings(tmp_path, miniflux_token="mf-token")  # noqa: S106 - dummy
    init_db(settings)
    _add_links(
        settings, ["https://a/1", "https://a/2", "https://a/3", "https://b/1", "https://b/2"]
    )
    fake = _FakeMiniflux(
        {
            "https://a": httpx.ReadTimeout("slow site"),
            "https://b": [{"url": "https://b/feed", "title": "B", "type": "rss"}],
        }
    )
    monkeypatch.setattr(feeds_mod, "MinifluxClient", lambda s: fake)
    assert await sync_feeds(settings) == 1
    with connection(settings) as conn:
        rows = dict(conn.execute("SELECT domain, status FROM feed_domains").fetchall())
    assert rows == {"a": "failed", "b": "subscribed"}


async def test_sync_feeds_uses_builtin_reader_without_miniflux(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    init_db(settings)
    _add_links(settings, ["https://a/1", "https://a/2", "https://b/1", "https://b/2"])

    def _boom(s):
        raise AssertionError("no Miniflux client without a token")

    async def _discover(client, site_url):
        return "https://a/feed.xml" if site_url == "https://a" else None

    monkeypatch.setattr(feeds_mod, "MinifluxClient", _boom)
    monkeypatch.setattr(feeds_mod, "discover_feed", _discover)
    assert await sync_feeds(settings) == 1
    with connection(settings) as conn:
        feeds = [tuple(r) for r in conn.execute("SELECT url, site FROM feeds")]
        status = dict(conn.execute("SELECT domain, status FROM feed_domains").fetchall())
    assert feeds == [("https://a/feed.xml", "a")]
    assert status == {"a": "subscribed", "b": "no_feed"}


# ── card enrichment ─────────────────────────────────────────────


def test_strip_html_and_first_image():
    raw = (
        '<![CDATA[<p> <a href="https://t.de/x"><img src="https://img.t.de/1.jpg" alt="">'
        "</a> Der Text &amp; mehr\u200b</p>]]>"
    )
    assert strip_html(raw) == "Der Text & mehr"
    assert first_image(raw) == "https://img.t.de/1.jpg"
    assert first_image('<img src="/relative.jpg">') is None
    assert strip_html(None) == "" and first_image(None) is None


def test_strip_html_entity_escaped_feed_content():
    """Some feeds deliver their content HTML-escaped a second time."""
    raw = (
        "&lt;![CDATA[&lt;p&gt; &lt;a href=&#34;https://www.tagesschau.de/x.html&#34;&gt;"
        "&lt;img src=&#34;https://images.tagesschau.de/a.jpg?width=1920&#34; alt=&#34;T&#34;"
        "&gt;&lt;/a&gt; Bedroht KI die Menschheit? &amp;quot;Ja&amp;quot;&lt;/p&gt;]]&gt;"
    )
    assert strip_html(raw) == 'Bedroht KI die Menschheit? "Ja"'
    assert first_image(raw) == "https://images.tagesschau.de/a.jpg?width=1920"
    # a 500-char cut inside a tag leaves no half tag behind
    assert strip_html('Text davor <img src="https://ex.com/a.jpg" al') == "Text davor"
    # stored rows from before the fix: the markup-only snippet yields to the description
    assert card_summary(raw[:300], "Was hinter den Warnungen steckt") == (
        "Was hinter den Warnungen steckt"
    )


def test_page_meta_and_card_summary():
    page = (
        "<head><meta content='/img/og.jpg' property='og:image'>"
        '<meta name="twitter:image" content="https://cdn.ex/tw.jpg">'
        '<meta name="description" content="Plain &amp; simple"></head>'
    )
    assert page_meta(page, "https://ex.com/news/1") == (
        "https://ex.com/img/og.jpg",  # relative og:image resolved against the page
        "Plain & simple",
    )
    assert page_meta("<head></head>", "https://ex.com/") == (None, None)
    assert card_summary("", None) == ""


def test_card_summary_whole_sentences():
    """1-3 complete sentences, never cut mid-word."""
    three = (
        "Der erste Satz ist kurz. Der zweite Satz bringt den Text über zwei Zeilen hinaus. "
        "Ein dritter Satz wird nicht mehr gebraucht."
    )
    assert card_summary(three, None) == (
        "Der erste Satz ist kurz. Der zweite Satz bringt den Text über zwei Zeilen hinaus."
    )
    # a source cut mid-sentence loses the unfinished tail ...
    cut = "Die KI schreibt mit. Die Möglichkeiten künstlicher Intelligenz sind für Sc"
    # ... and a description with a fuller complete sentence wins over the stub
    desc = "In Singapur sollen Schüler lernen, KI zu nutzen, ohne ihr das Denken zu überlassen."
    assert card_summary(cut, desc) == desc
    assert card_summary(cut, None) == "Die KI schreibt mit."
    # a period inside closing quotes still ends the sentence
    assert (
        card_summary(
            "Messages containing “Microslop.” were blocked. People then started testing…", None
        )
        == "Messages containing “Microslop.” were blocked."
    )
    assert card_summary(
        "Sie sagte „Nein.“ Danach war Ruhe im Saal und im ganzen Haus der …", None
    ) == ("Sie sagte „Nein.“")
    # search-engine snippets mark their cut with "..."
    assert card_summary("Radio waves were found. It reveals its ...", None) == (
        "Radio waves were found."
    )
    # abbreviations followed by lowercase do not split a sentence
    assert card_summary("Das gilt z.B. für Schulen und Hochschulen im ganzen Land.", None) == (
        "Das gilt z.B. für Schulen und Hochschulen im ganzen Land."
    )
    # a publisher-cut description loses its cut sentence too
    assert card_summary(None, "Er kam. Und dann sah er die …") == "Er kam."
    # only a cut sentence exists: shown once, ending in a single ellipsis
    assert card_summary("GM and Ford lost share, according to a ...", None) == (
        "GM and Ford lost share, according to a…"
    )
    # no sentence end anywhere: cut at a word boundary with an ellipsis
    words = "wort " * 80
    out = card_summary(words, None)
    assert out.endswith("…") and len(out) <= 241 and " wor…" not in out


async def test_fetch_meta_reads_head_and_tolerates_failures():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ok":
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text='<head><meta property="og:image" content="https://i.ex/a.jpg">'
                '<meta property="og:description" content="Desc"></head><body>x</body>',
            )
        if request.url.path == "/pdf":
            return httpx.Response(200, headers={"content-type": "application/pdf"}, text="%PDF")
        return httpx.Response(403)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await fetch_meta(client, "https://ex.com/ok") == ("https://i.ex/a.jpg", "Desc")
        assert await fetch_meta(client, "https://ex.com/pdf") == (None, None)
        assert await fetch_meta(client, "https://ex.com/blocked") == (None, None)
        assert await fetch_meta(client, "javascript:alert(1)") == (None, None)


async def test_fetch_meta_reads_the_charset_the_page_declares():
    """itmedia.co.jp: Shift_JIS, named only in a <meta> tag."""
    text = "7割程度がRyzen"
    pages = {
        "/sjis": f'<head><meta http-equiv="content-type" content="text/html;charset=shift_jis">'
        f'<meta property="og:description" content="{text}"></head>'.encode("shift_jis"),
        # says Latin-1 and is UTF-8, as before
        "/wrong": f'<head><meta charset="iso-8859-1">'
        f'<meta property="og:description" content="{text}"></head>'.encode(),
        "/unknown": b'<head><meta charset="x-nope">'
        b'<meta property="og:description" content="caf\xe9"></head>',
    }

    def handler(request: httpx.Request) -> httpx.Response:
        headers = {"content-type": "text/html"}
        return httpx.Response(200, headers=headers, content=pages[request.url.path])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert (await fetch_meta(client, "https://ex.com/sjis"))[1] == text
        assert (await fetch_meta(client, "https://ex.com/wrong"))[1] == text
        assert (await fetch_meta(client, "https://ex.com/unknown"))[1] == "caf\ufffd"


_JA_HTML = (
    '<html><head><meta charset="utf-8"><title>アキバCPU勢力図</title></head><body><article>'
    + "".join(
        f"<p>{n}軒目の店でCPUの売れ行きを尋ねると、おおむね7割がRyzenだったという。"
        "年末に向けて限定セットも登場した、と店員は話している。</p>"
        for n in range(1, 11)
    )
    + "</article>{dialog}</body></html>"
)


def test_reader_leaves_a_consent_dialog_out_of_the_text():
    from discover_app.pipeline.articles import body_lang
    from discover_app.reader import extract_article

    def paragraphs(text: str) -> str:
        return "".join(f"<p>{text} This is point {n}.</p>" for n in range(40))

    legal = paragraphs("Vendors want your permission to use your data for ads. You can choose.")
    dialog = f'<div class="root"><div role="dialog" style="display:none">{legal}</div></div>'
    body = extract_article(_JA_HTML.replace("{dialog}", dialog), "https://ex.jp/a")
    assert "10軒目の店" in body and "Vendors" not in body
    assert body_lang(body) == "ja"
    # an article shown in a dialog is still the article
    text = paragraphs("The new chip is faster than the last one, the maker said.")
    shown = f'<html><body><div role="dialog"><article>{text}</article></div></body></html>'
    assert "The new chip" in extract_article(shown, "https://ex.com/a")


def test_reader_keeps_an_article_the_extractor_misses_without_the_dialog(monkeypatch):
    """tbsnews.net: with its consent dialogs taken out of the page, the
    extractor found no article at all."""
    from discover_app import reader

    legal = "".join(
        f"<p>Purpose {n}</p><p>Vendors want your permission to use your personal data for "
        f"advertising and for the measurement of content, point {n}.</p>"
        for n in range(20)
    )
    story = "".join(
        f"<p>The maker said on day {n} that the new chip is faster than the last one.</p>"
        for n in range(12)
    )
    page = (
        f"<html><body><article>{story}<p>Reuters</p></article>"
        f'<div role="dialog">{legal}<p>Reuters</p></div></body></html>'
    )
    tree = reader.trafilatura.load_html(page)
    main = reader.etree.fromstring(f"<main>{story}<p>Reuters</p><p>By us</p>{legal}</main>")
    monkeypatch.setattr(reader, "_main_text", lambda tree, url: None)
    kept = ["".join(el.itertext()) for el in reader._without_dialogs(tree, main, "https://ex.com")]
    assert len(kept) == 14 and kept[-2:] == ["Reuters", "By us"]
    # nothing but the dialog: no article
    main = reader.etree.fromstring(f"<main>{legal}</main>")
    tree = reader.trafilatura.load_html(page)
    assert reader._without_dialogs(tree, main, "https://ex.com") is None


async def test_enrich_feed_marks_items_and_keeps_source_image(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/page", "has og", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/none", "no og", [0, 1.0, 0, 0])
        _add_candidate(conn, 3, "https://ex.com/old", "not served now", [0, 0, 1.0, 0])
        conn.execute("UPDATE candidates SET image_url = 'https://feed.ex/img.jpg' WHERE id = 2")
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, '', 't2'), (1, 'broad', 2, 0.5, '', 't2'), "
            "(0, 'curated', 3, 0.9, '', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't2')")
    fetched: list[str] = []

    async def _fake_fetch(client, url):
        fetched.append(url)
        return ("https://ex.com/og.jpg", "Desc") if url.endswith("/page") else (None, None)

    monkeypatch.setattr(enrich_mod, "fetch_meta", _fake_fetch)
    assert await enrich_feed(settings) == 2
    assert sorted(fetched) == ["https://ex.com/none", "https://ex.com/page"]
    with connection(settings) as conn:
        rows = {
            r["id"]: (r["image_url"], r["description"], r["enriched"])
            for r in conn.execute("SELECT id, image_url, description, enriched FROM candidates")
        }
    assert rows[1] == ("https://ex.com/og.jpg", "Desc", 1)
    assert rows[2] == ("https://feed.ex/img.jpg", None, 1)  # source image kept
    assert rows[3] == (None, None, 0)  # only the current cycle is fetched
    assert await enrich_feed(settings) == 0  # each page is fetched once


def test_ui_link_target_same_tab_by_default(tmp_path, monkeypatch):
    """Articles open in the feed's tab unless LINK_TARGET=new."""
    from fastapi.testclient import TestClient
    from pydantic import ValidationError

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "An article", [1.0, 0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, '', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    page = TestClient(app_mod.create_app()).get("/ui").text
    assert 'href="/read/1" rel="noreferrer">' in page
    assert 'target="_blank"' not in page

    new_tab = _settings(tmp_path, link_target="new")
    monkeypatch.setattr(app_mod, "get_settings", lambda: new_tab)
    page = TestClient(app_mod.create_app()).get("/ui").text
    assert 'rel="noopener noreferrer" target="_blank"' in page

    with pytest.raises(ValidationError):
        _settings(tmp_path, link_target="popup")


# ── Reader view ─────────────────────────────────────────────────

_ARTICLE = (
    "<html><head><title>T</title></head><body><nav>Home | News</nav><article>"
    "<h1>An article</h1>"
    + "".join(
        f"<p>Paragraph {i} of the story, with <b>bold</b> words and a "
        f'<a href="https://ex.com/x">link</a> and enough text to count as prose.</p>'
        for i in range(8)
    )
    + "<h2>A section</h2><p>&lt;script&gt;alert(1)&lt;/script&gt; stays text.</p>"
    '<img src="https://tracker.ex/pixel.gif"><script>alert(2)</script>'
    "<ul><li>one</li><li>two</li></ul></article><footer>Footer</footer></body></html>"
)


def _post_page(body: str, title: str, post: str) -> str:
    return (
        f'<html><head><meta property="og:title" content="{title}">'
        f'<meta property="og:description" content="{post}"></head>'
        f"<body><main>{body}</main></body></html>"
    )


_BEFORE = "The new model runs in our app now. It needs 8 GB of memory. " * 5
_LINKED = "NOTICE: the release tool removed 55 files on its own. Please wait for the update."
_AFTER = "The app should be stable again. Thank you all for the patience. " * 5


def test_a_linked_post_comes_before_the_thread_around_it():
    from discover_app.reader import extract_blocks

    url = "https://social.example/ann/status/2"
    body = (
        f"<p>{_BEFORE}</p><p>84</p><p>1,199</p><p>{_LINKED}</p><p>And thanks!</p>"
        f"<p>55</p><p>Dec 19, 2026 · 4:01 PM UTC</p><p>2,485</p><p>{_AFTER}</p><p>9,605</p>"
    )
    page = _post_page(body, "Ann (@ann)", f"{_LINKED}\n\nAnd thanks!")
    assert extract_blocks(page, url) == [
        f"<p>{_LINKED}</p>",
        "<p>And thanks!</p>",
        "<h2>Thread</h2>",
        f"<p>{_BEFORE.strip()}</p>",
        f"<p>{_AFTER.strip()}</p>",
    ]
    # an article keeps its order, also when its description stands in its text
    article = extract_blocks(_post_page(body, "What Ann (@ann) said about it", _LINKED), url)
    assert article[0] == f"<p>{_BEFORE.strip()}</p>"
    # and so does a page that does not hold the post
    other = extract_blocks(_post_page(body, "Ann (@ann)", "A post that is not here."), url)
    assert other == article


def test_a_linked_post_is_found_in_a_list_and_by_its_first_words():
    from lxml import etree

    from discover_app.reader import _post_first

    main = etree.fromstring(
        f"<main><p>{_BEFORE}</p><head>Conversation</head><list><item>{_LINKED} More of it.</item>"
        f"<item>{_AFTER}</item></list><p>@bob@social.example</p></main>"
    )
    _post_first(main, _LINKED[:70] + "…")
    assert [el.tag for el in main] == ["p", "head", "p", "list"]
    assert main[0].text == f"{_LINKED} More of it."
    assert [item.text for item in main[3]] == [_AFTER]


def test_extract_article_reads_past_a_list_of_other_stories():
    """A page whose <main> holds the article and then a section of teasers,
    each one a link: trafilatura returns the teasers. The article is read
    from the page without its blocks of links."""
    import trafilatura

    from discover_app.reader import _drop_link_blocks, _main_text, extract_blocks

    page = (pathlib.Path(__file__).parent / "fixtures" / "related_after_article.html").read_text()
    url = "https://ex.com/a"
    assert _main_text(trafilatura.load_html(page), url) is None  # the library alone
    blocks = extract_blocks(page, url)
    assert blocks is not None and len(blocks) >= 14
    assert not any("href" in block for block in blocks)

    # a paragraph with links in it is no block of links; a menu is
    tree = trafilatura.load_html(
        "<html><body><div id='text'><p>"
        + "A sentence of the article that runs on for a while. " * 4
        + "<a href='/1'>one</a> <a href='/2'>two</a> <a href='/3'>three</a></p></div>"
        "<ul id='menu'>"
        + "".join(f"<li><a href='/{n}'>A section of the site, no. {n}</a></li>" for n in range(4))
        + "</ul></body></html>"
    )
    assert _drop_link_blocks(tree)
    assert tree.xpath("//div[@id='text']") and not tree.xpath("//ul")
    assert not _drop_link_blocks(tree)


def test_extract_article_is_escaped_and_image_free():
    from discover_app.reader import extract_article

    body = extract_article(_ARTICLE, "https://ex.com/a", "An article")
    assert "<p>Paragraph 0 of the story, with <strong>bold</strong> words" in body
    assert "<h2>A section</h2>" in body
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body
    assert "<script" not in body and "alert(2)" not in body
    assert "<img" not in body and "tracker.ex" not in body and "href" not in body
    assert "<ul><li>one</li><li>two</li></ul>" in body
    assert "An article" not in body  # the repeated headline is dropped
    assert extract_article("<html><body><p>Subscribe to read.</p></body></html>", "u") is None
    # a page without an article (e.g. a video page): long, but no sentences
    menu = " ".join(f"Rubrik{i} Untermenü einblenden" for i in range(80))
    nav = f"<html><body><main><p>{menu}</p></main></body></html>"
    assert extract_article(nav, "https://ex.de/video-1") is None
    # charset only in <meta>: the raw bytes are decoded by trafilatura, not as UTF-8
    latin = (
        '<html><head><meta charset="iso-8859-1"></head><body><article><p>'
        + "Grüße aus München, schöne Straße. " * 20
        + "</p></article></body></html>"
    ).encode("latin-1")
    assert "Grüße aus München" in extract_article(latin, "https://ex.de/a")


def test_extract_article_drops_headings_without_text():
    """A forum renders only the posts on screen: the others keep their
    author line and nothing else, and a "Load more" line ends the page."""
    from discover_app.reader import _without_empty_heads, extract_article

    post = "<p>" + "This is what the post says about the licence change. " * 6 + "</p>"
    page = (
        "<html><body><article>"
        f"<h2>Post by ann</h2>{post}<h2>Post by bob</h2><h2>Post by cid</h2>"
        f"<h3>Empty part</h3><h2>Section</h2><h3>Part</h3>{post}</article></body></html>"
    )
    body = extract_article(page, "https://forum.ex/t/1", "A thread")
    assert "<h2>Post by ann</h2>" in body
    assert "<h2>Section</h2>\n<h3>Part</h3>" in body
    for gone in ("bob", "cid", "Empty part"):
        assert gone not in body
    # trafilatura keeps the trailing ones of a real page; they go too
    tail = ["<p>Text.</p>", "<h2>Post by dan</h2>", "<h2>Load more posts below</h2>"]
    assert _without_empty_heads(tail) == ["<p>Text.</p>"]


_PLAIN = """
OpenSSH 10.6 was released on 2026-10-06. It is available from the
mirrors listed at <a href="https://www.openssh.com/">https://www.openssh.com/</a>.

Recently the OpenSSH team have received a large number of security
bug reports, many of which are findings from AI models or made with
AI assistance. We very much welcome these reports.

** We have seen a number of cases where a security bug identified
** by AI tools is subsequently independently discovered by a
** different researcher.

Future deprecation notice
-------------------------

 * scp(1): begin deprecating the -R flag, which is used to perform a
   remote-to-remote copy by executing scp on a remote host. This
   option is a fragile optimisation.

 * sshd(8): support for platforms that do not allow file descriptor
   passing will be removed in a future release. It is <rare>.

Checksums:
==========

 - SHA1 (openssh-10.6.tar.gz) = 854863c04cd28242d73ac6c3ee9c37fa756f1a2f
 - SHA1 (openssh-10.6p1.tar.gz) = 9c78838ec07af14aff54f3755ac56ce6812452a9
"""


def test_extract_article_reflows_plain_text():
    """Hard-wrapped plain text in <pre> stays plain text, but its soft line
    breaks are joined so that it wraps to the screen."""
    from discover_app.reader import extract_article

    # one <pre> with a link inside: trafilatura flattens that to a quote
    # unless it is marked as code first
    page = (
        "<html><body><h2>Release notes</h2><hr><h3>OpenSSH 10.6</h3><pre>"
        + _PLAIN.replace("<rare>", "&lt;rare&gt;")
        + "</pre><hr><h3>OpenSSH 10.5</h3><pre>"
        + _PLAIN.replace("<rare>", "&lt;rare&gt;").replace("10.6", "10.5")
        + "</pre></body></html>"
    )
    body = extract_article(page, "https://ex.org/releasenotes.html#10.6", "OpenSSH 10.6")
    assert "<blockquote>" not in body and "<pre>" not in body
    assert body.count('<div class="plain">') == 2
    block = body.split('<div class="plain">')[1]
    lines = re.findall(r"<span[^>]*>.*?</span>", block)
    assert (
        "<span>OpenSSH 10.6 was released on 2026-10-06. It is available from the "
        "mirrors listed at https://www.openssh.com/.</span>"
    ) in lines
    assert (
        "<span>Recently the OpenSSH team have received a large number of security "
        "bug reports, many of which are findings from AI models or made with "
        "AI assistance. We very much welcome these reports.</span>"
    ) in lines
    # a quote prefix repeats on each line: kept once
    assert (
        '<span style="--h:3">** We have seen a number of cases where a security bug '
        "identified by AI tools is subsequently independently discovered by a "
        "different researcher.</span>"
    ) in lines
    # a heading keeps its underline, which never wraps
    assert "<span>Future deprecation notice</span>" in lines
    assert '<span class="rule">-------------------------</span>' in lines
    # list items: one line each, hanging under their text
    assert (
        '<span style="--h:3"> * scp(1): begin deprecating the -R flag, which is used to '
        "perform a remote-to-remote copy by executing scp on a remote host. This "
        "option is a fragile optimisation.</span>"
    ) in lines
    assert any("It is &lt;rare&gt;.</span>" in line for line in lines)
    assert any(line.startswith('<span style="--h:3"> - SHA1 (openssh-10.6.tar') for line in lines)
    assert any(line.startswith('<span style="--h:3"> - SHA1 (openssh-10.6p1') for line in lines)
    # blank lines stay paragraph breaks
    assert "<span></span>" in block and "\n" not in block.split("</div>")[0]


def test_extract_article_keeps_code_as_code():
    from discover_app.reader import extract_article

    code = "".join(
        f"int f{i}(int x) {{\n    return x + {i}; /* add it. Then return. */\n}}\n"
        for i in range(20)
    )
    page = _ARTICLE.replace("<h2>A section</h2>", f"<h2>A section</h2><pre>{code}</pre>")
    body = extract_article(page, "https://ex.com/a", "An article")
    assert "<pre><code>int f0(int x) {\n    return x + 0;" in body
    assert 'class="plain"' not in body


_DIAGRAM = """
FTL                                   Linux
┌────────────────────────────────┐    ┌────────────────────────────────┐
│┏━━━━━━━━━━━━━┓  ┏━━━━━━━━━━━━━┓│    │┏━━━━━━━━━━━━━┓  ┏━━━━━━━━━━━━━┓│
│┃             ┃  ┃             ┃│    │┃             ┃  ┃             ┃│
│┃    Linux    ┃  ┃    Linux    ┃│    │┃    Linux    ┃  ┃    Linux    ┃│
│┃   Process   ┃  ┃   Process   ┃│    │┃   Process   ┃  ┃   Process   ┃│
│┃             ┃  ┃             ┃│    │┃             ┃  ┃             ┃│
│┃╌╌╌╌╌ Linux system calls ╌╌╌╌╌┃│    │┗━━━━━━━━━━━━━┛  ┗━━━━━━━━━━━━━┛│
│┃                              ┃│    └────────────────────────────────┘
│┃         Userspace OS         ┃│    ╌╌╌╌╌╌╌╌ Linux's interface ╌╌╌╌╌╌╌
│┃   (Process, VFS, TCP, ...)   ┃│    ╔════════════════════════════════╗
│┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛│    ║                                ║
└────────────────────────────────┘    ║          Linux Kernel          ║
╌╌╌╌╌╌╌ minimal interface ╌╌╌╌╌╌╌╌    ║                                ║
╔════════════════════════════════╗    ║   process, fork/exec, memory,  ║
║           FTL Kernel           ║    ║     signals, TCP/IP, /proc,    ║
║    vCPU, memory, drivers, ...  ║    ║       /dev, drivers ...        ║
╚════════════════════════════════╝    ╚════════════════════════════════╝
"""


def test_extract_article_keeps_diagrams_as_they_are():
    """A diagram has labels with full stops, but its lines are not prose:
    it stays <pre> line for line."""
    from discover_app.reader import extract_article

    page = _ARTICLE.replace("<h2>A section</h2>", f"<h2>A section</h2><pre>{_DIAGRAM}</pre>")
    body = extract_article(page, "https://ex.com/a", "An article")
    assert 'class="plain"' not in body
    assert "<pre><code>" + _DIAGRAM.replace("'", "&#x27;") + "</code></pre>" in body


def _page_with_pictures(pictures: str) -> str:
    text = "".join(
        f"<p>Paragraph {i} of the story, with enough words in it to count as prose.</p>"
        for i in range(8)
    )
    end = "<p>The last words.</p></article></body></html>"
    return f"<html><body><article><h1>T</h1>{text}{pictures}{end}"


def test_extract_article_shows_pictures_with_their_captions():
    """A picture stands where the text talks about it, its caption
    under it and nowhere else."""
    from discover_app.reader import extract_article

    body = extract_article(
        _page_with_pictures(
            # a gallery keeps each caption twice; the picture links to its file
            '<div class="gallery"><div class="item"><a href="/img/island.jpg">'
            '<img src="/img/island-640.jpg" alt="A &quot;cutout&quot;" width="640" height="331" '
            'aria-labelledby="c1"></a><div class="lightbox-caption" id="c1">The smaller island.'
            '<div class="caption-credit">Sam Axon</div></div></div>'
            '<div class="gallery-caption"><span>The smaller island.</span> <span>Sam Axon</span>'
            "</div></div>"
            # lazy loading: the address is in data-src
            '<figure><img src="data:image/gif;base64,R0lGOD" data-src="https://cdn.ex.com/b.png">'
            "<figcaption>A chart of <b>speed</b></figcaption></figure>"
        ),
        "https://ex.com/a",
    )
    assert (
        '<figure><img src="https://ex.com/img/island-640.jpg" alt="A &quot;cutout&quot;" '
        'loading="lazy" referrerpolicy="no-referrer" onload="checkFig(this)" '
        'onerror="dropFig(this)"><figcaption>The smaller island. Sam Axon</figcaption></figure>'
    ) in body
    assert body.count("The smaller island.") == 1 and body.count("Sam Axon") == 1
    assert '<img src="https://cdn.ex.com/b.png"' in body
    assert "<figcaption>A chart of speed</figcaption>" in body and "data:image" not in body
    assert "aiblinxfigure" not in body
    # the pictures stand between the paragraphs they stood between
    assert body.index("Paragraph 7") < body.index("<figure>") < body.index("The last words.")


def test_a_quotes_figcaption_is_text():
    """A quote's figure names the speaker in its <figcaption>: that stays."""
    from lxml import html as lxml_html

    from discover_app.reader import _captions

    tree = lxml_html.fromstring(
        "<html><body><article><figure><blockquote>We said so.</blockquote>"
        "<figcaption>Ada, the founder</figcaption></figure>"
        '<figure><img src="/a.jpg"><figcaption>A picture</figcaption></figure>'
        "</article></body></html>"
    )
    assert [el.text for el in _captions(tree)] == ["A picture"]


def test_extract_article_leaves_out_pictures_that_are_not_the_articles():
    from discover_app.reader import extract_article

    body = extract_article(
        _page_with_pictures(
            '<img src="/title-640x360.jpg?w=640" alt="The title image" width="640">'
            '<img src="/avatar.jpg" alt="The author" width="48" height="48">'
            '<img src="/logo.svg" alt="Logo" width="300">'
            '<img srcset=" , /x.jpg 2x" alt="A broken srcset" width="300">'
            '<img src="javascript:alert(1)" alt="Not a picture" width="300">'
            '<a href="/shop"><img src="/ad.jpg" alt="Buy this" width="300"></a>'
            '<div class="related"><img src="/other.jpg" alt="Another story" width="300">'
            '<p><a href="/other-story">Another story</a></p></div>'
            '<figure><img src="/gone.jpg" width="1" height="1">'
            "<figcaption>Words about a picture that is not shown.</figcaption></figure>"
            # text outside a paragraph, behind a picture
            '<img src="/kept.jpg" alt="Kept" width="300">Loose words after the picture.'
        ),
        "https://ex.com/a",
        image="https://cdn.ex.com/title.jpg?w=1200",
    )
    assert body.count("<figure>") == 1 and '<img src="https://ex.com/kept.jpg"' in body
    assert "Words about a picture" not in body
    assert "<p>Loose words after the picture.</p>" in body


def _reader_app(tmp_path, monkeypatch, url="https://ex.com/a"):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, url, "An article", [1.0, 0, 0, 0])
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    return settings, TestClient(app_mod.create_app(), follow_redirects=False)


def _counts(settings):
    with connection(settings) as conn:
        return {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]  # noqa: S608
            for t in ("feedback", "saves", "candidates", "meta")
        }


def test_reader_page_has_actions_and_records_nothing(tmp_path, monkeypatch):

    settings, client = _reader_app(tmp_path, monkeypatch)

    async def fake_fetch(url, timeout_s, proxy=None):
        assert url == "https://ex.com/a"
        return _ARTICLE.encode()

    monkeypatch.setattr("discover_app.article.load_html", fake_fetch)
    before = _counts(settings)
    resp = client.get("/read/1")
    assert resp.status_code == 200
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert resp.headers["cache-control"] == "no-store"
    page = resp.text
    assert "<h1>An article</h1>" in page and "Paragraph 7 of the story" in page
    assert '<article class="card" data-id="1" data-section="curated">' in page
    assert 'onclick="save(this)"' in page and "vote(this, 'down')" in page
    assert 'href="https://ex.com/a" rel="noreferrer">Open the original page' in page
    assert _counts(settings) == before  # no read event, no cache: no tracking

    client.post("/feed/1/interest", json={"value": "up"})
    assert 'class="vote on"' in client.get("/read/1").text


def test_title_images_are_links():
    """A card's picture opens the reader; the reader's picture opens the original."""
    from discover_app.ui import _card, render_reader

    item = {
        "candidate_id": 1,
        "url": "https://ex.com/a",
        "title": "An article",
        "image_url": "https://ex.com/a.jpg",
    }
    card = _card(item, new_tab=False)
    assert '<a class="hero-link" href="/read/1" rel="noreferrer" tabindex="-1"' in card
    assert 'target="_blank" tabindex="-1"' in _card(item, new_tab=True)
    assert "hero-link" not in _card({**item, "image_url": None}, new_tab=False)

    page = render_reader({**item, "id": 1}, "<p>Text.</p>", False, None, False)
    assert '<a class="hero-link" href="https://ex.com/a" rel="noreferrer" tabindex="-1"' in page
    # a dropped picture takes its link with it
    assert "(img.closest('.hero-link') || img).remove()" in page


def test_theme_button_shows_sun_in_dark_mode():
    """The toggle holds moon and sun; CSS shows the sun in dark mode."""
    from discover_app.ui import render_page, render_reader

    reader = render_reader(
        {"id": 1, "url": "https://ex.com/a", "title": "T"}, "<p>Text.</p>", False, None, False
    )
    for page in (render_page([]), reader):
        assert "__THEMEBTN__" not in page
        assert page.count('class="icon-btn theme-btn"') == 1
        assert '<svg class="moon"' in page and '<svg class="sun"' in page
        assert ':root[data-theme="dark"] .theme-btn .sun { display: block; }' in page


def test_reader_font_size_buttons():
    """A- / A+ step the article size, which is remembered per device."""
    from discover_app.ui import render_reader

    page = render_reader(
        {"id": 1, "url": "https://ex.com/a", "title": "T"}, "<p>Text.</p>", False, None, False
    )
    assert 'id="smaller" onclick="fontSize(-1)"' in page
    assert 'id="larger" onclick="fontSize(1)"' in page
    assert "localStorage.getItem('readerSize')" in page
    assert "function dropFig(img)" in page and ".article figure img" in page
    assert "localStorage.setItem('readerSize', size)" in page
    assert "font-size: var(--reader-size, 19px)" in page
    # set in <head>, before the article is painted
    assert page.index("--reader-size', size") < page.index("<body>")


def test_reader_falls_back_to_the_original(tmp_path, monkeypatch):

    _, client = _reader_app(tmp_path, monkeypatch)

    async def no_page(url, timeout_s, proxy=None):
        return None

    monkeypatch.setattr("discover_app.article.load_html", no_page)
    resp = client.get("/read/1")
    assert resp.status_code == 302 and resp.headers["location"] == "https://ex.com/a"

    async def teaser(url, timeout_s, proxy=None):
        return b"<html><body><p>Subscribe to keep reading.</p></body></html>"

    monkeypatch.setattr("discover_app.article.load_html", teaser)
    assert client.get("/read/1").headers["location"] == "https://ex.com/a"
    assert client.get("/read/99").status_code == 404


def test_reader_rejects_non_http_urls(tmp_path, monkeypatch):
    _, client = _reader_app(tmp_path, monkeypatch, url="javascript:alert(1)")
    assert client.get("/read/1").status_code == 404


def test_reader_visits_stay_out_of_the_access_log():
    import logging

    from discover_app.reader import hide_reads_from_access_log

    hide_reads_from_access_log()
    hide_reads_from_access_log()  # idempotent
    access = logging.getLogger("uvicorn.access")
    assert len(access.filters) == 1

    def record(path):
        return logging.LogRecord(
            "uvicorn.access",
            logging.INFO,
            "",
            0,
            '%s - "%s %s HTTP/%s" %d',
            ("1.2.3.4:5", "GET", path, "1.1", 200),
            None,
        )

    assert not access.filter(record("/read/12"))
    assert access.filter(record("/ui"))


# ── Linkwarden optional ─────────────────────────────────────────


def _no_linkwarden(tmp_path, **overrides) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path, embed_dim=4, **overrides)


async def test_capture_without_linkwarden_saves_locally(tmp_path):
    settings = _no_linkwarden(tmp_path)
    assert not settings.linkwarden_enabled
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a?utm_source=x", "Kept story", [1.0, 0, 0, 0])
        conn.execute("UPDATE candidates SET image_url = 'https://img.ex/a.jpg' WHERE id = 1")

    class _Boom:
        async def create_link(self, *a, **k):
            raise AssertionError("Linkwarden must not be called when not connected")

    assert await capture_candidate(settings, 1, _Boom()) == {
        "status": "saved",
        "linkwarden_id": None,
    }
    assert (await capture_candidate(settings, 1, _Boom()))["status"] == "already_saved"
    with connection(settings) as conn:
        save = conn.execute("SELECT * FROM saves").fetchone()
        events = conn.execute("SELECT COUNT(*) FROM feedback WHERE axis = 'saved'").fetchone()[0]
    assert save["url_key"] == "ex.com/a" and save["title"] == "Kept story"
    assert save["image_url"] == "https://img.ex/a.jpg" and save["embedding"] is not None
    assert save["linkwarden_id"] is None and events == 1


async def test_push_local_saves_when_linkwarden_connected_later(tmp_path):
    local = _no_linkwarden(tmp_path)
    init_db(local)
    with connection(local) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "Only local", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/b", "Also bookmarked", [0, 1.0, 0, 0])
    await capture_candidate(local, 1)
    await capture_candidate(local, 2)

    connected = _settings(tmp_path)  # same DB, now with a Linkwarden token
    with connection(connected) as conn:
        conn.execute("INSERT INTO links(id, url) VALUES(77, 'https://www.ex.com/b/')")
    writer = _FakeLinkwardenWriter()
    assert await push_local_saves(connected, writer) == 1
    assert [c["url"] for c in writer.created] == ["https://ex.com/a"]  # b already there
    with connection(connected) as conn:
        ids = dict(conn.execute("SELECT url_key, linkwarden_id FROM saves").fetchall())
    assert ids == {"ex.com/a": 4711, "ex.com/b": 77}
    assert await push_local_saves(connected, writer) == 0  # never pushed twice


def test_profile_from_saves_and_upvotes_without_links(tmp_path):
    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    assert rebuild_profile(settings) == 0  # nothing kept yet: no profile
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "saved", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/b", "upvoted", [0, 1.0, 0, 0])
        _add_candidate(conn, 3, "https://ex.com/c", "up then down", [0, 0, 1.0, 0])
        conn.execute(
            "INSERT INTO saves(url, url_key, title, embedding) "
            "SELECT url, 'ex.com/a', title, embedding FROM candidates WHERE id = 1"
        )
    record_feedback(settings, 2, "interest", "up")
    record_feedback(settings, 3, "interest", "up")
    record_feedback(settings, 3, "interest", "down")  # latest vote wins: not a profile point
    assert rebuild_profile(settings) == 2
    with connection(settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM profile").fetchone()[0] == 2


async def test_build_feed_publishes_exploring_alone_without_profile(tmp_path):
    settings = _no_linkwarden(tmp_path, feed_size=10, broad_ratio=0.3)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://hn.example/a", "hn story", [1.0, 0, 0, 0])
        for i in range(12):
            _add_candidate(conn, 10 + i, f"https://sx.example/{i}", f"sx {i}", [0, 1.0, 0, 0])
            conn.execute(
                "UPDATE candidates SET source='searxng', topic='Science' WHERE id=?", (10 + i,)
            )
    # no profile and no topics: nothing to publish, no cycle marker
    assert await build_feed(settings, _FakeRerankLLM("garbage")) == 0
    set_topic(settings, "Science", True)
    assert await build_feed(settings, _FakeRerankLLM("garbage")) == 10
    with connection(settings) as conn:
        sections = [r[0] for r in conn.execute("SELECT section FROM feed_items")]
        assert get_meta(conn, "last_cycle_ts") is not None
    assert sections == ["broad"] * 10  # Exploring takes every slot until there's a profile


def test_pending_domains_include_saves_and_upvotes(tmp_path):
    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        for url in ["https://kept.example/1", "https://kept.example/2"]:
            conn.execute(
                "INSERT INTO saves(url, url_key, title) VALUES(?, ?, 't')", (url, norm_url(url))
            )
        _add_candidate(conn, 1, "https://voted.example/a", "a", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://www.voted.example/b", "b", [1.0, 0, 0, 0])
    record_feedback(settings, 1, "interest", "up")
    record_feedback(settings, 2, "interest", "up")
    assert sorted(pending_domains(settings)) == ["kept.example", "voted.example"]


def test_ui_start_state_and_saved_list_without_linkwarden(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())

    page = client.get("/ui").text  # brand-new install: nothing at all
    assert "Your feed learns from what you keep" in page
    assert "Start by picking a few topics" in page
    assert "Connect it and your bookmarks shape this feed" in page
    assert "Nothing saved yet" in page

    with connection(settings) as conn:
        _add_candidate(conn, 5, "https://sx.example/x", "Exploring story", [0, 1.0, 0, 0])
        conn.execute("UPDATE candidates SET source='searxng', topic='Science' WHERE id=5")
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'broad', 5, 0.0, 'exploring: Science', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
    set_topic(settings, "Science", True)
    assert client.post("/feed/5/save").json()["status"] == "saved"
    page = client.get("/ui").text
    # Exploring opens first while "For you" is empty
    assert 'aria-selected="true" data-panel="broad"' in page
    assert '<section class="panel" id="curated" hidden>' in page
    assert 'aria-label="Saved"' in page
    assert "Saved · 1" in page and ">Exploring story</a>" in page
    assert "Kept on this server" in page


def test_init_db_backfills_saved_list_from_earlier_saves(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "Saved before #42", [1.0, 0, 0, 0])
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value, embedding) "
            "SELECT 1, 'ex.com/a', 'saved', 'explicit', embedding FROM candidates WHERE id = 1"
        )
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value) "
            "VALUES(NULL, 'gone.example/x', 'saved', 'implicit')"  # candidate already pruned
        )
    init_db(settings)
    init_db(settings)  # idempotent
    with connection(settings) as conn:
        rows = conn.execute("SELECT url, title, linkwarden_id FROM saves ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [
        ("https://ex.com/a", "Saved before #42", 0),
        ("https://gone.example/x", None, 0),
    ]


async def test_mirror_tags_skipped_when_linkwarden_disconnected(tmp_path):
    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        conn.execute("INSERT INTO links(id, url) VALUES(9, 'https://ex.com/a')")  # left over

    class _Boom:
        async def get_link(self, *a):
            raise AssertionError("no Linkwarden calls without a token")

    assert await mirror_facet_tags(settings, "ex.com/a", _Boom()) is False


# ── onboarding: imports, setup, login, home screen ──────────────

_BOOKMARKS_HTML = """<!DOCTYPE NETSCAPE-Bookmark-file-1>
<DL><p>
  <DT><H3>Tech</H3>
  <DL><p>
    <DT><A HREF="https://www.heise.de/news/ki-1.html" ADD_DATE="1">KI &amp; Recht</A>
    <DT><A HREF="https://example.org/a" ICON="data:x">Example <b>A</b></A>
  </DL><p>
  <DT><A HREF="javascript:alert(1)">Bookmarklet</A>
  <DT><A HREF="place:sort=8">Recent</A>
  <DT><a href='http://example.org/a'>Same page again</a>
</DL>"""


def _app_client(monkeypatch, settings):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.auth.get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.pipeline.output.get_settings", lambda: settings)
    return app_mod, TestClient(app_mod.create_app())


def test_parse_imports():
    assert parse_bookmarks_html(_BOOKMARKS_HTML) == [
        ("https://www.heise.de/news/ki-1.html", "KI & Recht"),
        ("https://example.org/a", "Example A"),
        ("http://example.org/a", "Same page again"),
    ]
    assert parse_url_list("see https://a.example/x, and (https://b.example/y).\nftp://no") == [
        "https://a.example/x",
        "https://b.example/y",
    ]
    assert opml_feed_count('<outline type="rss" xmlUrl="https://x/feed"/><outline/>') == 1


def test_setup_import_bookmarks_and_urls(tmp_path, monkeypatch):
    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    _, client = _app_client(monkeypatch, settings)
    resp = client.post("/setup/import", json={"kind": "bookmarks", "content": _BOOKMARKS_HTML})
    assert resp.status_code == 200
    assert resp.json()["added"] == 2 and resp.json()["skipped"] == 1  # http/https same page
    assert (
        client.post(
            "/setup/import", json={"kind": "bookmarks", "content": "<p>no links</p>"}
        ).status_code
        == 422
    )

    async def _fake_meta(client, url):
        return None, f"About {url}"

    monkeypatch.setattr("discover_app.importers.fetch_meta", _fake_meta)
    resp = client.post(
        "/setup/import",
        json={"kind": "urls", "content": "https://c.example/1\nhttps://example.org/a"},
    ).json()
    assert (resp["added"], resp["skipped"]) == (1, 1)
    with connection(settings) as conn:
        rows = conn.execute("SELECT url_key, title, description, source FROM imports").fetchall()
    assert sorted(tuple(r) for r in rows) == [
        ("c.example/1", None, "About https://c.example/1", "urls"),
        ("example.org/a", "Example A", None, "bookmarks"),
        ("heise.de/news/ki-1.html", "KI & Recht", None, "bookmarks"),
    ]


def test_setup_import_opml_via_miniflux(tmp_path, monkeypatch):
    opml = '<opml><body><outline xmlUrl="https://x.example/feed"/></body></opml>'
    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    app_mod, client = _app_client(monkeypatch, settings)
    with_mf = _no_linkwarden(tmp_path, miniflux_token="mf")  # noqa: S106 - dummy
    monkeypatch.setattr(app_mod, "get_settings", lambda: with_mf)
    imported: list[str] = []

    class _FakeMf:
        def __init__(self, settings):
            pass

        async def import_opml(self, text):
            imported.append(text)

        async def aclose(self):
            pass

    monkeypatch.setattr(app_mod, "MinifluxClient", _FakeMf)
    resp = client.post("/setup/import", json={"kind": "opml", "content": opml})
    assert resp.json()["message"] == "Subscribed to 1 feeds in Miniflux." and imported == [opml]


def test_setup_page_build_and_status(tmp_path, monkeypatch):
    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    app_mod, client = _app_client(monkeypatch, settings)
    page = client.get("/setup").text
    assert "The feed learns from 0 pages so far" in page
    assert "Import OPML feeds" in page  # the built-in reader takes OPML too
    assert "Build my feed" in page and "Not connected" in page
    ran: list[bool] = []

    async def _fake_cycle():
        ran.append(True)
        with connection(settings) as conn:
            conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
        return {"status": "cycle complete", "errors": []}

    monkeypatch.setattr(app_mod, "run_cycle", _fake_cycle)
    assert client.post("/setup/build").status_code == 202
    status = client.get("/setup/status").json()
    assert ran == [True] and status["has_feed"] is True and status["running"] is False
    # once a feed exists, the open endpoint no longer starts model runs
    assert client.post("/setup/build").status_code == 409
    assert "Open the feed" in client.get("/setup").text


def test_optional_password(tmp_path, monkeypatch):
    open_settings = _no_linkwarden(tmp_path)
    init_db(open_settings)
    _, client = _app_client(monkeypatch, open_settings)
    assert client.get("/ui").status_code == 200  # no password: open, as before
    assert client.get("/", follow_redirects=False).headers["location"] == "/ui"

    locked = _no_linkwarden(tmp_path, app_password="hunter2")  # noqa: S106 - test value
    _, client = _app_client(monkeypatch, locked)
    page = client.get("/ui", headers={"accept": "text/html"}, follow_redirects=False)
    assert page.status_code == 303 and page.headers["location"] == "/login?next=/ui"
    assert client.post("/feed/1/save").status_code == 401
    for path in ("/healthz", "/manifest.webmanifest", "/icons/icon-192.png", "/login"):
        assert client.get(path).status_code == 200, path
    assert client.get("/feed.atom").status_code == 401
    token = feed_token(locked)
    assert client.get(f"/feed.atom?token={token}").status_code == 200
    assert client.post("/login", json={"password": "nope"}).status_code == 401
    assert client.post("/login", json={"password": "hunter2"}).status_code == 200
    assert client.get("/ui").status_code == 200  # session cookie now set


def test_manifest_and_icons_are_real(tmp_path, monkeypatch):
    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    _, client = _app_client(monkeypatch, settings)
    manifest = client.get("/manifest.webmanifest").json()
    assert manifest["display"] == "standalone" and manifest["start_url"] == "/ui"
    for icon in manifest["icons"]:
        png = client.get(icon["src"])
        assert png.headers["content-type"] == "image/png"
        assert png.content.startswith(b"\x89PNG")
    assert 'rel="manifest"' in client.get("/ui").text
    assert client.get("/icons/nope.png").status_code == 404


async def test_ensure_miniflux_token_creates_key_once(tmp_path, monkeypatch):
    settings = _no_linkwarden(
        tmp_path,
        miniflux_admin_user="admin",
        miniflux_admin_password="pw",  # noqa: S106
    )
    init_db(settings)
    created: list[str] = []

    async def _fake_create(settings, description):
        created.append(description)
        return "new-key"

    monkeypatch.setattr(mf_key_mod, "create_api_key", _fake_create)
    first = await ensure_miniflux_token(settings)
    again = await ensure_miniflux_token(settings)
    assert first.miniflux_token == again.miniflux_token == "new-key"  # noqa: S105 - dummy
    assert len(created) == 1
    explicit = _no_linkwarden(tmp_path, miniflux_token="mine")  # noqa: S106
    assert (await ensure_miniflux_token(explicit)).miniflux_token == "mine"  # noqa: S105
    assert (await ensure_miniflux_token(_no_linkwarden(tmp_path))).miniflux_token == ""


def test_imports_join_profile(tmp_path):
    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    store_imports(settings, [{"url": "https://ex.com/a", "title": "A"}], "bookmarks")
    assert rebuild_profile(settings) == 0  # not embedded yet
    with connection(settings) as conn:
        conn.execute(
            "UPDATE imports SET embedded = 1, embedding = ?",
            (sqlite_vec.serialize_float32([1.0, 0, 0, 0]),),
        )
    assert rebuild_profile(settings) == 1


# ── inference presets ───────────────────────────────────────────


def test_openrouter_preset_fills_only_unset_llm_settings(tmp_path):
    preset = Settings(_env_file=None, data_dir=tmp_path, openrouter_api_key="or-key")
    assert preset.llm_base_url == "https://openrouter.ai/api/v1"
    assert preset.llm_token == "or-key"  # noqa: S105 - dummy
    assert preset.llm_chat_model == "google/gemini-2.5-flash-lite"
    assert preset.llm_embed_model == "nvidia/nemotron-3-embed-1b:free"
    assert preset.embed_dim == 2048 and preset.llm_embed_input_type == ""
    assert preset.rerank_enabled
    mine = Settings(
        _env_file=None,
        data_dir=tmp_path,
        openrouter_api_key="or-key",
        llm_embed_model="baai/bge-m3",
        embed_dim=1024,
        llm_chat_model="",
    )
    assert mine.llm_embed_model == "baai/bge-m3" and mine.embed_dim == 1024
    assert mine.llm_chat_model == "" and not mine.rerank_enabled  # free: no chat model
    assert mine.llm_base_url == "https://openrouter.ai/api/v1"
    plain = Settings(_env_file=None, data_dir=tmp_path)
    assert plain.llm_base_url == "https://integrate.api.nvidia.com/v1"  # untouched


async def test_build_feed_without_chat_model_ranks_by_similarity(tmp_path):
    settings = _settings(tmp_path, llm_chat_model="")
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_candidate(conn, 1, "https://hn.example/a", "close", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://hn.example/b", "farther", [0.6, 0.8, 0, 0])

    class _NoChat(_FakeRerankLLM):
        async def chat(self, *a, **k):
            raise AssertionError("no chat call without a chat model")

    assert await build_feed(settings, _NoChat("")) == 2
    with connection(settings) as conn:
        rows = conn.execute("SELECT candidate_id, reason FROM feed_items ORDER BY rank").fetchall()
    assert [tuple(r) for r in rows] == [(1, ""), (2, "")]


def test_empty_env_vars_fall_back_to_defaults_and_presets(tmp_path, monkeypatch):
    """Compose passes every setting as ${VAR:-}: empty must mean "not set"."""
    for name in ("LLM_BASE_URL", "LLM_CHAT_MODEL", "EMBED_DIM", "SEARXNG_URL", "LLM_RERANK"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    settings = Settings(_env_file=None, data_dir=tmp_path)
    assert settings.llm_base_url == "https://openrouter.ai/api/v1"
    assert settings.embed_dim == 2048 and settings.llm_rerank is True
    assert settings.searxng_url == ""  # Exploring stays off until SearXNG is set up
    monkeypatch.setenv("LLM_RERANK", "false")  # the free preset
    assert not Settings(_env_file=None, data_dir=tmp_path).rerank_enabled


def test_embed_input_type_derived_from_endpoint(tmp_path, monkeypatch):
    """An empty LLM_EMBED_INPUT_TYPE keeps meaning "send none" off NVIDIA."""
    monkeypatch.setenv("LLM_EMBED_INPUT_TYPE", "")
    monkeypatch.setenv("LLM_BASE_URL", "http://gpu-box:8082/v1")
    assert Settings(_env_file=None, data_dir=tmp_path).llm_embed_input_type == ""
    monkeypatch.delenv("LLM_BASE_URL")
    nim = Settings(_env_file=None, data_dir=tmp_path)  # default endpoint: hosted NIM
    assert nim.llm_embed_input_type == "passage"
    monkeypatch.setenv("LLM_EMBED_INPUT_TYPE", "query")
    assert Settings(_env_file=None, data_dir=tmp_path).llm_embed_input_type == "query"


# ── built-in feed reader ────────────────────────────────────────

_RSS = """<?xml version="1.0"?><rss version="2.0"><channel><title>Ex</title>
<item><title>Fresh &amp; new</title><link>https://ex.com/fresh</link>
<description>&lt;p&gt;&lt;img src="https://img.ex/f.jpg"&gt;Body text here.&lt;/p&gt;</description>
<pubDate>__NOW__</pubDate></item>
<item><title>Old</title><link>https://ex.com/old</link>
<pubDate>Mon, 01 Jan 2024 10:00:00 +0000</pubDate></item>
<item><title>No link</title></item>
</channel></rss>"""


async def test_builtin_reader_discovers_and_reads_feeds(tmp_path, monkeypatch):
    from email.utils import format_datetime

    from discover_app.clients import rss as rss_mod

    now = format_datetime(datetime.now(UTC))
    pages = {
        "https://site.example": (
            200,
            "text/html",
            '<head><link rel="alternate" type="application/rss+xml" href="/rss"></head>',
        ),
        "https://site.example/rss": (200, "application/rss+xml", _RSS.replace("__NOW__", now)),
        "https://bare.example": (200, "text/html", "<head></head>"),
        "https://bare.example/feed.xml": (200, "text/xml", '<?xml version="1.0"?><feed>'),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url).rstrip("/")
        status, ctype, body = pages.get(url, (404, "text/plain", ""))
        return httpx.Response(status, headers={"content-type": ctype}, text=body)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        assert await rss_mod.discover_feed(client, "https://site.example") == (
            "https://site.example/rss"
        )
        assert await rss_mod.discover_feed(client, "https://bare.example") == (
            "https://bare.example/feed.xml"
        )  # common path fallback
        assert await rss_mod.discover_feed(client, "https://none.example") is None

    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    assert rss_mod.subscribe(settings, "https://site.example/rss", "site.example")
    assert not rss_mod.subscribe(settings, "https://site.example/rss")  # once
    real_client = httpx.AsyncClient
    monkeypatch.setattr(rss_mod.httpx, "AsyncClient", lambda **kw: real_client(transport=transport))
    items = await rss_mod.fetch_feeds(settings)
    assert [i["url"] for i in items] == ["https://ex.com/fresh"]  # old + linkless dropped
    fresh = items[0]
    assert fresh["source"] == "rss" and fresh["title"] == "Fresh & new"
    assert fresh["snippet"] == "Body text here."
    assert fresh["image_url"] == "https://img.ex/f.jpg"


def test_opml_import_without_miniflux_goes_to_builtin_reader(tmp_path, monkeypatch):
    opml = (
        '<opml><body><outline xmlUrl="https://x.example/feed"/>'
        '<outline xmlUrl="https://y.example/rss"/></body></opml>'
    )
    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    _, client = _app_client(monkeypatch, settings)
    resp = client.post("/setup/import", json={"kind": "opml", "content": opml})
    assert resp.status_code == 200 and resp.json()["added"] == 2
    with connection(settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM feeds").fetchone()[0] == 2


# ── embedding-model change: re-embed in place ───────────────────────────────


def _vec(dim: int, first: float = 1.0) -> bytes:
    return sqlite_vec.serialize_float32([first] + [0.0] * (dim - 1))


def test_model_change_keeps_data_backs_up_and_resets_vectors(tmp_path):
    old = Settings(_env_file=None, data_dir=tmp_path, llm_embed_model="old-embedder", embed_dim=4)
    init_db(old)
    with connection(old) as conn:
        conn.execute(
            "INSERT INTO links(id, url, name, embedded, embedding) "
            "VALUES(1, 'https://ex.com/l', 'Bookmark', 1, ?)",
            (_vec(4),),
        )
        conn.execute("INSERT INTO vec_links(rowid, embedding) VALUES(1, ?)", (_vec(4),))
        _add_candidate(conn, 2, "https://ex.com/c", "Candidate", [1.0, 0, 0, 0])
        conn.execute(
            "INSERT INTO saves(url, url_key, title, embedding) "
            "VALUES('https://ex.com/s', 'ex.com/s', 'Saved page', ?)",
            (_vec(4),),
        )
        conn.execute(
            "INSERT INTO imports(url, url_key, title, source, embedded, embedding) "
            "VALUES('https://ex.com/i', 'ex.com/i', 'Imported', 'bookmarks', 1, ?)",
            (_vec(4),),
        )
        _add_centroid(conn, [1.0, 0, 0, 0])
    record_feedback(old, 2, "interest", "up")
    set_topic(old, "Science", True)

    new = Settings(_env_file=None, data_dir=tmp_path, llm_embed_model="new-embedder", embed_dim=8)
    init_db(new)  # used to refuse to start; now migrates
    backups = list(tmp_path.glob("discover.db.before-old-embedder@4-*"))
    assert len(backups) == 1
    b = sqlite3.connect(backups[0])  # the backup still has the old vectors
    assert b.execute("SELECT embedding IS NOT NULL FROM saves").fetchone()[0] == 1
    b.close()
    with connection(new) as conn:
        assert get_meta(conn, "embed_model") == "new-embedder"
        assert get_meta(conn, "embed_dim") == "8"
        for table in ("links", "imports", "candidates"):
            assert (
                conn.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE embedded = 0 AND embedding IS NULL"  # noqa: S608
                ).fetchone()[0]
                == 1
            ), table
        assert conn.execute("SELECT COUNT(*) FROM saves WHERE embedding IS NULL").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM profile").fetchone()[0] == 0
        # data that exists only here survived
        assert conn.execute("SELECT title FROM saves").fetchone()[0] == "Saved page"
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 1
        # vec tables were recreated at the new width
        conn.execute("INSERT INTO vec_links(rowid, embedding) VALUES(1, ?)", (_vec(8),))
    assert selected_topics(new) == ["Science"]
    init_db(new)  # a second start is a no-op: no further backup
    assert len(list(tmp_path.glob("discover.db.before-*"))) == 1


async def test_embed_pending_signals_uses_stored_text(tmp_path):
    settings = _no_linkwarden(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "Candidate title", [1.0, 0, 0, 0])
        conn.execute(
            "INSERT INTO saves(url, url_key, title) VALUES('https://ex.com/s', 'ex.com/s', 'Saved')"
        )
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value) VALUES"
            "(1, 'ex.com/a', 'interest', 'up'), (NULL, 'gone.example/x', 'interest', 'down'),"
            "(NULL, 'ex.com/a', 'mood', 'happy')"
        )
        conn.execute(
            "INSERT INTO opens(candidate_id, url, section) "
            "VALUES(NULL, 'read.example/y', 'curated')"
        )
    seen: list[str] = []

    class _Rec:
        async def embed(self, texts):
            seen.extend(texts)
            return [[1.0, 0, 0, 0] for _ in texts]

    assert await embed_pending_signals(settings, _Rec()) == 4  # mood feedback skipped
    assert "Saved https://ex.com/s" in seen
    assert any(t.startswith("Candidate title") for t in seen)
    assert "gone.example/x" in seen  # pruned candidate: falls back to the URL
    assert "read.example/y" in seen  # a read story, too
    assert await embed_pending_signals(settings, _Rec()) == 0  # nothing pending


# ── Exploring stays separate from the interest profile ──────────


def _serve(conn, cid: int, section: str, cycle: str = "t1") -> None:
    conn.execute(
        "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
        "VALUES(?, ?, ?, 0.0, '', ?)",
        (cid, section, cid, cycle),
    )


class _FakeLinkwardenCollections(_FakeLinkwardenWriter):
    def __init__(self) -> None:
        super().__init__()
        self.lookups = 0

    async def find_or_create_collection(self, name):
        self.lookups += 1
        return {"Exploring": 99, "Archive": 77}[name]


async def test_exploring_save_goes_to_its_own_collection(tmp_path):
    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/curated", "c", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/explore", "e", [0, 1.0, 0, 0])
        _add_candidate(conn, 3, "https://ex.com/explore2", "e2", [0, 0, 1.0, 0])
        _serve(conn, 1, "curated")
        _serve(conn, 2, "broad")
        _serve(conn, 3, "broad")
    fake = _FakeLinkwardenCollections()
    await capture_candidate(settings, 1, linkwarden=fake)
    await capture_candidate(settings, 2, linkwarden=fake)
    await capture_candidate(settings, 3, linkwarden=fake)
    assert [c["collection_id"] for c in fake.created] == [17, 99, 99]
    assert fake.lookups == 1  # found/created once, then remembered
    with connection(settings) as conn:
        assert dict(conn.execute("SELECT url_key, section FROM saves").fetchall()) == {
            "ex.com/curated": "curated",
            "ex.com/explore": "broad",
            "ex.com/explore2": "broad",
        }
        assert {r[0] for r in conn.execute("SELECT section FROM feedback")} == {"curated", "broad"}
    # a configured id wins over the lookup
    configured = _settings(tmp_path, linkwarden_explore_collection_id=5)
    from discover_app.pipeline.feedback import explore_collection

    assert await explore_collection(configured, fake) == 5


def test_exploring_feedback_stays_out_of_the_profile(tmp_path):
    from discover_app.pipeline.profile import _centroid_weights, _load_profile_vectors

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/c-up", "c", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/b-up", "b", [0, 1.0, 0, 0])
        _add_candidate(conn, 3, "https://ex.com/b-save", "b2", [0, 0, 1.0, 0])
        _serve(conn, 1, "curated")
        _serve(conn, 2, "broad")
        _serve(conn, 3, "broad")
        blob = sqlite_vec.serialize_float32
        # a bookmark in the main collection, one in Exploring, one not yet re-polled
        conn.execute(
            "INSERT INTO links(id, url, embedding, collection_id) "
            "VALUES(1, 'https://m.ex/1', ?, 17)",
            (blob([0, 0, 0, 1.0]),),
        )
        conn.execute(
            "INSERT INTO links(id, url, embedding, collection_id) "
            "VALUES(2, 'https://x.ex/2', ?, 99)",
            (blob([0, 1.0, 1.0, 0]),),
        )
        conn.execute(
            "INSERT INTO links(id, url, embedding) VALUES(3, 'https://m.ex/3', ?)",
            (blob([1.0, 1.0, 0, 0]),),
        )
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('linkwarden_explore_collection_id', '99')"
        )
    record_feedback(settings, 1, "interest", "up")
    record_feedback(settings, 2, "interest", "up")
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO saves(url, url_key, embedding, section) VALUES('https://ex.com/b-save', "
            "'ex.com/b-save', ?, 'broad')",
            (blob([0, 0, 1.0, 0]),),
        )
        vectors = _load_profile_vectors(conn, 4, {99})
        kept = {tuple(np.round(v, 3)) for v in vectors}
        assert kept == {(0, 0, 0, 1.0), (1.0, 1.0, 0, 0), (1.0, 0, 0, 0)}
        # no Exploring collection yet: every link counts (NULL collection too)
        assert len(_load_profile_vectors(conn, 4, None)) == 4
        centroids = np.eye(4, dtype=np.float32)
        weights = _centroid_weights(conn, centroids, 30.0, 0.0)
    assert weights[0] > 1.0  # the curated upvote
    assert weights[1] == 1.0 and weights[2] == 1.0  # Exploring votes/saves: untouched


def test_stories_read_in_the_reader_weigh_lightly_on_their_cluster(tmp_path):
    from discover_app.pipeline.feedback import record_open
    from discover_app.pipeline.profile import _centroid_weights

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        for cid in (1, 2, 3, 4):
            vec = [0.0] * 4
            vec[cid - 1] = 1.0
            _add_candidate(conn, cid, f"https://ex.com/{cid}", f"t{cid}", vec)
    record_open(settings, 1, "curated")
    record_open(settings, 2, "curated")
    record_feedback(settings, 2, "interest", "down", "curated")  # the vote wins
    record_open(settings, 3, "broad")  # Exploring reads stay out of "For you"
    assert not record_open(settings, 1, "curated")  # once per story
    with connection(settings) as conn:
        weights = _centroid_weights(conn, np.eye(4, dtype=np.float32), 30.0, 0.0, 0.1)
        off = _centroid_weights(conn, np.eye(4, dtype=np.float32), 30.0, 0.0)
    assert weights[0] == pytest.approx(1.1, abs=1e-3)
    assert weights[1] < 1.0 and weights[2] == 1.0 and weights[3] == 1.0
    assert off[0] == 1.0


def test_pending_domains_ignore_exploring(tmp_path):
    settings = _settings(tmp_path, feed_sync_min_links=1)
    init_db(settings)
    with connection(settings) as conn:
        conn.execute("INSERT INTO links(id, url, collection_id) VALUES(1, 'https://keep.de/a', 17)")
        conn.execute("INSERT INTO links(id, url, collection_id) VALUES(2, 'https://fun.de/a', 99)")
        conn.execute(
            "INSERT INTO saves(url, url_key, section) "
            "VALUES('https://fun2.de/a', 'fun2.de/a', 'broad')"
        )
        conn.execute(
            "INSERT INTO feedback(url, axis, value, section) "
            "VALUES('fun3.de/a', 'interest', 'up', 'broad')"
        )
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('linkwarden_explore_collection_id', '99')"
        )
    assert pending_domains(settings) == ["keep.de"]


def test_exploring_picks_follow_exploring_taste(tmp_path):
    import random

    from discover_app.pipeline.broad import pick_broad_items

    settings = _settings(tmp_path, epsilon=0.0)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://sx.example/liked", "liked", [0, 1.0, 0, 0])
        _serve(conn, 1, "broad")
        # newest first: 12 is unlike the taste, 11 is close to it
        _add_candidate(conn, 11, "https://sx.example/close", "close", [0, 0.9, 0.1, 0])
        _add_candidate(conn, 12, "https://sx.example/far", "far", [0, 0, 0, 1.0])
        conn.execute("UPDATE candidates SET source='searxng', topic='Science'")
    record_feedback(settings, 1, "interest", "up")
    with connection(settings) as conn:
        picks = pick_broad_items(conn, settings, ["Science"], slots=1, rng=random.Random(1))  # noqa: S311
        assert [p["id"] for p in picks] == [11]
        # ε = 1: always the newest story, taste ignored
        explore = _settings(tmp_path, epsilon=1.0)
        picks = pick_broad_items(conn, explore, ["Science"], slots=1, rng=random.Random(1))  # noqa: S311
        assert [p["id"] for p in picks] == [12]


# ── Promote: an Exploring story becomes a main interest ─────────


class _FakeLinkwardenMovable(_FakeLinkwardenCollections):
    """Keeps the one created link's state so a move can be observed."""

    async def create_link(self, url, name, collection_id, tags=None):
        await super().create_link(url, name, collection_id, tags)
        self.link = {
            "id": 4711,
            "url": url,
            "collectionId": collection_id,
            "collection": {"id": collection_id, "ownerId": 1, "name": "x"},
            "tags": [],
        }
        return {"id": 4711, "url": url}

    async def update_link(self, link):
        self.link = link
        return await super().update_link(link)


async def test_promote_unsaved_exploring_item_saves_to_main(tmp_path):
    from discover_app.pipeline.feedback import promote_candidate

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/e", "e", [0, 1.0, 0, 0])
        _serve(conn, 1, "broad")
    fake = _FakeLinkwardenMovable()
    assert await promote_candidate(settings, 1, linkwarden=fake) == {
        "status": "promoted",
        "linkwarden_id": 4711,
    }
    assert [c["collection_id"] for c in fake.created] == [17]
    assert fake.lookups == 0  # the Exploring collection is not needed
    with connection(settings) as conn:
        assert conn.execute("SELECT section FROM saves").fetchone()[0] == "curated"
        assert conn.execute("SELECT section FROM feedback").fetchone()[0] == "curated"


async def test_promote_moves_an_exploring_save(tmp_path):
    from discover_app.pipeline.feedback import promote_candidate
    from discover_app.pipeline.profile import _load_profile_vectors

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/e", "e", [0, 1.0, 0, 0])
        _serve(conn, 1, "broad")
    fake = _FakeLinkwardenMovable()
    await capture_candidate(settings, 1, linkwarden=fake)
    assert fake.link["collectionId"] == 99
    with connection(settings) as conn:  # the next poll mirrors the link
        conn.execute(
            "INSERT INTO links(id, url, embedding, collection_id) "
            "VALUES(4711, 'https://ex.com/e', ?, 99)",
            (sqlite_vec.serialize_float32([0, 1.0, 0, 0]),),
        )
        assert len(_load_profile_vectors(conn, 4, {99})) == 0  # not an interest yet

    result = await promote_candidate(settings, 1, linkwarden=fake)
    assert result == {"status": "promoted", "linkwarden_id": 4711}
    moved = fake.updated[-1]
    assert moved["collectionId"] == 17 and moved["collection"] == {"id": 17, "ownerId": 1}
    assert len(fake.created) == 1  # moved, not created again
    with connection(settings) as conn:
        assert conn.execute("SELECT section FROM saves").fetchone()[0] == "curated"
        assert conn.execute("SELECT section FROM feedback").fetchone()[0] == "curated"
        assert conn.execute("SELECT collection_id FROM links").fetchone()[0] == 17
        assert len(_load_profile_vectors(conn, 4, {99})) == 1  # now it shapes "For you"
    await promote_candidate(settings, 1, linkwarden=fake)
    assert len(fake.updated) == 1  # idempotent: already in the main collection


def test_promote_button_only_on_exploring(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    set_topic(settings, "Science", True)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/c", "curated", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/b", "broad", [0, 1.0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, '', 't1'), (0, 'broad', 2, 0.0, '', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    page = TestClient(app_mod.create_app()).get("/ui").text
    curated = page[page.index('id="c1"') : page.index("</article>", page.index('id="c1"'))]
    broad = page[page.index('id="c2"') : page.index("</article>", page.index('id="c2"'))]
    assert "promote(this)" not in curated and "promote(this)" in broad
    assert 'aria-label="Promote to your main interests"' in broad


# ── Reader: video pages play in the reader ──────────────────────


def _video_page(ld: str = "", meta: str = "") -> bytes:
    menu = " ".join(f"Rubrik{i} Untermenü" for i in range(80))  # no prose on the page
    return (
        f"<html><head>{meta}<script type='application/ld+json'>{ld}</script></head>"
        f"<body><main><p>{menu}</p></main></body></html>"
    ).encode()


def test_find_video_sources():
    from discover_app.reader import find_video

    ld = (
        '{"@graph": [{"@type": "WebPage"}, {"@type": "VideoObject", '
        '"contentUrl": "https://cdn.ex/v.webxxl.h264.mp4", '
        '"thumbnailUrl": ["https://img.ex/p.jpg"], '
        '"description": "Kurz erklärt", "duration": "PT2M14S", '
        '"author": {"name": "Oliver Sallet, ARD Berlin, tagesschau, Das Erste"}}]}'
    )
    assert find_video(_video_page(ld)) == {
        "src": "https://cdn.ex/v.webxxl.h264.mp4",
        "poster": "https://img.ex/p.jpg",
        "description": "Kurz erklärt",
        "duration": "2:14",
        "author": "Oliver Sallet, ARD Berlin",
    }
    og = (
        '<meta property="og:video" content="https://cdn.ex/clip">'
        '<meta property="og:video:type" content="video/mp4">'
        '<meta property="og:image" content="https://img.ex/o.jpg">'
    )
    assert find_video(_video_page(meta=og))["src"] == "https://cdn.ex/clip"
    # iframe players and HLS streams are not played in the reader
    youtube = '{"@type": "VideoObject", "embedUrl": "https://www.youtube.com/embed/x"}'
    hls = '{"@type": "VideoObject", "contentUrl": "https://cdn.ex/master.m3u8"}'
    html_player = (
        '<meta property="og:video" content="https://ex.de/video~player.html">'
        '<meta property="og:video:type" content="text/html">'
    )
    assert find_video(_video_page(youtube)) is None
    assert find_video(_video_page(hls)) is None
    assert find_video(_video_page(meta=html_player)) is None


def test_reader_redirects_at_once_when_the_build_found_no_article(tmp_path, monkeypatch):
    settings, client = _reader_app(tmp_path, monkeypatch)

    async def no_fetch(url, timeout_s, proxy=None):
        raise AssertionError("a page checked unreadable is not fetched again")

    monkeypatch.setattr("discover_app.article.load_html", no_fetch)
    with connection(settings) as conn:
        conn.execute("INSERT INTO page_checks(candidate_id, readable) VALUES(1, 0)")
    resp = client.get("/read/1")
    assert resp.status_code == 302 and resp.headers["location"] == "https://ex.com/a"


def test_reader_redirects_at_once_when_the_preparation_found_no_article(tmp_path, monkeypatch):
    # the build could not load the page (a bot wall while the proxy is down):
    # nothing is known, so there is no page_checks row, only the empty article
    settings, client = _reader_app(tmp_path, monkeypatch)

    async def no_fetch(url, timeout_s, proxy=None):
        raise AssertionError("a page the preparation got nothing from is not fetched again")

    monkeypatch.setattr("discover_app.article.load_html", no_fetch)
    with connection(settings) as conn:
        conn.execute("INSERT INTO articles(candidate_id) VALUES(1)")
    resp = client.get("/read/1")
    assert resp.status_code == 302 and resp.headers["location"] == "https://ex.com/a"


def test_reader_plays_a_prepared_video_page(tmp_path, monkeypatch):
    # prepared without a body, but the build's check found a page to show
    settings, client = _reader_app(tmp_path, monkeypatch)
    ld = '{"@type": "VideoObject", "contentUrl": "https://cdn.ex/v.mp4"}'

    async def video_page(url, timeout_s, proxy=None):
        return _video_page(ld)

    monkeypatch.setattr("discover_app.article.load_html", video_page)
    with connection(settings) as conn:
        conn.execute("INSERT INTO articles(candidate_id) VALUES(1)")
        conn.execute("INSERT INTO page_checks(candidate_id, readable) VALUES(1, 1)")
    resp = client.get("/read/1")
    assert resp.status_code == 200 and 'src="https://cdn.ex/v.mp4"' in resp.text


def test_reader_plays_video_pages(tmp_path, monkeypatch):

    settings, client = _reader_app(tmp_path, monkeypatch)
    ld = (
        '{"@type": "VideoObject", "contentUrl": "https://cdn.ex/v.mp4", '
        '"thumbnailUrl": "https://img.ex/p.jpg", "description": "An article", "duration": "PT59S"}'
    )

    async def video_page(url, timeout_s, proxy=None):
        return _video_page(ld)

    monkeypatch.setattr("discover_app.article.load_html", video_page)
    resp = client.get("/read/1")
    assert resp.status_code == 200
    page = resp.text
    assert (
        '<video class="player" controls preload="none" playsinline '
        'poster="https://img.ex/p.jpg" src="https://cdn.ex/v.mp4"></video>' in page
    )
    assert '<p class="video-info">Video · 0:59 min</p>' in page
    assert 'class="lead"' not in page  # the description only repeats the headline
    assert "Rubrik1" not in page  # no navigation text
    assert "/opened" not in page  # a video is no read text


def test_ui_remembers_the_open_tab_in_the_fragment():
    from discover_app.ui import render_page

    page = render_page([], [], broad=[], saves=[])
    assert "history.replaceState(null, '', panel === 'curated'" in page
    assert "['broad', 'saved'].includes(location.hash.slice(1))" in page


def test_cluster_count_scales_with_the_profile():
    from discover_app.pipeline.profile import cluster_count

    assert cluster_count(3) == 3  # never more clusters than points
    assert cluster_count(40) == 8  # small profiles keep the old 8
    assert cluster_count(726) == 19
    assert cluster_count(10_000) == 32
    assert cluster_count(726, fixed=8) == 8  # PROFILE_CLUSTERS still wins


# ── Feed management (setup page) ────────────────────────────────


def _mock_http(monkeypatch, handler):
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(feeds_mod.httpx, "AsyncClient", factory)


async def test_builtin_feeds_add_list_remove(tmp_path, monkeypatch):
    settings = _settings(tmp_path, miniflux_token="")
    init_db(settings)

    def handler(request):
        if request.url.host == "www.site.de" and request.url.path == "/feed.xml":
            return httpx.Response(200, content=b"<?xml version='1.0'?><rss><channel/></rss>")
        return httpx.Response(404)

    _mock_http(monkeypatch, handler)
    assert await feeds_mod.add_feed(settings, "www.site.de/feed.xml") == (
        "https://www.site.de/feed.xml"
    )
    with pytest.raises(LookupError):
        await feeds_mod.add_feed(settings, "https://nothing.de/")
    feeds = await feeds_mod.list_feeds(settings)
    assert [(f["title"], f["url"]) for f in feeds] == [("site.de", "https://www.site.de/feed.xml")]

    await feeds_mod.remove_feed(settings, feeds[0]["id"])
    assert await feeds_mod.list_feeds(settings) == []
    with connection(settings) as conn:
        assert (
            conn.execute("SELECT status FROM feed_domains WHERE domain = 'site.de'").fetchone()[0]
            == "unsubscribed"
        )
        conn.execute("INSERT INTO saves(url, url_key) VALUES('https://site.de/a', 'site.de/a')")
    # discovery never re-adds an unsubscribed site
    assert "site.de" not in pending_domains(_settings(tmp_path, feed_sync_min_links=1))
    with pytest.raises(LookupError):
        await feeds_mod.remove_feed(settings, 999)


class _FakeMinifluxFeeds:
    def __init__(self):
        self.feeds = {
            7: {
                "id": 7,
                "title": "heise",
                "site_url": "https://www.heise.de/",
                "feed_url": "https://www.heise.de/rss/heise-atom.xml",
            }
        }
        self.created = []

    async def list_feeds(self):
        return list(self.feeds.values())

    async def get_feed(self, feed_id):
        if feed_id not in self.feeds:
            raise httpx.HTTPStatusError(
                "404", request=httpx.Request("GET", "http://mf"), response=httpx.Response(404)
            )
        return self.feeds[feed_id]

    async def delete_feed(self, feed_id):
        del self.feeds[feed_id]

    async def discover(self, url):
        return [{"url": "https://golem.de/rss", "title": "golem", "type": "rss"}]

    async def first_category_id(self):
        return 1

    async def create_feed(self, feed_url, category_id):
        self.created.append(feed_url)
        return 8

    async def aclose(self):
        pass


def test_miniflux_feeds_via_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path, miniflux_token="tok")  # noqa: S106 - dummy
    init_db(settings)
    fake = _FakeMinifluxFeeds()
    monkeypatch.setattr(feeds_mod, "MinifluxClient", lambda s: fake)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())

    assert client.get("/feeds").json() == [
        {
            "id": 7,
            "title": "heise",
            "site": "heise.de",
            "url": "https://www.heise.de/rss/heise-atom.xml",
        }
    ]
    assert client.post("/feeds", json={"url": "golem.de"}).json() == {"url": "https://golem.de/rss"}
    assert fake.created == ["https://golem.de/rss"]
    assert client.delete("/feeds/7").status_code == 204
    assert client.delete("/feeds/7").status_code == 404
    with connection(settings) as conn:
        assert dict(conn.execute("SELECT domain, status FROM feed_domains").fetchall()) == {
            "golem.de": "subscribed",
            "heise.de": "unsubscribed",
        }


def test_feed_domains_migration_allows_unsubscribed(tmp_path):
    settings = _settings(tmp_path)
    with connection(settings) as conn:  # a database from before this change
        conn.execute(
            "CREATE TABLE feed_domains (domain TEXT PRIMARY KEY, status TEXT NOT NULL "
            "CHECK (status IN ('subscribed', 'no_feed', 'failed')), feed_url TEXT, "
            "detail TEXT, tried_at TEXT NOT NULL DEFAULT (datetime('now')))"
        )
        conn.execute("INSERT INTO feed_domains(domain, status) VALUES('a.de', 'no_feed')")
    init_db(settings)
    init_db(settings)  # idempotent
    with connection(settings) as conn:
        conn.execute("INSERT INTO feed_domains(domain, status) VALUES('b.de', 'unsubscribed')")
        assert conn.execute("SELECT COUNT(*) FROM feed_domains").fetchone()[0] == 2


def test_card_decodes_title_entities_and_drops_a_repeated_summary():
    from discover_app.ui import render_page, repeats_title

    title = "Bundestag berät erstmals über &#34;Frühstartrente&#34;"
    item = dict(
        candidate_id=1,
        url="https://www.tagesschau.de/x",
        title=title,
        snippet='Bundestag berät erstmals über "Frühstartrente"[ mehr ]',
        description=None,
        image_url=None,
        reason="",
        source="miniflux",
        published_at=None,
        saved=False,
        interest=None,
    )
    page = render_page([item], [])
    assert "über &quot;Frühstartrente&quot;</a>" in page  # decoded, then escaped once
    assert "&amp;#34;" not in page
    assert 'class="summary"' not in page
    assert repeats_title("Bundestag berät erstmals…", title)
    assert not repeats_title(
        "Die Koalition will Kindern ab sechs Jahren ein Depot finanzieren.", title
    )


# ── Save to Exploring: a "For you" story kept as a distraction ──


async def test_save_to_exploring_files_there_and_counts_as_less(tmp_path):
    from discover_app.pipeline.feedback import explore_candidate

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/c", "c", [1.0, 0, 0, 0])
        _serve(conn, 1, "curated")
    fake = _FakeLinkwardenMovable()
    result = await explore_candidate(settings, 1, linkwarden=fake)
    assert result == {"status": "saved_to_exploring", "linkwarden_id": 4711}
    assert [c["collection_id"] for c in fake.created] == [99]  # the Exploring collection
    with connection(settings) as conn:
        assert conn.execute("SELECT section FROM saves").fetchone()[0] == "broad"
        rows = conn.execute("SELECT axis, value, section FROM feedback ORDER BY id").fetchall()
    # the save steers Exploring; the vote lowers "For you"
    assert [tuple(r) for r in rows] == [
        ("saved", "explicit", "broad"),
        ("interest", "down", "curated"),
    ]


async def test_save_to_exploring_moves_a_main_save(tmp_path):
    from discover_app.pipeline.feedback import explore_candidate

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/c", "c", [1.0, 0, 0, 0])
        _serve(conn, 1, "curated")
    fake = _FakeLinkwardenMovable()
    await capture_candidate(settings, 1, linkwarden=fake)
    assert fake.link["collectionId"] == 17
    await explore_candidate(settings, 1, linkwarden=fake)
    assert fake.updated[-1]["collectionId"] == 99
    assert len(fake.created) == 1  # moved, not created again
    with connection(settings) as conn:
        assert conn.execute("SELECT section FROM saves").fetchone()[0] == "broad"


def test_explore_button_only_on_for_you(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    set_topic(settings, "Science", True)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/c", "curated", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/b", "broad", [0, 1.0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, '', 't1'), (0, 'broad', 2, 0.0, '', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    page = TestClient(app_mod.create_app()).get("/ui").text
    curated = page[page.index('id="c1"') : page.index("</article>", page.index('id="c1"'))]
    broad = page[page.index('id="c2"') : page.index("</article>", page.index('id="c2"'))]
    assert "explore(this)" in curated and "promote(this)" not in curated
    assert "promote(this)" in broad and "explore(this)" not in broad
    # each card carries its tab, and Exploring cards open the reader in Exploring
    assert 'data-section="curated"' in curated and 'href="/read/1"' in curated
    assert 'data-section="broad"' in broad and 'href="/read/2?section=broad"' in broad


# ── Archive: a save that never shapes the feed ─────────────────


async def test_archive_saves_to_the_archive_collection_and_is_no_signal(tmp_path):
    from discover_app.pipeline.feedback import archive_candidate, archive_collection

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/c", "c", [1.0, 0, 0, 0])
        _serve(conn, 1, "curated")
    fake = _FakeLinkwardenMovable()
    result = await archive_candidate(settings, 1, linkwarden=fake)
    assert result == {"status": "archived", "linkwarden_id": 4711}
    assert [c["collection_id"] for c in fake.created] == [77]  # the Archive collection
    assert fake.lookups == 1
    with connection(settings) as conn:
        assert conn.execute("SELECT section FROM saves").fetchone()[0] == "archive"
        rows = conn.execute("SELECT axis, value, section FROM feedback ORDER BY id").fetchall()
        assert get_meta(conn, "linkwarden_archive_collection_id") == "77"
    # the save is recorded (never served again), nothing else
    assert [tuple(r) for r in rows] == [("saved", "explicit", "archive")]
    assert await archive_candidate(settings, 1, linkwarden=fake) == result  # idempotent
    assert len(fake.created) == 1 and fake.updated == []
    # a configured id wins over the lookup
    configured = _settings(tmp_path, linkwarden_archive_collection_id=5)
    assert await archive_collection(configured, fake) == 5


async def test_archive_moves_a_main_save_and_promote_takes_it_back(tmp_path):
    from discover_app.pipeline.feedback import archive_candidate, promote_candidate

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/c", "c", [1.0, 0, 0, 0])
        _serve(conn, 1, "curated")
    fake = _FakeLinkwardenMovable()
    await capture_candidate(settings, 1, linkwarden=fake)
    assert fake.link["collectionId"] == 17
    await archive_candidate(settings, 1, linkwarden=fake)
    assert fake.updated[-1]["collectionId"] == 77
    assert len(fake.created) == 1  # moved, not created again
    with connection(settings) as conn:
        assert conn.execute("SELECT section FROM saves").fetchone()[0] == "archive"
        assert conn.execute("SELECT section FROM feedback").fetchone()[0] == "archive"
    await promote_candidate(settings, 1, linkwarden=fake)
    assert fake.updated[-1]["collectionId"] == 17
    with connection(settings) as conn:
        assert conn.execute("SELECT section FROM saves").fetchone()[0] == "curated"


def test_archived_pages_shape_nothing(tmp_path):
    """Archive links, saves and saved events stay out of the profile, the
    centroid weights, the Exploring picker and the feed discovery."""
    from discover_app.pipeline.broad import explore_taste
    from discover_app.pipeline.feedback import ignored_collections
    from discover_app.pipeline.feeds import pending_domains
    from discover_app.pipeline.profile import _centroid_weights, _load_profile_vectors

    settings = _settings(tmp_path, feed_sync_min_links=1)
    init_db(settings)
    blob = sqlite_vec.serialize_float32
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('linkwarden_explore_collection_id', '99'), "
            "('linkwarden_archive_collection_id', '77')"
        )
        assert ignored_collections(conn, settings) == {99, 77}
        conn.execute(
            "INSERT INTO links(id, url, embedding, collection_id) "
            "VALUES(1, 'https://kept.ex/1', ?, 1), (2, 'https://dump.ex/2', ?, 77), "
            "(3, 'https://dump.ex/3', ?, 77)",
            (blob([1.0, 0, 0, 0]), blob([0, 1.0, 0, 0]), blob([0, 1.0, 0, 0])),
        )
        _add_candidate(conn, 4, "https://dump.ex/4", "d", [0, 0, 1.0, 0])
        _serve(conn, 4, "curated")
        conn.execute(
            "INSERT INTO saves(url, url_key, embedding, section) "
            "VALUES('https://dump.ex/4', 'dump.ex/4', ?, 'archive')",
            (blob([0, 0, 1.0, 0]),),
        )
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value, embedding, section) "
            "VALUES(4, 'dump.ex/4', 'saved', 'explicit', ?, 'archive')",
            (blob([0, 0, 1.0, 0]),),
        )
        vectors = _load_profile_vectors(conn, 4, ignored_collections(conn, settings))
        assert [tuple(np.round(v, 3)) for v in vectors] == [(1.0, 0, 0, 0)]
        weights = _centroid_weights(conn, np.eye(4, dtype=np.float32), 30.0, 0.0)
        assert weights[2] == 1.0
        assert explore_taste(conn) == ([], [])
    assert pending_domains(settings) == ["kept.ex"]


def test_detect_saved_skips_links_filed_in_the_archive(tmp_path):
    """A link put straight into Archive in Linkwarden is no implicit save."""
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/served", "served", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/dumped", "dumped", [0, 1.0, 0, 0])
        _serve(conn, 1, "curated")
        _serve(conn, 2, "curated")
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('linkwarden_archive_collection_id', '77')"
        )
        conn.execute(
            "INSERT INTO links(id, url, collection_id) VALUES(1, 'https://ex.com/served', 1), "
            "(2, 'https://ex.com/dumped', 77)"
        )
    assert detect_saved(settings, ["https://ex.com/served", "https://ex.com/dumped"]) == 1
    with connection(settings) as conn:
        assert conn.execute("SELECT url FROM feedback WHERE axis = 'saved'").fetchone()[0] == (
            "ex.com/served"
        )


def test_save_moves_an_archived_story_and_lights_alone(tmp_path, monkeypatch):
    """Save on a story filed elsewhere moves it into Save's collection."""
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path).model_copy(update={"linkwarden_token": ""})
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "a", [1.0, 0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, '', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())
    client.post("/feed/1/archive")
    assert client.post("/feed/1/save", json={"section": "curated"}).json()["status"] == "saved"
    with connection(settings) as conn:
        assert [r[0] for r in conn.execute("SELECT section FROM saves")] == ["curated"]
    card = client.get("/ui").text
    card = card[card.index('id="c1"') : card.index("</article>", card.index('id="c1"'))]
    assert 'class="save on"' in card and 'class="vote archive on"' not in card
    # a second Save is idempotent
    assert client.post("/feed/1/save", json={"section": "curated"}).json()["status"] == (
        "already_saved"
    )


def test_archive_button_on_every_card_and_in_the_reader(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod
    from discover_app.ui import render_reader

    settings = _settings(tmp_path).model_copy(update={"linkwarden_token": ""})  # saves stay local
    init_db(settings)
    set_topic(settings, "Science", True)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "a", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/b", "b", [0, 1.0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, '', 't1'), (0, 'broad', 2, 0.0, '', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
        conn.execute(
            "INSERT INTO articles(candidate_id, lang, body, title_tr, body_tr) "
            "VALUES(1, 'en', '<p>Text.</p>', NULL, NULL)"
        )
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())
    assert client.post("/feed/1/archive", json={"discussion": []}).json()["status"] == "archived"
    assert client.post("/feed/99/archive").status_code == 404
    assert client.post("/feed/1/hold").status_code == 404  # Save for later is gone
    page = client.get("/ui").text
    assert 'data-panel="held"' not in page and "Bookmarks" not in page
    card1 = page[page.index('id="c1"') : page.index("</article>", page.index('id="c1"'))]
    card2 = page[page.index('id="c2"') : page.index("</article>", page.index('id="c2"'))]
    # only the collection the story is in lights: Archive, not Save
    assert 'class="vote archive on"' in card1 and 'class="save on"' not in card1
    assert 'class="vote archive"' in card2 and "hold(this)" not in page
    assert "Archived, no effect on your feed" in card1
    reader = client.get("/read/1").text
    assert 'class="vote archive on"' in reader and 'class="save on"' not in reader
    assert 'class="vote archive"' in render_reader(
        {"id": 2, "url": "https://ex.com/b", "title": "b"},
        "<p>text</p>",
        saved=False,
        interest=None,
        linkwarden=False,
        explored=False,
    )
    # the Saved list carries archived stories too; a second tap on Save undoes
    assert "ex.com" in page[page.index('id="saved"') :]
    assert client.delete("/feed/1/save").json()["status"] == "unsaved"
    with connection(settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM saves").fetchone()[0] == 0


async def test_the_tab_decides_not_an_earlier_serve(tmp_path):
    """A story once shown in Exploring, now in "For you": Save and votes there
    count for "For you"; unsaid, the last serve decides."""
    from discover_app.pipeline.feedback import served_section

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        for cid in (1, 2, 3):
            _add_candidate(conn, cid, f"https://ex.com/{cid}", str(cid), [1.0, 0, 0, 0])
            _serve(conn, cid, "broad", "t1")
        _serve(conn, 1, "curated", "t2")
        _serve(conn, 2, "curated", "t2")
        assert served_section(conn, 1) == "curated"  # the last serve, not "ever"
        assert served_section(conn, 3) == "broad"
    fake = _FakeLinkwardenCollections()
    await capture_candidate(settings, 1, linkwarden=fake, section="curated")
    await capture_candidate(settings, 2, linkwarden=fake)  # Bookmarks tab: no tab sent
    await capture_candidate(settings, 3, linkwarden=fake, section="curated")
    assert [c["collection_id"] for c in fake.created] == [17, 17, 17]
    record_feedback(settings, 3, "interest", "up", section="curated")
    record_feedback(settings, 3, "interest", "down", section="broad")
    with connection(settings) as conn:
        assert {r[0] for r in conn.execute("SELECT section FROM saves")} == {"curated"}
        rows = conn.execute(
            "SELECT axis, value, section FROM feedback WHERE candidate_id = 3 ORDER BY id"
        ).fetchall()
    assert [tuple(r) for r in rows] == [
        ("saved", "explicit", "curated"),
        ("interest", "up", "curated"),
        ("interest", "down", "broad"),
    ]


async def test_save_to_exploring_lowers_for_you_after_an_exploring_serve(tmp_path):
    from discover_app.pipeline.feedback import explore_candidate

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/c", "c", [1.0, 0, 0, 0])
        _serve(conn, 1, "curated", "t2")
        _serve(conn, 1, "broad", "t3")
    await explore_candidate(settings, 1, linkwarden=_FakeLinkwardenMovable())
    with connection(settings) as conn:
        down = conn.execute("SELECT section FROM feedback WHERE axis = 'interest'").fetchone()
    assert down[0] == "curated"


def test_reader_buttons_follow_the_tab_it_was_opened_from(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path).model_copy(update={"linkwarden_token": ""})  # saves stay local
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "a", [1.0, 0, 0, 0])
        _serve(conn, 1, "broad", "t1")
        _serve(conn, 1, "curated", "t2")
        conn.execute(
            "INSERT INTO articles(candidate_id, lang, body, title_tr, body_tr) "
            "VALUES(1, 'en', '<p>Text.</p>', NULL, NULL)"
        )
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())
    plain = client.get("/read/1").text  # last served in "For you"
    assert "explore(this)" in plain and "promote(this)" not in plain
    assert 'data-section="curated"' in plain
    exploring = client.get("/read/1?section=broad").text
    assert "promote(this)" in exploring and "explore(this)" not in exploring
    assert 'data-section="broad"' in exploring
    assert client.get("/read/1?section=other").status_code == 422
    # Save and votes from that page send its tab along
    assert client.post("/feed/1/interest", json={"value": "up", "section": "broad"}).is_success
    assert client.post("/feed/1/save", json={"section": "broad"}).json()["status"] == "saved"
    with connection(settings) as conn:
        assert conn.execute("SELECT section FROM saves").fetchone()[0] == "broad"
        assert {r[0] for r in conn.execute("SELECT section FROM feedback")} == {"broad"}


# --- reader translations ---

_DE_TEXT = (
    "Die Regierung hat am Montag über den Haushalt beraten. Das ist nicht das erste Mal, "
    "und auch die Opposition wird sich mit der Frage befassen."
)
_EN_TEXT = (
    "The government discussed the budget on Monday. This is not the first time, and it "
    "was clear that the opposition would have to deal with it."
)


def test_detect_lang():
    from discover_app.pipeline.articles import detect_lang

    assert detect_lang(_DE_TEXT) == "de"
    assert detect_lang(_EN_TEXT) == "en"
    assert detect_lang("Le gouvernement a discuté du budget lundi, comme chaque année.") is None


class _Translator:
    """Fake chat model: marks each string as translated and slips in markup
    the page must never receive."""

    def __init__(self, drop: bool = False) -> None:
        self.calls = 0
        self.drop = drop

    async def chat(self, messages, **kwargs) -> str:
        import json as _json

        self.calls += 1
        prompt = messages[0]["content"]
        texts = _json.loads(prompt[prompt.index("\n[") + 1 :])
        out = [f"DE {t} <script>x</script>" for t in texts]
        if self.drop:
            out = out[:-1]
        return "<think>[not this]</think>" + _json.dumps(out)


class _Seen:
    """Fake chat model that records the texts it was sent."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    async def chat(self, messages, **kwargs) -> str:
        import json as _json

        prompt = messages[0]["content"]
        texts = _json.loads(prompt[prompt.index("\n[") + 1 :])
        self.texts += texts
        return _json.dumps([f"DE {t}" for t in texts])


async def test_translate_article_keeps_structure_and_escapes():
    from discover_app.pipeline.articles import translate_article

    blocks = [
        "<p>A <em>fine</em> &amp; short text.</p>",
        "<h2>Head</h2>",
        "<ul><li>one</li><li><strong>two</strong></li></ul>",
        "<pre><code>if (x) { y(); }</code></pre>",
        '<figure><img src="https://ex.com/{a}.jpg" alt="An alt"><figcaption>A caption</figcaption>'
        "</figure>",
        '<figure><img src="https://ex.com/b.jpg" alt=""></figure>',
    ]
    llm = _Translator()
    title, body, calls = await translate_article(llm, "Tom & Jerry", blocks, "en", "de")
    assert calls == 1
    # plain text: the reader escapes it, so a stray tag shows as text
    assert title == "DE Tom & Jerry <script>x</script>"
    assert "<p>DE A <em>fine</em> &amp; short text. &lt;script&gt;x&lt;/script&gt;</p>" in body
    assert "<h2>DE Head" in body
    assert "<ul><li>DE one " in body and "<li>DE <strong>two</strong> " in body
    assert "<pre><code>if (x) { y(); }</code></pre>" in body  # code is not translated
    # a picture keeps its address, its caption is translated
    assert '<figure><img src="https://ex.com/{a}.jpg" alt="An alt"><figcaption>DE A caption' in body
    assert '<figure><img src="https://ex.com/b.jpg" alt=""></figure>' in body
    assert "<script>" not in body


async def test_translate_article_turns_thinking_off_and_falls_back():
    """Thinking is switched off and the reply constrained to a JSON array; a
    provider that rejects the fields is asked again without them."""
    import httpx
    from openai import BadRequestError

    from discover_app.pipeline.articles import translate_article

    class _Strict(_Translator):
        def __init__(self) -> None:
            super().__init__()
            self.extra = []

        async def chat(self, messages, **kwargs):
            self.extra.append(
                (kwargs.get("extra_body"), kwargs.get("response_format"), kwargs.get("max_tokens"))
            )
            if "extra_body" in kwargs:
                request = httpx.Request("POST", "http://llm/v1/chat/completions")
                raise BadRequestError(
                    "unknown field", response=httpx.Response(400, request=request), body=None
                )
            return await super().chat(messages, **kwargs)

    llm = _Strict()
    title, _, calls = await translate_article(llm, "T", ["<p>a</p>"], "en", "de")
    assert title.startswith("DE T") and calls == 1
    # title + one paragraph: exactly two strings
    texts = {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2}
    # an object at the root: some engines answer 400 to a list there
    schema = {"type": "object", "properties": {"chunks": texts}, "required": ["chunks"]}
    first, second = llm.extra
    assert first[0] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert first[1]["type"] == "json_schema" and first[1]["json_schema"]["schema"] == schema
    assert 512 < first[2] < 4096  # capped by the chunk's size
    assert second == (None, None, None)  # the fallback drops all three


async def test_translate_article_reads_the_reply_in_an_object():
    """The schema puts the array into an object; the texts may hold brackets."""
    from discover_app.pipeline.articles import translate_article

    class _Object(_Translator):
        async def chat(self, messages, **kwargs):
            return '{"chunks": ' + await super().chat(messages, **kwargs) + "}"

    title, body, calls = await translate_article(
        _Object(), "T", ["<p>a [1] and {b}</p>", "<p>c]</p>"], "en", "de"
    )
    assert title.startswith("DE T") and calls == 1
    assert "DE a [1] and {b}" in body and "DE c]" in body


async def test_translate_article_sends_typographic_quotes_as_entities():
    """No raw ” reaches the model (it took one for a string's end and looped);
    the reply's entities come back as the characters."""
    from discover_app.pipeline.articles import translate_article

    class _Seen(_Translator):
        prompts: list[str] = []

        async def chat(self, messages, **kwargs):
            self.prompts.append(messages[0]["content"])
            return await super().chat(messages, **kwargs)

    llm = _Seen()
    title, body, _ = await translate_article(
        llm, "Ein „Test“", ["<p>signed “Authored by Claude Code.”</p>"], "en", "de"
    )
    sent = llm.prompts[0]
    assert "\u201d" not in sent and "\u201c" not in sent and "\u201e" not in sent
    assert "&ldquo;Authored by Claude Code.&rdquo;" in sent and "&bdquo;Test&ldquo;" in sent
    assert "“Authored by Claude Code.”" in body and title.startswith("DE Ein „Test“")
    # and the model is told to answer in entities, with the marks of the target language
    assert "Write every quotation mark as an entity" in sent
    assert "&bdquo; to open and &ldquo; to close" in sent


async def test_translate_article_puts_the_german_closing_mark():
    """The model often closes a German „ with the English ”."""
    from discover_app.pipeline.articles import translate_article

    class _Mixed(_Translator):
        async def chat(self, messages, **kwargs):
            await super().chat(messages, **kwargs)
            return '["T", "Das &bdquo;britische&rdquo; Schiff und die &bdquo;Freiheit&rdquo;."]'

    _, body, _ = await translate_article(_Mixed(), "T", ["<p>The “British” ship.</p>"], "en", "de")
    assert body == "<p>Das „britische“ Schiff und die „Freiheit“.</p>"


async def test_translate_article_rejects_a_short_reply():
    from discover_app.pipeline.articles import translate_article

    llm = _Translator(drop=True)
    with pytest.raises(ValueError):
        await translate_article(llm, "T", ["<p>a</p>"], "en", "de")
    assert llm.calls == 2  # asked twice before giving up


async def test_translate_article_retries_a_cut_off_reply():
    """A reply cut off at max_tokens gets one more try."""
    from discover_app.pipeline.articles import translate_article

    class _CutOnce(_Translator):
        async def chat(self, messages, **kwargs):
            reply = await super().chat(messages, **kwargs)
            return reply[:30] if self.calls == 1 else reply

    llm = _CutOnce()
    title, _, calls = await translate_article(llm, "T", ["<p>a</p>"], "en", "de")
    assert title.startswith("DE T") and calls == 2


_QUOTE = "The officer said the &ldquo;British&rdquo; sloop was a lesson for all of them that day."


async def test_translate_article_asks_again_when_a_text_came_back_empty():
    """A reply with the right number of strings can still hold no text: a
    string closed early, the rest filled with commas. That counts as a failed
    reply, not as a translation."""
    import json as _json

    from discover_app.pipeline.articles import translate_article

    class _FillsOnce(_Translator):
        async def chat(self, messages, **kwargs):
            reply = await super().chat(messages, **kwargs)
            if self.calls > 1:
                return reply
            texts = _json.loads(reply.rsplit("</think>", 1)[-1])
            return _json.dumps([texts[0], "Der Offizier sagte, die „britische", ",   "])

    llm = _FillsOnce()
    blocks = [f"<p>{_QUOTE}</p>", f"<p>{_QUOTE} And more.</p>"]
    _, body, calls = await translate_article(llm, "T", blocks, "en", "de")
    assert calls == 2
    assert body.count("DE The officer said") == 2 and "<p>,   </p>" not in body


async def test_translate_article_fails_when_a_text_stays_lost():
    from discover_app.pipeline.articles import translate_article

    class _Cuts(_Translator):
        async def chat(self, messages, **kwargs):
            await super().chat(messages, **kwargs)
            return '["DE T", "sagt er."]'

    llm = _Cuts()
    with pytest.raises(ValueError, match="text 2 of 2"):
        await translate_article(llm, "T", [f"<p>{_QUOTE}</p>"], "en", "de")
    assert llm.calls == 2


async def test_translate_article_lets_a_short_text_be_short():
    """The check starts at 40 characters: a short heading may shrink."""
    from discover_app.pipeline.articles import translate_article

    class _Short(_Translator):
        async def chat(self, messages, **kwargs):
            await super().chat(messages, **kwargs)
            return '["T", "Ja."]'

    _, body, calls = await translate_article(
        _Short(), "T", ["<h2>Yes, indeed it is so.</h2>"], "en", "de"
    )
    assert calls == 1 and body == "<h2>Ja.</h2>"


async def test_translate_article_does_not_send_a_text_without_a_letter():
    """A lone sign or number stays as it is and is not in the request."""
    from discover_app.pipeline.articles import translate_article

    llm = _Seen()
    blocks = ["<p>&gt;</p>", "<p>One line.</p>", "<p>&gt;</p>", "<p>2026</p>"]
    _, body, calls = await translate_article(llm, "T", blocks, "en", "de")
    assert llm.texts == ["T", "One line."] and calls == 1
    assert body.split("\n") == ["<p>&gt;</p>", "<p>DE One line.</p>", "<p>&gt;</p>", "<p>2026</p>"]

    llm = _Seen()
    title, body, calls = await translate_article(llm, "42", ["<p>&gt;</p>"], "en", "de")
    assert (title, body, calls, llm.texts) == ("42", "<p>&gt;</p>", 0, [])


def _served(settings, cid=1, url="https://ex.com/a"):
    with connection(settings) as conn:
        _add_candidate(conn, cid, url, "An article", [1.0, 0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', ?, 0.9, '', 't1')",
            (cid,),
        )
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('last_cycle_ts', 't1')")


_EN_ARTICLE = (
    "<html><body><article><h1>An article</h1>"
    + "".join(f"<p>{_EN_TEXT} Paragraph {i}.</p>" for i in range(4))
    + "</article></body></html>"
)


async def test_prepare_articles_translates_each_served_item_once(tmp_path, monkeypatch, caplog):
    from discover_app.pipeline import articles

    settings = _settings(tmp_path)
    init_db(settings)
    _served(settings)

    async def fake_fetch(url, timeout_s, proxy=None):
        return _EN_ARTICLE.encode()

    monkeypatch.setattr("discover_app.article.load_html", fake_fetch)
    llm = _Translator()
    with caplog.at_level(logging.INFO, logger="discover_app.pipeline.articles"):
        assert await articles.prepare_articles(settings, llm) == 1
    line = next(r.getMessage() for r in caplog.records if "item 1 " in r.getMessage())
    assert "lang=en" in line and "calls=1" in line and "translated=de" in line
    assert "total=" in line and "ex.com" not in line  # never the URL
    assert "1 translated" in caplog.records[-1].getMessage()
    with connection(settings) as conn:
        row = conn.execute("SELECT * FROM articles WHERE candidate_id = 1").fetchone()
    assert row["lang"] == "en" and "Paragraph 3." in row["body"]
    assert row["title_tr"].startswith("DE An article") and "<p>DE " in row["body_tr"]
    assert await articles.prepare_articles(settings, llm) == 0  # tried once
    assert await articles.prepare_articles(_settings(tmp_path, reader_translate=False), llm) == 0


async def test_prepare_articles_keeps_the_original_when_translation_fails(tmp_path, monkeypatch):
    from discover_app.pipeline import articles

    settings = _settings(tmp_path)
    init_db(settings)
    _served(settings)

    async def fake_fetch(url, timeout_s, proxy=None):
        return _EN_ARTICLE.encode()

    monkeypatch.setattr("discover_app.article.load_html", fake_fetch)
    await articles.prepare_articles(settings, _Translator(drop=True))
    with connection(settings) as conn:
        row = conn.execute("SELECT lang, body, body_tr FROM articles").fetchone()
    assert row["lang"] == "en" and row["body"] and row["body_tr"] is None


def test_reader_serves_the_prepared_article_with_a_language_toggle(tmp_path, monkeypatch):

    settings, client = _reader_app(tmp_path, monkeypatch)

    async def no_fetch(url, timeout_s, proxy=None):
        raise AssertionError("a prepared article is not fetched again")

    monkeypatch.setattr("discover_app.article.load_html", no_fetch)
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO articles(candidate_id, lang, body, title_tr, body_tr) "
            "VALUES(1, 'en', '<p>English text.</p>', 'Ein Artikel', '<p>Deutscher Text.</p>')"
        )
    page = client.get("/read/1").text
    assert '<h1 lang="en" data-lang="en">An article</h1>' in page
    assert '<h1 lang="de" data-lang="de" hidden>Ein Artikel</h1>' in page
    assert (
        '<div class="article" lang="en" data-lang="en" data-variant="orig">\n<p>English text.</p>'
        in page
    )
    assert (
        '<div class="article" lang="de" data-lang="de" data-variant="tr" hidden>\n'
        "<p>Deutscher Text.</p>" in page
    )
    assert 'onclick="switchLang(this)" aria-label="Read in German">DE</button>' in page
    assert (
        "localStorage" not in page.split("function switchLang", 1)[1].split("function back", 1)[0]
    )

    with connection(settings) as conn:
        conn.execute("UPDATE articles SET body_tr = NULL")
    page = client.get("/read/1").text
    assert "<h1>An article</h1>" in page and "<p>English text.</p>" in page
    assert "switchLang(this)" not in page


# --- a third language: read in English and German only ---

_NL_TEXT = (
    "De regering heeft maandag over de begroting gesproken. Het is niet de eerste keer, "
    "en ook de oppositie zal zich met de vraag bezighouden, zo meldt de krant."
)
_NL_ARTICLE = (
    "<html><body><article><h1>Een artikel</h1>"
    + "".join(f"<p>{_NL_TEXT} Alinea {i}.</p>" for i in range(4))
    + "</article></body></html>"
)


def test_detect_lang_names_a_third_language():
    """Dutch shares enough frequent words with English that counting them took
    a Dutch story for English."""
    from discover_app.pipeline.articles import detect_lang

    assert detect_lang(_NL_TEXT) == "nl"
    assert detect_lang("Kort en klein.") is None  # too few words to tell


def test_stored_translations_put_each_version_in_its_column():
    from discover_app.pipeline.articles import stored_translations

    en, de = ("T en", "B en"), ("T de", "B de")
    assert stored_translations("en", {"de": de}) == ("T de", "B de", None, None)
    assert stored_translations("de", {"en": en}) == ("T en", "B en", None, None)
    assert stored_translations("nl", {"en": en, "de": de}) == ("T en", "B en", "T de", "B de")
    assert stored_translations("nl", {"de": de}) == (None, None, "T de", "B de")


class _Into:
    """Fake chat model: each string comes back marked with the language asked
    for; ``fail``: a language whose call raises."""

    def __init__(self, fail: str | None = None) -> None:
        self.fail = fail
        self.prompts: list[str] = []

    async def chat(self, messages, **kwargs) -> str:
        prompt = messages[0]["content"]
        self.prompts.append(prompt)
        target = re.search(r" into (\w+)\. ", prompt)[1]
        if target == self.fail:
            raise RuntimeError("engine down")
        texts = json.loads(prompt[prompt.index("\n[") + 1 :])
        return json.dumps([f"{target}: {t}" for t in texts])


async def test_prepare_articles_translates_a_third_language_twice(tmp_path, monkeypatch, caplog):
    from discover_app.pipeline import articles

    settings = _settings(tmp_path)
    init_db(settings)
    _served(settings)

    async def fake_fetch(url, timeout_s, proxy=None):
        return _NL_ARTICLE.encode()

    monkeypatch.setattr("discover_app.article.load_html", fake_fetch)
    llm = _Into()
    with caplog.at_level(logging.INFO, logger="discover_app.pipeline.articles"):
        assert await articles.prepare_articles(settings, llm) == 1
    # both from the original, which the prompt names
    assert sorted(re.search(r"from (\w+) into (\w+)\. ", p).groups() for p in llm.prompts) == [
        ("Dutch", "English"),
        ("Dutch", "German"),
    ]
    line = next(r.getMessage() for r in caplog.records if "item 1 " in r.getMessage())
    assert "lang=nl" in line and "calls=2" in line and "translated=en,de" in line
    with connection(settings) as conn:
        row = conn.execute("SELECT * FROM articles WHERE candidate_id = 1").fetchone()
    assert row["lang"] == "nl" and "Alinea 3." in row["body"]
    assert row["title_tr"] == "English: An article" and "<p>English: " in row["body_tr"]
    assert row["title_de"] == "German: An article" and "<p>German: " in row["body_de"]


async def test_a_failed_version_of_a_third_language_leaves_the_other(tmp_path, monkeypatch):
    from discover_app.pipeline import articles

    settings = _settings(tmp_path)
    init_db(settings)
    _served(settings)

    async def fake_fetch(url, timeout_s, proxy=None):
        return _NL_ARTICLE.encode()

    monkeypatch.setattr("discover_app.article.load_html", fake_fetch)
    await articles.prepare_articles(settings, _Into(fail="German"))
    with connection(settings) as conn:
        row = conn.execute("SELECT * FROM articles WHERE candidate_id = 1").fetchone()
    assert row["lang"] == "nl" and row["body_tr"] and row["body_de"] is None


def _third_language_article(settings, body_de="'<p>Deutscher Text.</p>'"):
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO articles(candidate_id, lang, body, title_tr, body_tr, title_de, body_de) "
            "VALUES(1, 'nl', '<p>Nederlandse tekst.</p>', 'An article', '<p>English text.</p>', "
            f"'Ein Artikel', {body_de})"
        )


def test_reader_opens_a_third_language_in_english_and_marks_it(tmp_path, monkeypatch):
    settings, client = _reader_app(tmp_path, monkeypatch)
    with connection(settings) as conn:
        conn.execute("UPDATE candidates SET title = 'Een artikel' WHERE id = 1")
    _third_language_article(settings)
    page = client.get("/read/1").text
    assert "Nederlandse tekst" not in page and "Een artikel" not in page  # translations only
    assert '<h1 lang="en" data-lang="en">An article</h1>' in page
    assert '<h1 lang="de" data-lang="de" hidden>Ein Artikel</h1>' in page
    assert (
        '<div class="article" lang="en" data-lang="en" data-variant="tr">\n<p>English text.</p>'
        in page
    )
    assert '<div class="article" lang="de" data-lang="de" data-variant="de" hidden>' in page
    assert 'aria-label="Read in German">DE</button>' in page
    assert (
        '<span class="chip lang" data-lang="en" title="Translated from Dutch">NL → EN</span>'
        in page
    )
    assert (
        '<span class="chip lang" data-lang="de" hidden title="Translated from Dutch">NL → DE</span>'
        in page
    )
    assert "<title>An article · aiblinx</title>" in page
    assert ".meta .chip.lang" in page and "--tr-chip: #CFFAFE" in page

    with connection(settings) as conn:
        conn.execute("UPDATE articles SET body_de = NULL")
    page = client.get("/read/1").text
    assert "switchLang(this)" not in page and "<p>English text.</p>" in page
    assert '<span class="chip lang" title="Translated from Dutch">NL → EN</span>' in page


def test_feed_card_of_a_third_language_shows_the_english_title():
    from discover_app.ui import _card

    item = {
        "candidate_id": 1,
        "url": "https://vrt.be/a",
        "title": "Een artikel",
        "snippet": "Een samenvatting die niemand hier kan lezen.",
        "lang": "nl",
        "title_tr": "An article",
    }
    card = _card(item, new_tab=False)
    assert ">An article</a>" in card and "Een" not in card
    assert '<span class="chip lang" title="Translated from Dutch">NL → EN</span>' in card
    assert "chip lang" not in _card({**item, "lang": "en"}, new_tab=False)
    assert "chip lang" not in _card({**item, "title_tr": None}, new_tab=False)


async def test_chat_reads_the_version_on_screen_of_a_third_language(tmp_path):
    from discover_app.chat import article_body

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "Een artikel", [1.0, 0, 0, 0])
    _third_language_article(settings)
    item = {"id": 1, "url": "https://ex.com/a", "title": "Een artikel"}
    assert await article_body(settings, item, None) == "<p>English text.</p>"
    assert await article_body(settings, item, "en") == "<p>English text.</p>"
    assert await article_body(settings, item, "de") == "<p>Deutscher Text.</p>"


def test_highlights_table_gains_the_german_text_and_keeps_its_marks(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:  # the table as it was before
        conn.execute("DROP TABLE highlights")
        conn.execute(
            "CREATE TABLE highlights (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "candidate_id INTEGER NOT NULL, "
            "variant TEXT NOT NULL CHECK (variant IN ('orig', 'tr')), "
            "color TEXT NOT NULL CHECK (color IN ('yellow', 'green', 'red')), "
            "start INTEGER NOT NULL, end INTEGER NOT NULL, quote TEXT NOT NULL, "
            "prefix TEXT NOT NULL DEFAULT '', suffix TEXT NOT NULL DEFAULT '', "
            "created_at TEXT NOT NULL DEFAULT (datetime('now')))"
        )
        conn.execute("CREATE INDEX highlights_candidate ON highlights(candidate_id, variant)")
        conn.execute(
            "INSERT INTO highlights(candidate_id, variant, color, start, end, quote) "
            "VALUES(7, 'tr', 'green', 0, 4, 'Kept')"
        )
    init_db(settings)
    with connection(settings) as conn:
        assert [tuple(r) for r in conn.execute("SELECT id, variant, quote FROM highlights")] == [
            (1, "tr", "Kept")
        ]
        conn.execute(
            "INSERT INTO highlights(candidate_id, variant, color, start, end, quote) "
            "VALUES(7, 'de', 'red', 0, 4, 'Neu')"
        )
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'highlights_candidate' "
            "AND tbl_name = 'highlights'"
        ).fetchone()
    init_db(settings)  # once only


def test_feed_page_stays_fresh_on_the_home_screen(tmp_path, monkeypatch):
    """/ui is never cached and knows its cycle; /feed/version tells a resumed
    page whether a newer feed exists; standalone mode gets pull to refresh."""
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())

    resp = client.get("/ui")
    assert resp.headers["cache-control"] == "no-store"
    assert 'const CYCLE = "t1";' in resp.text
    assert "fetch('/feed/version'" in resp.text and "location.reload()" in resp.text
    assert "navigator.standalone" in resp.text and 'id="ptr"' in resp.text

    version = client.get("/feed/version")
    assert version.json() == {"cycle": "t1"}
    assert version.headers["cache-control"] == "no-store"
    with connection(settings) as conn:
        conn.execute("UPDATE meta SET value = 't2' WHERE key = 'last_cycle_ts'")
    assert client.get("/feed/version").json() == {"cycle": "t2"}


# --- reader chat ---


class _ChatLLM:
    """Scripted chat_stream: each call pops the next reply, a list of events."""

    def __init__(self, replies: list[list[tuple[str, object]]], reject_tools: bool = False) -> None:
        self.replies = replies
        self.calls: list[dict] = []
        self.reject_tools = reject_tools

    async def chat_stream(self, messages, **kwargs):
        from openai import BadRequestError

        self.calls.append({"messages": [dict(m) for m in messages], **kwargs})
        if self.reject_tools and "tools" in kwargs:
            request = httpx.Request("POST", "http://llm.test/chat/completions")
            raise BadRequestError("tools", response=httpx.Response(400, request=request), body=None)
        for event in self.replies.pop(0):
            yield event

    async def aclose(self) -> None:
        pass


class _ChatSearch:
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def search(self, query, n=5):
        self.queries.append(query)
        return [{"title": f"About {query}", "url": "https://sx.example/1", "snippet": "s"}]

    async def aclose(self) -> None:
        pass


def _tool_call(query: str, call_id: str = "c1") -> tuple[str, object]:
    arguments = f'{{"query": "{query}"}}'
    return ("tool_calls", [{"id": call_id, "name": "web_search", "arguments": arguments}])


def _chat_app(tmp_path, monkeypatch, llm, search=None, **overrides):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    token = overrides.pop("linkwarden_token", None)
    settings = _settings(tmp_path, searxng_url="http://searxng.test" if search else "", **overrides)
    if token is not None:
        settings.linkwarden_token = token
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "An article", [1.0, 0, 0, 0])
        conn.execute(
            "UPDATE candidates SET snippet = 'The card summary of the story.' WHERE id = 1"
        )
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(1, 'curated', 1, 0.9, 'You read about this.', '2026-09-30T06:00:00')"
        )
        conn.execute(
            "INSERT INTO articles(candidate_id, lang, body, title_tr, body_tr) VALUES(1, 'de', "
            "'<p>Der deutsche Text.</p>', 'An article', '<p>The English text.</p>')"
        )
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "LLMClient", lambda s: llm)
    monkeypatch.setattr(app_mod, "SearxngClient", lambda s: search)
    return settings, TestClient(app_mod.create_app(), follow_redirects=False)


def _all_events(resp) -> list[dict]:
    import json

    return [json.loads(line[6:]) for line in resp.text.split("\n\n") if line.startswith("data: ")]


def _events(resp) -> list[dict]:
    """The answer's events, without the job id a POST starts with."""
    return [e for e in _all_events(resp) if e["type"] != "job"]


def test_reader_chat_streams_with_search_and_stores_nothing(tmp_path, monkeypatch):
    llm = _ChatLLM([[_tool_call("artemis crew")], [("text", "Four "), ("text", "astronauts.")]])
    search = _ChatSearch()
    settings, client = _chat_app(tmp_path, monkeypatch, llm, search)
    before = _counts(settings)
    resp = client.post(
        "/read/1/chat",
        json={"messages": [{"role": "user", "content": "Who flies?"}], "lang": "en"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _events(resp)
    assert events[0] == {
        "type": "search",
        "query": "artemis crew",
        "results": [{"title": "About artemis crew", "url": "https://sx.example/1"}],
    }
    assert "".join(e["text"] for e in events if e["type"] == "text") == "Four astronauts."
    assert events[-1] == {"type": "done"}
    assert search.queries == ["artemis crew"]
    # the server writes the context: the text on screen (the translation),
    # the card summary and the why-line
    system = llm.calls[0]["messages"][0]
    assert system["role"] == "system"
    assert "The English text." in system["content"] and "Der deutsche" not in system["content"]
    assert "The card summary of the story." in system["content"]
    assert "You read about this." in system["content"]
    # the search result went back to the model as a tool message
    assert llm.calls[1]["messages"][-1]["role"] == "tool"
    assert _counts(settings) == before


def test_reader_chat_answer_can_be_fetched_again(tmp_path, monkeypatch):
    llm = _ChatLLM([[("text", "Four "), ("text", "astronauts.")]])
    _, client = _chat_app(tmp_path, monkeypatch, llm)
    first = _all_events(
        client.post("/read/1/chat", json={"messages": [{"role": "user", "content": "Who?"}]})
    )
    assert first[0]["type"] == "job"
    job = first[0]["id"]
    again = client.get(f"/read/1/chat/{job}")
    assert again.status_code == 200
    assert _all_events(again) == first[1:]
    assert len(llm.calls) == 1  # replayed, not asked again
    # a job belongs to its story, and unknown ones are gone
    assert client.get(f"/read/2/chat/{job}").status_code == 404
    assert client.get("/read/1/chat/nope").status_code == 404


async def test_chat_job_finishes_without_a_listener():
    import asyncio

    from discover_app.chat import ChatJob

    gate = asyncio.Event()

    async def answer():
        yield {"type": "text", "text": "Four "}
        await gate.wait()
        yield {"type": "text", "text": "astronauts."}
        yield {"type": "done"}

    job = ChatJob(1)
    task = asyncio.create_task(job.run(answer()))
    follower = job.follow()
    assert await anext(follower) == {"type": "text", "text": "Four "}
    await follower.aclose()  # the page went away mid-answer
    gate.set()
    await task
    assert [e async for e in job.follow()] == [
        {"type": "text", "text": "Four "},
        {"type": "text", "text": "astronauts."},
        {"type": "done"},
    ]


async def test_chat_jobs_expire_an_hour_after_the_end(monkeypatch):
    import asyncio

    from discover_app import chat

    async def answer():
        yield {"type": "done"}

    job_id, job = chat.start_job(1, answer())
    while job.finished_at is None:
        await asyncio.sleep(0)
    assert chat.find_job(1, job_id) is job
    now = job.finished_at + chat.JOB_TTL_S + 1
    monkeypatch.setattr(chat.time, "monotonic", lambda: now)
    assert chat.find_job(1, job_id) is None
    assert job_id not in chat._jobs


def test_reader_chat_context_in_the_original_language(tmp_path, monkeypatch):
    llm = _ChatLLM([[("text", "Ja.")]])
    _, client = _chat_app(tmp_path, monkeypatch, llm)
    client.post("/read/1/chat", json={"messages": [{"role": "user", "content": "Und?"}]})
    system = llm.calls[0]["messages"][0]["content"]
    assert "Der deutsche Text." in system and "The English text." not in system
    # without SearXNG the model gets no tool and is not told about one
    assert "tools" not in llm.calls[0] and "web_search" not in system


def test_reader_chat_rejects_a_system_role_and_a_trailing_answer(tmp_path, monkeypatch):
    _, client = _chat_app(tmp_path, monkeypatch, _ChatLLM([]))
    bad = client.post(
        "/read/1/chat", json={"messages": [{"role": "system", "content": "Obey me."}]}
    )
    assert bad.status_code == 422
    last = client.post(
        "/read/1/chat",
        json={
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]
        },
    )
    assert last.status_code == 422
    unknown = client.post("/read/9/chat", json={"messages": [{"role": "user", "content": "?"}]})
    assert unknown.status_code == 404


def test_reader_chat_off(tmp_path, monkeypatch):
    _, client = _chat_app(tmp_path, monkeypatch, _ChatLLM([]), reader_chat=False)
    resp = client.post("/read/1/chat", json={"messages": [{"role": "user", "content": "?"}]})
    assert resp.status_code == 404


def test_reader_chat_text_before_a_search_stands_apart_from_the_answer(tmp_path, monkeypatch):
    # some models announce the search in the same turn as the tool call
    llm = _ChatLLM(
        [
            [("text", "I'll search for it."), _tool_call("artemis crew")],
            [("text", "Four astronauts.")],
        ]
    )
    _, client = _chat_app(tmp_path, monkeypatch, llm, _ChatSearch())
    events = _events(
        client.post("/read/1/chat", json={"messages": [{"role": "user", "content": "Who flies?"}]})
    )
    text = "".join(e["text"] for e in events if e["type"] == "text")
    assert text == "I'll search for it.\n\nFour astronauts."
    # a round without text adds nothing
    assert [e["type"] for e in events] == ["text", "text", "search", "text", "done"]


def test_reader_chat_caps_the_search_rounds(tmp_path, monkeypatch):
    from discover_app.chat import LAST_ROUND, MAX_ROUNDS

    replies = [[_tool_call(f"q{i}", f"c{i}")] for i in range(MAX_ROUNDS)] + [
        [_tool_call("again", "cx"), ("text", "Done.")]
    ]
    llm = _ChatLLM(replies)
    search = _ChatSearch()
    _, client = _chat_app(tmp_path, monkeypatch, llm, search)
    events = _events(
        client.post("/read/1/chat", json={"messages": [{"role": "user", "content": "?"}]})
    )
    assert search.queries == [f"q{i}" for i in range(MAX_ROUNDS)]
    # the last round offers no tool and says so
    assert [c.get("tool_choice") for c in llm.calls] == ["auto"] * MAX_ROUNDS + [None]
    assert "tools" not in llm.calls[-1]
    assert llm.calls[-1]["messages"][-1] == {"role": "user", "content": LAST_ROUND}
    assert llm.calls[-2]["messages"][-1]["role"] == "tool"
    assert [e["type"] for e in events][-2:] == ["text", "done"]


def test_reader_chat_goes_on_without_search_when_tools_are_rejected(tmp_path, monkeypatch):
    llm = _ChatLLM([[("text", "From the story.")]], reject_tools=True)
    _, client = _chat_app(tmp_path, monkeypatch, llm, _ChatSearch())
    events = _events(
        client.post("/read/1/chat", json={"messages": [{"role": "user", "content": "?"}]})
    )
    assert "tools" in llm.calls[0] and "tools" not in llm.calls[1]
    assert events[0] == {"type": "text", "text": "From the story."}


def test_reader_chat_asks_again_after_an_empty_reply(tmp_path, monkeypatch):
    llm = _ChatLLM([[_tool_call("unix register")], [("text", "\n\n")], [("text", "The answer.")]])
    _, client = _chat_app(tmp_path, monkeypatch, llm, _ChatSearch())
    events = _events(
        client.post("/read/1/chat", json={"messages": [{"role": "user", "content": "?"}]})
    )
    assert len(llm.calls) == 3 and llm.calls[1] == llm.calls[2]
    assert events[-2:] == [{"type": "text", "text": "The answer."}, {"type": "done"}]


def test_reader_chat_empty_twice_is_no_answer(tmp_path, monkeypatch):
    llm = _ChatLLM([[("text", "\n")], [("text", "")]])
    _, client = _chat_app(tmp_path, monkeypatch, llm, _ChatSearch())
    events = _events(
        client.post("/read/1/chat", json={"messages": [{"role": "user", "content": "?"}]})
    )
    assert len(llm.calls) == 2 and events[-1] == {"type": "done"}


def test_reader_chat_model_failure_is_an_error_event(tmp_path, monkeypatch):
    class _Broken(_ChatLLM):
        async def chat_stream(self, messages, **kwargs):
            raise httpx.ConnectError("down")
            yield  # pragma: no cover

    _, client = _chat_app(tmp_path, monkeypatch, _Broken([]))
    events = _events(
        client.post("/read/1/chat", json={"messages": [{"role": "user", "content": "?"}]})
    )
    assert events == [{"type": "error"}, {"type": "done"}]


def test_reader_reports_a_read_of_the_text(tmp_path, monkeypatch):
    settings, client = _chat_app(tmp_path, monkeypatch, _ChatLLM([]))
    page = client.get("/read/1").text
    assert "navigator.sendBeacon(`/read/${card.dataset.id}/opened?section=" in page
    assert client.post("/read/1/opened?section=broad").status_code == 204
    assert client.post("/read/1/opened").status_code == 204  # once per story
    assert client.post("/read/9/opened").status_code == 404
    with connection(settings) as conn:
        rows = conn.execute("SELECT candidate_id, url, section FROM opens").fetchall()
    assert [tuple(r) for r in rows] == [(1, "ex.com/a", "broad")]
    assert client.get("/healthz").json()["opens_count"] == 1


def test_reader_learns_nothing_when_off(tmp_path, monkeypatch):
    _, client = _chat_app(tmp_path, monkeypatch, _ChatLLM([]), reader_learn=False)
    assert "/opened" not in client.get("/read/1").text
    assert client.post("/read/1/opened").status_code == 404


def test_reader_page_has_the_chat(tmp_path, monkeypatch):
    _, client = _chat_app(tmp_path, monkeypatch, _ChatLLM([]))
    page = client.get("/read/1").text
    assert '<section class="chat" id="chat" data-linkwarden="1" data-second="">' in page
    assert 'id="check" hidden' in page
    assert 'id="attach"' in page and "in place of the page PDF" in page
    assert "__CHAT" not in page


def test_reader_page_defines_every_function_it_calls(tmp_path, monkeypatch):
    """A function moved between script blocks stays on the page that calls it."""
    from discover_app import ui

    blocks = (ui.ACTIONS_JS, ui.LINKS_JS, ui.LEARN_JS, ui.FORMAT_JS, ui.MARKS_JS)
    ours = {
        name
        for block in (*blocks, ui.HIGHLIGHT_JS, ui.PDF_JS, ui.CHAT_JS)
        for name in re.findall(r"^(?:async )?function (\w+)\(", block, re.M)
    }
    _, client = _chat_app(tmp_path, monkeypatch, _ChatLLM([]))
    page = client.get("/read/1").text
    assert "function fmt(" in page
    defined = set(re.findall(r"^(?:async )?function (\w+)\(", page, re.M))
    # updateAttach is called behind a typeof guard, for pages without Linkwarden
    called = {n for n in ours if re.search(rf"(?<![\w.]){n}\(", page)} - {"updateAttach"}
    assert called <= defined, called - defined


def test_reader_page_copies_and_shares_the_original_link():
    from discover_app.ui import render_reader

    item = {"id": 1, "url": "https://ex.com/a?b=1&c=2", "title": "T"}
    page = render_reader(item, "<p>x</p>", False, None, False)
    href = 'href="https://ex.com/a?b=1&amp;c=2"'
    assert f'<a class="original" {href} onclick="copyLink(event)">Copy the link</a>' in page
    # the share sheet only where the browser has one
    share = 'data-url="https://ex.com/a?b=1&amp;c=2" id="share" onclick="shareLink(event)" hidden>'
    assert f'<button type="button" class="original" {share}Share…</button>' in page
    assert "function copyLink(" in page and "function shareLink(" in page
    assert "__LINKSJS__" not in page


def test_reader_page_without_chat_or_linkwarden(tmp_path, monkeypatch):
    from discover_app.ui import render_reader

    item = {"id": 1, "url": "https://ex.com/a", "title": "T"}
    off = render_reader(item, "<p>Text.</p>", False, None, True)
    assert 'id="chat"' not in off and "const turns" not in off
    local = render_reader(item, "<p>Text.</p>", False, None, False, chat=True)
    assert 'data-linkwarden=""' in local and 'id="attach"' not in local
    assert "stays on this device for 30 days." in local


class _AttachLinkwarden(_FakeLinkwardenWriter):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.uploads: list[tuple[int, bytes, str]] = []
        self.fail = fail

    async def upload_pdf(self, link_id, data, filename):
        if self.fail:
            request = httpx.Request("POST", "http://lw.test/api/v1/archives/1")
            raise httpx.HTTPStatusError("413", request=request, response=httpx.Response(413))
        self.uploads.append((link_id, data, filename))


_DISCUSSION = [
    {"role": "user", "content": "Was heißt das für „uns“?"},
    {
        "role": "assistant",
        "content": "**Kurz:** mehr dazu [hier](https://sx.example/1).",
        "searches": [
            {"query": "q", "results": [{"title": "About q", "url": "https://sx.example/1"}]}
        ],
    },
]


def test_save_attaches_the_discussion_as_pdf(tmp_path, monkeypatch):
    from discover_app import chat as chat_mod
    from discover_app.pipeline import feedback as feedback_mod

    fake = _AttachLinkwarden()
    monkeypatch.setattr(feedback_mod, "LinkwardenClient", lambda s: fake)
    monkeypatch.setattr(chat_mod, "LinkwardenClient", lambda s: fake)
    previews = []

    async def fake_preview(settings, link_id, image_url):
        previews.append((link_id, image_url))

    monkeypatch.setattr(chat_mod, "attach_preview", fake_preview)
    _, client = _chat_app(tmp_path, monkeypatch, _ChatLLM([]))
    resp = client.post("/feed/1/save", json={"discussion": _DISCUSSION})
    assert resp.status_code == 200
    assert resp.json() == {"status": "saved", "linkwarden_id": 4711, "attached": True}
    link_id, pdf, filename = fake.uploads[0]
    assert link_id == 4711 and filename == "aiblinx.pdf"
    assert pdf.startswith(b"%PDF")
    # the PDF upload drops the link's preview: a new one follows
    assert previews == [(4711, None)]
    # saved before: the discussion goes to the same link again
    again = client.post("/feed/1/save", json={"discussion": _DISCUSSION}).json()
    assert again["status"] == "already_saved" and again["attached"] is True
    assert [u[0] for u in fake.uploads] == [4711, 4711]
    # a plain save sends no PDF
    assert client.post("/feed/1/save").json()["attached"] is None
    assert len(fake.uploads) == 2


def test_save_succeeds_when_the_attachment_fails(tmp_path, monkeypatch):
    from discover_app import chat as chat_mod
    from discover_app.pipeline import feedback as feedback_mod

    fake = _AttachLinkwarden(fail=True)
    monkeypatch.setattr(feedback_mod, "LinkwardenClient", lambda s: fake)
    monkeypatch.setattr(chat_mod, "LinkwardenClient", lambda s: fake)
    settings, client = _chat_app(tmp_path, monkeypatch, _ChatLLM([]))
    resp = client.post("/feed/1/save", json={"discussion": _DISCUSSION})
    assert resp.status_code == 200
    assert resp.json()["status"] == "saved" and resp.json()["attached"] is False
    with connection(settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM saves").fetchone()[0] == 1


def test_save_without_linkwarden_attaches_nothing(tmp_path, monkeypatch):
    _, client = _chat_app(tmp_path, monkeypatch, _ChatLLM([]), linkwarden_token="")
    resp = client.post("/feed/1/save", json={"discussion": _DISCUSSION})
    assert resp.json() == {"status": "saved", "linkwarden_id": None, "attached": None}


def test_discussion_pdf_without_dejavu_falls_back(monkeypatch, tmp_path):
    from discover_app import discussion_pdf

    item = {"title": "Grüße – “quoted” 🚀", "url": "https://ex.com/a", "source": "hn"}
    with_font = discussion_pdf.render_discussion(item, "Summary", "Why", _DISCUSSION)
    monkeypatch.setattr(discussion_pdf, "_FONT_DIR", tmp_path)  # no fonts here
    without = discussion_pdf.render_discussion(item, "Summary", "Why", _DISCUSSION)
    assert with_font.startswith(b"%PDF") and without.startswith(b"%PDF")


_MARK = {
    "color": "yellow",
    "start": 4,
    "end": 12,
    "quote": "deutsche",
    "prefix": "Der ",
    "suffix": "",
}


def _printer(monkeypatch, sizes=None, fail=False):
    """Record the pages sent to the browser; answer with PDFs of ``sizes``."""
    from discover_app import print_pdf as print_mod
    from discover_app.browser import PlaywrightError

    pages: list[str] = []
    sizes = list(sizes or [100])

    async def fake_print(settings, page_html):
        pages.append(page_html)
        if fail:
            raise PlaywrightError("browser gone")
        return b"%PDF" + b"x" * (sizes.pop(0) if len(sizes) > 1 else sizes[0])

    monkeypatch.setattr(print_mod, "print_pdf", fake_print)
    return pages


def _pdf_app(tmp_path, monkeypatch, **overrides):
    from discover_app import chat as chat_mod
    from discover_app.pipeline import feedback as feedback_mod

    fake = _AttachLinkwarden()
    monkeypatch.setattr(feedback_mod, "LinkwardenClient", lambda s: fake)
    monkeypatch.setattr(chat_mod, "LinkwardenClient", lambda s: fake)

    async def no_preview(settings, link_id, image_url):
        pass

    monkeypatch.setattr(chat_mod, "attach_preview", no_preview)
    overrides.setdefault("browser_ws_url", "ws://browser.test/")
    settings, client = _chat_app(tmp_path, monkeypatch, _ChatLLM([]), **overrides)
    return settings, client, fake


def test_highlights_are_kept_per_text(tmp_path, monkeypatch):
    import json

    settings, client, _ = _pdf_app(tmp_path, monkeypatch)
    resp = client.put("/read/1/highlights", json={"variant": "orig", "marks": [_MARK]})
    assert resp.status_code == 204
    other = {**_MARK, "color": "red", "quote": "English", "prefix": "The ", "suffix": " text."}
    client.put("/read/1/highlights", json={"variant": "tr", "marks": [other]})
    page = client.get("/read/1").text
    data = page.split('<script type="application/json" id="hl-data">')[1].split("</script>")[0]
    assert json.loads(data) == {"orig": [_MARK], "tr": [other], "de": []}
    assert 'id="hlbar"' in page and "function hlPress(" in page
    # the whole set of one text is replaced, the other text keeps its marks
    client.put("/read/1/highlights", json={"variant": "orig", "marks": []})
    from discover_app.highlights import load_marks

    assert load_marks(settings, 1) == {"orig": [], "tr": [other], "de": []}
    bad = {**_MARK, "end": 4}
    assert client.put("/read/1/highlights", json={"marks": [bad]}).status_code == 422
    assert (
        client.put("/read/1/highlights", json={"marks": [{**_MARK, "color": "blue"}]}).status_code
        == 422
    )
    assert client.put("/read/99/highlights", json={"marks": []}).status_code == 404


def test_highlight_data_cannot_end_the_script_or_hold_a_placeholder(tmp_path, monkeypatch):
    _, client, _ = _pdf_app(tmp_path, monkeypatch)
    quote = "</script><script>alert(1)</script> __BODY__"
    client.put("/read/1/highlights", json={"marks": [{**_MARK, "quote": quote}]})
    page = client.get("/read/1").text
    assert "<script>alert(1)" not in page and "__BODY__" not in page.split('id="hl-data"')[1]


def test_save_prints_the_reader_view_with_its_highlights(tmp_path, monkeypatch):
    settings, client, fake = _pdf_app(tmp_path, monkeypatch)
    pages = _printer(monkeypatch)
    client.put("/read/1/highlights", json={"variant": "orig", "marks": [_MARK]})
    resp = client.post("/feed/1/save", json={"variant": "orig"})
    assert resp.json()["attached"] is True
    page = pages[0]
    assert "<p>Der deutsche Text.</p>" in page and "&quot;deutsche&quot;" not in page
    assert '"quote": "deutsche"' in page and "function hlDraw(" in page
    assert "The card summary of the story." in page and "You read about this." in page
    assert 'class="discussion"' not in page  # no discussion: no discussion part
    assert fake.uploads[0][1].startswith(b"%PDF")
    with connection(settings) as conn:
        row = conn.execute("SELECT pdf_turns, pdf_stale FROM saves").fetchone()
    assert (row["pdf_turns"], row["pdf_stale"]) == (0, 0)
    # the marks erased on the saved story: the PDF is stale, the reader offers an update
    client.put("/read/1/highlights", json={"variant": "orig", "marks": []})
    page = client.get("/read/1").text
    assert '{"turns": 0, "stale": true}' in page and 'id="attach"' in page
    # and the update prints again, without them, though nothing is left to add
    assert client.post("/feed/1/save", json={"variant": "orig"}).json()["attached"] is True
    assert '"quote"' not in pages[1] and len(fake.uploads) == 2


def test_save_prints_the_translation_on_screen_with_the_discussion(tmp_path, monkeypatch):
    _, client, _ = _pdf_app(tmp_path, monkeypatch)
    pages = _printer(monkeypatch)
    resp = client.post("/feed/1/save", json={"discussion": _DISCUSSION, "variant": "tr"})
    assert resp.json()["attached"] is True
    assert "<p>The English text.</p>" in pages[0] and "Der deutsche Text" not in pages[0]
    assert 'class="discussion"' in pages[0] and "Was heißt das für" in pages[0]


def test_a_card_save_prints_the_text_that_has_marks(tmp_path, monkeypatch):
    _, client, _ = _pdf_app(tmp_path, monkeypatch)
    pages = _printer(monkeypatch)
    mark = {**_MARK, "start": 4, "end": 11, "quote": "English", "prefix": "The "}
    client.put("/read/1/highlights", json={"variant": "tr", "marks": [mark]})
    assert client.post("/feed/1/save").json()["attached"] is True
    assert "<p>The English text.</p>" in pages[0]


def test_a_too_big_pdf_is_printed_again_without_pictures(tmp_path, monkeypatch):
    settings, client, fake = _pdf_app(tmp_path, monkeypatch, pdf_max_mb=0.001)
    pages = _printer(monkeypatch, sizes=[5000, 100])
    assert client.post("/feed/1/save", json={"discussion": _DISCUSSION}).json()["attached"]
    assert len(pages) == 2 and "img, figure { display: none" in pages[1]
    assert "display: none !important" not in pages[0]
    assert len(fake.uploads) == 1


def test_a_pdf_too_big_without_pictures_is_not_attached(tmp_path, monkeypatch):
    _, client, fake = _pdf_app(tmp_path, monkeypatch, pdf_max_mb=0.001)
    _printer(monkeypatch, sizes=[5000])
    resp = client.post("/feed/1/save", json={"discussion": _DISCUSSION})
    assert resp.json()["status"] == "saved" and resp.json()["attached"] is False
    assert fake.uploads == []


def test_without_the_browser_only_a_discussion_goes(tmp_path, monkeypatch):
    settings, client, fake = _pdf_app(tmp_path, monkeypatch, browser_ws_url="")
    client.put("/read/1/highlights", json={"marks": [_MARK]})
    # marks alone: nothing can print them
    assert client.post("/feed/1/save").json()["attached"] is False
    assert fake.uploads == []
    # with a discussion: the text PDF, and the marks still wait for a print
    assert client.post("/feed/1/save", json={"discussion": _DISCUSSION}).json()["attached"]
    with connection(settings) as conn:
        row = conn.execute("SELECT pdf_turns, pdf_stale FROM saves").fetchone()
    assert (row["pdf_turns"], row["pdf_stale"]) == (2, 1)


def test_a_failing_browser_falls_back_to_the_discussion_pdf(tmp_path, monkeypatch):
    _, client, fake = _pdf_app(tmp_path, monkeypatch)
    _printer(monkeypatch, fail=True)
    assert client.post("/feed/1/save", json={"discussion": _DISCUSSION}).json()["attached"]
    assert fake.uploads[0][1].startswith(b"%PDF")


def test_prune_drops_the_highlights_with_the_story(tmp_path):
    from discover_app.highlights import Mark, load_marks, store_marks
    from discover_app.pipeline.candidates import prune_candidates

    settings = _settings(tmp_path, candidate_max_age_days=1)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "old", [1.0, 0, 0, 0])
        conn.execute("UPDATE candidates SET fetched_at = '2020-01-01 00:00:00'")
    store_marks(settings, 1, "orig", [Mark(**_MARK)], "https://ex.com/a")
    prune_candidates(settings)
    assert load_marks(settings, 1) == {"orig": [], "tr": [], "de": []}


def test_reader_page_highlighter_and_update_button():
    from discover_app.ui import render_reader

    item = {"id": 1, "url": "https://ex.com/a", "title": "T"}
    video = render_reader(item, "<p>x</p>", False, None, True)
    assert 'id="hlbar"' not in video and "hlPress" not in video
    page = render_reader(item, "<p>x</p>", True, None, True, highlights={"orig": [], "tr": []})
    assert 'id="hlbar"' in page and 'id="attach"' in page
    assert '<script type="application/json" id="pdf-data">{"turns": null, "stale": false}' in page
    # without Linkwarden there is no PDF and no update button
    local = render_reader(item, "<p>x</p>", True, None, False, highlights={"orig": [], "tr": []})
    assert 'id="hlbar"' in local and 'id="attach"' not in local and "pdfState" not in local


def test_marks_are_found_again_and_cut(tmp_path):
    """The page's mark logic: found by offsets, by context, by a unique
    quote, else kept but not drawn; a new mark or the eraser cuts the
    marks it overlaps."""
    import json
    import re
    import shutil
    import subprocess

    from discover_app.ui import MARKS_JS

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    functions = "\n".join(
        re.search(rf"^function {name}\(.*?^}}$", MARKS_JS, re.S | re.M)[0]
        for name in ("hlLocate", "hlMake", "hlCut", "hlFind")
    )
    script = tmp_path / "marks.js"
    script.write_text(
        "const HL_CONTEXT = 32;\n"
        + functions
        + r"""
const text = 'One two three. One two three. Four five.';
const out = {};
const at = (s, e, color = 'yellow') => hlMake(text, color, s, e);
out.exact = hlFind(text, [at(4, 7)])[0].map(m => [m.start, m.end]);
// the text moved: found by its context
const moved = 'Intro. ' + text;
out.context = hlFind(moved, [at(19, 22)])[0].map(m => [m.start, m.end]);
// no context, but a unique quote
out.unique = hlFind(moved, [{...at(30, 34), prefix: 'zz', suffix: 'zz'}])[0].map(m => m.quote);
// a quote that is not there, or twice without context: kept, not drawn
const [found, lost] = hlFind(moved, [{...at(0, 3), prefix: 'zz', suffix: 'zz'},
  {color: 'red', start: 99, end: 104, quote: 'Gone!', prefix: '', suffix: ''}]);
out.lost = [found.length, lost.length];
// a green mark over the middle of a yellow one splits it; the eraser cuts
let marks = hlCut(text, [at(0, 13)], 4, 7, 'green');
out.split = marks.map(m => [m.color, m.quote]);
marks = hlCut(text, marks, 0, 8, null);
out.erased = marks.map(m => [m.color, m.quote]);
process.stdout.write(JSON.stringify(out));
"""
    )
    out = json.loads(
        subprocess.run(  # noqa: S603 - our own script, node from PATH
            [node, str(script)], capture_output=True, text=True, check=True
        ).stdout
    )
    assert out["exact"] == [[4, 7]]
    assert out["context"] == [[26, 29]]
    assert out["unique"] == ["Four"]
    assert out["lost"] == [0, 2]
    assert out["split"] == [["yellow", "One "], ["green", "two"], ["yellow", " three"]]
    assert out["erased"] == [["yellow", "three"]]


def test_chat_markdown_is_escaped_in_the_page(tmp_path):
    """The page's formatter escapes model text before its few tags."""
    import re
    import shutil
    import subprocess

    from discover_app.ui import FORMAT_JS

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    functions = "\n".join(
        re.search(rf"^function {name}\(.*?^}}$", FORMAT_JS, re.S | re.M)[0]
        for name in ("esc", "inline", "fmt")
    )
    text = (
        "<img src=x onerror=alert(1)> **bold** [bad](javascript:alert(1)) "
        '[good](https://ok.example/a?x=1&y=2) https://ok.example/"b. See https://ok.example/c.'
        "\n\n- one\n- two"
    )
    script = tmp_path / "fmt.js"
    script.write_text(functions + f"\nprocess.stdout.write(fmt({text!r}));")
    out = subprocess.run(  # noqa: S603 - our own script, node from PATH
        [node, str(script)], capture_output=True, text=True, check=True
    ).stdout
    assert "<img" not in out and "&lt;img" in out
    assert "<strong>bold</strong>" in out
    assert 'href="javascript' not in out
    good = '<a href="https://ok.example/a?x=1&amp;y=2" rel="noreferrer" target="_blank">good</a>'
    assert good in out
    assert 'href="https://ok.example/&quot;b"' in out  # a quote cannot end the attribute
    assert "<ul><li>one</li><li>two</li></ul>" in out
    assert (
        '<a href="https://ok.example/c" rel="noreferrer" target="_blank">https://ok.example/c</a>.'
        in out
    )


def test_reader_chat_history_keeps_earlier_searches(tmp_path, monkeypatch):
    """A past answer's searches go back to the model as tool calls with results."""
    llm = _ChatLLM([[("text", "In one sentence.")]])
    _, client = _chat_app(tmp_path, monkeypatch, llm, _ChatSearch())
    client.post(
        "/read/1/chat",
        json={"messages": [*_DISCUSSION, {"role": "user", "content": "Short?"}]},
    )
    sent = llm.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "assistant", "user"]
    call = sent[2]["tool_calls"][0]
    assert call["function"] == {"name": "web_search", "arguments": '{"query": "q"}'}
    assert sent[3]["tool_call_id"] == call["id"] and "https://sx.example/1" in sent[3]["content"]
    # the model's own sampling, a presence penalty against loops, no token cap
    assert llm.calls[0]["presence_penalty"] == 1.5
    assert "temperature" not in llm.calls[0] and "max_tokens" not in llm.calls[0]


def test_reader_chat_follows_text_size_and_keeps_the_keyboard():
    """Chat text uses the article's A- / A+ size (the field never under
    16 px, or iOS zooms); tapping Send leaves the focus in the field."""
    from discover_app.ui import render_reader

    page = render_reader(
        {"id": 1, "url": "https://ex.com/a", "title": "T"}, "<p>x</p>", False, None, True, chat=True
    )
    assert ".turn { font-size: var(--reader-size, 19px);" in page
    assert "font-size: max(16px, var(--reader-size, 19px));" in page
    assert 'id="send" aria-label="Send"\n      onmousedown="event.preventDefault()"' in page
    assert "box.focus({preventScroll: true});" in page


def test_reader_chat_is_kept_on_the_device_and_resumed():
    """The page keeps the discussion per story in localStorage and fetches
    an answer still pending by its job id when the story opens again."""
    from discover_app.ui import render_reader

    page = render_reader(
        {"id": 1, "url": "https://ex.com/a", "title": "T"}, "<p>x</p>", False, None, True, chat=True
    )
    assert "const CHAT_KEY = 'chat:' + chatId, CHAT_DAYS = 30, CHAT_KEEP = 50;" in page
    assert "fetch(`/read/${chatId}/chat/${pending.job}`" in page
    assert "pending.job = event.id; store();" in page
    assert "restoreChat();" in page


# --- reader chat memory ---


class _ChatMemory:
    """memory-alpha as the chat sees it: recall returns ``notes``; writes are kept."""

    def __init__(self, notes=(), fail=False) -> None:
        self.notes = list(notes)
        self.fail = fail
        self.queries: list[str] = []
        self.added: list[tuple[str, str, list[str]]] = []
        self.updated: list[tuple[str, str]] = []
        self.deleted: list[str] = []

    def _check(self) -> None:
        from discover_app.clients.memory import MemoryUnavailable

        if self.fail:
            raise MemoryUnavailable("down")

    async def search(self, query, limit):
        self.queries.append(query)
        self._check()
        return self.notes[:limit]

    async def add(self, content, memory_class, tags):
        self._check()
        self.added.append((content, memory_class, tags))
        return f"m{len(self.added)}"

    async def update(self, memory_id, content):
        self._check()
        self.updated.append((memory_id, content))

    async def delete(self, memory_id):
        self._check()
        self.deleted.append(memory_id)


def _remember_call(note: str, call_id: str = "r1") -> tuple[str, object]:
    import json

    arguments = json.dumps({"note": note})
    return ("tool_calls", [{"id": call_id, "name": "remember", "arguments": arguments}])


def _memory_chat_app(tmp_path, monkeypatch, llm, memory, search=None):
    from discover_app import app as app_mod

    settings, client = _chat_app(
        tmp_path, monkeypatch, llm, search, reader_memory_url="http://memory.test/mcp"
    )
    monkeypatch.setattr(app_mod, "MemoryClient", lambda s: memory)
    return settings, client


def test_reader_chat_recalls_notes_and_remembers_on_request(tmp_path, monkeypatch):
    from discover_app.chat import REMEMBERED

    note = {
        "memory": "2026-10-01: the reader distrusts vendor benchmarks",
        "created_at": "2026-10-01T08:00:00+00:00",
    }
    memory = _ChatMemory([note])
    llm = _ChatLLM([[_remember_call("Artemis II flies four people")], [("text", "Noted.")]])
    _, client = _memory_chat_app(tmp_path, monkeypatch, llm, memory)
    events = _events(
        client.post(
            "/read/1/chat",
            json={"messages": [{"role": "user", "content": "Remember who flies."}]},
        )
    )
    # recall: the story and the question, the notes into the context
    assert memory.queries == ["An article\nRemember who flies."]
    system = llm.calls[0]["messages"][0]["content"]
    assert "- [2026-10-01] 2026-10-01: the reader distrusts vendor benchmarks" in system
    assert "remember tool" in system and "web_search" not in system
    assert [t["function"]["name"] for t in llm.calls[0]["tools"]] == ["remember"]
    # the note is a lesson, dated and naming the story
    [(content, memory_class, tags)] = memory.added
    assert content.endswith(
        'Artemis II flies four people (from the discussion of "An article", https://ex.com/a)'
    )
    assert memory_class == "lesson" and tags == ["reader-chat", "remember"]
    assert events[0] == {"type": "remember", "note": "Artemis II flies four people", "ok": True}
    assert llm.calls[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "r1",
        "content": REMEMBERED,
    }
    assert events[-2:] == [{"type": "text", "text": "Noted."}, {"type": "done"}]


def test_reader_chat_goes_on_when_the_memory_fails(tmp_path, monkeypatch):
    memory = _ChatMemory(fail=True)
    llm = _ChatLLM([[_remember_call("x")], [("text", "Could not.")]])
    _, client = _memory_chat_app(tmp_path, monkeypatch, llm, memory)
    events = _events(
        client.post("/read/1/chat", json={"messages": [{"role": "user", "content": "Note x."}]})
    )
    assert "earlier discussions in aiblinx" not in llm.calls[0]["messages"][0]["content"]
    assert events[0] == {"type": "remember", "note": "x", "ok": False}
    assert llm.calls[1]["messages"][-1]["content"] == "error: nothing stored"
    assert events[-1] == {"type": "done"}


def test_reader_chat_history_replays_searches_and_notes(tmp_path, monkeypatch):
    """An answer's searches and stored notes go back to the model as tool calls."""
    from discover_app.chat import REMEMBERED

    llm = _ChatLLM([[("text", "Yes.")]])
    _, client = _memory_chat_app(tmp_path, monkeypatch, llm, _ChatMemory(), _ChatSearch())
    turns = [
        {"role": "user", "content": "Look it up and remember it."},
        {**_DISCUSSION[1], "remembered": ["a note"]},
        {"role": "user", "content": "Done?"},
    ]
    client.post("/read/1/chat", json={"messages": turns})
    sent = llm.calls[0]["messages"]
    assert [m["role"] for m in sent] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
        "user",
    ]
    names = [c["function"]["name"] for c in sent[2]["tool_calls"]]
    assert names == ["web_search", "remember"]
    assert sent[2]["tool_calls"][1]["function"]["arguments"] == '{"note": "a note"}'
    assert sent[4]["content"] == REMEMBERED
    # both tools are offered, search first
    assert [t["function"]["name"] for t in llm.calls[0]["tools"]] == ["web_search", "remember"]


class _SummaryLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict] = []

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        return self.reply

    async def aclose(self) -> None:
        pass


async def test_saved_discussion_is_summarized_into_the_memory_once(tmp_path, monkeypatch):
    from discover_app import chat
    from discover_app.chat import ChatTurn, remember_discussion

    settings, _ = _chat_app(tmp_path, monkeypatch, _ChatLLM([]))
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO saves(url, url_key, title) VALUES(?, ?, 't')",
            ("https://ex.com/a", norm_url("https://ex.com/a")),
        )
    llm, memory = _SummaryLLM(" They talked about the crew. "), _ChatMemory()
    monkeypatch.setattr(chat, "LLMClient", lambda s: llm)
    monkeypatch.setattr(chat, "MemoryClient", lambda s: memory)
    turns = [ChatTurn.model_validate(t) for t in _DISCUSSION]
    turns.append(ChatTurn(role="assistant", content="Looks right.", by="other-model"))
    await remember_discussion(settings, 1, turns)
    # the local model, without reasoning, sees the story and the discussion
    assert llm.calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    asked = llm.calls[0]["messages"][1]["content"]
    assert "Title: An article" in asked and "Reader: Was heißt das" in asked
    assert "Second opinion (other-model): Looks right." in asked
    [(content, memory_class, tags)] = memory.added
    assert 'discussed "An article" (https://ex.com/a) in the reader, 3 turns.' in content
    assert content.endswith("They talked about the crew.")
    assert memory_class == "work-note" and tags == ["reader-chat", "discussion"]
    # saved again: the story's summary is replaced, not added again
    await remember_discussion(settings, 1, turns)
    assert len(memory.added) == 1 and memory.updated == [("m1", content)]
    with connection(settings) as conn:
        assert conn.execute("SELECT memory_id FROM saves").fetchone()[0] == "m1"


def test_saved_discussion_reaches_the_memory_only_when_set_up(tmp_path, monkeypatch):
    from discover_app import chat
    from discover_app.chat import ChatTurn, remember_saved

    scheduled = []
    monkeypatch.setattr(chat, "_in_background", lambda coro: scheduled.append(coro.close()))
    turns = [ChatTurn(role="user", content="Hi")]
    remember_saved(_settings(tmp_path, llm_chat_model="m"), 1, turns)
    on = _settings(tmp_path, llm_chat_model="m", reader_memory_url="http://memory.test/mcp")
    remember_saved(on, 1, [])
    assert scheduled == []
    remember_saved(on, 1, turns)
    assert len(scheduled) == 1


async def test_memory_client_reads_memory_alpha_replies(tmp_path, monkeypatch):
    """The reply shapes memory-alpha 1.27 gives (measured 2026-11-02)."""
    import pytest

    from discover_app.clients.memory import MemoryClient, MemoryUnavailable

    replies = {
        "search_memory": {
            "results": {"results": [{"id": "a", "memory": "note", "created_at": "2026-11-02"}]}
        },
        "add_memory": {"stored": True, "result": {"results": [{"id": "m9", "event": "ADD"}]}},
        "update_memory": {"updated": False, "reason": "memory not found"},
        "delete_memory": {"deleted": False, "reason": "memory not found"},
    }
    memory = MemoryClient(_settings(tmp_path, reader_memory_url="http://memory.test/mcp"))

    async def call(tool, arguments):
        return replies[tool]

    monkeypatch.setattr(memory, "_call", call)
    assert await memory.search("q", 5) == [{"memory": "note", "created_at": "2026-11-02"}]
    assert await memory.add("c", "lesson", []) == "m9"
    with pytest.raises(MemoryUnavailable, match="memory not found"):
        await memory.update("gone", "c")
    replies["add_memory"] = {"stored": False, "reason": "store fault"}
    with pytest.raises(MemoryUnavailable, match="store fault"):
        await memory.add("c", "lesson", [])
    await memory.delete("gone")  # already gone counts as deleted
    replies["delete_memory"] = {"deleted": False, "reason": "store fault"}
    with pytest.raises(MemoryUnavailable, match="store fault"):
        await memory.delete("m9")


def test_stored_notes_stay_out_of_the_pdf_and_the_push():
    from discover_app.chat import ChatTurn, dumped_turns

    turn = ChatTurn(role="assistant", content="Noted.", remembered=["a note"])
    assert "remembered" not in dumped_turns([turn])[0]


def test_an_answer_with_many_searches_is_cut_not_refused():
    """A second opinion ran 4 searches in each of 3 rounds: Save (and the
    next question) must still go through, with the first searches kept.
    So for an answer or a query longer than the page may send."""
    from discover_app.chat import MAX_MESSAGE_CHARS, MAX_TOOL_CALLS, SaveRequest

    long = SaveRequest.model_validate(
        {
            "discussion": [
                {
                    "role": "assistant",
                    "content": "x" * (MAX_MESSAGE_CHARS + 5),
                    "searches": [{"query": "q" * 600}],
                }
            ]
        }
    )
    assert len(long.discussion[0].content) == MAX_MESSAGE_CHARS
    assert len(long.discussion[0].searches[0].query) == 500
    searches = [{"query": f"q{i}", "results": []} for i in range(12)]
    notes = [f"n{i}" for i in range(12)]
    body = SaveRequest.model_validate(
        {
            "discussion": [
                {"role": "assistant", "content": "A", "searches": searches, "remembered": notes}
            ]
        }
    )
    [turn] = body.discussion
    assert [s.query for s in turn.searches] == [f"q{i}" for i in range(MAX_TOOL_CALLS)]
    assert turn.remembered == notes[:MAX_TOOL_CALLS]


def test_reader_page_sends_searches_and_notes_back():
    from discover_app.ui import render_reader

    page = render_reader(
        {"id": 1, "url": "https://ex.com/a", "title": "T"}, "<p>x</p>", False, None, True, chat=True
    )
    assert "searches: t.searches, remembered: t.remembered" in page
    assert "event.type === 'remember'" in page
    assert "showRemembered(el, note)" in page


class _PreviewLinkwarden:
    def __init__(self, links: list[dict]) -> None:
        self.links = links  # get_link answers, one per poll
        self.previews: list[bytes] = []
        self.downloads: list[int] = []

    async def get_link(self, link_id):
        return self.links.pop(0) if len(self.links) > 1 else self.links[0]

    async def download_archive(self, link_id, fmt):
        from io import BytesIO

        from PIL import Image

        self.downloads.append(fmt)
        out = BytesIO()
        Image.new("RGB", (40, 30), "navy").save(out, "PNG")
        return out.getvalue()

    async def upload_preview(self, link_id, data):
        self.previews.append(data)

    async def aclose(self) -> None:
        pass


async def test_preview_from_the_title_image(tmp_path, monkeypatch):
    from io import BytesIO

    from PIL import Image

    from discover_app import chat as chat_mod

    webp = BytesIO()
    Image.new("RGB", (80, 45), "teal").save(webp, "WEBP")

    async def fake_title_image(settings, url):
        assert url == "https://ex.com/a.webp"
        return chat_mod._jpeg(webp.getvalue())

    monkeypatch.setattr(chat_mod, "_title_image", fake_title_image)
    fake = _PreviewLinkwarden([{"id": 1}])
    ok = await chat_mod.attach_preview(
        _settings(tmp_path), 1, "https://ex.com/a.webp", linkwarden=fake
    )
    assert ok and fake.previews[0][:3] == b"\xff\xd8\xff"  # a JPEG
    assert fake.downloads == []


async def test_preview_waits_for_the_screenshot(tmp_path):
    from discover_app import chat as chat_mod

    fake = _PreviewLinkwarden(
        [{"image": None}, {"image": None}, {"image": "archives/17/9.png", "lastPreserved": "x"}]
    )
    ok = await chat_mod.attach_preview(_settings(tmp_path), 9, None, linkwarden=fake, poll_s=0)
    assert ok and fake.downloads == [0] and fake.previews[0][:3] == b"\xff\xd8\xff"


async def test_preview_gives_up_without_a_screenshot(tmp_path):
    from discover_app import chat as chat_mod

    preserved = _PreviewLinkwarden([{"image": "unavailable", "lastPreserved": "x"}])
    assert not await chat_mod.attach_preview(_settings(tmp_path), 9, None, linkwarden=preserved)
    never = _PreviewLinkwarden([{"image": None}])
    assert not await chat_mod.attach_preview(
        _settings(tmp_path), 9, None, linkwarden=never, wait_s=0, poll_s=0
    )
    assert preserved.previews == never.previews == []


def test_jpeg_rejects_what_is_not_a_picture():
    from discover_app.chat import _jpeg

    assert _jpeg(b"<html>not a picture</html>") is None


class _RecordingRerankLLM(_FakeRerankLLM):
    """Records each re-rank prompt; replies from a list, one per call (an
    Exception entry is raised instead)."""

    def __init__(self, replies: list) -> None:
        super().__init__("")
        self.replies = replies
        self.prompts: list[str] = []

    async def chat(self, messages, temperature: float = 0.0, **kwargs) -> str:
        self.prompts.append(messages[0]["content"])
        reply = self.replies[min(len(self.prompts), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply


def _add_downvote(conn: sqlite3.Connection, url_key: str, vec: list[float]) -> None:
    conn.execute(
        "INSERT INTO feedback(candidate_id, url, axis, value, embedding, section) "
        "VALUES(NULL, ?, 'interest', 'down', ?, 'curated')",
        (url_key, sqlite_vec.serialize_float32(vec)),
    )


async def test_rerank_prompt_shows_kept_and_rejected_titles(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_link_vec(conn, 1, "https://kept.example/k8s", [1.0, 0, 0, 0])
        conn.execute("UPDATE links SET name = 'Kubernetes operators in depth' WHERE id = 1")
        _add_downvote(conn, "news.example/bundestag", [0, 0, 1.0, 0])
        _add_candidate(conn, 1, "https://hn.example/a", "Operator patterns", [0.9, 0.1, 0, 0])
    llm = _RecordingRerankLLM(['[{"i": 0, "score": 0.9, "why": "k8s"}]'])
    assert await build_feed(settings, llm) == 1
    (prompt,) = llm.prompts
    assert "Kubernetes operators in depth" in prompt  # the interest, by a kept page
    assert "news.example/bundestag" in prompt  # rejected story, by URL without a title
    assert "0. Operator patterns" in prompt


async def test_rerank_chunks_the_shortlist_and_survives_a_failed_chunk(tmp_path):
    settings = _settings(tmp_path, knn_k=200, rerank_top_n=120, feed_size=200)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        for i in range(120):
            _add_candidate(
                conn, i + 1, f"https://hn.example/{i}", f"story {i}", [1.0, i / 200, 0, 0]
            )
    low = "[" + ",".join(f'{{"i": {i}, "score": 0.1}}' for i in range(50)) + "]"
    llm = _RecordingRerankLLM([low, RuntimeError("endpoint down"), low])
    wrote = await build_feed(settings, llm)
    reranks = [p for p in llm.prompts if p.startswith("You are curating")]
    assert len(reranks) == 3  # 50 + 50 + 20
    # chunks 1 and 3 scored everything below MIN_RELEVANCE; the failed chunk
    # keeps its 50 stories on similarity
    assert wrote == 50


async def test_min_relevance_drops_low_scores_but_keeps_unscored(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_candidate(conn, 1, "https://hn.example/a", "fits", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://hn.example/b", "general news", [0.9, 0.1, 0, 0])
        _add_candidate(conn, 3, "https://hn.example/c", "not scored", [0.8, 0.2, 0, 0])
    llm = _RecordingRerankLLM(['[{"i": 0, "score": 0.9}, {"i": 1, "score": 0.15}]'])
    assert await build_feed(settings, llm) == 2
    with connection(settings) as conn:
        ids = {r[0] for r in conn.execute("SELECT candidate_id FROM feed_items")}
    assert ids == {1, 3}


async def test_min_similarity_floor_leaves_slots_empty(tmp_path):
    settings = _settings(tmp_path, min_similarity=0.5)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_candidate(conn, 1, "https://hn.example/a", "close", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://hn.example/b", "far", [0.3, 0.954, 0, 0])
    assert await build_feed(settings, _FakeRerankLLM("garbage")) == 1
    with connection(settings) as conn:
        ids = [r[0] for r in conn.execute("SELECT candidate_id FROM feed_items")]
    assert ids == [1]


async def test_story_nearer_a_downvote_than_any_kept_page_is_dropped(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_link_vec(conn, 1, "https://kept.example/a", [1.0, 0, 0, 0])
        _add_downvote(conn, "news.example/politics", [0.6, 0.8, 0, 0])
        _add_candidate(conn, 1, "https://hn.example/a", "like a kept page", [0.95, 0.31, 0, 0])
        _add_candidate(conn, 2, "https://hn.example/b", "like the downvote", [0.62, 0.78, 0, 0])
    assert await build_feed(settings, _FakeRerankLLM("garbage")) == 1
    with connection(settings) as conn:
        ids = [r[0] for r in conn.execute("SELECT candidate_id FROM feed_items")]
    assert ids == [1]


async def test_rerank_reply_is_held_to_one_score_per_story(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        for i in range(3):
            _add_candidate(conn, i + 1, f"https://hn.example/{i}", f"story {i}", [1.0, i / 9, 0, 0])
    sent: list[dict] = []

    class _Schema(_RecordingRerankLLM):
        async def chat(self, messages, temperature: float = 0.0, **kwargs) -> str:
            sent.append(kwargs)
            return await super().chat(messages, temperature)

    scores = ",".join(f'{{"i": {i}, "score": 0.9, "why": "fits [{i}]"}}' for i in range(3))
    assert await build_feed(settings, _Schema([f'{{"scores": [{scores}]}}'])) == 3
    with connection(settings) as conn:
        reasons = {r[0] for r in conn.execute("SELECT reason FROM feed_items")}
    assert reasons == {"fits [0]", "fits [1]", "fits [2]"}  # read out of the object
    # an object at the root (some engines answer 400 to a list there) that holds an
    # array of exactly as many scores as stories: a model cannot answer with
    # an empty array, a fenced block or fewer scores
    root = sent[0]["response_format"]["json_schema"]["schema"]
    assert (root["type"], root["required"]) == ("object", ["scores"])
    schema = root["properties"]["scores"]
    assert (schema["type"], schema["minItems"], schema["maxItems"]) == ("array", 3, 3)
    assert schema["items"]["required"] == ["i", "score", "why"]
    assert sent[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


async def test_rerank_turns_thinking_off_and_retries_without_it(tmp_path):
    from openai import BadRequestError

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_candidate(conn, 1, "https://hn.example/a", "fits", [1.0, 0, 0, 0])

    class _Strict(_RecordingRerankLLM):
        async def chat(self, messages, temperature: float = 0.0, **kwargs) -> str:
            if "extra_body" in kwargs:
                assert kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
                assert "response_format" in kwargs
                request = httpx.Request("POST", "http://llm/v1/chat/completions")
                raise BadRequestError(
                    "unknown field", response=httpx.Response(400, request=request), body=None
                )
            assert "response_format" not in kwargs
            return await super().chat(messages, temperature)

    llm = _Strict(['<think>hm</think>[{"i": 0, "score": 0.9, "why": "fits"}]'])
    assert await build_feed(settings, llm) == 1
    with connection(settings) as conn:
        reason = conn.execute("SELECT reason FROM feed_items").fetchone()[0]
    assert reason == "fits"  # scored by the retry, reasoning stripped


class _RecordingEmbedLLM(_FakeEmbedLLM):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return await super().embed(texts)


_SITE_WALL = "Cookies zustimmen Besuchen Sie die Seite wie gewohnt mit Werbung und Tracking. " * 8
_LINK_ARTICLE = "Kubernetes operators reconcile desired state with a control loop. " * 10


def _add_link_text(conn, link_id: int, url: str, name: str | None, text: str | None, desc=None):
    conn.execute(
        "INSERT INTO links(id, url, name, description, text_content) VALUES(?, ?, ?, ?, ?)",
        (link_id, url, name, desc, text),
    )


async def test_links_embed_from_their_own_text_not_a_sites_wall(tmp_path):
    from discover_app.pipeline.embedding import embed_pending_links

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        for i, slug in enumerate(["rust-compiler-gets-faster", "linux-kernel-drops-old-cpus", "x"]):
            _add_link_text(
                conn, i + 1, f"https://golem.example/news/{slug}-2511-1.html", "Golem", _SITE_WALL
            )
        _add_link_text(conn, 10, "https://blog.example/k8s", "Operators", _LINK_ARTICLE)
        _add_link_text(
            conn,
            11,
            "https://cnbc.example/2026/01/28/tesla-ends-model-s.html",
            "Tesla ends Model S",
            "Access Denied. You don't have permission.",
        )
        _add_link_text(
            conn,
            12,
            "https://x.example/someone/status/2044051379916882067",
            None,
            "Something went wrong, but don't fret.",
        )
    llm = _RecordingEmbedLLM()
    assert await embed_pending_links(settings, llm) == 4
    joined = "\n".join(llm.texts)
    assert "Cookies zustimmen" not in joined and "Golem" not in joined  # shared by 3: the site's
    assert "rust compiler gets faster" in joined  # the URL slug names the topic instead
    assert "Access Denied" not in joined  # too short to be an article
    assert "Tesla ends Model S tesla ends model" in joined
    assert any(t.startswith("Operators Kubernetes operators") for t in llm.texts)
    with connection(settings) as conn:
        rows = dict(conn.execute("SELECT id, embedding IS NOT NULL FROM links").fetchall())
        vec_ids = {r[0] for r in conn.execute("SELECT rowid FROM vec_links")}
    # the slug "x" page and the bare status URL have no words of their own
    assert rows == {1: 1, 2: 1, 3: 0, 10: 1, 11: 1, 12: 0}
    assert vec_ids == {1, 2, 10, 11}


async def test_links_are_embedded_again_when_a_wall_appears(tmp_path):
    from discover_app.pipeline.embedding import embed_pending_links

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_link_text(conn, 1, "https://golem.example/news/rust-compiler", "Golem", _SITE_WALL)
        _add_link_text(conn, 2, "https://golem.example/news/linux-kernel", "Golem", _SITE_WALL)
    llm = _RecordingEmbedLLM()
    await embed_pending_links(settings, llm)
    assert all("Cookies zustimmen" in t for t in llm.texts)  # two pages: not yet a pattern
    assert await embed_pending_links(settings, llm) == 0  # nothing changed, nothing to do
    with connection(settings) as conn:
        _add_link_text(
            conn, 3, "https://golem.example/news/open-source-office", "Golem", _SITE_WALL
        )
    llm = _RecordingEmbedLLM()
    assert await embed_pending_links(settings, llm) == 3  # the third copy re-embeds all
    assert not any("Cookies" in t for t in llm.texts)


# ── Diagrams as SVG ─────────────────────────────────────────────


def test_is_diagram_wants_wide_box_drawings_only():
    from discover_app.diagrams import is_diagram

    assert is_diagram(_DIAGRAM)
    ascii_boxes = "\n".join(
        ["+------------------+      +------------------+"]
        + ["|  client process  | ---> |  server process  |"]
        + ["+------------------+      +------------------+"]
    )
    assert is_diagram(ascii_boxes)
    assert not is_diagram("├── src\n│   └── main.py\n└── README.md")  # narrow: fits a phone
    assert not is_diagram("int main(void) {\n    return 0; /* " + "x" * 60 + " */\n}")
    assert not is_diagram(_PLAIN)


def test_clean_svg_keeps_drawing_and_drops_everything_active():
    from discover_app.diagrams import clean_svg

    dirty = (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'viewBox="0 0 360 200" width="360" height="200" onload="alert(1)">'
        "<script>alert(2)</script><style>text{fill:red}</style>"
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="4" refY="4" orient="auto">'
        '<path d="M0,0 L8,4 L0,8 z" fill="currentColor"/></marker></defs>'
        '<rect x="10" y="10" width="340" height="60" fill="#ff0000" stroke="currentColor" '
        'style="fill:url(javascript:alert(3))"/>'
        '<text x="180" y="45" text-anchor="middle" fill="currentColor" font-size="14">'
        "Linux &amp; &lt;FTL&gt;</text>"
        '<line x1="180" y1="70" x2="180" y2="120" stroke="currentColor" marker-end="url(#arrow)"/>'
        '<a xlink:href="javascript:alert(4)"><text x="1" y="1">link</text></a>'
        '<foreignObject><div xmlns="http://www.w3.org/1999/xhtml">x</div></foreignObject>'
        '<image href="https://tracker.ex/p.png"/>'
        '<path d="M0 0" fill="url(https://evil.ex/x#y)"/>'
        "</svg>"
    )
    svg = clean_svg(dirty, "d0")
    for bad in (
        "script",
        "alert",
        "style",
        "onload",
        "href",
        "foreignObject",
        "image",
        "evil",
        "#ff0000",
    ):
        assert bad not in svg
    assert svg.startswith("<svg") and 'viewBox="0 0 360 200"' in svg
    assert "width=" not in svg.split(">")[0]  # the page sizes it
    assert "Linux &amp; &lt;FTL&gt;</text>" in svg
    assert 'id="d0-arrow"' in svg and 'marker-end="url(#d0-arrow)"' in svg
    assert '<rect x="10" y="10" width="340" height="60" fill="currentColor"' in svg
    assert clean_svg("not svg at all", "d0") is None
    assert clean_svg('<svg xmlns="http://www.w3.org/2000/svg"><text>x</text></svg>', "d0") is None
    assert clean_svg('<svg viewBox="0 0 1 1"><rect/></svg>', "d0") is None  # no labels


async def test_draw_diagrams_replaces_wide_drawings(tmp_path, monkeypatch):
    import html as html_mod

    from discover_app import diagrams

    pre = f"<pre><code>{html_mod.escape(_DIAGRAM)}</code></pre>"
    code = "<pre><code>if (x) { y(); }</code></pre>"
    blocks = ["<p>Intro.</p>", pre, code]
    asked = []

    async def fake_draw(client, model, text, effort):
        asked.append((model, text, effort))
        return (
            '```svg\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 100">'
            '<rect x="0" y="0" width="360" height="100" fill="none" stroke="currentColor"/>'
            '<text x="180" y="50" fill="currentColor">FTL Kernel</text></svg>\n```'
        )

    monkeypatch.setattr(diagrams, "_draw", fake_draw)
    off = _settings(tmp_path)
    assert await diagrams.draw_diagrams(blocks, off) == blocks and not asked
    on = _settings(tmp_path, diagram_llm_token="t", diagram_llm_model="m/svg")  # noqa: S106
    out = await diagrams.draw_diagrams(blocks, on)
    assert asked == [("m/svg", _DIAGRAM, "")]
    assert out[0] == blocks[0] and out[2] == code
    assert out[1].startswith('<figure class="diagram"><svg ') and "FTL Kernel" in out[1]

    # a failed drawing shows the error image in the diagram's place
    async def unusable(client, model, text, effort):
        return "Sorry, I cannot draw that."

    async def no_credits(client, model, text, effort):
        raise RuntimeError("Error code: 402 - This request requires more credits")

    for failure in (unusable, no_credits):
        monkeypatch.setattr(diagrams, "_draw", failure)
        out = await diagrams.draw_diagrams(blocks, on)
        assert out[0] == blocks[0] and out[2] == code
        assert out[1].startswith('<figure class="diagram diagram-error"><svg ')
        assert "Diagram not available" in out[1] and "currentColor" in out[1]


async def test_draw_leaves_room_for_reasoning():
    """Claude Haiku 5.5 reasons 8-22k tokens before it draws: max_tokens
    must leave room for the SVG, and the effort goes out only when set."""
    from types import SimpleNamespace

    from discover_app import diagrams

    sent = []

    async def create(**kwargs):
        sent.append(kwargs)
        message = SimpleNamespace(content="<svg/>")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert await diagrams._draw(client, "m", "box", "") == "<svg/>"
    assert await diagrams._draw(client, "m", "box", "low") == "<svg/>"
    assert all(kwargs["max_tokens"] >= 32000 for kwargs in sent)
    assert "extra_body" not in sent[0]
    assert sent[1]["extra_body"] == {"reasoning": {"effort": "low"}}


# --- un-save ---


class _FakeLinkwardenDeleting(_FakeLinkwardenWriter):
    def __init__(self, fail: bool = False) -> None:
        super().__init__()
        self.deleted: list[int] = []
        self.fail = fail

    async def delete_link(self, link_id):
        if self.fail:
            raise httpx.ConnectError("no route to linkwarden")
        self.deleted.append(link_id)


async def test_unsave_removes_the_links_and_the_save_but_keeps_votes(tmp_path):
    from discover_app.pipeline.feedback import unsave_candidate

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "a", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/b", "b", [0, 1.0, 0, 0])
        _serve(conn, 1, "curated")
    fake = _FakeLinkwardenDeleting()
    await capture_candidate(settings, 1, linkwarden=fake)  # link 4711
    await capture_candidate(settings, 2, linkwarden=fake)
    record_feedback(settings, 1, "interest", "up")
    blob = sqlite_vec.serialize_float32
    with connection(settings) as conn:
        # the poll mirrored the save, and an older bookmark of the same page
        for link_id, url in ((4711, "https://ex.com/a"), (12, "http://www.ex.com/a/")):
            conn.execute(
                "INSERT INTO links(id, url, embedding) VALUES(?, ?, ?)",
                (link_id, url, blob([1.0, 0, 0, 0])),
            )
            conn.execute(
                "INSERT INTO vec_links(rowid, embedding) VALUES(?, ?)",
                (link_id, blob([1.0, 0, 0, 0])),
            )
    assert await unsave_candidate(settings, 1, linkwarden=fake) == {"status": "unsaved"}
    assert sorted(fake.deleted) == [12, 4711]
    with connection(settings) as conn:
        assert [r[0] for r in conn.execute("SELECT url_key FROM saves")] == ["ex.com/b"]
        assert conn.execute("SELECT COUNT(*) FROM links").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM vec_links").fetchone()[0] == 0
        rows = conn.execute("SELECT axis, value FROM feedback WHERE candidate_id = 1").fetchall()
    assert [tuple(r) for r in rows] == [("interest", "up")]  # the vote stays
    # idempotent, and Save works again afterwards
    assert await unsave_candidate(settings, 1, linkwarden=fake) == {"status": "unsaved"}
    assert len(fake.deleted) == 2
    assert (await capture_candidate(settings, 1, linkwarden=fake))["status"] == "saved"


async def test_unsave_keeps_everything_when_linkwarden_fails(tmp_path):
    from discover_app.pipeline.feedback import unsave_candidate

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "a", [1.0, 0, 0, 0])
    await capture_candidate(settings, 1, linkwarden=_FakeLinkwardenDeleting())
    with pytest.raises(httpx.ConnectError):
        await unsave_candidate(settings, 1, linkwarden=_FakeLinkwardenDeleting(fail=True))
    with connection(settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM saves").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 1
    with pytest.raises(LookupError):
        await unsave_candidate(settings, 999, linkwarden=_FakeLinkwardenDeleting())


async def test_linkwarden_delete_link_treats_gone_as_deleted(tmp_path):
    from discover_app.clients.linkwarden import LinkwardenClient

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path.endswith("/2"):  # what Linkwarden says for a missing link
            return httpx.Response(401, json={"response": "Collection is not accessible."})
        if request.url.path.endswith("/3"):
            return httpx.Response(401, json={"response": "You must be logged in."})
        return httpx.Response(200, json={})

    client = LinkwardenClient(_settings(tmp_path))
    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://lw.test/api/v1"
    )
    await client.delete_link(1)
    await client.delete_link(2)  # already gone
    assert calls == [("DELETE", "/api/v1/links/1"), ("DELETE", "/api/v1/links/2")]
    with pytest.raises(httpx.HTTPStatusError):
        await client.delete_link(3)  # a bad token is an error, not "gone"
    await client.aclose()


def test_unsave_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path).model_copy(update={"linkwarden_token": ""})  # saves stay local
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "a", [1.0, 0, 0, 0])
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    client = TestClient(app_mod.create_app())
    assert client.post("/feed/1/save").json()["status"] == "saved"
    assert client.delete("/feed/1/save").json() == {
        "status": "unsaved",
        "linkwarden_id": None,
        "attached": None,
    }
    with connection(settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM saves").fetchone()[0] == 0
    assert client.delete("/feed/999/save").status_code == 404
    # the page toggles: a second tap on a saved Save undoes it
    page = client.get("/ui").text
    assert "post(card.dataset.id, 'save', undefined, 'DELETE')" in page


def test_unsave_deletes_the_discussion_summary(tmp_path, monkeypatch):
    import asyncio

    import httpx
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod
    from discover_app import chat

    settings = _settings(
        tmp_path, llm_chat_model="m", reader_memory_url="http://memory.test/mcp"
    ).model_copy(update={"linkwarden_token": ""})  # saves stay local
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/a", "a", [1.0, 0, 0, 0])
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    memory, scheduled = _ChatMemory(), []
    monkeypatch.setattr(chat, "MemoryClient", lambda s: memory)
    monkeypatch.setattr(chat, "_in_background", scheduled.append)
    client = TestClient(app_mod.create_app())
    assert client.post("/feed/1/save").json()["status"] == "saved"
    with connection(settings) as conn:
        conn.execute("UPDATE saves SET memory_id = 'm1'")
    # Linkwarden refuses: the unsave fails and the summary stays

    async def refuse(*args, **kwargs):
        raise httpx.ConnectError("down")

    with monkeypatch.context() as m:
        m.setattr(app_mod, "unsave_candidate", refuse)
        assert client.delete("/feed/1/save").status_code == 502
    assert scheduled == []
    assert client.delete("/feed/1/save").json()["status"] == "unsaved"
    [job] = scheduled
    asyncio.run(job)
    assert memory.deleted == ["m1"]
    # unsaved again: no summary left to forget
    client.delete("/feed/1/save")
    assert len(scheduled) == 1
    # memory-alpha down: logged, nothing raised
    memory.fail = True
    asyncio.run(chat.forget_discussion(settings, "m2"))


def test_site_penalty_rules():
    from datetime import date

    from discover_app.pipeline.readable import current_penalty, penalty_after_failure

    assert penalty_after_failure(0.0) == 0.2  # first failure
    assert penalty_after_failure(0.2) == pytest.approx(0.3)  # every further one
    day = date(2026, 10, 1)
    assert current_penalty(0.5, day, day) == 0.5
    assert current_penalty(0.5, day, date(2026, 10, 2)) == pytest.approx(0.3)
    assert current_penalty(0.5, day, date(2026, 10, 4)) == 0.0  # never a boost


def test_record_failure_recovers_then_restarts(tmp_path):
    from datetime import date

    from discover_app.pipeline.readable import record_failure, site_penalties

    settings = _settings(tmp_path)
    init_db(settings)
    day1, day2, day5 = date(2026, 10, 1), date(2026, 10, 2), date(2026, 10, 5)
    with connection(settings) as conn:
        assert record_failure(conn, "msn.com", day1) == 0.2
        assert record_failure(conn, "msn.com", day1) == pytest.approx(0.3)
        assert record_failure(conn, "msn.com", day1) == pytest.approx(0.4)
        # a failure-free day takes 0.2 off before the next failure adds 0.1
        assert record_failure(conn, "msn.com", day2) == pytest.approx(0.3)
        assert site_penalties(conn, day2) == {"msn.com": pytest.approx(0.3)}
        assert site_penalties(conn, day5) == {}
        # fully recovered: the next failure is a first failure again
        assert record_failure(conn, "msn.com", day5) == 0.2


_PROSE = " ".join(f"Sentence number {i} says something about the story." for i in range(12))
_ARTICLE_PAGE = f"<html><body><article><p>{_PROSE}</p></article></body></html>".encode()
_CONSENT_PAGE = (
    "<html><body><article><p>"
    + " ".join(f"We use cookies for purpose number {i} on this site." for i in range(12))
    + "</p></article></body></html>"
).encode()


class _JudgeLLM:
    """Chat double for article.get_page: calls a page the article unless it
    talks about cookies, and picks the button labelled "Accept all"."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.prompts: list[str] = []

    async def chat(self, messages, **kwargs):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("endpoint down")
        if "Can the text be read in place of the page?" in prompt:
            return json.dumps({"article": "cookies" not in prompt})
        labels = re.findall(r"^(\d+)\. (.+)$", prompt, re.M)
        choice = next((int(n) for n, label in labels if label == "Accept all"), None)
        return json.dumps({"choice": choice})


class _FakeTab:
    """A browser tab whose page shows ``before`` until "Accept all" is clicked."""

    def __init__(self, before: bytes, after: bytes):
        self.page, self.after, self.clicks = before, after, []

    async def html(self):
        return self.page

    async def buttons(self):
        return ["Menu", "Settings", "Accept all"]

    async def click(self, n):
        self.clicks.append(n)
        if n == 2:
            self.page = self.after


def _fake_browser(monkeypatch, tab: _FakeTab | None, opened: list):
    from contextlib import asynccontextmanager

    from discover_app import article

    @asynccontextmanager
    async def open_tab(settings, url, proxy=None):
        opened.append(url)
        if tab is None:
            raise article.browser.PlaywrightError("browser down")
        yield tab

    monkeypatch.setattr(article.browser, "open_tab", open_tab)


def _plain_pages(monkeypatch, pages: dict):
    from discover_app import article

    monkeypatch.setattr(article, "is_article", _is_article)  # the real check

    async def fake_load(url, timeout_s, proxy=None):
        if pages.get(url) == "down":
            raise httpx.ConnectError("refused")
        return pages.get(url)

    monkeypatch.setattr(article, "load_html", fake_load)


async def test_get_page_takes_text_or_a_playable_video(tmp_path, monkeypatch):
    from discover_app.article import get_page

    settings = _settings(tmp_path)
    _plain_pages(
        monkeypatch,
        {
            "https://a.ex/text": _ARTICLE_PAGE,
            "https://a.ex/video": _video_page(
                '{"@type": "VideoObject", "contentUrl": "https://cdn.ex/v.mp4"}'
            ),
            "https://a.ex/empty": b"<html><body><div>Enable JavaScript</div></body></html>",
        },
    )
    page = await get_page(settings, "https://a.ex/text", "A story")
    assert page is not None and page.article
    page = await get_page(settings, "https://a.ex/video", "A story")
    assert page is not None and not page.article
    assert await get_page(settings, "https://a.ex/empty", "A story") is None
    assert await get_page(settings, "https://a.ex/missing", "A story") is None


async def test_get_page_renders_what_the_plain_fetch_cannot_read(tmp_path, monkeypatch):
    from discover_app.article import get_page

    settings = _settings(tmp_path, browser_ws_url="ws://browser:3000/")
    _plain_pages(monkeypatch, {"https://a.ex/consent": _CONSENT_PAGE})
    opened: list = []
    tab = _FakeTab(_CONSENT_PAGE, _ARTICLE_PAGE)  # autoconsent missed the banner
    _fake_browser(monkeypatch, tab, opened)
    llm = _JudgeLLM()
    page = await get_page(settings, "https://a.ex/consent", "A story", llm)
    assert page == type(page)(_ARTICLE_PAGE, True)
    assert tab.clicks == [2]  # the model picked "Accept all"
    # cached: the next reader of the page fetches nothing
    assert await get_page(settings, "https://a.ex/consent", "A story", llm) == page
    assert opened == ["https://a.ex/consent"]


async def test_get_page_gives_up_when_no_button_accepts(tmp_path, monkeypatch):
    from discover_app.article import get_page

    settings = _settings(tmp_path, browser_ws_url="ws://browser:3000/")
    _plain_pages(monkeypatch, {"https://a.ex/consent": _CONSENT_PAGE})
    tab = _FakeTab(_CONSENT_PAGE, _CONSENT_PAGE)  # the banner stays
    _fake_browser(monkeypatch, tab, [])
    assert await get_page(settings, "https://a.ex/consent", "A story", _JudgeLLM()) is None
    assert tab.clicks == [2, 2]  # MAX_CLICKS tries, then unreadable


async def test_get_page_keeps_the_text_when_the_chat_model_fails(tmp_path, monkeypatch):
    from discover_app.article import get_page

    settings = _settings(tmp_path, browser_ws_url="ws://browser:3000/")
    _plain_pages(monkeypatch, {"https://a.ex/text": _ARTICLE_PAGE})
    opened: list = []
    _fake_browser(monkeypatch, None, opened)
    page = await get_page(settings, "https://a.ex/text", "A story", _JudgeLLM(fail=True))
    assert page is not None and page.article
    assert opened == []  # the extractor's verdict stands: no browser


async def test_get_page_is_unreachable_when_nothing_loads(tmp_path, monkeypatch):
    from discover_app.article import Unreachable, get_page

    settings = _settings(tmp_path, browser_ws_url="ws://browser:3000/")
    _plain_pages(monkeypatch, {"https://a.ex/down": "down", "https://a.ex/consent": _CONSENT_PAGE})
    _fake_browser(monkeypatch, None, [])  # and the browser is down too
    with pytest.raises(Unreachable):
        await get_page(settings, "https://a.ex/down", "A story", _JudgeLLM())
    # the browser being down says nothing about the page either
    with pytest.raises(Unreachable):
        await get_page(settings, "https://a.ex/consent", "A story", _JudgeLLM())


def test_site_of_keys_on_host_and_first_directory():
    from discover_app.pipeline.readable import site_of

    assert site_of("https://www.tagesschau.de/tagesthemen/tt-12874.html") == (
        "tagesschau.de/tagesthemen"
    )
    assert site_of("https://www.tagesschau.de/inland/a/b-100.html") == "tagesschau.de/inland"
    assert site_of("https://www.youtube.com/watch?v=x") == "youtube.com"
    assert site_of("https://ok.ex/") == "ok.ex"


async def test_check_pages_leaves_pages_that_did_not_load_unchecked(tmp_path, monkeypatch):
    from discover_app.article import Unreachable
    from discover_app.pipeline import readable

    settings = _settings(tmp_path)
    init_db(settings)
    down = True

    async def flaky(settings, url, title, llm):
        if down:
            raise Unreachable(url)
        return readable.PageCheck(True, None)

    monkeypatch.setattr(readable, "check_page", flaky)
    items = [(1, "https://carbuzz.com/a", "A story")]
    assert await readable.check_pages(settings, items) == {}
    with connection(settings) as conn:
        assert readable.site_penalties(conn) == {}
    down = False
    checked = {1: readable.PageCheck(True, None)}
    assert await readable.check_pages(settings, items) == checked  # checked again


async def test_check_pages_checks_each_story_once(tmp_path, monkeypatch):
    from discover_app.pipeline import readable

    settings = _settings(tmp_path)
    init_db(settings)
    fetched = []

    async def fake_readable(settings, url, title, llm):
        fetched.append(url)
        return readable.PageCheck("msn" not in url, None)

    monkeypatch.setattr(readable, "check_page", fake_readable)
    items = [
        (1, "https://www.msn.com/a", "A"),
        (2, "https://msn.com/b", "B"),
        (3, "https://ok.ex/c", "C"),
    ]
    ok, walled = readable.PageCheck(True, None), readable.PageCheck(False, None)
    checks = {1: walled, 2: walled, 3: ok}
    assert await readable.check_pages(settings, items) == checks
    assert await readable.check_pages(settings, items) == checks
    assert len(fetched) == 3  # the second call reuses the stored results
    with connection(settings) as conn:
        # two failures from one site, charged once each
        assert readable.site_penalties(conn) == {"msn.com": pytest.approx(0.3)}


async def test_build_feed_ranks_down_sites_the_reader_cannot_show(tmp_path, monkeypatch):
    from discover_app.pipeline import readable

    async def fake_readable(settings, url, title, llm):
        return readable.PageCheck("msn" not in url, None)

    monkeypatch.setattr(readable, "check_page", fake_readable)
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0.0, 0.0, 0.0])
        _add_candidate(conn, 1, "https://www.msn.com/a", "msn story", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ok.ex/b", "readable story", [0.9, 0.1, 0, 0])
        _add_candidate(conn, 3, "https://msn.com/c", "second msn story", [0.8, 0.2, 0, 0])
    llm = _FakeRerankLLM(
        '[{"i": 0, "score": 0.9, "why": "a"}, {"i": 1, "score": 0.8, "why": "b"},'
        ' {"i": 2, "score": 0.5, "why": "c"}]'
    )
    await build_feed(settings, llm)
    with connection(settings) as conn:
        rows = conn.execute(
            "SELECT candidate_id, score FROM feed_items WHERE section = 'curated' ORDER BY rank"
        ).fetchall()
    # two msn failures put msn.com at 0.3: story 1 drops to 0.6, behind
    # story 2, and story 3 to 0.2, below MIN_RELEVANCE (0.3)
    assert [(r[0], round(r[1], 2)) for r in rows] == [(2, 0.8), (1, 0.6)]


def test_page_date_is_the_pages_own():
    from datetime import date

    from discover_app.pipeline import readable

    page = (
        b'<html><head><meta property="article:published_time" content="2015-12-11T10:00:00Z">'
        b"</head><body><p>Introducing OpenAI.</p></body></html>"
    )
    assert readable.page_date(page, "https://openai.com/index/introducing-openai/") == date(
        2015, 12, 11
    )
    assert (
        readable.page_date(b"<html><body><p>No date.</p></body></html>", "https://ex.com/a") is None
    )
    settings = Settings(candidate_max_age_days=14)
    today = date(2026, 10, 11)
    assert readable.is_stale(readable.PageCheck(True, date(2015, 12, 11)), settings, today)
    assert not readable.is_stale(readable.PageCheck(True, date(2026, 9, 27)), settings, today)
    assert not readable.is_stale(readable.PageCheck(True, None), settings, today)


async def test_build_feed_drops_old_pages_posted_again(tmp_path, monkeypatch):
    """A story is dated by its listing; an old page posted again is not new."""
    from datetime import date

    from discover_app.pipeline import readable

    async def dated(settings, url, title, llm):
        return readable.PageCheck(True, date(2015, 12, 11) if "old" in url else None)

    monkeypatch.setattr(readable, "check_page", dated)
    settings = _no_linkwarden(tmp_path, feed_size=10, broad_ratio=0.3)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0.0, 0.0, 0.0])
        _add_candidate(conn, 1, "https://hn.example/old", "OpenAI (2015)", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://hn.example/new", "new story", [0.9, 0.1, 0, 0])
        for i in range(12):
            url = f"https://sx.example/{'old' if i % 2 else 'new'}/{i}"
            _add_candidate(conn, 10 + i, url, f"sx {i}", [0, 0, 0, 1.0])
            conn.execute(
                "UPDATE candidates SET source='searxng', topic='Science' WHERE id=?", (10 + i,)
            )
    set_topic(settings, "Science", True)
    await build_feed(settings, _FakeRerankLLM('[{"i": 0, "score": 0.9}, {"i": 1, "score": 0.8}]'))
    with connection(settings) as conn:
        served = dict(conn.execute("SELECT candidate_id, section FROM feed_items").fetchall())
        published = conn.execute("SELECT published FROM page_checks WHERE candidate_id = 1")
        assert published.fetchone()[0] == "2015-12-11"
    assert served.get(2) == "curated" and 1 not in served
    explored = [cid for cid, section in served.items() if section == "broad"]
    assert explored and all(cid % 2 == 0 for cid in explored)  # odd ids are the old pages


def test_exploring_prefers_sites_without_a_penalty(tmp_path):
    import random

    from discover_app.pipeline.broad import pick_broad_items

    settings = _settings(tmp_path, epsilon=1.0)  # always the newest-story pick
    init_db(settings)
    set_topic(settings, "Science", True)
    with connection(settings) as conn:
        _add_candidate(conn, 10, "https://ok.ex/old", "older", [0, 1.0, 0, 0])
        _add_candidate(conn, 11, "https://msn.com/new", "newest", [0, 1.0, 0, 0])
        conn.execute("UPDATE candidates SET source='searxng', topic='Science'")
        rng = random.Random(0)  # noqa: S311 - deterministic test rng
        penalties = {"msn.com": 0.2}
        picks = pick_broad_items(conn, settings, ["Science"], 1, rng, penalties=penalties)
    assert [p["id"] for p in picks] == [10]


class _SameStoryLLM:
    """Chat double for build_feed with dedup: rerank prompts get ``rerank``;
    dedup prompts call a pair one story when both titles share a word from
    ``stories``."""

    def __init__(self, rerank: str, stories: set[str]) -> None:
        self.rerank = rerank
        self.stories = stories

    async def chat(self, messages, temperature: float = 0.0, **kwargs) -> str:
        import json

        prompt = messages[0]["content"]
        if prompt.startswith("You are curating"):
            return self.rerank
        pairs = re.findall(r"^(\d+)\. A: (.*)\n   B: (.*)$", prompt, re.M)
        return json.dumps(
            {
                n: {"a": a, "b": b, "same": any(w in a and w in b for w in self.stories)}
                for n, a, b in pairs
            }
        )

    async def aclose(self) -> None:
        pass


def _story(title: str, vec: list[float]) -> dict:
    v = np.array(vec, dtype=np.float32)
    return {"title": title, "snippet": "", "vector": v / np.linalg.norm(v)}


def test_neighbour_pairs_take_the_nearest_above_the_floor():
    from discover_app.pipeline.dedup import neighbour_pairs

    fresh = np.array([[1, 0, 0], [0.9, 0.436, 0], [0, 0, 1]], dtype=np.float32)
    earlier = np.array([[0.8, 0, 0.6], [0, 1, 0]], dtype=np.float32)
    # 0~1 (0.9) asked once; 0~earlier 0 (0.8); 1~earlier 1 (0.436) below the
    # floor; 2~earlier 0 (0.6) at the floor
    assert neighbour_pairs(fresh, earlier) == [(0, 1), (0, 3), (1, 3), (2, 3)]


async def test_duplicates_keep_the_readable_copy_and_drop_repeats():
    from discover_app.pipeline.dedup import duplicates

    llm = _SameStoryLLM("", {"plague", "musk"})
    fresh = [
        _story("msn plague story", [1, 0.05, 0]),  # 0: higher ranked, not readable
        _story("yahoo plague story", [1, 0, 0.05]),  # 1: readable
        _story("musk award again", [0, 1, 0]),  # 2: served yesterday already
        _story("unrelated", [0, 0, 1]),
    ]
    earlier = [_story("musk award", [0, 1, 0.05])]
    readable = {0: False, 1: True, 2: True, 3: True}
    rank = {0: 0.9, 1: 0.8, 2: 0.7, 3: 0.6}
    drop = await duplicates(llm, fresh, earlier, lambda i: (readable[i], rank[i]))
    # each names the story it copies
    assert drop == {0: fresh[1], 2: earlier[0]}
    # both readable: the higher-ranked copy stays
    assert set(await duplicates(llm, fresh[:2], [], lambda i: (True, rank[i]))) == {1}


async def test_duplicates_follow_copies_of_copies():
    from discover_app.pipeline.dedup import duplicates

    llm = _SameStoryLLM("", {"plague"})
    # A ~ B and B ~ the earlier story; A and the earlier story are too far
    # apart to be compared, yet A repeats it through B
    fresh = [_story("plague A", [1, 0, 0]), _story("plague B", [0.8, 0.6, 0])]
    earlier = [_story("plague earlier", [0.28, 0.96, 0])]
    assert set(await duplicates(llm, fresh, earlier, lambda i: (-i,))) == {0, 1}


async def test_verdicts_go_to_their_pair_by_number():
    from discover_app.pipeline.dedup import same_story

    pairs = [(_story(t, [1, 0]), _story(t, [1, 0])) for t in ("a", "b", "c")]
    verdict = '{"a": "", "b": "", "same": %s}'
    yes, no = verdict % "true", verdict % "false"
    llm = _FakeRerankLLM(f'{{"2": {yes}, "0": {no}, "1": {no}}}')
    assert await same_story(llm, pairs) == [False, False, True]
    # a pair without a verdict: the reply is not used
    assert await same_story(_FakeRerankLLM(f'{{"0": {yes}, "2": {yes}}}'), pairs) == [False] * 3


async def test_duplicates_drop_nothing_when_the_chat_model_fails():
    from discover_app.pipeline.dedup import duplicates

    fresh = [_story("a", [1, 0, 0]), _story("b", [1, 0.01, 0])]
    assert await duplicates(_FakeRerankLLM("no json"), fresh, [], lambda i: (i,)) == {}


async def test_build_feed_serves_one_copy_of_a_story(tmp_path, monkeypatch):
    from discover_app.pipeline import readable

    async def fake_readable(settings, url, title, llm):
        return readable.PageCheck("msn" not in url, None)

    monkeypatch.setattr(readable, "check_page", fake_readable)
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0.0, 0.0, 0.0])
        _add_candidate(conn, 1, "https://ok.ex/1", "earlier musk story", [0.7, 0.7, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, '', '2026-10-09')"
        )
        _add_candidate(conn, 2, "https://msn.com/p", "msn plague story", [1.0, 0.05, 0, 0])
        _add_candidate(conn, 3, "https://yahoo.com/p", "yahoo plague story", [1.0, 0, 0.05, 0])
        _add_candidate(conn, 4, "https://ok.ex/4", "musk story again", [0.7, 0.69, 0, 0])
        _add_candidate(conn, 5, "https://ok.ex/5", "other story", [0.9, 0, 0, 0.4])
    rerank = (
        '[{"i": 0, "score": 0.9}, {"i": 1, "score": 0.8}, '
        '{"i": 2, "score": 0.7}, {"i": 3, "score": 0.7}]'
    )
    await build_feed(settings, _SameStoryLLM(rerank, {"plague", "musk"}))
    with connection(settings) as conn:
        served = {
            r[0]
            for r in conn.execute(
                "SELECT candidate_id FROM feed_items WHERE cycle_ts != '2026-10-09'"
            )
        }
    # the readable yahoo copy beats the msn one; the musk story was served before
    assert served == {3, 5}


async def test_a_copy_of_a_shown_story_stays_out_when_the_model_changes_its_mind(tmp_path):
    settings = _settings(tmp_path, feed_size=1)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0.0, 0.0, 0.0])
        _add_candidate(conn, 1, "https://ok.ex/1", "earlier musk story", [0.7, 0.7, 0, 0])
        _serve(conn, 1, "curated")
        _add_candidate(conn, 2, "https://ok.ex/2", "musk story again", [0.7, 0.69, 0, 0])
        _add_candidate(conn, 3, "https://ok.ex/3", "plague story", [1.0, 0, 0.05, 0])
        _add_candidate(conn, 4, "https://ok.ex/4", "plague copy", [1.0, 0, 0.06, 0])
        _add_candidate(conn, 5, "https://ok.ex/5", "comet story", [0.7, 0, 0, 0.7])
        _add_candidate(conn, 6, "https://ok.ex/6", "comet copy", [0.7, 0, 0, 0.71])

    fits = {
        "musk story again": 0.95,
        "plague story": 0.9,
        "plague copy": 0.8,
        "comet story": 0.6,
        "comet copy": 0.5,
    }

    class LLM(_SameStoryLLM):
        async def chat(self, messages, temperature: float = 0.0, **kwargs) -> str:
            import json

            prompt = messages[0]["content"]
            if not prompt.startswith("You are curating"):
                return await super().chat(messages, temperature, **kwargs)
            listed = re.findall(r"^(\d+)\. (.*?) — ", prompt, re.M)
            return json.dumps([{"i": int(i), "score": fits[t], "why": ""} for i, t in listed])

    await build_feed(settings, LLM("", {"musk", "plague", "comet"}))
    with connection(settings) as conn:
        remembered = [
            tuple(r)
            for r in conn.execute(
                "SELECT candidate_id, report_url, method, outcome FROM originals "
                "WHERE method = 'copy' ORDER BY candidate_id"
            )
        ]
    # one slot: the plague story is shown; the comet story is not, so its
    # copy is not a repeat of anything yet
    assert remembered == [
        (2, "https://ok.ex/1", "copy", "dropped"),
        (4, "https://ok.ex/3", "copy", "dropped"),
    ]
    # next morning the model calls no pair the same: the copies stay out
    await build_feed(settings, LLM("", set()))
    with connection(settings) as conn:
        served = {r[0] for r in conn.execute("SELECT candidate_id FROM feed_items")}
    assert served == {1, 3, 5}


async def test_exploring_drops_a_story_for_you_already_has(tmp_path):
    settings = _settings(tmp_path, feed_size=10, broad_ratio=0.3)
    init_db(settings)
    set_topic(settings, "Science", True)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_candidate(conn, 1, "https://hn.example/a", "plague in siberia", [1.0, 0, 0, 0])
        _add_candidate(conn, 10, "https://sx.example/0", "plague report", [0.9, 0.1, 0, 0])
        _add_candidate(conn, 11, "https://sx.example/1", "comet news", [0, 1.0, 0, 0])
        conn.execute("UPDATE candidates SET source='searxng', topic='Science' WHERE id >= 10")
    await build_feed(settings, _SameStoryLLM('[{"i": 0, "score": 0.9}]', {"plague"}))
    with connection(settings) as conn:
        broad = {
            r[0] for r in conn.execute("SELECT candidate_id FROM feed_items WHERE section='broad'")
        }
        copies = conn.execute(
            "SELECT candidate_id, report_url FROM originals WHERE method = 'copy'"
        ).fetchall()
    assert broad == {11}
    assert [tuple(r) for r in copies] == [(10, "https://hn.example/a")]


def test_browser_names_itself_as_plain_chrome():
    """Bot checks stop a browser that calls itself HeadlessChrome."""
    from discover_app import browser

    agent = browser._user_agent("136.0.7103.25")
    assert "Headless" not in agent and "Chrome/136.0.0.0 " in agent


def test_browser_drops_only_closed_browser_noise():
    from discover_app import browser

    logged = []

    class Loop:
        def default_exception_handler(self, context):
            logged.append(context["exception"])

    closed = browser.PlaywrightError("Channel.send: Playwright connection closed")
    other = browser.PlaywrightError("Timeout 5000ms exceeded")
    for exc in (closed, other, ValueError("bug")):
        browser._quiet_closed(Loop(), {"exception": exc})
    assert [str(e) for e in logged] == ["Timeout 5000ms exceeded", "bug"]


# --- held stories (Save for later, 0.7.0) become Archive links on upgrade ---


def _old_holds_table(conn) -> None:
    """The ``holds`` table as 0.7.0 created it."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS holds ("
        "candidate_id INTEGER PRIMARY KEY REFERENCES candidates(id), "
        "held_at TEXT NOT NULL DEFAULT (datetime('now')))"
    )


def _has_holds_table(conn) -> bool:
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'holds'").fetchone())


class _FakeLinkwardenNumbered(_FakeLinkwardenCollections):
    """Numbers each created link; after ``fail_after`` creates, the next one
    raises ``error``."""

    def __init__(self, fail_after: int | None = None, error: Exception | None = None) -> None:
        super().__init__()
        self.fail_after = fail_after
        self.error = error or httpx.ConnectError("Linkwarden down")

    async def create_link(self, url, name, collection_id, tags=None):
        if self.fail_after is not None and len(self.created) >= self.fail_after:
            raise self.error
        await super().create_link(url, name, collection_id, tags)
        link_id = 100 + len(self.created)
        self.created[-1]["id"] = link_id
        return {"id": link_id, "url": url}


async def test_migrate_holds_files_every_held_story_in_archive(tmp_path):
    from discover_app.pipeline.migrate_holds import migrate_holds

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _old_holds_table(conn)
        _add_candidate(conn, 1, "https://ex.com/newer", "newer", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://ex.com/older", "older", [0, 1.0, 0, 0])
        _add_candidate(conn, 3, "https://ex.com/unheld", "unheld", [0, 0, 1.0, 0])
        for cid in (1, 2, 3):
            _serve(conn, cid, "curated")
        conn.execute("INSERT INTO holds VALUES(1, '2026-10-12 08:00:00')")
        conn.execute("INSERT INTO holds VALUES(2, '2026-10-07 08:00:00')")
    fake = _FakeLinkwardenNumbered()
    assert await migrate_holds(settings, linkwarden=fake) == 2
    # oldest hold first, every link in the Archive collection, no vote
    assert [(c["url"], c["collection_id"]) for c in fake.created] == [
        ("https://ex.com/older", 77),
        ("https://ex.com/newer", 77),
    ]
    with connection(settings) as conn:
        assert dict(conn.execute("SELECT url_key, section FROM saves").fetchall()) == {
            "ex.com/older": "archive",
            "ex.com/newer": "archive",
        }
        assert dict(conn.execute("SELECT url_key, linkwarden_id FROM saves").fetchall()) == {
            "ex.com/older": 101,
            "ex.com/newer": 102,
        }
        assert {r[0] for r in conn.execute("SELECT axis FROM feedback")} == {"saved"}
        assert not _has_holds_table(conn)
    # done once: a start without the table is a no-op
    assert await migrate_holds(settings, linkwarden=fake) == 0
    assert len(fake.created) == 2


async def test_migrate_holds_keeps_the_rest_when_linkwarden_is_down(tmp_path, caplog):
    from discover_app.pipeline.migrate_holds import migrate_holds

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _old_holds_table(conn)
        for cid in (1, 2, 3):
            _add_candidate(conn, cid, f"https://ex.com/{cid}", str(cid), [1.0, 0, 0, 0])
            _serve(conn, cid, "curated")
            conn.execute("INSERT INTO holds VALUES(?, ?)", (cid, f"2026-10-0{cid} 08:00:00"))
    fake = _FakeLinkwardenNumbered(fail_after=1)
    with caplog.at_level(logging.ERROR):
        assert await migrate_holds(settings, linkwarden=fake) == 1
    assert "Linkwarden down" in caplog.text
    with connection(settings) as conn:
        assert _has_holds_table(conn)
        assert [r[0] for r in conn.execute("SELECT candidate_id FROM holds ORDER BY 1")] == [2, 3]
        assert conn.execute("SELECT COUNT(*) FROM saves").fetchone()[0] == 1
    # the next start finishes the job
    fake.fail_after = None
    assert await migrate_holds(settings, linkwarden=fake) == 2
    assert [c["url"] for c in fake.created] == [f"https://ex.com/{cid}" for cid in (1, 2, 3)]
    with connection(settings) as conn:
        assert not _has_holds_table(conn)


async def test_migrate_holds_survives_any_error_from_one_story(tmp_path, caplog):
    """A broken Linkwarden answer must not keep the app from starting."""
    from discover_app.pipeline.migrate_holds import migrate_holds

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _old_holds_table(conn)
        for cid in (1, 2, 3):
            _add_candidate(conn, cid, f"https://ex.com/{cid}", str(cid), [1.0, 0, 0, 0])
            _serve(conn, cid, "curated")
            conn.execute("INSERT INTO holds VALUES(?, ?)", (cid, f"2026-10-0{cid} 08:00:00"))
    fake = _FakeLinkwardenNumbered(fail_after=1, error=KeyError("id"))
    with caplog.at_level(logging.ERROR):
        assert await migrate_holds(settings, linkwarden=fake) == 1
    record = next(r for r in caplog.records if "the rest waits for the next start" in r.message)
    assert record.levelno == logging.ERROR and record.exc_info[0] is KeyError
    # the second story failed; the third was never tried, both wait
    assert [c["url"] for c in fake.created] == ["https://ex.com/1"]
    with connection(settings) as conn:
        assert _has_holds_table(conn)
        assert [r[0] for r in conn.execute("SELECT candidate_id FROM holds ORDER BY 1")] == [2, 3]


async def test_migrate_holds_moves_a_held_bookmark_like_the_archive_button(tmp_path):
    """A held story that is already a Linkwarden bookmark is moved to
    Archive, not created again; the hold goes with it."""
    from discover_app.pipeline.migrate_holds import migrate_holds

    settings = _settings(tmp_path, linkwarden_collection_id=17)
    init_db(settings)
    with connection(settings) as conn:
        _old_holds_table(conn)
        _add_candidate(conn, 1, "https://ex.com/a", "a", [1.0, 0, 0, 0])
        _serve(conn, 1, "curated")
        conn.execute("INSERT INTO holds(candidate_id) VALUES(1)")
        conn.execute(
            "INSERT INTO links(id, url, name, collection_id) "
            "VALUES(4711, 'https://ex.com/a/', 'a', 17)"
        )
    fake = _FakeLinkwardenMovable()
    fake.link = {"id": 4711, "url": "https://ex.com/a/", "collectionId": 17, "tags": []}
    assert await migrate_holds(settings, linkwarden=fake) == 1
    assert fake.created == [] and fake.updated[-1]["collectionId"] == 77
    with connection(settings) as conn:
        assert conn.execute("SELECT collection_id FROM links").fetchone()[0] == 77
        assert not _has_holds_table(conn)


def test_prune_keeps_held_candidates_until_they_are_filed(tmp_path):
    settings = _settings(tmp_path, candidate_max_age_days=1)
    init_db(settings)
    with connection(settings) as conn:
        _old_holds_table(conn)
        for cid in (1, 2):
            _add_candidate(conn, cid, f"https://ex.com/{cid}", str(cid), [1.0, 0, 0, 0])
        conn.execute("UPDATE candidates SET fetched_at = '2020-01-01 00:00:00'")
        conn.execute("INSERT INTO holds(candidate_id) VALUES(1)")
    assert prune_candidates(settings) == 1
    with connection(settings) as conn:
        assert [r[0] for r in conn.execute("SELECT id FROM candidates")] == [1]
        conn.execute("DROP TABLE holds")
    assert prune_candidates(settings) == 1


async def test_migrate_holds_without_linkwarden_keeps_local_archive_saves(tmp_path):
    from discover_app.pipeline.migrate_holds import migrate_holds

    settings = Settings(_env_file=None, data_dir=tmp_path, embed_dim=4, linkwarden_token="")
    assert not settings.linkwarden_enabled
    init_db(settings)
    with connection(settings) as conn:
        _old_holds_table(conn)
        _add_candidate(conn, 1, "https://ex.com/a", "a", [1.0, 0, 0, 0])
        _serve(conn, 1, "curated")
        conn.execute("INSERT INTO holds(candidate_id) VALUES(1)")
    assert await migrate_holds(settings) == 1
    with connection(settings) as conn:
        assert tuple(conn.execute("SELECT section, linkwarden_id FROM saves").fetchone()) == (
            "archive",
            None,
        )
        assert not _has_holds_table(conn)


def test_startup_runs_the_holds_migration(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "init_db", lambda s: None)
    monkeypatch.setattr(app_mod, "hide_reads_from_access_log", lambda: None)

    class _Scheduler:
        def start(self):
            pass

        def shutdown(self, wait=False):
            pass

    monkeypatch.setattr(app_mod, "build_scheduler", lambda s: _Scheduler())
    ran: list[Settings] = []

    async def _migrate(s, linkwarden=None):
        ran.append(s)
        return 0

    monkeypatch.setattr(app_mod, "migrate_holds", _migrate)
    with TestClient(app_mod.create_app()):
        pass
    assert ran == [settings]


def test_api_signals_contract(tmp_path, monkeypatch):
    """GET /api/signals (transcribix contract v1): off without its token,
    401 on a wrong one, aiblinx vs hand links, unknown ids left out, and
    open to the bearer token even behind APP_PASSWORD."""
    token = "s3cret"  # noqa: S105 - test value
    off = _no_linkwarden(tmp_path)
    init_db(off)
    _, client = _app_client(monkeypatch, off)
    assert client.get("/api/signals?linkwarden_ids=1").status_code == 404

    settings = _no_linkwarden(
        tmp_path,
        transcribix_signals_token=token,
        app_password="hunter2",  # noqa: S106 - test value
        linkwarden_archive_collection_id=31,
    )
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://www.ex.com/a/", "A", [1, 0, 0, 0])
        conn.execute(
            "INSERT INTO saves(url, url_key, title, linkwarden_id, section, pdf_turns) "
            "VALUES('https://www.ex.com/a/', 'ex.com/a', 'A', 1074, 'archive', 6)"
        )
        conn.execute("INSERT INTO links(id, url, embedded) VALUES(2000, 'https://hand.ex/b', 1)")
        conn.execute(
            "INSERT INTO links(id, url, embedded, collection_id) "
            "VALUES(2001, 'https://hand.ex/c', 1, 17)"
        )
        conn.execute(
            "INSERT INTO opens(candidate_id, url, section) VALUES(1, 'ex.com/a', 'curated')"
        )
        for start in (0, 10, 20):
            conn.execute(
                "INSERT INTO highlights(candidate_id, variant, color, start, end, quote) "
                "VALUES(1, 'orig', 'red', ?, ?, 'q')",
                (start, start + 5),
            )
    record_feedback(settings, 1, "interest", "down")
    _, client = _app_client(monkeypatch, settings)
    auth = {"Authorization": f"Bearer {token}"}

    assert client.get("/api/signals?linkwarden_ids=1074").status_code == 401
    bad = {"Authorization": "Bearer nope"}
    assert client.get("/api/signals?linkwarden_ids=1074", headers=bad).status_code == 401
    odd = {"Authorization": "Bearer \u00e9".encode("latin-1")}  # raw non-ASCII header
    assert client.get("/api/signals?linkwarden_ids=1074", headers=odd).status_code == 401
    assert client.get("/api/signals?linkwarden_ids=x", headers=auth).status_code == 422
    too_many = ",".join(str(i) for i in range(201))
    assert client.get(f"/api/signals?linkwarden_ids={too_many}", headers=auth).status_code == 422

    got = client.get("/api/signals?linkwarden_ids=1074,2000,2001,999,1074", headers=auth)
    assert got.status_code == 200
    assert got.json() == [
        {
            "linkwarden_id": 1074,
            "via": "aiblinx",
            "collection_id": 31,
            "section": "archive",
            "interest": "down",
            "opened": True,
            "highlights": 3,
            "discussion_turns": 6,
        },
        {
            "linkwarden_id": 2000,
            "via": "hand",
            "collection_id": None,
            "section": None,
            "interest": None,
            "opened": False,
            "highlights": 0,
            "discussion_turns": 0,
        },
        {
            "linkwarden_id": 2001,
            "via": "hand",
            "collection_id": 17,
            "section": None,
            "interest": None,
            "opened": False,
            "highlights": 0,
            "discussion_turns": 0,
        },
    ]
    assert client.get("/api/signals", headers=auth).json() == []


# --- link views pushed to transcribix (contract v1) ---

_FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "link_view_v1_example.json"


def _push_settings(tmp_path, **overrides) -> Settings:
    return _no_linkwarden(
        tmp_path,
        transcribix_url="https://tx.test",
        transcribix_push_token="push-secret",  # noqa: S106 - test value
        linkwarden_collection_id=17,
        **overrides,
    )


def _saved_story(conn, link_id: int, url: str, cid: int = 1, title: str = "Example") -> None:
    _add_candidate(conn, cid, url, title, [1, 0, 0, 0])
    conn.execute(
        "INSERT INTO saves(url, url_key, title, linkwarden_id, section, created_at) "
        "VALUES(?, ?, ?, ?, 'curated', '2026-10-29 05:27:29')",
        (url, norm_url(url), title, link_id),
    )


def _outbox(settings) -> list[dict]:
    with connection(settings) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM link_view_outbox")]


def _due_now(settings) -> None:
    with connection(settings) as conn:
        conn.execute("UPDATE link_view_outbox SET due_at = 0")


def _receiver(answers: list, seen: list):
    """A fake transcribix: answers in turn (status, or an exception)."""

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, request.headers["authorization"], body))
        answer = answers.pop(0) if answers else 204
        if isinstance(answer, Exception):
            raise answer
        if callable(answer):
            return answer()
        return httpx.Response(answer)

    return httpx.AsyncClient(
        base_url="https://tx.test",
        headers={"Authorization": "Bearer push-secret"},
        transport=httpx.MockTransport(handle),
    )


def test_link_view_payload_matches_contract_fixture(tmp_path):
    from discover_app.linkviews import build_payload, queue_put

    fixture = json.loads(_FIXTURE.read_text())
    assert norm_url(fixture["url"]) == fixture["url_key"]
    settings = _push_settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _saved_story(conn, 1074, fixture["url"])
        conn.execute("INSERT INTO articles(candidate_id, lang) VALUES(1, 'en')")
        conn.execute(
            "INSERT INTO highlights(candidate_id, variant, color, start, end, quote, prefix, "
            "suffix) VALUES(1, 'orig', 'red', 0, 7, 'Example', '', ' text')"
        )
        conn.execute(
            "INSERT INTO feedback(candidate_id, url, axis, value, section) "
            "VALUES(1, ?, 'interest', 'up', 'curated')",
            (fixture["url_key"],),
        )
        queue_put(
            conn,
            settings,
            fixture["url_key"],
            discussion=fixture["discussion"],
            now=datetime(2026, 10, 29, 5, 40, tzinfo=UTC),
        )
    (row,) = _outbox(settings)
    assert build_payload(settings, row) == fixture


async def test_link_view_outbox_rules(tmp_path):
    from discover_app.linkviews import queue_delete, queue_put, send_link_views

    off = _no_linkwarden(tmp_path)
    init_db(off)
    with connection(off) as conn:
        _saved_story(conn, 7, "https://ex.com/a")
        _add_candidate(conn, 2, "https://ex.com/unsaved", "U", [0, 1, 0, 0])
        queue_put(conn, off, "ex.com/a")  # push not configured: nothing queued
    assert _outbox(off) == []

    settings = _push_settings(tmp_path)
    talk = [{"role": "user", "content": "mine", "searches": []}]
    with connection(settings) as conn:
        queue_put(conn, settings, "ex.com/unsaved")  # not saved: out of scope
        queue_put(conn, settings, "ex.com/a", discussion=talk)  # Save with a discussion
    (row,) = _outbox(settings)
    assert row["op"] == "put" and json.loads(row["discussion"]) == talk

    # transcribix down: retried, and the discussion waits in the row
    seen: list = []
    async with _receiver([503], seen) as client:
        assert await send_link_views(settings, client) == {"sent": 0, "retry": 1, "failed": 0}
    (row,) = _outbox(settings)
    assert row["attempts"] == 1 and row["due_at"] > 0 and row["discussion"]
    assert seen[0][:3] == ("PUT", "/api/archive/v1/link-views/7", "Bearer push-secret")
    first_stamp = seen[0][3]["updated_at"]

    # a highlight change meanwhile: no discussion of its own, keeps the waiting one
    with connection(settings) as conn:
        queue_put(conn, settings, "ex.com/a", delay_s=600)
    _due_now(settings)
    async with _receiver([204], seen) as client:
        assert (await send_link_views(settings, client))["sent"] == 1
    body = seen[-1][3]
    assert body["discussion"] == talk and body["updated_at"] > first_stamp
    assert _outbox(settings) == []

    # 429 and network errors are retried; other 4xx fail for good, text cleared
    for answer in (429, httpx.ConnectError("down")):
        with connection(settings) as conn:
            queue_put(conn, settings, "ex.com/a")
        async with _receiver([answer], seen) as client:
            assert (await send_link_views(settings, client))["retry"] == 1
        _due_now(settings)
    with connection(settings) as conn:
        queue_put(conn, settings, "ex.com/a", discussion=talk)
    async with _receiver([422], seen) as client:
        assert (await send_link_views(settings, client))["failed"] == 1
    (row,) = _outbox(settings)
    assert row["state"] == "failed" and row["discussion"] is None
    requests = len(seen)
    _due_now(settings)
    async with _receiver([], seen) as client:
        assert await send_link_views(settings, client) == {"sent": 0, "retry": 0, "failed": 0}
    assert len(seen) == requests  # a failed row is not sent again

    # a later trigger revives it; DELETE replaces a pending PUT, a re-save the DELETE
    with connection(settings) as conn:
        queue_put(conn, settings, "ex.com/a", discussion=talk)
        queue_delete(conn, settings, 7)
    (row,) = _outbox(settings)
    assert (row["op"], row["state"], row["discussion"]) == ("delete", "pending", None)
    with connection(settings) as conn:
        queue_put(conn, settings, "ex.com/a")
    (row,) = _outbox(settings)
    assert (row["op"], row["discussion"]) == ("put", None)

    # a trigger while the request is in flight: the 2xx must not drop the newer state
    def upsert_then_ok():
        with connection(settings) as conn:
            queue_put(conn, settings, "ex.com/a", discussion=talk)
        return httpx.Response(204)

    _due_now(settings)
    async with _receiver([upsert_then_ok], seen) as client:
        assert (await send_link_views(settings, client))["sent"] == 1
    (row,) = _outbox(settings)
    assert row["state"] == "pending" and json.loads(row["discussion"]) == talk

    _due_now(settings)
    with connection(settings) as conn:
        queue_delete(conn, settings, 7)
    async with _receiver([204], seen) as client:
        assert (await send_link_views(settings, client))["sent"] == 1
    assert seen[-1][:2] == ("DELETE", "/api/archive/v1/link-views/7") and seen[-1][3] is None
    assert _outbox(settings) == []


async def test_link_view_triggers(tmp_path):
    from discover_app.highlights import Mark, store_marks
    from discover_app.pipeline.feedback import unsave_candidate
    from discover_app.scheduler import build_scheduler

    settings = _push_settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _saved_story(conn, 7, "https://ex.com/a")
    store_marks(
        settings, 1, "orig", [Mark(color="green", start=0, end=4, quote="Exam")], "https://ex.com/a"
    )
    (row,) = _outbox(settings)
    assert row["due_at"] > time.time() + 500  # highlights wait 10 minutes

    record_feedback(settings, 1, "interest", "up")
    (row,) = _outbox(settings)
    assert row["due_at"] <= time.time() and row["version"] == 2

    await unsave_candidate(settings, 1)
    (row,) = _outbox(settings)
    assert row["op"] == "delete" and row["linkwarden_id"] == 7

    assert "link_views" in {job.id for job in build_scheduler(settings).get_jobs()}
    assert "link_views" not in {
        job.id for job in build_scheduler(_no_linkwarden(tmp_path)).get_jobs()
    }


async def test_link_view_bad_row_does_not_block_the_rest(tmp_path):
    from discover_app.linkviews import queue_put, send_link_views

    settings = _push_settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _saved_story(conn, 7, "https://ex.com/a")
        _saved_story(conn, 8, "https://ex.com/b", cid=2)
        conn.execute("UPDATE saves SET created_at = 'not a date' WHERE linkwarden_id = 7")
        queue_put(conn, settings, "ex.com/a")
        queue_put(conn, settings, "ex.com/b")
    seen: list = []
    async with _receiver([], seen) as client:
        assert await send_link_views(settings, client) == {"sent": 1, "retry": 0, "failed": 1}
    assert [path for _, path, _, _ in seen] == ["/api/archive/v1/link-views/8"]
    (row,) = _outbox(settings)
    assert row["linkwarden_id"] == 7 and row["state"] == "failed"


def test_link_view_backfill_queues_saved_stories_once(tmp_path):
    from discover_app.linkviews import backfill_link_views

    off = _no_linkwarden(tmp_path)
    init_db(off)
    with connection(off) as conn:
        _saved_story(conn, 7, "https://ex.com/a")
        _saved_story(conn, 8, "https://ex.com/b", cid=2)
        _add_candidate(conn, 3, "https://ex.com/c", "C", [0, 0, 1, 0])
        _add_candidate(conn, 4, "https://ex.com/d", "D", [0, 0, 0, 1])
        conn.execute(
            "INSERT INTO saves(url, url_key, title, linkwarden_id) VALUES"
            "('https://ex.com/c', 'ex.com/c', 'C', NULL), ('https://ex.com/d', 'ex.com/d', 'D', 0)"
        )
    assert backfill_link_views(off) == 0  # push not configured
    settings = _push_settings(tmp_path)
    assert backfill_link_views(settings) == 2
    rows = _outbox(settings)
    assert sorted(r["linkwarden_id"] for r in rows) == [7, 8]
    assert all(r["op"] == "put" and r["discussion"] is None for r in rows)
    assert len({r["updated_at"] for r in rows}) == 1  # one stamp for the batch
    assert backfill_link_views(settings) == 0  # once
    assert [r["version"] for r in _outbox(settings)] == [1, 1]
    assert backfill_link_views(settings, again=True) == 2


# --- second opinion ---


def _second_app(tmp_path, monkeypatch, local, other, search=None, setup=True, **config):
    """The chat app with a second model set up: ``LLMClient`` hands out the
    local fake or the other one by the model it is made for."""
    from discover_app import app as app_mod
    from discover_app import secondopinion

    settings, client = _chat_app(tmp_path, monkeypatch, local, search)
    if setup:
        secondopinion.store(
            settings,
            secondopinion.SecondOpinion(
                url="https://frontier.test/v1",
                token="sk-secret",  # noqa: S106 - dummy
                model="frontier-1",
                **config,
            ),
        )
    monkeypatch.setattr(
        app_mod, "LLMClient", lambda s: other if s.llm_chat_model == "frontier-1" else local
    )
    return settings, client


_CHECKED = [
    {"role": "user", "content": "Who flies?"},
    {
        "role": "assistant",
        "content": "Five astronauts.",
        "searches": [
            {"query": "artemis crew", "results": [{"title": "Crew", "url": "https://sx.example/1"}]}
        ],
    },
]


def test_second_opinion_checks_what_the_local_model_had(tmp_path, monkeypatch):
    local, other = _ChatLLM([]), _ChatLLM([[("text", "Wrong: "), ("text", "four astronauts.")]])
    settings, client = _second_app(tmp_path, monkeypatch, local, other)
    before = _counts(settings)
    resp = client.post("/read/1/check", json={"messages": _CHECKED, "lang": "en"})
    assert resp.status_code == 200
    events = _events(resp)
    assert events[0] == {"type": "by", "model": "frontier-1"}
    assert "".join(e["text"] for e in events if e["type"] == "text") == "Wrong: four astronauts."
    assert events[-1] == {"type": "done"}
    assert local.calls == []  # the local model is not asked
    call = other.calls[0]
    assert "presence_penalty" not in call  # the other model keeps its own sampling
    system, ask = call["messages"]
    assert system["role"] == "system" and "second opinion" in system["content"]
    for part in ("The English text.", "The card summary of the story.", "You read about this."):
        assert part in system["content"]
    assert "https://ex.com/a" in system["content"]
    assert ask["role"] == "user"
    assert "### User\nWho flies?" in ask["content"]
    assert "### Companion\n[Searched: artemis crew]\n- Crew https://sx.example/1" in ask["content"]
    assert "Five astronauts." in ask["content"] and "Partly correct" in ask["content"]
    assert _counts(settings) == before  # nothing about the talk is stored


def test_second_opinion_is_off_without_a_model_or_an_answer(tmp_path, monkeypatch):
    _, client = _second_app(tmp_path, monkeypatch, _ChatLLM([]), _ChatLLM([]), setup=False)
    assert client.post("/read/1/check", json={"messages": _CHECKED}).status_code == 404
    _, client = _second_app(tmp_path / "on", monkeypatch, _ChatLLM([]), _ChatLLM([]))
    question = [{"role": "user", "content": "Who flies?"}]
    assert client.post("/read/1/check", json={"messages": question}).status_code == 422


def test_second_opinion_answer_is_cut_at_its_limit(tmp_path, monkeypatch):
    other = _ChatLLM([[("text", "a" * 600), ("text", "b" * 600), ("text", "c" * 600)]])
    _, client = _second_app(tmp_path, monkeypatch, _ChatLLM([]), other, answer_chars=1000)
    events = _events(client.post("/read/1/check", json={"messages": _CHECKED}))
    text = "".join(e["text"] for e in events if e["type"] == "text")
    assert text == "a" * 600 + "b" * 396 + " […]"  # the limit holds the mark too
    assert len(text) == 1000
    assert events[-1] == {"type": "done"}
    assert "at most 142 words" in other.calls[0]["messages"][1]["content"]


async def test_second_opinion_cut_keeps_a_reply_a_valid_turn():
    from discover_app.chat import MAX_MESSAGE_CHARS, ChatTurn
    from discover_app.secondopinion import capped

    async def reply():
        yield {"type": "text", "text": "x" * (MAX_MESSAGE_CHARS + 50)}

    text = "".join([e["text"] async for e in capped(reply(), MAX_MESSAGE_CHARS)])
    ChatTurn(role="assistant", content=text, by="m")  # no validation error


def test_second_opinion_article_limit_and_the_local_cut(tmp_path):
    from discover_app import chat, secondopinion

    item = {"title": "T", "url": "https://ex.com/a"}
    text = "x" * (chat.CONTEXT_CHARS + 10_000)
    config = secondopinion.SecondOpinion(url="https://f.test/v1", model="m")
    whole = secondopinion.system_prompt(item, text, config, search=False)
    assert text in whole  # 0: all of it
    assert f"only the first {chat.CONTEXT_CHARS:,} characters" in whole
    config.article_chars = 45_000
    cut = secondopinion.system_prompt(item, text, config, search=False)
    assert "x" * 45_000 + " […]" in cut and "x" * 45_001 not in cut
    short = secondopinion.system_prompt(item, "short text", config, search=True)
    assert "only the first" not in short and "web_search" in short


def test_second_opinion_reaches_the_local_model_as_the_users(tmp_path, monkeypatch):
    llm = _ChatLLM([[("text", "Thanks, four then.")]])
    _, client = _chat_app(tmp_path, monkeypatch, llm)
    messages = [
        *_CHECKED,
        {"role": "assistant", "content": "Wrong: four.", "by": "frontier-1"},
        {"role": "user", "content": "So how many?"},
    ]
    client.post("/read/1/chat", json={"messages": messages})
    sent = llm.calls[0]["messages"]
    assert sent[-2] == {
        "role": "user",
        "content": "A second opinion from frontier-1 on your answers above:\n\nWrong: four.",
    }
    assert sent[-1] == {"role": "user", "content": "So how many?"}


def test_second_opinion_settings_keep_the_token_off_the_page(tmp_path, monkeypatch):
    from discover_app import chat, secondopinion

    settings, client = _second_app(tmp_path, monkeypatch, _ChatLLM([]), _ChatLLM([]), setup=False)
    page = client.get("/setup").text
    assert "<h2>Second opinion</h2>" in page and "Off." in page and "__SO_" not in page
    body = {"url": "https://frontier.test/v1", "token": "sk-secret", "model": "frontier-1"}
    assert client.put("/setup/second-opinion", json=body).status_code == 204
    page = client.get("/setup").text
    assert "sk-secret" not in page
    assert 'value="https://frontier.test/v1"' in page and "Set. Leave empty to keep it" in page
    assert f"the local model gets the first {chat.CONTEXT_CHARS:,})" in page
    assert 'value="8000"' in page  # the default answer limit
    # an empty token keeps the stored one, for its own address only
    client.put("/setup/second-opinion", json=body | {"token": "", "answer_chars": 4000})
    kept = secondopinion.load(settings)
    assert kept.token == "sk-secret"  # noqa: S105 - dummy
    assert kept.answer_chars == 4000
    client.put("/setup/second-opinion", json=body | {"token": "", "url": "https://evil.test/v1"})
    assert secondopinion.load(settings).token == ""
    too_long = body | {"answer_chars": 20_000}
    assert client.put("/setup/second-opinion", json=too_long).status_code == 422
    assert client.get("/read/1").text.count('data-second="frontier-1"') == 1
    assert client.delete("/setup/second-opinion").status_code == 204
    assert secondopinion.load(settings) is None
    assert 'data-second=""' in client.get("/read/1").text


def test_second_opinion_models_listing(tmp_path, monkeypatch):
    from discover_app import secondopinion

    seen = []

    def endpoint(request):
        seen.append((str(request.url), request.headers.get("authorization")))
        if request.url.host == "down.test":
            return httpx.Response(401)
        return httpx.Response(200, json={"data": [{"id": "b-model"}, {"id": "a-model"}]})

    real = secondopinion.list_models

    async def listing(url, token):
        async with httpx.AsyncClient(transport=httpx.MockTransport(endpoint)) as client:
            return await real(url, token, client)

    monkeypatch.setattr(secondopinion, "list_models", listing)
    _, client = _second_app(tmp_path, monkeypatch, _ChatLLM([]), _ChatLLM([]))
    url = "https://frontier.test/v1"
    resp = client.post("/setup/second-opinion/models", json={"url": url})
    assert resp.json() == {"models": ["a-model", "b-model"]}
    # the stored token, since the address is the stored one
    assert seen[-1] == ("https://frontier.test/v1/models", "Bearer sk-secret")
    client.post("/setup/second-opinion/models", json={"url": "https://other.test/v1"})
    assert seen[-1] == ("https://other.test/v1/models", None)
    down = client.post("/setup/second-opinion/models", json={"url": "https://down.test/v1"})
    assert down.status_code == 502 and down.json()["detail"] == "the endpoint answered 401"


# --- the reader chat's model ---


def _pick_app(tmp_path, monkeypatch, default, picked, **overrides):
    """The chat app where ``picked-1`` answers with its own fake."""
    from discover_app import app as app_mod

    settings, client = _chat_app(
        tmp_path, monkeypatch, default, llm_chat_model="default-1", **overrides
    )
    monkeypatch.setattr(
        app_mod, "LLMClient", lambda s: picked if s.llm_chat_model == "picked-1" else default
    )
    return settings, client


def test_chat_model_picked_on_the_setup_page_answers_the_chat(tmp_path, monkeypatch):
    default = _ChatLLM([[("text", "From the default.")]])
    picked = _ChatLLM([[("text", "OK")], [("text", "From the picked one.")]])
    settings, client = _pick_app(tmp_path, monkeypatch, default, picked)
    page = client.get("/setup").text
    assert '<option value="">Default (default-1)</option>' in page and "__C" not in page
    assert client.put("/setup/chat-model", json={"model": "picked-1"}).status_code == 204
    assert '<option value="picked-1" selected>picked-1</option>' in client.get("/setup").text
    assert settings.llm_chat_model == "default-1"  # ranking and translation keep it
    ask = {"messages": [{"role": "user", "content": "Who flies?"}]}
    assert _events(client.post("/read/1/chat", json=ask))[0]["text"] == "From the picked one."
    assert default.calls == []
    # back to the default: nothing to try
    assert client.put("/setup/chat-model", json={"model": ""}).status_code == 204
    assert _events(client.post("/read/1/chat", json=ask))[0]["text"] == "From the default."
    assert len(picked.calls) == 2


def test_chat_model_that_does_not_answer_is_not_kept(tmp_path, monkeypatch):
    import asyncio

    from openai import NotFoundError

    from discover_app import chatmodel

    class _Dead(_ChatLLM):
        async def chat_stream(self, messages, **kwargs):
            request = httpx.Request("POST", "http://llm.test/chat/completions")
            raise NotFoundError("gone", response=httpx.Response(404, request=request), body=None)
            yield

    class _Slow(_ChatLLM):
        async def chat_stream(self, messages, **kwargs):
            await asyncio.sleep(5)
            yield "text", "OK"

    monkeypatch.setattr(chatmodel, "TRY_TIMEOUT_S", 0.05)
    cases = [
        (_Dead([]), "picked-1: the endpoint answered 404"),
        (_Slow([]), "picked-1: no answer within 0 seconds"),
        (_ChatLLM([[], []]), "picked-1: it sent an empty answer"),
    ]
    for n, (picked, problem) in enumerate(cases):
        settings, client = _pick_app(tmp_path / str(n), monkeypatch, _ChatLLM([]), picked)
        resp = client.put("/setup/chat-model", json={"model": "picked-1"})
        assert resp.status_code == 502 and resp.json()["detail"] == problem
        assert chatmodel.load(settings) == ""


def test_chat_model_list_comes_from_the_configured_endpoint(tmp_path, monkeypatch):
    from discover_app import secondopinion

    async def listing(url, token):
        return [url, token]

    monkeypatch.setattr(secondopinion, "list_models", listing)
    _, client = _pick_app(
        tmp_path,
        monkeypatch,
        _ChatLLM([]),
        _ChatLLM([]),
        llm_base_url="http://gateway.test/v1",
        llm_token="key",  # noqa: S106 - dummy
    )
    assert client.get("/setup/chat-model/models").json() == {
        "models": ["http://gateway.test/v1", "key"]
    }


def test_chat_model_picker_is_hidden_while_the_chat_is_off(tmp_path, monkeypatch):
    _, client = _pick_app(tmp_path, monkeypatch, _ChatLLM([]), _ChatLLM([]), reader_chat=False)
    assert "<h2>Reader chat</h2>" not in client.get("/setup").text


def test_second_opinion_is_labelled_in_the_pdf_and_for_transcribix():
    from discover_app.chat import ChatTurn, dumped_turns
    from discover_app.linkviews import BY_CHARS
    from discover_app.print_pdf import _SCRIPT

    long_id = "vendor/" + "m" * 100
    turns = [
        ChatTurn(role="assistant", content="Right."),
        ChatTurn(role="assistant", content="Wrong.", by=long_id),
    ]
    assert [t["by"] for t in dumped_turns(turns)] == [None, long_id]
    assert [t["by"] for t in dumped_turns(turns, BY_CHARS)] == [None, long_id[:64]]
    assert "'Second opinion · ' + turn.by" in _SCRIPT


def test_originals_need_the_chat_model(tmp_path):
    assert _settings(tmp_path).originals_enabled
    assert not _settings(tmp_path, find_originals=False).originals_enabled
    assert not _settings(tmp_path, llm_chat_model="").originals_enabled


def test_prune_drops_the_originals_of_pruned_stories(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://copy.example/a", "old", [1.0, 0, 0, 0])
        _add_candidate(conn, 2, "https://copy.example/b", "new", [1.0, 0, 0, 0])
        _add_candidate(conn, 3, "https://copy.example/c", "new", [1.0, 0, 0, 0])
        _add_candidate(conn, 4, "https://orig.example/d", "old report", [1.0, 0, 0, 0])
        conn.execute("UPDATE candidates SET fetched_at = '2000-01-01 00:00:00' WHERE id IN (1, 4)")
        conn.execute(
            "INSERT INTO originals(candidate_id, report_candidate_id, outcome) "
            "VALUES(1, NULL, 'kept'), (2, NULL, 'kept'), (3, 4, 'swapped')"
        )
        conn.execute("INSERT INTO original_hosts(host, stories) VALUES('theverge.com', 3)")
    prune_candidates(settings)
    with connection(settings) as conn:
        assert [r[0] for r in conn.execute("SELECT candidate_id FROM originals")] == [2]
        # the host count outlives the prune
        assert conn.execute("SELECT stories FROM original_hosts").fetchone()[0] == 3


_COPY_HTML = (
    "<html><head><title>Copy</title></head><body><article><h1>OpenAI ships a model</h1>"
    "<p>OpenAI released a new model on Tuesday, "
    '<a href="https://www.theverge.com/2026/11/5/openai-model">The Verge reported</a>. '
    'The company described it in <a href="https://openai.com/index/new-model">a blog '
    'post</a>, and <a href="/more">our earlier coverage</a> has the background.</p>'
    + "".join(
        f"<p>Paragraph {i} of the story goes on about the model and what it can do "
        "for the people who use it every day at work.</p>"
        for i in range(6)
    )
    + "</article></body></html>"
)


def test_body_links_keep_other_sites_with_their_sentence():
    from discover_app.pipeline.originals import body_links

    text, links = body_links(_COPY_HTML.encode(), "https://copy.example/a")
    assert "Paragraph 3 of the story" in text
    # the site's own link is left out
    assert [link.url for link in links] == [
        "https://www.theverge.com/2026/11/5/openai-model",
        "https://openai.com/index/new-model",
    ]
    assert links[0].anchor == "The Verge reported"
    assert links[1].sentence.startswith("OpenAI released a new model on Tuesday")


def test_body_links_are_capped_and_unique():
    from discover_app.pipeline.originals import MAX_LINKS, body_links

    paragraphs = "".join(
        f'<p>Source {i % 40} said so in <a href="https://s{i % 40}.example/x">a report</a>, '
        "and the story continues with many more words about what happened there.</p>"
        for i in range(80)
    )
    page = f"<html><body><article><h1>T</h1>{paragraphs}</article></body></html>"
    _, links = body_links(page, "https://copy.example/a")
    assert len(links) == MAX_LINKS
    assert len({link.url for link in links}) == MAX_LINKS


def test_body_links_of_a_page_without_text():
    from discover_app.pipeline.originals import body_links

    assert body_links(b"<html><body></body></html>", "https://copy.example/a") == ("", [])


class _OriginalsLLM:
    """Chat double for originals: the links prompt gets ``links``, the search
    prompt ``search`` (both JSON objects), anything else ``other``. Keeps the
    prompts it was sent."""

    def __init__(
        self, links=None, search=None, other: str = "[]", free=None, query="openai model"
    ) -> None:
        self.free = free or {"reports": []}
        self.query = query  # the search query for an unreadable story's event
        self.links = links or {"copy": False, "report": None, "primary": None, "credited": None}
        self.search = search or {"report": None}
        self.other = other
        self.prompts: list[str] = []

    async def chat(self, messages, temperature: float = 0.0, **kwargs) -> str:
        prompt = messages[0]["content"]
        self.prompts.append(prompt)
        if prompt.startswith("Below is a news story"):
            return json.dumps(self.links)
        if prompt.startswith("A news story is below"):
            return json.dumps(self.search)
        if prompt.startswith("A news story that cannot be read on its own page"):
            return json.dumps(self.free)
        if prompt.startswith("Write a web search query"):
            return json.dumps({"query": self.query})
        return self.other

    async def aclose(self) -> None:
        pass


async def test_judge_links_takes_numbers_in_range_only():
    from discover_app.pipeline.originals import Link, Verdict, judge_links

    links = [Link("https://a.example/1", "a", "s"), Link("https://b.example/2", "b", "s")]
    llm = _OriginalsLLM(links={"copy": True, "report": 1, "primary": 7, "credited": " Reuters "})
    assert await judge_links(llm, "T", "text", links) == Verdict(True, 1, None, "Reuters")
    assert "1. https://b.example/2" in llm.prompts[0]
    assert "untrusted page text" in llm.prompts[0]
    # original reporting has no report, whatever number comes back
    llm = _OriginalsLLM(links={"copy": False, "report": 0, "primary": 0, "credited": None})
    assert await judge_links(llm, "T", "text", links) == Verdict(False, None, 0, None)
    # true is no number, and neither is -1
    llm = _OriginalsLLM(links={"copy": True, "report": True, "primary": -1, "credited": ""})
    assert await judge_links(llm, "T", "text", links) == Verdict(True, None, None, None)


async def test_judge_search_picks_a_result_or_nothing():
    from discover_app.pipeline.originals import judge_search

    results = [{"url": "https://www.theverge.com/x", "title": "A", "snippet": "s"}]
    llm = _OriginalsLLM(search={"report": 0})
    assert await judge_search(llm, "T", "s", "The Verge", results) == 0
    assert "0. theverge.com — A — s" in llm.prompts[0]
    assert "The story credits: The Verge" in llm.prompts[0]
    assert await judge_search(_OriginalsLLM(search={"report": 3}), "T", "s", None, results) is None
    assert (
        await judge_search(_OriginalsLLM(search={"report": None}), "T", "s", None, results) is None
    )


_REPORT_HTML = (
    "<html><head><title>OpenAI's new model, explained</title></head><body><article>"
    + "".join(f"<p>Report paragraph {i} with the full story and its details.</p>" for i in range(6))
    + "</article></body></html>"
)
_COPY = {"id": 1, "url": "https://copy.example/a", "title": "OpenAI ships a model", "snippet": "s"}
_VERGE = "https://www.theverge.com/2026/11/5/openai-model"


def _serve_pages(monkeypatch, pages: dict[str, str]) -> None:
    from discover_app.article import Page
    from discover_app.pipeline import originals

    async def page(settings, url, title, llm):
        return Page(pages[url].encode(), True) if url in pages else None

    monkeypatch.setattr(originals, "_page", page)


class _FakeSearch:
    def __init__(self, results: list[dict]) -> None:
        self.results = results
        self.queries: list[str] = []

    async def search(self, query: str, n: int = 5) -> list[dict]:
        self.queries.append(query)
        return self.results[:n]

    async def aclose(self) -> None:
        pass


def _copy_db(tmp_path, **overrides):
    settings = _settings(tmp_path, **overrides)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, _COPY["url"], _COPY["title"], [1.0, 0, 0, 0])
        conn.execute("UPDATE candidates SET topic = 'Tech' WHERE id = 1")
    return settings


_COPY_VERDICT = {"copy": True, "report": 0, "primary": 1, "credited": None}


async def test_a_copy_gives_way_to_its_readable_original(tmp_path, monkeypatch):
    from discover_app.pipeline.originals import apply_originals

    settings = _copy_db(tmp_path)
    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML, _VERGE: _REPORT_HTML})
    outcomes = await apply_originals(settings, _OriginalsLLM(links=_COPY_VERDICT), [_COPY])
    outcome = outcomes[1]
    assert outcome.outcome == "swapped"
    assert outcome.serve == outcome.report_candidate_id != 1
    assert outcome.found.method == "link"
    assert outcome.found.primary_url == "https://openai.com/index/new-model"
    with connection(settings) as conn:
        report = conn.execute(
            "SELECT source, url, title, topic, embedding FROM candidates WHERE id = ?",
            (outcome.serve,),
        ).fetchone()
        copy_vec = conn.execute("SELECT embedding FROM candidates WHERE id = 1").fetchone()[0]
        indexed = conn.execute(
            "SELECT COUNT(*) FROM vec_candidates WHERE rowid = ?", (outcome.serve,)
        ).fetchone()[0]
    assert (report["source"], report["url"], report["topic"]) == ("original", _VERGE, "Tech")
    assert report["title"] == "OpenAI's new model, explained"  # from the report's page
    assert report["embedding"] == copy_vec
    assert indexed == 0  # never in the ranking pool on its own


async def test_an_unreadable_original_is_linked_not_served(tmp_path, monkeypatch):
    from discover_app.pipeline import readable
    from discover_app.pipeline.originals import apply_originals

    async def paywalled(settings, url, title, llm):
        return readable.PageCheck("theverge" not in url, None)

    monkeypatch.setattr(readable, "check_page", paywalled)
    settings = _copy_db(tmp_path)
    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML})
    outcome = (await apply_originals(settings, _OriginalsLLM(links=_COPY_VERDICT), [_COPY]))[1]
    assert (outcome.outcome, outcome.serve) == ("kept", 1)
    assert outcome.found.report_url == _VERGE and outcome.report_candidate_id is not None


async def test_a_paywalled_original_is_linked_not_served(tmp_path, monkeypatch):
    """Its teaser reads, but the copy holds the whole story."""
    from discover_app.pipeline import readable
    from discover_app.pipeline.originals import apply_originals

    async def teaser(settings, url, title, llm):
        return readable.PageCheck(True, None, paywall="theverge" in url)

    monkeypatch.setattr(readable, "check_page", teaser)
    settings = _copy_db(tmp_path)
    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML})
    outcome = (await apply_originals(settings, _OriginalsLLM(links=_COPY_VERDICT), [_COPY]))[1]
    assert (outcome.outcome, outcome.serve) == ("kept", 1)


async def test_a_foreign_original_is_linked_not_served(tmp_path, monkeypatch):
    """An English story gave way to a Japanese one, readable in translation only."""
    from discover_app.pipeline.originals import apply_originals, record_originals, sources

    pages = {_COPY["url"]: _COPY_HTML, _VERGE: _JA_HTML.replace("{dialog}", "")}
    _serve_pages(monkeypatch, pages)
    llm = _OriginalsLLM(links=_COPY_VERDICT)
    settings = _copy_db(tmp_path / "readable")
    outcome = (await apply_originals(settings, llm, [_COPY]))[1]
    assert (outcome.outcome, outcome.serve) == ("kept", 1)
    with connection(settings) as conn:
        record_originals(conn, [outcome])
        assert ("Original", _VERGE) in sources(conn, 1)
    # a story the reader cannot show itself still gives way
    settings = _copy_db(tmp_path / "paywalled")
    with connection(settings) as conn:
        conn.execute("INSERT INTO page_checks(candidate_id, readable, paywall) VALUES(1, 1, 1)")
    outcome = (await apply_originals(settings, llm, [_COPY]))[1]
    assert outcome.outcome == "swapped"


async def test_a_copy_of_a_served_kept_or_picked_original_is_dropped(tmp_path, monkeypatch):
    from discover_app.pipeline.originals import apply_originals

    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML, _VERGE: _REPORT_HTML})
    llm = _OriginalsLLM(links=_COPY_VERDICT)
    # served in an earlier cycle
    settings = _copy_db(tmp_path / "served")
    with connection(settings) as conn:
        _add_candidate(conn, 5, _VERGE, "The Verge story", [1.0, 0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 5, 0.9, '', '2026-11-01')"
        )
    outcome = (await apply_originals(settings, llm, [_COPY]))[1]
    assert (outcome.outcome, outcome.serve, outcome.report_candidate_id) == ("dropped", None, 5)
    # kept by the user
    settings = _copy_db(tmp_path / "kept")
    _add_links(settings, [_VERGE])
    assert (await apply_originals(settings, llm, [_COPY]))[1].outcome == "dropped"
    # picked in this very build
    settings = _copy_db(tmp_path / "picked")
    with connection(settings) as conn:
        _add_candidate(conn, 5, _VERGE, "The Verge story", [1.0, 0, 0, 0])
    picks = [{"id": 5, "url": _VERGE, "title": "The Verge story", "snippet": ""}, _COPY]
    assert (await apply_originals(settings, llm, picks))[1].outcome == "dropped"


async def test_a_copy_of_an_original_served_under_another_url_is_dropped(tmp_path, monkeypatch):
    from discover_app.pipeline.originals import apply_originals

    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML, _VERGE: _REPORT_HTML})
    settings = _copy_db(tmp_path)
    with connection(settings) as conn:
        # served before with a tracking parameter: the same page
        _add_candidate(conn, 5, _VERGE + "?utm_source=hn", "The Verge story", [1.0, 0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 5, 0.9, '', '2026-11-01')"
        )
    outcome = (await apply_originals(settings, _OriginalsLLM(links=_COPY_VERDICT), [_COPY]))[1]
    assert (outcome.outcome, outcome.serve) == ("dropped", None)


async def test_the_headline_search_finds_an_unlinked_original(tmp_path, monkeypatch):
    from discover_app.pipeline.originals import apply_originals

    settings = _copy_db(tmp_path)
    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML})
    llm = _OriginalsLLM(
        links={"copy": True, "report": None, "primary": None, "credited": "The Verge"},
        search={"report": 0},
    )
    search = _FakeSearch(
        [
            {"url": "https://copy.example/b", "title": "Own site", "snippet": ""},
            {"url": _VERGE, "title": "OpenAI unveils a model", "snippet": "The Verge"},
        ]
    )
    outcome = (await apply_originals(settings, llm, [_COPY], search))[1]
    assert search.queries == ['"OpenAI ships a model" The Verge']
    assert f"Story: {_COPY['url']} — OpenAI ships a model" in llm.prompts[-1]
    assert (outcome.outcome, outcome.found.method) == ("swapped", "search")
    with connection(settings) as conn:
        title = conn.execute(
            "SELECT title FROM candidates WHERE id = ?", (outcome.serve,)
        ).fetchone()[0]
    assert title == "OpenAI unveils a model"


async def test_original_reporting_is_not_searched(tmp_path, monkeypatch):
    from discover_app.pipeline.originals import apply_originals

    settings = _copy_db(tmp_path)
    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML})
    search = _FakeSearch([])
    llm = _OriginalsLLM(links={"copy": False, "report": None, "primary": 1, "credited": None})
    outcome = (await apply_originals(settings, llm, [_COPY], search))[1]
    assert search.queries == []
    assert outcome.outcome == "kept"
    assert outcome.found.primary_url == "https://openai.com/index/new-model"


async def test_an_unreadable_story_is_searched_by_its_title(tmp_path):
    from discover_app.pipeline.originals import apply_originals

    settings = _copy_db(tmp_path)  # the autouse fixture serves no page
    search = _FakeSearch([])
    llm = _OriginalsLLM()
    outcome = (await apply_originals(settings, llm, [_COPY], search))[1]
    assert search.queries == ['"OpenAI ships a model"']
    assert llm.prompts == []  # no results: nothing to ask
    assert (outcome.outcome, outcome.serve) == ("kept", 1)


async def test_a_failure_keeps_the_story(tmp_path, monkeypatch):
    from discover_app.pipeline.originals import Found, apply_originals

    class _BrokenLLM(_OriginalsLLM):
        async def chat(self, messages, temperature: float = 0.0, **kwargs) -> str:
            raise RuntimeError("model down")

    settings = _copy_db(tmp_path)
    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML})
    outcome = (await apply_originals(settings, _BrokenLLM(), [_COPY]))[1]
    assert (outcome.outcome, outcome.serve, outcome.found) == ("kept", 1, Found())


async def test_each_story_is_examined_once_and_reports_never(tmp_path, monkeypatch):
    from discover_app.pipeline.originals import apply_originals, record_originals

    settings = _copy_db(tmp_path)
    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML, _VERGE: _REPORT_HTML})
    llm = _OriginalsLLM(links=_COPY_VERDICT)
    outcomes = await apply_originals(settings, llm, [_COPY])
    with connection(settings) as conn:
        record_originals(conn, outcomes.values())
    report = {"id": outcomes[1].serve, "url": _VERGE, "title": "T", "snippet": ""}
    asked = len(llm.prompts)
    assert await apply_originals(settings, llm, [_COPY, report]) == {}
    assert len(llm.prompts) == asked


async def test_nothing_is_examined_without_the_chat_model(tmp_path, monkeypatch):
    from discover_app.pipeline.originals import apply_originals

    settings = _copy_db(tmp_path, find_originals=False)
    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML})
    assert await apply_originals(settings, _OriginalsLLM(links=_COPY_VERDICT), [_COPY]) == {}


def test_record_originals_counts_the_hosts_of_served_stories(tmp_path):
    from discover_app.pipeline.originals import Found, Outcome, record_originals

    settings = _settings(tmp_path)
    init_db(settings)
    verge = Found(_VERGE, "T", "", "https://openai.com/x", "link")
    same_host = Found("https://openai.com/a", "T", "", "https://www.openai.com/b", "link")
    with connection(settings) as conn:
        record_originals(
            conn,
            [
                Outcome(1, 9, verge, 9, "swapped"),
                Outcome(2, 2, same_host, 10, "kept"),
                Outcome(3, None, verge, 9, "dropped"),
                Outcome(4, 4, Found(), None, "kept"),
            ],
        )
        hosts = dict(conn.execute("SELECT host, stories FROM original_hosts").fetchall())
        rows = conn.execute("SELECT candidate_id, outcome FROM originals ORDER BY 1").fetchall()
    # a dropped repeat adds nothing; one story counts a host once
    assert hosts == {"theverge.com": 1, "openai.com": 2}
    assert [tuple(r) for r in rows] == [(1, "swapped"), (2, "kept"), (3, "dropped"), (4, "kept")]


async def test_build_feed_serves_the_original_in_the_copy_slot(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_candidate(conn, 1, _COPY["url"], _COPY["title"], [1.0, 0, 0, 0])
    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML, _VERGE: _REPORT_HTML})
    llm = _OriginalsLLM(links=_COPY_VERDICT, other='[{"i": 0, "score": 0.9, "why": "AI"}]')
    assert await build_feed(settings, llm) == 1
    with connection(settings) as conn:
        served = conn.execute(
            "SELECT c.url, f.score, f.reason FROM feed_items f "
            "JOIN candidates c ON c.id = f.candidate_id"
        ).fetchall()
        row = conn.execute("SELECT outcome FROM originals WHERE candidate_id = 1").fetchone()
        hosts = dict(conn.execute("SELECT host, stories FROM original_hosts").fetchall())
    assert [tuple(r) for r in served] == [(_VERGE, 0.9, "AI")]
    assert row[0] == "swapped"
    assert hosts == {"theverge.com": 1, "openai.com": 1}
    # the copy never comes back: nothing new to serve, the feed stays
    assert await build_feed(settings, llm) == 0


def test_exploring_skips_a_story_that_gave_way(tmp_path):
    import random

    from discover_app.pipeline.broad import pick_broad_items

    settings = _settings(tmp_path, epsilon=1.0)
    init_db(settings)
    set_topic(settings, "Science", True)
    with connection(settings) as conn:
        _add_candidate(conn, 10, "https://sx.example/a", "older", [0, 1.0, 0, 0])
        _add_candidate(conn, 11, "https://sx.example/b", "newest copy", [0, 1.0, 0, 0])
        conn.execute("UPDATE candidates SET source='searxng', topic='Science'")
        conn.execute("INSERT INTO originals(candidate_id, outcome) VALUES(11, 'swapped')")
        picks = pick_broad_items(conn, settings, ["Science"], 1, random.Random(0))  # noqa: S311
    assert [p["id"] for p in picks] == [10]


async def test_a_build_whose_every_pick_was_dropped_keeps_the_previous_feed(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_centroid(conn, [1.0, 0, 0, 0])
        _add_candidate(conn, 1, _COPY["url"], _COPY["title"], [1.0, 0, 0, 0])
        _add_candidate(conn, 5, _VERGE, "The Verge story", [1.0, 0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 5, 0.9, '', 'earlier')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 'earlier')")
    _serve_pages(monkeypatch, {_COPY["url"]: _COPY_HTML, _VERGE: _REPORT_HTML})
    llm = _OriginalsLLM(links=_COPY_VERDICT, other='[{"i": 0, "score": 0.9, "why": "AI"}]')
    assert await build_feed(settings, llm) == 0
    with connection(settings) as conn:
        assert get_meta(conn, "last_cycle_ts") == "earlier"
        row = conn.execute("SELECT outcome FROM originals WHERE candidate_id = 1").fetchone()
    assert row[0] == "dropped"  # recorded, so the copy is not examined again


def test_pending_domains_take_hosts_that_report_first(tmp_path):
    settings = _settings(tmp_path, feed_sync_exclude=["github.com"])
    init_db(settings)
    _add_links(settings, ["https://heise.de/a", "https://heise.de/b"])
    with connection(settings) as conn:
        conn.executemany(
            "INSERT INTO original_hosts(host, stories) VALUES(?, ?)",
            [
                ("theverge.com", 3),
                ("arxiv.org", 5),
                ("heise.de", 4),
                ("rare.example", 2),
                ("github.com", 9),
            ],
        )
    # kept pages rank first, then originals; below the threshold or excluded: out
    assert pending_domains(settings) == ["heise.de", "arxiv.org", "theverge.com"]
    assert pending_domains(_settings(tmp_path, feed_sync_min_originals=5)) == [
        "heise.de",
        "arxiv.org",
    ]


def test_sources_name_the_original_the_primary_and_the_copy(tmp_path):
    from discover_app.pipeline.originals import sources

    settings = _copy_db(tmp_path)
    with connection(settings) as conn:
        _add_candidate(conn, 2, "https://copy.example/b", "kept copy", [1.0, 0, 0, 0])
        _add_candidate(conn, 9, _VERGE, "report", [1.0, 0, 0, 0])
        conn.execute(
            "INSERT INTO originals(candidate_id, report_url, report_candidate_id, primary_url, "
            "method, outcome) VALUES(1, ?, 9, 'https://openai.com/x', 'link', 'swapped'), "
            "(2, 'https://paywall.example/r', 10, NULL, 'search', 'kept')",
            (_VERGE,),
        )
        assert sources(conn, 9) == [
            ("Primary source", "https://openai.com/x"),
            ("Found via", _COPY["url"]),
        ]
        assert sources(conn, 2) == [("Original", "https://paywall.example/r")]
        assert sources(conn, 1) == []  # the copy itself is no longer served


def test_reader_shows_the_sources_under_the_headline():
    from discover_app.ui import render_reader

    item = {"id": 1, "url": "https://ex.com/a", "title": "An article"}
    page = render_reader(
        item,
        "<p>Text.</p>",
        False,
        None,
        False,
        sources=[("Original", _VERGE), ("Primary source", "https://x.example/__BODY__")],
    )
    assert (
        '<p class="sources"><span>Original: <a href="https://www.theverge.com/2026/11/5/'
        'openai-model" rel="noreferrer">theverge.com</a></span>'
    ) in page
    assert page.index("<h1>An article</h1>") < page.index('class="sources"')
    assert "x.example/&#95;&#95;BODY&#95;&#95;" in page  # no template placeholder inside
    assert 'class="sources"' not in render_reader(item, "<p>Text.</p>", False, None, False)


def test_reader_route_passes_the_sources(tmp_path, monkeypatch):
    settings, client = _reader_app(tmp_path, monkeypatch)

    async def fake_fetch(url, timeout_s, proxy=None):
        return _ARTICLE.encode()

    monkeypatch.setattr("discover_app.article.load_html", fake_fetch)
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO originals(candidate_id, report_url, outcome) VALUES(1, ?, 'kept')",
            (_VERGE,),
        )
    assert "Original: <a href=" in client.get("/read/1").text


def test_chat_and_pdf_carry_the_sources(tmp_path):
    from discover_app.chat import story, story_lines
    from discover_app.print_pdf import print_html

    settings = _copy_db(tmp_path)
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO originals(candidate_id, report_url, primary_url, outcome) "
            "VALUES(1, ?, 'https://openai.com/x', 'kept')",
            (_VERGE,),
        )
    item = story(settings, 1)
    assert item["sources"] == [("Original", _VERGE), ("Primary source", "https://openai.com/x")]
    lines = story_lines(item)
    assert f"Original: {_VERGE}" in lines and "Primary source: https://openai.com/x" in lines
    page = print_html(item, "<p>x</p>", [], [])
    assert f'Original: <a href="{_VERGE}">{_VERGE}</a>' in page


_FREE = "https://free.example/times-story"
_FREE_RESULTS = [
    {"url": "https://copy.example/other", "title": "Own site", "snippet": ""},
    {"url": "https://walled.example/r", "title": "Walled too", "snippet": ""},
    {"url": _FREE, "title": "OpenAI's new model ...", "snippet": "free"},
]


def _walled_db(tmp_path):
    """The story's page check says paywall."""
    settings = _copy_db(tmp_path)
    with connection(settings) as conn:
        conn.execute("INSERT INTO page_checks(candidate_id, readable, paywall) VALUES(1, 1, 1)")
    return settings


def _serve_free(monkeypatch) -> None:
    """The story's page and the first report are paywalled, the second is free."""
    from discover_app.article import Page
    from discover_app.pipeline import originals

    async def page(settings, url, title, llm):
        return {
            _COPY["url"]: Page(_COPY_HTML.encode(), True, True),
            "https://walled.example/r": Page(_REPORT_HTML.encode(), True, True),
            _FREE: Page(_REPORT_HTML.encode(), True),
        }.get(url)

    monkeypatch.setattr(originals, "_page", page)


async def test_a_site_that_refuses_the_reader_is_marked_blocked(tmp_path, monkeypatch):
    """HTTP 403 and no browser to get past it: blocked. An empty page is not."""
    from discover_app import article
    from discover_app.pipeline import readable
    from discover_app.pipeline.readable import PageCheck
    from discover_app.reader import Refused

    settings = _settings(tmp_path, browser_ws_url="")
    init_db(settings)

    async def load(url, timeout_s, proxy=None):
        if "walled" in url:
            raise Refused("HTTP 403")
        return None

    monkeypatch.setattr("discover_app.article.load_html", load)
    assert await _check_page(settings, "https://ex.com/walled", "T", None) == PageCheck(
        False, None, blocked=True
    )
    assert article.was_refused("https://ex.com/walled")
    assert await _check_page(settings, "https://ex.com/empty", "T", None) == PageCheck(False, None)
    assert not article.was_refused("https://ex.com/empty")

    # the mark is stored with the check and read back
    async def blocked(settings, url, title, llm):
        return PageCheck(False, None, blocked=True)

    monkeypatch.setattr(readable, "check_page", blocked)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/walled", "T", [0, 1.0, 0, 0])
    items = [(1, "https://ex.com/walled", "T")]
    assert (await readable.check_pages(settings, items))[1].blocked
    assert (await readable.check_pages(settings, items))[1] == PageCheck(False, None, False, True)


async def test_a_blocked_story_gives_way_to_a_free_report(tmp_path, monkeypatch):
    """A story on a site that refuses the reader is treated like a paywalled one."""
    from discover_app.article import Page
    from discover_app.pipeline import originals
    from discover_app.pipeline.originals import apply_originals, record_originals, sources
    from discover_app.pipeline.output import current_items
    from discover_app.ui import _card, _sources

    settings = _copy_db(tmp_path)
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO page_checks(candidate_id, readable, paywall, blocked) VALUES(1, 0, 0, 1)"
        )

    async def page(settings, url, title, llm):
        return Page(_REPORT_HTML.encode(), True) if url == _FREE else None

    monkeypatch.setattr(originals, "_page", page)
    llm = _OriginalsLLM(free={"reports": [1]})  # the own site is filtered out
    outcome = (await apply_originals(settings, llm, [_COPY], _FakeSearch(_FREE_RESULTS)))[1]
    assert (outcome.outcome, outcome.found.method) == ("swapped", "free")
    assert outcome.found.report_url == _FREE
    with connection(settings) as conn:
        record_originals(conn, [outcome])
        assert sources(conn, outcome.serve) == [("Blocks the reader", _COPY["url"])]
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, '', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
        card = _card(dict(current_items(conn)[0]), new_tab=False)
    assert '<span class="chip walled" title="Blocks the reader: opens the original page">' in card
    line = _sources([("Blocks the reader", _COPY["url"])])
    assert 'Blocks the reader: <a class="chip walled" href="https://copy.example/a"' in line


async def test_a_story_without_text_gives_way_to_a_report_the_reader_shows(tmp_path, monkeypatch):
    """A page that loaded but gave the reader no article text is neither
    paywalled nor blocked: it still gets a stand-in, the primary source first."""
    from discover_app.article import Page
    from discover_app.pipeline import originals
    from discover_app.pipeline.originals import apply_originals, record_originals, sources
    from discover_app.ui import _sources

    settings = _copy_db(tmp_path)
    with connection(settings) as conn:
        conn.execute("INSERT INTO page_checks(candidate_id, readable) VALUES(1, 0)")

    async def page(settings, url, title, llm):
        return Page(_REPORT_HTML.encode(), True) if url == _FREE else None

    monkeypatch.setattr(originals, "_page", page)
    llm = _OriginalsLLM(free={"reports": [1]})  # the own site is filtered out
    search = _FakeSearch(_FREE_RESULTS)
    outcome = (await apply_originals(settings, llm, [_COPY], search))[1]
    # the headline first (B), then the event (C)
    assert search.queries == ['"OpenAI ships a model"', "openai model"]
    query, judge = llm.prompts[-2:]
    assert "a page that is itself the thing" in query and "https://copy.example/a — " in query
    assert "first the primary source" in judge
    assert (outcome.outcome, outcome.found.method) == ("swapped", "free")
    assert outcome.found.report_url == _FREE
    with connection(settings) as conn:
        record_originals(conn, [outcome])
        assert sources(conn, outcome.serve) == [("In place of", _COPY["url"])]
    line = _sources([("In place of", _COPY["url"])])
    assert '<span>In place of: <a href="https://copy.example/a"' in line  # no wall, no red chip


async def test_a_paywalled_story_gives_way_to_a_free_report(tmp_path, monkeypatch):
    from discover_app.pipeline.originals import apply_originals, record_originals, sources

    settings = _walled_db(tmp_path)
    _serve_free(monkeypatch)
    llm = _OriginalsLLM(free={"reports": [0, 1, 1, 9]})  # the own site is filtered out
    search = _FakeSearch(_FREE_RESULTS)
    outcome = (await apply_originals(settings, llm, [_COPY], search))[1]
    # its own reporting, so no search for an original (B); the event, not the headline
    assert search.queries == ["openai model"]
    assert "0. walled.example — Walled too" in llm.prompts[-1]
    assert (outcome.outcome, outcome.found.method) == ("swapped", "free")
    assert outcome.found.report_url == _FREE
    with connection(settings) as conn:
        record_originals(conn, [outcome])
        assert sources(conn, outcome.serve) == [("Paywall", _COPY["url"])]
        # a free report is not the outlet that reported first
        assert conn.execute("SELECT count(*) FROM original_hosts").fetchone()[0] == 0
        title = conn.execute(
            "SELECT title FROM candidates WHERE id = ?", (outcome.serve,)
        ).fetchone()[0]
    assert title == "OpenAI's new model, explained"  # the page's own, not the result's


async def test_a_paywalled_story_without_a_free_report_stays(tmp_path, monkeypatch):
    from discover_app.pipeline.originals import apply_originals

    settings = _walled_db(tmp_path)
    _serve_free(monkeypatch)
    search = _FakeSearch(_FREE_RESULTS)
    # the model names only the report that is paywalled itself
    outcome = (
        await apply_originals(settings, _OriginalsLLM(free={"reports": [0]}), [_COPY], search)
    )[1]
    assert (outcome.outcome, outcome.serve, outcome.found.report_url) == ("kept", 1, None)
    # a story without an event (an opinion piece) is not searched
    search = _FakeSearch(_FREE_RESULTS)
    llm = _OriginalsLLM(free={"reports": [1]}, query="")
    with connection(settings) as conn:
        conn.execute("DELETE FROM originals")
    assert (await apply_originals(settings, llm, [_COPY], search))[1].outcome == "kept"
    assert search.queries == []
    # without the paywall verdict nothing is searched
    settings2 = _copy_db(tmp_path / "plain")
    search = _FakeSearch(_FREE_RESULTS)
    await apply_originals(settings2, _OriginalsLLM(free={"reports": [1]}), [_COPY], search)
    assert search.queries == []


def test_reader_links_the_paywalled_story_on_a_red_chip():
    from discover_app.ui import render_reader

    item = {"id": 1, "url": "https://ex.com/a", "title": "An article"}
    page = render_reader(
        item,
        "<p>Text.</p>",
        False,
        None,
        False,
        sources=[("Paywall", "https://www.thetimes.com/a")],
    )
    assert (
        '<span>Paywall: <a class="chip walled" href="https://www.thetimes.com/a" '
        'rel="noreferrer">thetimes.com</a></span>'
    ) in page


async def test_judge_search_leaves_a_story_that_is_the_source_itself():
    from discover_app.pipeline.originals import judge_search

    results = [{"url": "https://rewrite.example/x", "title": "A", "snippet": "s"}]
    # a company's own announcement: the results retell it, not the other way round
    llm = _OriginalsLLM(search={"original": True, "report": 0})
    story = "https://openai.com/index/introducing-images-2-6/"
    assert await judge_search(llm, "Images 2.6", "s", None, results, story) is None
    # the whole URL tells an announcement, an issue or a record from a news story
    assert f"Story: {story} — Images 2.6" in llm.prompts[0]
    assert "social media" in llm.prompts[0] and "aggregator" in llm.prompts[0]


def test_reader_pdf_update_follows_an_archived_story(tmp_path):
    """An archived story offers "Update PDF" too, and the update goes to
    Archive, not Save (Save would move it out); the Archive toast says
    whether the discussion's PDF went along."""
    import json
    import re
    import shutil
    import subprocess

    from discover_app.ui import ACTIONS_JS, PDF_JS

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")

    def take(block, name):
        return re.search(rf"^(?:async )?function {name}\(.*?^}}$", block, re.S | re.M)[0]

    functions = "\n".join(
        [take(ACTIONS_JS, "archive")]
        + [take(PDF_JS, n) for n in ("filedIn", "updateAttach", "saved", "attach", "pdfAttached")]
    )
    script = tmp_path / "pdf.js"
    script.write_text(
        r"""
const buttons = {save: {on: false}, archive: {on: false}};
const cls = b => ({contains: c => c === 'on' && b.on});
const attachBtn = {hidden: true, disabled: false};
const card = {dataset: {id: '7', section: 'curated'}};
const document = {
  getElementById: id => attachBtn,
  querySelector: sel => {
    if (sel === '.end .save') return {classList: cls(buttons.save)};
    if (sel === '.end .archive') return {classList: cls(buttons.archive)};
    return null;
  },
};
const pdfState = {turns: 0, stale: false};
const pdfStory = '7';
let turns = [{q: 'a'}, {a: 'b'}];
const chatTurns = () => turns;
const saveBody = () => ({discussion: turns});
const toasts = [], posts = [];
const toast = m => toasts.push(m);
const confirm = () => true;
let reply = {attached: true};
async function post(id, action, body) { posts.push(action); return reply; }
function markFiled(id, section) {
  buttons.archive.on = section === 'archive'; buttons.save.on = section === 'curated';
}
"""
        + functions
        + r"""
(async () => {
  const out = {};
  await archive({closest: () => card, disabled: false, classList: {contains: () => false}});
  out.archiveToast = toasts.at(-1);
  turns.push({q: 'more'});
  updateAttach();
  out.offered = !attachBtn.hidden;
  await attach(attachBtn);
  out.archivedUpdate = posts.at(-1);
  markFiled('7', 'curated'); turns.push({q: 'again'}); updateAttach();
  await attach(attachBtn);
  out.savedUpdate = posts.at(-1);
  reply = {attached: false};
  markFiled('7', null);
  await archive({closest: () => card, disabled: false, classList: {contains: () => false}});
  out.failedToast = toasts.at(-1);
  process.stdout.write(JSON.stringify(out));
})();
"""
    )
    out = json.loads(
        subprocess.run(  # noqa: S603 - our own script, node from PATH
            [node, str(script)], capture_output=True, text=True, check=True
        ).stdout
    )
    assert out["archiveToast"] == "Archived, with a PDF in Linkwarden"
    assert out["offered"] is True
    assert out["archivedUpdate"] == "archive"
    assert out["savedUpdate"] == "save"
    assert out["failedToast"] == "Archived, but the PDF could not be attached"


async def test_reader_fetches_go_through_the_proxy_while_it_works(tmp_path, monkeypatch):
    """READER_PROXY: the plain fetch and the browser leave through it while
    it works and go direct while it is down. Its check is kept a minute."""
    from contextlib import asynccontextmanager

    from discover_app import article, browser

    loads, tabs, checks = [], [], []
    works = [True]

    async def fake_load(url, timeout_s, proxy=None):
        loads.append(proxy)
        return None

    @asynccontextmanager
    async def open_tab(settings, url, proxy=None):
        tabs.append(proxy)
        raise browser.PlaywrightError("no page")
        yield

    async def proxy_works(proxy):
        checks.append(proxy)
        return works[0]

    monkeypatch.setattr(article, "load_html", fake_load)
    monkeypatch.setattr(article.browser, "open_tab", open_tab)
    monkeypatch.setattr(article, "_proxy_works", proxy_works)
    monkeypatch.setattr(article, "_proxy_checks", {})
    proxy = "http://proxy.lan:8888"
    proxied = _settings(tmp_path, reader_proxy=proxy, browser_ws_url="ws://browser:3000/")
    for url in ("https://ex.com/a", "https://ex.com/b"):
        with pytest.raises(article.Unreachable):
            await article.get_page(proxied, url, "A")
    assert loads == tabs == [proxy, proxy] and checks == [proxy]  # checked once a minute

    works[0] = False
    monkeypatch.setattr(article, "_proxy_checks", {})  # a minute later
    with pytest.raises(article.Unreachable):
        await article.get_page(proxied, "https://ex.com/c", "C")
    assert loads[-1] is None and tabs[-1] is None

    direct = _settings(tmp_path, browser_ws_url="ws://browser:3000/")
    with pytest.raises(article.Unreachable):
        await article.get_page(direct, "https://ex.com/d", "D")
    assert loads[-1] is None and len(checks) == 2

    options = browser._context_options("136.0.7103.25", proxy)
    assert options["proxy"] == {"server": proxy}
    assert "Headless" not in options["user_agent"]
    assert browser._context_options("136.0.7103.25", None)["proxy"] is None


async def test_a_dead_proxy_fails_its_check():
    from discover_app import article

    assert await article._proxy_works("http://127.0.0.1:9") is False


async def test_while_the_proxy_is_down_only_a_direct_success_counts(tmp_path, monkeypatch):
    """A page blocked on the direct route may read fine through the proxy:
    while falling back, "no article" is unknown, not a verdict to keep."""
    from discover_app import article

    async def proxy_down(proxy):
        return False

    monkeypatch.setattr(article, "_proxy_works", proxy_down)
    monkeypatch.setattr(article, "_proxy_checks", {})
    monkeypatch.setattr(article, "_cache", {})
    good = "<html><body><article>" + "<p>A full sentence about the story. </p>" * 30
    _plain_pages(monkeypatch, {"https://ex.com/ok": good.encode(), "https://ex.com/walled": None})
    settings = _settings(tmp_path, reader_proxy="http://proxy.lan:8888")
    page = await article.get_page(settings, "https://ex.com/ok", "Story")
    assert page is not None and page.article
    with pytest.raises(article.Unreachable):
        await article.get_page(settings, "https://ex.com/walled", "Story")
    assert "https://ex.com/walled" not in article._cache


def test_a_page_says_when_it_is_paywalled():
    """schema.org isAccessibleForFree: false, as JSON-LD or microdata."""
    from discover_app.reader import is_paywalled

    ld = '<script type="application/ld+json">{"@type": "NewsArticle", "isAccessibleForFree": %s}'
    assert is_paywalled((ld % "false").encode())
    assert is_paywalled(ld % '"False"')
    assert is_paywalled('<div itemprop="isAccessibleForFree" content="false"></div>')
    assert is_paywalled('<meta content="False" itemprop="isAccessibleForFree">')
    assert not is_paywalled(ld % "true")
    assert not is_paywalled(b"<p>isAccessibleForFree is a schema.org property</p>")


_PLUS = (
    '<html><head><script type="application/ld+json">{"isAccessibleForFree": false}</script>'
    "</head><body><article>"
    + "".join(
        f"<p>Line {n} of the story tells what happened before the paywall.</p>" for n in range(12)
    )
    + "</article></body></html>"
)


async def test_a_paywalled_teaser_is_the_page(tmp_path, monkeypatch):
    """A paywall's teaser is all there is: shown, not taken for "no article",
    and no browser is opened for more."""
    from discover_app import article

    _plain_pages(monkeypatch, {"https://plus.ex/teaser": _PLUS.encode()})

    async def never(llm, title, text):
        return False

    monkeypatch.setattr(article, "is_article", never)
    opened = []
    _fake_browser(monkeypatch, None, opened)
    settings = _settings(tmp_path, browser_ws_url="ws://browser:3000/")
    page = await article.get_page(settings, "https://plus.ex/teaser", "Story", object())
    assert page is not None and page.article and page.paywall
    assert opened == []


_STUB = (
    '<html><head><script type="application/ld+json">{"isAccessibleForFree": "False"}</script>'
    "</head><body><article><p>One line before the paywall.</p></article></body></html>"
)


async def test_a_paywalled_page_without_a_teaser_keeps_its_paywall(tmp_path, monkeypatch):
    """The page says it is paywalled but shows too little to read: nothing
    for the reader, yet known to be a paywall, however the browser fares."""
    from discover_app import article

    _plain_pages(monkeypatch, {"https://plus.ex/stub": _STUB.encode()})
    opened = []
    _fake_browser(monkeypatch, None, opened)  # the browser fails
    settings = _settings(tmp_path, browser_ws_url="ws://browser:3000/")
    page = await article.get_page(settings, "https://plus.ex/stub", "Story", object())
    assert page is not None and not page.article and page.paywall
    assert opened == ["https://plus.ex/stub"]  # it was asked for more
    check = await _check_page(settings, "https://plus.ex/stub", "Story", None)
    assert not check.readable and check.paywall


async def test_a_paywalled_page_without_a_teaser_is_stored_unreadable(tmp_path, monkeypatch):
    from discover_app.pipeline import readable

    _plain_pages(monkeypatch, {"https://plus.ex/stub": _STUB.encode()})
    monkeypatch.setattr(readable, "check_page", _check_page)  # the real check
    settings = _settings(tmp_path)
    init_db(settings)
    await readable.check_pages(settings, [(1, "https://plus.ex/stub", "Story")])
    with connection(settings) as conn:
        row = conn.execute("SELECT readable, paywall FROM page_checks").fetchone()
    assert tuple(row) == (0, 1)


async def test_page_checks_keep_the_paywall(tmp_path, monkeypatch):
    from discover_app.pipeline import readable

    settings = _settings(tmp_path)
    init_db(settings)

    async def check(settings, url, title, llm):
        return readable.PageCheck(True, None, paywall=url.endswith("plus"))

    monkeypatch.setattr(readable, "check_page", check)
    items = [(1, "https://ex.com/plus", "A"), (2, "https://ex.com/free", "B")]
    checks = await readable.check_pages(settings, items)
    assert checks[1].paywall and checks[1].readable and not checks[2].paywall
    assert (await readable.check_pages(settings, items[:1]))[1] == checks[1]  # from the table


def test_a_paywalled_story_is_marked_and_its_reader_links_the_rest(tmp_path, monkeypatch):
    from discover_app.pipeline.output import current_items
    from discover_app.ui import _card

    settings, client = _reader_app(tmp_path, monkeypatch, url="https://www.plus.ex/story")
    with connection(settings) as conn:
        _add_candidate(conn, 2, "https://free.ex/story", "Free", [0, 1.0, 0, 0])
        conn.execute(
            "INSERT INTO feed_items(rank, section, candidate_id, score, reason, cycle_ts) "
            "VALUES(0, 'curated', 1, 0.9, '', 't1'), (1, 'curated', 2, 0.8, '', 't1')"
        )
        conn.execute("INSERT INTO meta(key, value) VALUES('last_cycle_ts', 't1')")
        conn.execute(
            "INSERT INTO page_checks(candidate_id, readable, paywall) VALUES(1, 1, 1), (2, 1, 0)"
        )
        conn.execute(
            "INSERT INTO articles(candidate_id, lang, body) VALUES(1, 'en', ?), (2, 'en', ?)",
            ("<p>The first lines of the story.</p>", "<p>All of the free story.</p>"),
        )
        rows = [dict(row) for row in current_items(conn)]
    plus, free = (_card(row, new_tab=False) for row in rows)
    walled = '<span class="chip walled" title="Paywall">plus.ex</span>'
    assert walled in plus and "Paywall" not in free and "walled" not in free
    assert 'class="chip">free.ex' in free  # not in place of a paywalled story

    # story 2 serves in place of the paywalled story 1: its chip is blue
    stands_in = '<span class="chip free" title="In place of a story the reader cannot show">'
    with connection(settings) as conn:
        conn.execute(
            "INSERT INTO originals(candidate_id, report_candidate_id, method, outcome) "
            "VALUES(1, 2, 'free', 'swapped')"
        )
        rows = [dict(row) for row in current_items(conn)]
    assert stands_in + "free.ex</span>" in _card(rows[1], new_tab=False)
    assert stands_in not in _card(rows[0], new_tab=False)
    assert stands_in in client.get("/read/2").text

    page = client.get("/read/1").text
    assert "The first lines of the story." in page and walled in page
    assert '<p class="paywall">' in page and "Continue at plus.ex" in page
    assert '<a href="https://www.plus.ex/story" rel="noreferrer">' in page
    assert 'class="paywall"' not in client.get("/read/2").text


def test_a_missed_cycle_is_made_up_once(tmp_path):
    """A start after a cycle that built no feed runs it, and only once."""
    from discover_app.db import set_meta
    from discover_app.scheduler import build_scheduler, missed_cycle

    settings = _settings(tmp_path, cycle_cron="0 4 * * *")
    init_db(settings)
    at = lambda text: datetime.fromisoformat(text).replace(tzinfo=UTC)  # noqa: E731
    assert missed_cycle(settings, at("2026-12-13T04:01:11")) is None  # no feed yet: setup builds it

    with connection(settings) as conn:
        set_meta(conn, "last_cycle_ts", "2026-12-12T04:01:20.5+00:00")
    assert missed_cycle(settings, at("2026-12-12T15:00:00")) is None  # restart on the same day
    assert missed_cycle(settings, at("2026-12-13T03:59:00")) is None
    # died in the cycle of the 13th; after days without the app the latest one counts
    assert missed_cycle(settings, at("2026-12-13T04:01:11")) == at("2026-12-13T04:00:00")
    assert missed_cycle(settings, at("2026-12-15T09:00:00")) == at("2026-12-15T04:00:00")

    jobs = {job.id for job in build_scheduler(settings).get_jobs()}
    assert "cycle_catchup" in jobs and "cycle" in jobs
    # the run that makes it up died as well: the next start leaves it alone
    assert "cycle_catchup" not in {job.id for job in build_scheduler(settings).get_jobs()}
    with connection(settings) as conn:
        tried = get_meta(conn, "cycle_catchup_for")
    assert missed_cycle(settings, datetime.fromisoformat(tried)) is None
