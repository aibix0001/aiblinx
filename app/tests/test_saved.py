"""Network-free tests: a saved story keeps its reader."""

from __future__ import annotations

import asyncio
import json
import random
import sqlite3

import httpx
import pytest
import sqlite_vec

from discover_app.config import Settings
from discover_app.db import connection, init_db
from discover_app.highlights import Mark, load_marks, store_marks
from discover_app.pipeline.candidates import drop_saved_vectors, prune_candidates

ARTICLE = (
    "<html><head><title>T</title></head><body><article><h1>An article</h1>"
    + "".join(
        f"<p>Paragraph {i} of the story, with enough text to count as prose and "
        "to tell the language it is written in.</p>"
        for i in range(8)
    )
    + "</article></body></html>"
)
# what Linkwarden keeps as a link's readable copy: a fragment, not a page
STORED_COPY = "<div><h2>Kept by Linkwarden</h2>" + "".join(
    f"<p>Stored paragraph {i} of the story, with enough text to count as prose.</p>"
    for i in range(8)
)
MARK = {"color": "yellow", "start": 4, "end": 12, "quote": "raph 0 o", "prefix": "", "suffix": ""}


def _settings(tmp_path, **overrides) -> Settings:
    values = {
        "data_dir": tmp_path,
        "embed_dim": 4,
        "linkwarden_token": "test-token",  # dummy value, tests never hit the network
        "reader_translate": False,
    }
    return Settings(_env_file=None, **(values | overrides))


def _add_candidate(conn: sqlite3.Connection, cid: int, url: str, title: str = "A story") -> None:
    blob = sqlite_vec.serialize_float32([1.0, 0, 0, 0])
    conn.execute(
        "INSERT INTO candidates(id, source, url, title, snippet, embedded, embedding) "
        "VALUES(?, 'hackernews', ?, ?, '', 1, ?)",
        (cid, url, title, blob),
    )
    conn.execute("INSERT INTO vec_candidates(rowid, embedding) VALUES(?, ?)", (cid, blob))


def _add_save(conn: sqlite3.Connection, save_id: int, url: str, link_id: int | None = None) -> None:
    conn.execute(
        "INSERT INTO saves(id, url, url_key, title, embedding, linkwarden_id) "
        "VALUES(?, ?, ?, 'An article', ?, ?)",
        (
            save_id,
            url,
            url.split("://", 1)[1],
            sqlite_vec.serialize_float32([1.0, 0, 0, 0]),
            link_id,
        ),
    )


def _add_link(
    conn: sqlite3.Connection, link_id: int, url: str, name: str, collection_id: int | None = None
) -> None:
    conn.execute(
        "INSERT INTO links(id, url, name, embedded, collection_id) VALUES(?, ?, ?, 1, ?)",
        (link_id, url, name, collection_id),
    )


def _ids(conn: sqlite3.Connection, table: str, column: str = "candidate_id") -> list[int]:
    return [row[0] for row in conn.execute(f"SELECT {column} FROM {table} ORDER BY 1")]  # noqa: S608


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    from discover_app import article

    article._cache.clear()

    async def judged_article(llm, title, text):
        return True  # no test asks a real chat model what a page is

    monkeypatch.setattr(article, "is_article", judged_article)


def _page(monkeypatch, content: str | None) -> None:
    """What the story's page answers: its HTML, or nothing at all (None)."""

    async def load(url, timeout_s, proxy=None):
        if content is None:
            raise httpx.ConnectError("the page is gone")
        return content.encode()

    monkeypatch.setattr("discover_app.article.load_html", load)


def _app(tmp_path, monkeypatch, **overrides):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path, **overrides)
    init_db(settings)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    return settings, TestClient(app_mod.create_app(), follow_redirects=False)


class _Linkwarden:
    """LinkwardenClient double: every link's readable copy is ``STORED_COPY``."""

    asked: list[tuple[int, int]] = []

    def __init__(self, settings=None) -> None:
        pass

    async def download_archive(self, link_id: int, fmt: int) -> bytes:
        self.asked.append((link_id, fmt))
        return json.dumps({"title": "An article", "content": STORED_COPY}).encode()

    async def aclose(self) -> None:
        pass


def test_prune_keeps_a_saved_story_with_its_reader_text(tmp_path):
    settings = _settings(tmp_path, candidate_max_age_days=1)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/saved")
        _add_candidate(conn, 2, "https://ex.com/bookmarked?utm_source=feed")
        _add_candidate(conn, 3, "https://ex.com/unsaved")
        conn.execute("UPDATE candidates SET fetched_at = '2020-01-01 00:00:00'")
        _add_save(conn, 5, "https://ex.com/saved")
        _add_link(conn, 7, "https://www.ex.com/bookmarked/", "Saved by hand")
        for cid in (1, 2, 3):
            conn.execute(
                "INSERT INTO articles(candidate_id, lang, body, title_tr, body_tr) "
                "VALUES(?, 'en', '<p>Text.</p>', 'Titel', '<p>Text.</p>')",
                (cid,),
            )
            conn.execute("INSERT INTO page_checks(candidate_id, readable) VALUES(?, 1)", (cid,))
            conn.execute(
                "INSERT INTO feed_items(rank, section, candidate_id, score, cycle_ts) "
                "VALUES(?, 'curated', ?, 1.0, '2020-01-01T00:00:00Z')",
                (cid, cid),
            )
        # the saved story retells the one that is about to go
        conn.execute(
            "INSERT INTO originals(candidate_id, report_url, report_candidate_id, outcome) "
            "VALUES(1, 'https://ex.com/unsaved', 3, 'kept')"
        )
        conn.execute("INSERT INTO originals(candidate_id, outcome) VALUES(3, 'kept')")
    for cid, url in ((1, "https://ex.com/saved"), (3, "https://ex.com/unsaved")):
        store_marks(settings, cid, "orig", [Mark(**MARK)], url)

    assert prune_candidates(settings) == 1  # the story that is not saved

    with connection(settings) as conn:
        assert _ids(conn, "candidates", "id") == [1, 2]
        assert _ids(conn, "articles") == [1, 2]
        assert _ids(conn, "page_checks") == [1, 2]
        assert _ids(conn, "originals") == [1]  # the link to its original stays
        # a kept story takes no place in the ranking pool or the served history
        assert _ids(conn, "vec_candidates", "rowid") == []
        assert _ids(conn, "feed_items") == []
    assert len(load_marks(settings, 1)["orig"]) == 1
    assert load_marks(settings, 3) == {"orig": [], "tr": [], "de": []}

    # Unsave ends it: the next prune takes the story like any other
    with connection(settings) as conn:
        conn.execute("DELETE FROM saves")
    assert prune_candidates(settings) == 1
    with connection(settings) as conn:
        assert _ids(conn, "candidates", "id") == [2]


def test_a_saved_story_holds_no_ranking_vector(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://ex.com/saved")
        _add_candidate(conn, 2, "https://ex.com/fresh")
        _add_save(conn, 5, "https://ex.com/saved")
    drop_saved_vectors(settings)
    with connection(settings) as conn:
        assert _ids(conn, "vec_candidates", "rowid") == [2]
        assert _ids(conn, "candidates", "id") == [1, 2]


def test_exploring_never_serves_a_kept_save_again(tmp_path):
    """Without Linkwarden there is no bookmark to tell that the story is kept."""
    from discover_app.pipeline.broad import pick_broad_items

    settings = _settings(tmp_path, linkwarden_token="", epsilon=1.0)
    init_db(settings)
    with connection(settings) as conn:
        _add_candidate(conn, 1, "https://sx.example/kept")
        conn.execute("UPDATE candidates SET source = 'searxng', topic = 'Science'")
        _add_save(conn, 5, "https://sx.example/kept")
        picks = pick_broad_items(conn, settings, ["Science"], slots=1, rng=random.Random(1))  # noqa: S311
    assert picks == []


def test_a_pruned_save_opens_in_the_reader(tmp_path, monkeypatch):
    settings, client = _app(tmp_path, monkeypatch)
    with connection(settings) as conn:
        _add_save(conn, 5, "https://ex.com/a")
    _page(monkeypatch, ARTICLE)

    resp = client.get("/read/saved/5")
    assert (resp.status_code, resp.headers["location"]) == (302, "/read/1")
    assert resp.headers["cache-control"] == "no-store"
    with connection(settings) as conn:
        story = conn.execute("SELECT * FROM candidates").fetchone()
        assert (story["url"], story["title"], story["source"]) == (
            "https://ex.com/a",
            "An article",
            "",
        )
        # embedded already: the cycle gives it no vector, so it is never ranked
        assert story["embedded"] == 1 and story["embedding"] is not None
        assert _ids(conn, "vec_candidates", "rowid") == []
        article = conn.execute("SELECT lang, body FROM articles WHERE candidate_id = 1").fetchone()
        assert article["lang"] == "en" and "Paragraph 7 of the story" in article["body"]

    _page(monkeypatch, None)  # the text is kept: no second fetch
    page = client.get("/read/1").text
    assert "Paragraph 7 of the story" in page
    assert '<button class="save on" onclick="save(this)"' in page

    # the next open finds the same story, and marks made on it stay
    store_marks(settings, 1, "orig", [Mark(**MARK)], "https://ex.com/a")
    assert client.get("/read/saved/5").headers["location"] == "/read/1"
    with connection(settings) as conn:
        assert _ids(conn, "candidates", "id") == [1]
    assert len(load_marks(settings, 1)["orig"]) == 1
    assert client.get("/read/saved/99").status_code == 404


def test_a_story_still_in_the_feed_is_not_made_twice(tmp_path, monkeypatch):
    settings, client = _app(tmp_path, monkeypatch)
    with connection(settings) as conn:
        _add_candidate(conn, 4, "https://ex.com/a?utm_source=feed", "An article")
        conn.execute("INSERT INTO articles(candidate_id, body) VALUES(4, '<p>Prepared.</p>')")
        # the same page from another feed, newer and without a text
        _add_candidate(conn, 5, "https://ex.com/a?utm_source=other", "An article")
        _add_link(conn, 7, "https://www.ex.com/a", "An article")
    _page(monkeypatch, None)
    assert client.get("/read/link/7").headers["location"] == "/read/4"
    with connection(settings) as conn:
        assert _ids(conn, "candidates", "id") == [4, 5]


def test_a_page_that_is_gone_shows_the_copy_linkwarden_kept(tmp_path, monkeypatch):
    settings, client = _app(tmp_path, monkeypatch)
    _Linkwarden.asked = []
    monkeypatch.setattr("discover_app.saved.LinkwardenClient", _Linkwarden)
    with connection(settings) as conn:
        _add_save(conn, 5, "https://ex.com/a", link_id=42)
        _add_save(conn, 6, "https://ex.com/local")  # never reached Linkwarden
    _page(monkeypatch, None)

    assert client.get("/read/saved/5").headers["location"] == "/read/1"
    assert _Linkwarden.asked == [(42, 3)]  # format 3: the readable copy
    page = client.get("/read/1").text
    assert "<h2>Kept by Linkwarden</h2>" in page and "Stored paragraph 7" in page

    # nothing anywhere: straight to the original, without a second try in the reader
    resp = client.get("/read/saved/6")
    assert (resp.status_code, resp.headers["location"]) == (302, "https://ex.com/local")
    with connection(settings) as conn:
        assert _ids(conn, "articles") == [1]  # no empty text is kept: the next open tries again

    # a wall Linkwarden captured in the page's place is no article
    async def a_wall(llm, title, text):
        return False

    monkeypatch.setattr("discover_app.article.is_article", a_wall)
    with connection(settings) as conn:
        _add_save(conn, 8, "https://ex.com/walled", link_id=43)
    assert client.get("/read/saved/8").headers["location"] == "https://ex.com/walled"


def test_a_link_saved_by_hand_opens_in_the_reader_as_saved(tmp_path, monkeypatch):
    settings, client = _app(tmp_path, monkeypatch, linkwarden_archive_collection_id=31)
    with connection(settings) as conn:
        _add_link(conn, 7, "https://ex.com/a", "Saved by hand &amp; kept")
        _add_link(conn, 8, "https://ex.com/b", "", collection_id=31)
        _add_link(conn, 9, "javascript:alert(1)", "No page")
    _page(monkeypatch, ARTICLE)

    assert client.get("/read/link/7").headers["location"] == "/read/1"
    page = client.get("/read/1").text
    assert "Saved by hand &amp; kept</h1>" in page and "&amp;amp;" not in page
    assert '<button class="save on" onclick="save(this)"' in page
    assert '<button class="vote archive" onclick="archive(this)"' in page
    assert "/opened?section=" not in page  # a kept story's read is no new signal

    # a link in the Archive collection lights Archive, and a link without a
    # name gets one from its address
    assert client.get("/read/link/8").headers["location"] == "/read/2"
    page = client.get("/read/2").text
    assert '<button class="vote archive on" onclick="archive(this)"' in page
    assert '<button class="save" onclick="save(this)"' in page
    with connection(settings) as conn:
        assert conn.execute("SELECT title FROM candidates WHERE id = 2").fetchone()[0] == "b"

    assert client.get("/read/link/9").status_code == 404
    assert client.get("/read/link/99").status_code == 404


def test_the_translation_follows_in_the_background(tmp_path, monkeypatch):
    from discover_app import saved

    class Translator:
        def __init__(self, settings=None) -> None:
            pass

        async def chat(self, messages, **kwargs) -> str:
            texts = json.loads(messages[0]["content"].split("\n", 1)[1])
            return json.dumps(["DE " + text for text in texts])

        async def aclose(self) -> None:
            pass

    settings, client = _app(tmp_path, monkeypatch, reader_translate=True)
    monkeypatch.setattr(saved, "LLMClient", Translator)
    waiting = []
    monkeypatch.setattr(saved, "_in_background", waiting.append)
    with connection(settings) as conn:
        _add_save(conn, 5, "https://ex.com/a")
    _page(monkeypatch, ARTICLE)

    assert client.get("/read/saved/5").headers["location"] == "/read/1"
    assert "switchLang(this)" not in client.get("/read/1").text  # shown at once, untranslated
    assert len(waiting) == 1
    asyncio.run(waiting[0])
    with connection(settings) as conn:
        row = conn.execute("SELECT title_tr, body_tr FROM articles").fetchone()
    assert row["title_tr"] == "DE An article" and "<p>DE Paragraph 7" in row["body_tr"]
    assert "switchLang(this)" in client.get("/read/1").text

    # a translation that fails leaves the text as it is
    async def broken(self, messages, **kwargs) -> str:
        raise RuntimeError("the model is down")

    monkeypatch.setattr(Translator, "chat", broken)
    asyncio.run(saved._translate(settings, 1, "An article", ["<p>Text.</p>"], "en"))
    with connection(settings) as conn:
        assert conn.execute("SELECT title_tr FROM articles").fetchone()[0] == "DE An article"


def test_saved_rows_and_search_hits_open_the_reader():
    from discover_app.ui import render_page

    saves = [
        {"id": 5, "url": "https://ex.com/a", "title": "An article"},
        {"id": 6, "url": "javascript:alert(1)", "title": "No page"},
    ]
    page = render_page([], saves=saves, linkwarden=True)
    assert '<li><a href="/read/saved/5" rel="noreferrer">An article</a>' in page
    assert '<li><a href="#" rel="noreferrer">No page</a>' in page
    assert "findLink(r.url && '/read/link/' + r.linkwarden_id, r.title)" in page
    assert 'href="/read/saved/5" rel="noreferrer" target="_blank"' in render_page(
        [], saves=saves, new_tab=True
    )


def test_reader_visits_of_saved_stories_stay_out_of_the_access_log():
    import logging

    from discover_app.reader import _NoReads

    for path in ("/read/saved/5", "/read/link/7"):
        record = logging.LogRecord(
            "uvicorn.access", logging.INFO, "", 0, "%s", ("1.2.3.4", "GET", path, "1.1", 302), None
        )
        assert _NoReads().filter(record) is False


def test_a_story_that_came_back_names_no_feed_source_to_transcribix(tmp_path, monkeypatch):
    from discover_app.linkviews import build_payload

    settings, client = _app(tmp_path, monkeypatch)
    with connection(settings) as conn:
        _add_save(conn, 5, "https://ex.com/a", link_id=42)
    _page(monkeypatch, ARTICLE)
    client.get("/read/saved/5")
    row = {"linkwarden_id": 42, "updated_at": "2026-11-29T12:00:00Z", "discussion": None}
    payload = build_payload(settings, row)
    assert payload["source"] is None and payload["lang"] == "en"
