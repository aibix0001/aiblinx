"""Network-free tests for finding a saved story again (``GET /find``)."""

from __future__ import annotations

import sqlite3

import sqlite_vec

from discover_app.clients.llm import LLMClient
from discover_app.config import Settings
from discover_app.db import connection, init_db
from discover_app.find import find_links, merge_ranked, own_texts, word_ranking


def _settings(tmp_path, **overrides) -> Settings:
    values = {
        "data_dir": tmp_path,
        "embed_dim": 4,
        "linkwarden_token": "test-token",  # dummy value, tests never hit the network
        "linkwarden_base_url": "https://lw.example",
        "linkwarden_collection_id": 17,
    }
    return Settings(_env_file=None, **(values | overrides))


BODY = "Lorem ipsum dolor sit amet, consetetur sadipscing elitr. " * 10


def _add_link(
    conn: sqlite3.Connection,
    link_id: int,
    url: str,
    name: str,
    text: str = "",
    vec: list[float] | None = None,
    description: str = "",
    collection_id: int | None = None,
) -> None:
    blob = sqlite_vec.serialize_float32(vec) if vec else None
    conn.execute(
        "INSERT INTO links(id, url, name, description, text_content, created_at, embedded, "
        "embedding, collection_id) VALUES(?, ?, ?, ?, ?, '2026-10-03T08:00:00.000Z', 1, ?, ?)",
        (link_id, url, name, description, text, blob, collection_id),
    )
    if blob:
        conn.execute("INSERT INTO vec_links(rowid, embedding) VALUES(?, ?)", (link_id, blob))


class _FakeEmbedder:
    def __init__(self, vec: list[float] | None) -> None:
        self.vec = vec
        self.queries: list[str] = []

    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        if self.vec is None:
            raise RuntimeError("embedding endpoint is down")
        return self.vec


def _texts(conn: sqlite3.Connection) -> dict[int, tuple[str, str]]:
    sql = "SELECT id, url, name, description, text_content FROM links"
    return own_texts(conn.execute(sql).fetchall())


def test_word_ranking_prefers_rare_words_and_title_hits(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_link(conn, 1, "https://ex.com/1", "Drone regiment founded", "The army " + BODY)
        _add_link(conn, 2, "https://ex.com/2", "Budget talks", "The army buys a drone. " + BODY)
        _add_link(conn, 3, "https://ex.com/3", "Weather", "The army of clouds. " + BODY)
        _add_link(conn, 4, "https://ex.com/4", "Cooking", "The soup. " + BODY)
        texts = _texts(conn)

    ranked = [link_id for link_id, _ in word_ranking(texts, "the army drone")]
    # "the" is in every link and counts for nothing; link 3 has only "army",
    # under half of what the query's words weigh, so it is no hit
    assert ranked == [1, 2]
    assert word_ranking(texts, "xqzvkk") == []


def test_word_ranking_matches_inside_compounds_but_short_words_whole(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_link(conn, 1, "https://ex.com/1", "Heer", "Das erste Drohnenregiment. " + BODY)
        _add_link(conn, 2, "https://ex.com/2", "Politik", "Die Kirche und die KI. " + BODY)
        _add_link(conn, 3, "https://ex.com/3", "Musik", "Ein Kirchenkonzert. " + BODY)
        texts = _texts(conn)

    assert [i for i, _ in word_ranking(texts, "Drohnen")] == [1]  # inside a compound
    assert [i for i, _ in word_ranking(texts, "KI")] == [2]  # not the "ki" in "Kirche"
    assert [i for i, _ in word_ranking(texts, "WÄRME")] == []


def test_word_ranking_gives_an_excerpt_around_the_hit(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_link(conn, 1, "https://ex.com/1", "Heer", BODY + "Das Drohnenregiment kommt. " + BODY)
        texts = _texts(conn)

    [(link_id, excerpt)] = word_ranking(texts, "drohnenregiment")
    assert link_id == 1
    assert "Drohnenregiment" in excerpt and len(excerpt) < 260


def test_merge_ranked_puts_links_of_both_lists_first():
    assert merge_ranked([[1, 2, 3], [3, 4]]) == [3, 1, 2, 4]  # a tie keeps its order
    assert merge_ranked([[], [5]]) == [5]


async def test_find_links_merges_meaning_and_words(tmp_path):
    settings = _settings(tmp_path, llm_embed_query_prefix="Query: ")
    init_db(settings)
    with connection(settings) as conn:
        _add_link(
            conn,
            1,
            "https://www.ex.com/drones",
            "Army founds a drone unit",
            "Regiment. " + BODY,
            [1.0, 0, 0, 0],
            collection_id=17,
        )
        _add_link(conn, 2, "https://ex.com/soup", "Soup", "Carrots. " + BODY, [0, 1.0, 0, 0])
        # no vector (no text of its own), found by its word only
        _add_link(conn, 3, "https://ex.com/x", "Regiment history", "", None)

    llm = _FakeEmbedder([0.9, 0.1, 0, 0])
    found = await find_links(settings, llm, "  regiment ")

    assert llm.queries == ["regiment"]  # the prefix is the client's business
    assert found["semantic"] is True
    ids = [r["linkwarden_id"] for r in found["results"]]
    assert ids[0] == 1 and set(ids) == {1, 2, 3}
    first = found["results"][0]
    assert first["title"] == "Army founds a drone unit"
    assert first["host"] == "ex.com"
    assert first["saved_at"] == "2026-10-03"
    assert first["collection"] == "Saved"
    assert first["linkwarden_url"] == "https://lw.example/links/1"
    assert "Regiment" in first["excerpt"]


async def test_find_links_without_embeddings_returns_word_hits(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_link(conn, 1, "https://ex.com/a", "Regiment", BODY, [1.0, 0, 0, 0])
        _add_link(conn, 2, "https://ex.com/b", "Soup", BODY, [0, 1.0, 0, 0])

    found = await find_links(settings, _FakeEmbedder(None), "regiment")
    assert found["semantic"] is False
    assert [r["linkwarden_id"] for r in found["results"]] == [1]

    assert (await find_links(settings, _FakeEmbedder(None), "  "))["results"] == []


async def test_find_links_titles_urls_and_duplicates(tmp_path):
    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        # a consent wall: three links share the site's name and text
        for link_id, slug in ((1, "ki-chips-werden-knapp"), (2, "bahn-streik"), (3, "x")):
            _add_link(conn, link_id, f"https://golem.example/news/{slug}.html", "Golem", "Wall")
        conn.execute(
            "INSERT INTO saves(url, url_key, title, linkwarden_id) "
            "VALUES('https://golem.example/news/bahn-streik.html', "
            "'golem.example/news/bahn-streik.html', 'Bahn: Streik ab Montag', 2)"
        )
        # the same story twice, and a link no browser should open
        _add_link(conn, 4, "https://ex.com/chips?utm_source=x", "Chips &amp; more", "chips")
        _add_link(conn, 5, "https://www.ex.com/chips", "Chips &amp; more", "chips")
        _add_link(conn, 6, "javascript:alert(1)", "chips hostile", "chips")

    found = await find_links(settings, _FakeEmbedder(None), "chips")
    by_id = {r["linkwarden_id"]: r for r in found["results"]}
    assert by_id[1]["title"] == "ki chips werden knapp"  # the URL's words, not "Golem"
    assert by_id[1]["excerpt"] == ""  # the wall's text is not an excerpt
    assert (4 in by_id) != (5 in by_id)  # one story, one result
    assert by_id.get(4, by_id.get(5))["title"] == "Chips & more"
    assert by_id[6]["url"] == ""

    [streik] = (await find_links(settings, _FakeEmbedder(None), "streik"))["results"]
    assert streik["title"] == "Bahn: Streik ab Montag"  # the save's own title


def test_find_route_and_search_box(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from discover_app import app as app_mod

    settings = _settings(tmp_path)
    init_db(settings)
    with connection(settings) as conn:
        _add_link(conn, 1, "https://ex.com/a", "Regiment", BODY, [1.0, 0, 0, 0])
    monkeypatch.setattr(app_mod, "get_settings", lambda: settings)
    monkeypatch.setattr("discover_app.db.get_settings", lambda: settings)

    async def embed_query(self, text):
        return [1.0, 0, 0, 0]

    monkeypatch.setattr(LLMClient, "embed_query", embed_query)
    client = TestClient(app_mod.create_app())

    found = client.get("/find", params={"q": "regiment"})
    assert found.status_code == 200
    assert found.json()["results"][0]["linkwarden_id"] == 1
    assert client.get("/find").json()["results"] == []
    assert client.get("/find", params={"q": "x" * 301}).status_code == 422
    assert 'id="find-q"' in client.get("/ui").text

    # without Linkwarden there is no mirror to search
    local = _settings(tmp_path, linkwarden_token="")
    monkeypatch.setattr(app_mod, "get_settings", lambda: local)
    assert 'id="find-q"' not in client.get("/ui").text


async def test_embed_query_sends_the_prefix_and_the_query_input_type(tmp_path):
    sent: list[dict] = []

    class _Embeddings:
        async def create(self, **kwargs):
            sent.append(kwargs)

            class _Item:
                embedding = [1.0, 0, 0, 0]

            class _Resp:
                data = [_Item()]

            return _Resp()

    class _Client:
        embeddings = _Embeddings()

    # a literal "\n" from an .env file is a line break
    settings = _settings(
        tmp_path, llm_embed_input_type="", llm_embed_query_prefix="Instruct: find\\nQuery: "
    )
    llm = LLMClient(settings)
    llm._embed_client = _Client()
    assert await llm.embed_query("drones") == [1.0, 0, 0, 0]
    assert sent[-1]["input"] == ["Instruct: find\nQuery: drones"]
    assert "extra_body" not in sent[-1]

    nvidia = LLMClient(_settings(tmp_path, llm_embed_input_type="passage"))
    nvidia._embed_client = _Client()
    await nvidia.embed_query("drones")
    assert sent[-1]["input"] == ["drones"]
    assert sent[-1]["extra_body"]["input_type"] == "query"
    await nvidia.embed(["a stored page"])
    assert sent[-1]["extra_body"]["input_type"] == "passage"


def test_embedding_endpoint_gets_its_own_key(tmp_path):
    # the chat key stays with the chat endpoint when the embedder has its own
    own = LLMClient(_settings(tmp_path, llm_token="chat-key", llm_embed_token="embed-key"))  # noqa: S106
    assert (own._chat_client.api_key, own._embed_client.api_key) == ("chat-key", "embed-key")
    shared = LLMClient(_settings(tmp_path, llm_token="chat-key"))  # noqa: S106
    assert shared._embed_client.api_key == "chat-key"
