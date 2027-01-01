"""Find a saved story again: "I have read about this somewhere".

The search runs over the mirror of the Linkwarden links (``links``), two
ways at once, and joins the two rankings by reciprocal rank:

- by meaning: the query is embedded and compared with the links' vectors
  (``vec_links``). A vector covers only the head of a long text
  (``EMBED_MAX_CHARS``).
- by word: the query's words are looked up in each link's title,
  description and full text. Rare words weigh more, a hit in the title
  weighs more. Nothing is indexed: the mirror is small enough to scan.

Linkwarden's own search is not asked: it returns its hits newest first, so
its order says nothing about which link fits best.
"""

from __future__ import annotations

import html
import logging
import math
import re
import sqlite3
from typing import Protocol
from urllib.parse import urlsplit

import sqlite_vec

from .config import Settings
from .db import connection
from .pipeline.embedding import _MIN_ARTICLE_CHARS, _URL_NOISE, _norm, shared_texts
from .pipeline.feedback import known_archive_collection, known_explore_collection
from .urls import norm_url

log = logging.getLogger(__name__)

RESULTS = 20  # results returned, and how many each of the two rankings may add
QUERY_MAX_CHARS = 300
_RRF_K = 60  # the usual constant of reciprocal rank fusion
# A link is a word hit when the query words it holds make up at least this
# share of the weight of all the query's words: common words alone ("the",
# "with") never make a hit, and no list of stop words is needed.
_MIN_WEIGHT_SHARE = 0.5
_TF_SATURATION = 1.2  # BM25's k1: a word's tenth mention adds little
_SUBSTRING_MIN = 4  # shorter words match whole words only ("KI" is not in "Kirche")
_EXCERPT_CHARS = 200


class Embedder(Protocol):
    async def embed_query(self, text: str) -> list[float]: ...


def _query_words(query: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"[^\W_]{2,}", query.lower())))


def _whole_word(word: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![^\W_]){re.escape(word)}(?![^\W_])")


def _count(word: str, text: str) -> int:
    """How often ``word`` is in ``text`` (both lowercase). A long word also
    counts inside a longer one, which finds German compounds."""
    if len(word) >= _SUBSTRING_MIN:
        return text.count(word)
    return len(_whole_word(word).findall(text))


def _position(word: str, text: str) -> int:
    """Where ``_count`` finds ``word`` in ``text`` first."""
    if len(word) >= _SUBSTRING_MIN:
        return text.find(word)
    return _whole_word(word).search(text).start()


def slug_title(url: str) -> str:
    """A title out of the URL's last path segment: its words, without numbers
    and file extensions."""
    segments = [part for part in urlsplit(url).path.split("/") if part]
    words = re.split(r"[^A-Za-zÀ-ÿ]+", segments[-1]) if segments else []
    return " ".join(w for w in words if w and w.lower() not in _URL_NOISE)


def _excerpt(text: str, at: int) -> str:
    """About ``_EXCERPT_CHARS`` characters of ``text`` around position ``at``,
    cut at word boundaries."""
    start = max(0, at - _EXCERPT_CHARS // 3)
    if start > 0:
        start = text.find(" ", start, at) + 1 or start
    end = min(len(text), start + _EXCERPT_CHARS)
    last_space = text.rfind(" ", start, end)
    if end < len(text) and last_space > start:
        end = last_space
    return ("… " if start > 0 else "") + text[start:end].strip() + (" …" if end < len(text) else "")


def own_texts(
    rows: list[sqlite3.Row], save_titles: dict[str, str] | None = None
) -> dict[int, tuple[str, str]]:
    """Per link id, the title to show and the text of its own to search.

    A name, description or text that several links share word for word is a
    site's wall and is left out. The title is the save's own from
    ``save_titles`` (by ``norm_url``) when there is one, else the link's
    name, else the words of the URL."""
    save_titles = save_titles or {}
    shared = set(shared_texts(rows))
    texts: dict[int, tuple[str, str]] = {}
    for row in rows:
        url = row["url"] or ""
        own = (_norm(row[column]) for column in ("name", "description", "text_content"))
        name, description, body = ("" if value in shared else value for value in own)
        title = html.unescape(save_titles.get(norm_url(url)) or name) or slug_title(url) or url
        texts[row["id"]] = (title, " ".join(part for part in (description, body) if part))
    return texts


def word_ranking(texts: dict[int, tuple[str, str]], query: str) -> list[tuple[int, str]]:
    """The links of ``texts`` (see ``own_texts``) that hold the query's words,
    best first, each with an excerpt around its rarest hit ("" when the hit
    is in the title only)."""
    words = _query_words(query)
    if not words or not texts:
        return []
    lowered = {link_id: (title.lower(), body.lower()) for link_id, (title, body) in texts.items()}
    counts = {
        link_id: [(_count(word, title), _count(word, body)) for word in words]
        for link_id, (title, body) in lowered.items()
    }
    total = len(texts)
    weights = []
    for index in range(len(words)):
        holders = sum(1 for found in counts.values() if any(found[index]))
        weights.append(math.log((total - holders + 0.5) / (holders + 0.5) + 1.0))
    needed = _MIN_WEIGHT_SHARE * sum(weights)

    scored: list[tuple[float, int, str]] = []
    for link_id, found in counts.items():
        held = sum(weight for weight, hit in zip(weights, found, strict=True) if any(hit))
        if held <= 0 or held < needed:
            continue
        score = sum(
            weight * (in_body / (in_body + _TF_SATURATION) + (1.0 if in_title else 0.0))
            for weight, (in_title, in_body) in zip(weights, found, strict=True)
        )
        excerpt = ""
        body_hits = [i for i, (_, in_body) in enumerate(found) if in_body]
        if body_hits:
            rarest = max(body_hits, key=lambda i: weights[i])
            at = _position(words[rarest], lowered[link_id][1])
            excerpt = _excerpt(texts[link_id][1], at)
        scored.append((score, link_id, excerpt))
    scored.sort(key=lambda item: -item[0])
    return [(link_id, excerpt) for _, link_id, excerpt in scored]


def merge_ranked(rankings: list[list[int]]) -> list[int]:
    """Join rankings by reciprocal rank: an id high in several lists comes
    first. A tie keeps the order of first appearance."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (_RRF_K + rank)
    return sorted(scores, key=lambda item: -scores[item])


async def find_links(settings: Settings, llm: Embedder, query: str) -> dict:
    """The saved links that fit ``query``, best first: ``{"query", "semantic",
    "results"}``. ``semantic`` is False when the query could not be embedded;
    the results are then the word hits alone."""
    query = " ".join(query.split())[:QUERY_MAX_CHARS]
    if not query:
        return {"query": "", "semantic": True, "results": []}
    try:
        vector = await llm.embed_query(query)
    except Exception as exc:  # noqa: BLE001 - the endpoint is down: words still work
        log.warning("find: the query was not embedded (%s), word hits only", type(exc).__name__)
        vector = None

    with connection(settings) as conn:
        rows = conn.execute(
            "SELECT id, url, name, description, text_content, created_at, collection_id FROM links"
        ).fetchall()
        save_titles = {
            row["url_key"]: row["title"]
            for row in conn.execute("SELECT url_key, title FROM saves WHERE title <> ''")
        }
        nearest = []
        if vector is not None:
            nearest = [
                int(row[0])
                for row in conn.execute(
                    "SELECT rowid FROM vec_links WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
                    (sqlite_vec.serialize_float32(vector), RESULTS),
                )
            ]
        collections = {
            collection_id: label
            for collection_id, label in (
                (settings.linkwarden_collection_id, "Saved"),
                (known_explore_collection(conn, settings), "Exploring"),
                (known_archive_collection(conn, settings), "Archive"),
            )
            if collection_id is not None
        }

    texts = own_texts(rows, save_titles)
    by_word = word_ranking(texts, query)[:RESULTS]
    excerpts = dict(by_word)
    by_id = {row["id"]: row for row in rows}
    results: list[dict] = []
    seen: set[str] = set()
    for link_id in merge_ranked([nearest, [link_id for link_id, _ in by_word]]):
        row = by_id.get(link_id)
        if row is None:  # a vector whose link is gone from the mirror
            continue
        url = row["url"] or ""
        key = norm_url(url)
        if key in seen:  # the same story, saved twice
            continue
        seen.add(key)
        title, body = texts[link_id]
        excerpt = excerpts.get(link_id, "")
        if not excerpt and len(body) >= _MIN_ARTICLE_CHARS:
            excerpt = _excerpt(body, 0)
        results.append(
            {
                "linkwarden_id": link_id,
                "title": title,
                # only a web address is handed out as a link
                "url": url if url.startswith(("http://", "https://")) else "",
                "host": (urlsplit(url).hostname or "").removeprefix("www."),
                "saved_at": (row["created_at"] or "")[:10],
                "collection": collections.get(row["collection_id"]),
                "excerpt": excerpt,
                "linkwarden_url": f"{settings.linkwarden_base_url.rstrip('/')}/links/{link_id}",
            }
        )
        if len(results) == RESULTS:
            break
    return {"query": query, "semantic": vector is not None, "results": results}
