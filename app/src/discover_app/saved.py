"""A saved story keeps its reader.

The reader (``/read/{id}``) shows a feed candidate. The prune keeps the
candidates of saved stories (``pipeline.candidates.prune_candidates``); this
module gives a candidate to a saved story that has none: a save whose
candidate was pruned before the prune kept them, and a link saved by hand in
Linkwarden, which never was in the feed.

The story's page is fetched once, the way the reader does it, and its text
is kept in ``articles``, so later opens need no fetch and highlights have a
text that stays. When the page shows no article any more, the readable copy
Linkwarden made when the link was saved stands in. The translation is made
after the answer and is there on the next open.

A story made here has ``source`` "" and counts as embedded, so no cycle
gives it a ranking vector: it is never suggested.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging

import httpx

from .article import Unreachable, get_page, holds_article
from .chat import _in_background, _link_id
from .clients.linkwarden import LinkwardenClient
from .clients.llm import LLMClient
from .config import Settings
from .db import connection
from .find import own_texts
from .pipeline.articles import body_lang, page_blocks, stored_translations, translate_all
from .reader import extract_blocks
from .urls import norm_url

log = logging.getLogger(__name__)

_READABLE = 3  # Linkwarden's archive format of the readable copy


async def open_save(settings: Settings, save_id: int) -> str | None:
    """Where a row of the Saved list opens: the reader page of its candidate,
    made when it has none; the story's own address when there is nothing the
    reader could show. None when there is no such save or it is no web page."""
    with connection(settings) as conn:
        row = conn.execute(
            "SELECT url, title, image_url, embedding FROM saves WHERE id = ?", (save_id,)
        ).fetchone()
    if row is None or not row["url"].startswith(("http://", "https://")):
        return None
    return await _open(settings, row["url"], row["title"], row["image_url"], row["embedding"])


async def open_link(settings: Settings, link_id: int) -> str | None:
    """``open_save`` for a mirrored Linkwarden link (a search hit)."""
    with connection(settings) as conn:
        row = conn.execute("SELECT url, embedding FROM links WHERE id = ?", (link_id,)).fetchone()
        if row is None or not row["url"].startswith(("http://", "https://")):
            return None
        title = None
        if _candidate_id(conn, row["url"]) is None:
            # the title the search shows: a name several links share is a
            # site's wall, not this story's title
            links = conn.execute(
                "SELECT id, url, name, description, text_content FROM links"
            ).fetchall()
            titles = dict(conn.execute("SELECT url_key, title FROM saves WHERE title <> ''"))
            title = own_texts(links, titles)[link_id][0]
    return await _open(settings, row["url"], title, None, row["embedding"])


def _candidate_id(conn, url: str) -> int | None:
    """The candidate with this address, tracking parameters aside. Of
    several (a feed gave the address with other parameters) the one whose
    text is kept, as the highlights are on it, then the newest."""
    row = conn.execute("SELECT id FROM candidates WHERE url = ?", (url,)).fetchone()
    if row is not None:
        return row[0]
    key = norm_url(url)
    for candidate_id, other in conn.execute(
        "SELECT c.id, c.url FROM candidates c ORDER BY EXISTS("
        "  SELECT 1 FROM articles a WHERE a.candidate_id = c.id AND a.body IS NOT NULL) DESC, "
        "c.id DESC"
    ):
        if norm_url(other) == key:
            return candidate_id
    return None


async def _open(
    settings: Settings, url: str, title: str | None, image_url: str | None, embedding
) -> str:
    with connection(settings) as conn:
        candidate_id = _candidate_id(conn, url)
        if candidate_id is None:
            conn.execute(
                "INSERT OR IGNORE INTO candidates(source, url, title, image_url, embedded, "
                "embedding, enriched) VALUES('', ?, ?, ?, 1, ?, 1)",
                (url, title, image_url, embedding),
            )
            candidate_id = _candidate_id(conn, url)
        story = conn.execute(
            "SELECT url, title, image_url FROM candidates WHERE id = ?", (candidate_id,)
        ).fetchone()
        prepared = conn.execute(
            "SELECT 1 FROM articles WHERE candidate_id = ?", (candidate_id,)
        ).fetchone()
    if prepared is None and not await _keep_text(settings, candidate_id, story):
        # the reader would only load the page once more to find the same
        return story["url"]
    return f"/read/{candidate_id}"


async def _keep_text(settings: Settings, candidate_id: int, story) -> bool:
    """Fetch the story's text and keep it. False when the reader has nothing
    to show: no text, and no page with a video to play. Nothing is kept then,
    so the next open tries again."""
    url, title = story["url"], html.unescape(story["title"] or "")
    llm = LLMClient(settings) if settings.llm_chat_model else None
    try:
        try:
            page = await get_page(settings, url, title, llm)
        except Unreachable:
            page = None
        blocks = await page_blocks(settings, page, url, title, story["image_url"])
        live = bool(blocks)
        if not blocks and (page is None or page.paywall):
            # no article on the page itself (a video is left to play from it)
            blocks = await _stored_copy(settings, url, title, story["image_url"], llm)
    finally:
        if llm is not None:
            await llm.aclose()
    if not blocks:
        return page is not None
    body = "\n".join(blocks)
    lang = body_lang(body)
    with connection(settings) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO articles(candidate_id, lang, body) VALUES(?, ?, ?)",
            (candidate_id, lang, body),
        )
        if live:  # the reader marks a paywall's teaser as one
            conn.execute(
                "INSERT OR IGNORE INTO page_checks(candidate_id, readable, paywall) "
                "VALUES(?, 1, ?)",
                (candidate_id, int(page.paywall)),
            )
    if lang and settings.translate_enabled:
        _in_background(_translate(settings, candidate_id, title, blocks, lang))
    return True


async def _stored_copy(
    settings: Settings, url: str, title: str, image_url: str | None, llm: LLMClient | None
) -> list[str] | None:
    """The readable copy Linkwarden keeps of the story's link, as reader
    blocks. None when the story has no link, the link has no copy, or the
    copy is no article (Linkwarden also keeps a consent or bot wall)."""
    link_id = _link_id(settings, url) if settings.linkwarden_enabled else None
    if link_id is None:
        return None
    linkwarden = LinkwardenClient(settings)
    try:
        copy = json.loads(await linkwarden.download_archive(link_id, _READABLE))
    except (httpx.HTTPError, ValueError) as exc:
        # no id and no address: what is opened in the reader is not logged
        log.info("saved: Linkwarden has no readable copy (%s)", type(exc).__name__)
        return None
    finally:
        await linkwarden.aclose()
    content = copy.get("content") if isinstance(copy, dict) else None
    if not content or not isinstance(content, str):
        return None
    # the copy is a fragment; the extractor wants a page
    page = f"<html><body><article>{content}</article></body></html>"
    if not await holds_article(page.encode(), url, title, llm):
        return None
    return await asyncio.to_thread(extract_blocks, page, url, title, image_url)


async def _translate(
    settings: Settings, candidate_id: int, title: str, blocks: list[str], lang: str
) -> None:
    """Add the translation into the other of German / English to the kept
    text, or both for a third language. A failed one is left out."""
    llm = LLMClient(settings)  # its own client: never queued behind the cycle
    try:
        found, _, failed = await translate_all(llm, title, blocks, lang)
    finally:
        await llm.aclose()
    for exc in failed:  # a bad reply or LLM error
        log.warning("saved: a translation failed (%s)", type(exc).__name__)
    if not found:
        return
    with connection(settings) as conn:
        conn.execute(
            "UPDATE articles SET title_tr = ?, body_tr = ?, title_de = ?, body_de = ? "
            "WHERE candidate_id = ? AND body_tr IS NULL AND body_de IS NULL",
            (*stored_translations(lang, found), candidate_id),
        )
