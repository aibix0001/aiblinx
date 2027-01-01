"""FastAPI application: serves the feed and runs the scheduler in its lifespan."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from openai import APIError, APIStatusError

from . import chatmodel, secondopinion
from .article import Page, Unreachable, get_page
from .auth import feed_token, password_ok, require_login, set_session
from .chat import (
    Chat,
    ChatJob,
    ChatRequest,
    SaveRequest,
    article_text,
    attach_pdf,
    find_job,
    forget_saved,
    recall,
    remember_saved,
    start_job,
    story,
    summary_memory_id,
    system_prompt,
)
from .clients.llm import LLMClient
from .clients.memory import MemoryClient
from .clients.miniflux import MinifluxClient
from .clients.rss import subscribe
from .clients.searxng import SearxngClient
from .config import Settings, get_settings
from .db import connection, get_meta, init_db
from .find import QUERY_MAX_CHARS, find_links
from .highlights import MarksRequest, load_marks, store_marks
from .html_text import card_summary, strip_html
from .icons import ICONS, MANIFEST
from .importers import import_bookmarks, import_urls, opml_feed_count, opml_feed_urls
from .models import (
    CaptureResponse,
    FeedAdd,
    FeedbackRequest,
    FeedbackResponse,
    FeedInfo,
    FeedItem,
    FeedResponse,
    HealthResponse,
    ImportRequest,
    ImportResponse,
    LoginRequest,
    RatingResponse,
    RunCycleResponse,
    SetupStatus,
    Topic,
    TopicUpdate,
)
from .pipeline import originals
from .pipeline.cycle import run_cycle
from .pipeline.feedback import (
    archive_candidate,
    capture_candidate,
    explore_candidate,
    facet_query,
    kept_section,
    mirror_facet_tags,
    promote_candidate,
    record_feedback,
    record_open,
    record_rating,
    served_section,
    unsave_candidate,
)
from .pipeline.feeds import add_feed, list_feeds, remove_feed
from .pipeline.migrate_holds import migrate_holds
from .pipeline.miniflux_key import ensure_miniflux_token, miniflux_configured
from .pipeline.output import current_items, render_atom, render_markdown
from .reader import (
    extract_article,
    find_video,
    hide_reads_from_access_log,
    video_body,
)
from .saved import open_link, open_save
from .scheduler import build_scheduler
from .setup_ui import render_login, render_setup
from .signals import MAX_IDS as MAX_SIGNAL_IDS
from .signals import link_signals
from .topics import list_topics, set_topic
from .ui import render_page, render_reader
from .urls import norm_url

log = logging.getLogger("discover_app")

# The Saved panel shows the newest saves; older ones stay in the database.
_SAVED_LIST_MAX = 200


async def _page(settings: Settings, item: dict) -> Page | None:
    """The story's page for the reader view, None when it can't be shown."""
    llm = LLMClient(settings) if settings.llm_chat_model else None
    try:
        return await get_page(settings, item["url"], item["title"], llm)
    except Unreachable:
        return None
    finally:
        if llm is not None:
            await llm.aclose()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    init_db(settings)
    try:
        await migrate_holds(settings)
    except Exception:
        # the migration must never keep the app from starting
        log.exception("migrate_holds failed; held stories wait for the next start")
    hide_reads_from_access_log()
    scheduler = build_scheduler(settings)
    scheduler.start()
    app.state.scheduler = scheduler
    log.info("discover-app started (db=%s)", settings.db_path)
    try:
        yield
    finally:
        scheduler.shutdown(wait=False)


def create_app() -> FastAPI:
    # basicConfig here (not at import time) so plain library imports don't
    # mutate global logging; it is a no-op when uvicorn already configured it.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    app = FastAPI(title="aiblinx discover-app", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz", response_model=HealthResponse)
    def healthz() -> HealthResponse:
        with connection() as conn:
            counts = {
                table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608
                for table in ("links", "candidates", "feed_items")
            }
            saved = conn.execute("SELECT COUNT(*) FROM feedback WHERE axis = 'saved'").fetchone()[0]
            ratings = conn.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]
            opens = conn.execute("SELECT COUNT(*) FROM opens").fetchone()[0]
        return HealthResponse(
            status="ok", saved_events=saved, ratings_count=ratings, opens_count=opens, **counts
        )

    @app.get("/feed", response_model=FeedResponse)
    def feed(
        mood: str | None = None,
        interest: str | None = None,
        days: Annotated[int, Query(ge=1)] = 7,
    ) -> FeedResponse:
        """Current curated feed — or, with a facet param, the benchmark query:
        items whose latest mood/interest feedback matches, within `days`
        (answered from local SQLite per the invariant)."""
        if mood is not None and interest is not None:
            raise HTTPException(status_code=422, detail="use one facet per query")
        if mood is not None or interest is not None:
            axis, value = ("mood", mood) if mood is not None else ("interest", interest)
            try:
                found = facet_query(get_settings(), axis, value or "", days)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            items = [
                FeedItem(
                    rank=idx,
                    section="facet",
                    candidate_id=entry["candidate_id"],
                    source=entry["source"],
                    url=entry["url"],
                    title=entry["title"],
                    score=0.0,
                    reason=f"{axis}:{value} @ {entry['created_at']}",
                )
                for idx, entry in enumerate(found)
            ]
            return FeedResponse(count=len(items), items=items)
        with connection() as conn:
            rows = conn.execute(
                "SELECT f.rank, f.section, f.candidate_id, f.score, f.reason, "
                "f.cycle_ts, c.source, c.url, c.title, c.snippet, c.published_at, "
                "c.image_url, c.description "
                "FROM feed_items f JOIN candidates c ON c.id = f.candidate_id "
                "WHERE f.cycle_ts = (SELECT value FROM meta WHERE key = 'last_cycle_ts') "
                "ORDER BY CASE f.section WHEN 'curated' THEN 0 ELSE 1 END, f.rank"
            ).fetchall()
        items: list[FeedItem] = []
        for row in rows:
            url = row["url"] or ""
            domain = url.split("//")[-1].split("/")[0].replace("www.", "")
            items.append(
                FeedItem(
                    rank=row["rank"],
                    section=row["section"],
                    candidate_id=row["candidate_id"],
                    source=row["source"],
                    url=url,
                    title=row["title"] or row["url"],
                    snippet=strip_html(row["snippet"]),
                    score=row["score"],
                    reason=row["reason"] or "",
                    published_at=row["published_at"],
                    discovered_at=row["cycle_ts"],
                    favicon=(f"https://www.google.com/s2/favicons?domain={domain}&sz=128"),
                    image_url=row["image_url"],
                    summary=card_summary(row["snippet"], row["description"]),
                )
            )
        return FeedResponse(count=len(items), items=items)

    @app.get("/ui", response_class=HTMLResponse)
    def ui_page() -> HTMLResponse:
        """Server-rendered mobile-first feed: title-image cards with save and
        up/down, restored from the feedback log, plus the topic picker."""
        with connection() as conn:
            curated = [dict(row) for row in current_items(conn)]
            broad = [dict(row) for row in current_items(conn, section="broad")]
            # each button lights for its own collection only
            filed = dict(conn.execute("SELECT url_key, section FROM saves"))
            promoted = {
                row[0]
                for row in conn.execute("SELECT url_key FROM saves WHERE section = 'curated'")
            }
            explored = {
                row[0] for row in conn.execute("SELECT url_key FROM saves WHERE section = 'broad'")
            }
            archived = {
                row[0]
                for row in conn.execute("SELECT url_key FROM saves WHERE section = 'archive'")
            }
            interest = {
                row["url"]: row["value"]
                for row in conn.execute(
                    "SELECT url, value FROM feedback WHERE id IN ("
                    "  SELECT MAX(id) FROM feedback WHERE axis = 'interest' GROUP BY url)"
                )
            }
            saves = [
                dict(row)
                for row in conn.execute(
                    "SELECT id, url, title FROM saves ORDER BY id DESC LIMIT ?",
                    (_SAVED_LIST_MAX,),
                )
            ]
            has_profile = conn.execute("SELECT COUNT(*) FROM profile").fetchone()[0] > 0
            cycle = get_meta(conn, "last_cycle_ts") or ""
            settings = get_settings()
        for item in curated + broad:
            key = norm_url(item["url"] or "")
            item["saved"] = filed.get(key) == ("broad" if item in broad else "curated")
            item["interest"] = interest.get(key)
            item["promoted"] = key in promoted
            item["explored"] = key in explored
            item["archived"] = key in archived
        page = render_page(
            curated,
            list_topics(settings),
            broad=broad,
            new_tab=settings.link_target == "new",
            saves=saves,
            linkwarden=settings.linkwarden_enabled,
            has_profile=has_profile,
            cycle=cycle,
        )
        # always fresh: a home-screen app would otherwise keep yesterday's feed
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    @app.get("/feed/version", include_in_schema=False)
    def feed_version() -> JSONResponse:
        """The current cycle, for an open feed page to tell whether it is stale."""
        with connection() as conn:
            cycle = get_meta(conn, "last_cycle_ts") or ""
        return JSONResponse({"cycle": cycle}, headers={"Cache-Control": "no-store"})

    app.middleware("http")(require_login)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/ui")

    @app.get("/login", response_class=HTMLResponse, include_in_schema=False)
    def login_page() -> str:
        return render_login()

    @app.post("/login")
    async def login(body: LoginRequest) -> JSONResponse:
        """Exchange the optional APP_PASSWORD for a long-lived session cookie."""
        settings = get_settings()
        if not settings.app_password:
            return JSONResponse({"status": "open"})
        if not password_ok(settings, body.password):
            await asyncio.sleep(1.0)  # slows guessing without any lockout state
            raise HTTPException(status_code=401, detail="wrong password")
        response = JSONResponse({"status": "ok"})
        set_session(response, settings)
        return response

    @app.get("/manifest.webmanifest", include_in_schema=False)
    def manifest() -> JSONResponse:
        return JSONResponse(MANIFEST, media_type="application/manifest+json")

    @app.get("/icons/{name}", include_in_schema=False)
    def icon(name: str) -> Response:
        data = ICONS.get(name)
        if data is None:
            raise HTTPException(status_code=404, detail="no such icon")
        return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=604800"})

    @app.get("/setup", response_class=HTMLResponse)
    def setup_page() -> str:
        """First-run and import page: what the feed learns from, topics,
        connections, and building the first feed."""
        settings = get_settings()
        with connection() as conn:
            counts = {
                "bookmarks": conn.execute("SELECT COUNT(*) FROM links").fetchone()[0],
                "imports": conn.execute("SELECT COUNT(*) FROM imports").fetchone()[0],
                "saves": conn.execute("SELECT COUNT(*) FROM saves").fetchone()[0],
                "upvotes": conn.execute(
                    "SELECT COUNT(*) FROM feedback WHERE value = 'up' AND id IN ("
                    "  SELECT MAX(id) FROM feedback WHERE axis = 'interest' GROUP BY url)"
                ).fetchone()[0],
            }
            has_feed = get_meta(conn, "last_cycle_ts") is not None
        token = feed_token(settings)
        atom_url = settings.public_base_url.rstrip("/") + "/feed.atom"
        return render_setup(
            topics=list_topics(settings),
            counts=counts,
            linkwarden=settings.linkwarden_enabled,
            miniflux=miniflux_configured(settings),
            chat_model=settings.llm_chat_model if settings.rerank_enabled else "",
            default_model=settings.llm_chat_model,
            embed_model=settings.llm_embed_model,
            password_on=bool(settings.app_password),
            atom_url=f"{atom_url}?token={token}" if token else atom_url,
            has_feed=has_feed,
            second=_second_settings(settings),
            reader_chat=chatmodel.load(settings) if settings.chat_enabled else None,
        )

    @app.post("/setup/import", response_model=ImportResponse)
    async def setup_import(body: ImportRequest) -> ImportResponse:
        settings = get_settings()
        if body.kind == "opml":
            feeds = opml_feed_count(body.content)
            if not feeds:
                raise HTTPException(status_code=422, detail="No feeds found in that file.")
            if not miniflux_configured(settings):
                # no Miniflux: the built-in reader takes the subscriptions
                added = sum(subscribe(settings, url) for url in opml_feed_urls(body.content))
                return ImportResponse(
                    added=added,
                    skipped=feeds - added,
                    message=f"Subscribed to {added} feeds"
                    + (f" ({feeds - added} already there)." if feeds - added else "."),
                )
            settings = await ensure_miniflux_token(settings)
            miniflux = MinifluxClient(settings)
            try:
                await miniflux.import_opml(body.content)
            except httpx.HTTPError as exc:
                raise HTTPException(
                    status_code=502, detail=f"Miniflux rejected the file: {exc}"
                ) from exc
            finally:
                await miniflux.aclose()
            return ImportResponse(
                added=feeds, skipped=0, message=f"Subscribed to {feeds} feeds in Miniflux."
            )
        if body.kind == "bookmarks":
            added, skipped = import_bookmarks(settings, body.content)
            what = "bookmarks"
        else:
            added, skipped = await import_urls(settings, body.content)
            what = "links"
        if added + skipped == 0:
            raise HTTPException(
                status_code=422,
                detail="No links found. Is it a browser bookmarks export (an HTML file)?"
                if body.kind == "bookmarks"
                else "No links found in that text.",
            )
        note = f" ({skipped} already known)" if skipped else ""
        return ImportResponse(
            added=added,
            skipped=skipped,
            message=f"Added {added} {what}{note}. They shape your feed from the next update.",
        )

    @app.post("/setup/second-opinion/models", include_in_schema=False)
    async def second_opinion_models(body: secondopinion.ModelsRequest) -> dict:
        """The models a second-opinion endpoint offers, for the setup page's
        picker. An empty token means the stored one, for its own address
        only."""
        token = body.token or secondopinion.stored_token(get_settings(), body.url)
        return await _models(body.url, token)

    async def _models(url: str, token: str) -> dict:
        try:
            return {"models": await secondopinion.list_models(url, token)}
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502, detail=f"the endpoint answered {exc.response.status_code}"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(
                status_code=502, detail=f"could not reach the endpoint ({type(exc).__name__})"
            ) from exc

    @app.put("/setup/second-opinion", status_code=204, include_in_schema=False)
    def second_opinion_save(body: secondopinion.SecondOpinion) -> Response:
        """Keep the second model's settings. An empty token keeps the stored
        one, for its own address only."""
        settings = get_settings()
        if not body.token:
            body.token = secondopinion.stored_token(settings, body.url)
        secondopinion.store(settings, body)
        return Response(status_code=204)

    @app.delete("/setup/second-opinion", status_code=204, include_in_schema=False)
    def second_opinion_clear() -> Response:
        secondopinion.clear(get_settings())
        return Response(status_code=204)

    @app.get("/setup/chat-model/models", include_in_schema=False)
    async def chat_models() -> dict:
        """The models the configured endpoint offers, for the setup page's
        picker of the reader chat's model."""
        settings = get_settings()
        return await _models(settings.llm_base_url, settings.llm_token)

    @app.put("/setup/chat-model", status_code=204, include_in_schema=False)
    async def chat_model_save(body: chatmodel.ChatModel) -> Response:
        """Use this model for the reader chat, once it has answered a test
        message; an empty one goes back to the default."""
        settings = get_settings()
        if body.model:
            llm = LLMClient(chatmodel.chat_settings(settings, body.model))
            try:
                problem = "" if await chatmodel.answers(llm) else "it sent an empty answer"
            except TimeoutError:
                problem = f"no answer within {chatmodel.TRY_TIMEOUT_S:.0f} seconds"
            except APIStatusError as exc:
                problem = f"the endpoint answered {exc.status_code}"
            except (APIError, httpx.HTTPError) as exc:
                problem = type(exc).__name__
            finally:
                await llm.aclose()
            if problem:
                raise HTTPException(status_code=502, detail=f"{body.model}: {problem}")
        chatmodel.store(settings, body.model)
        return Response(status_code=204)

    @app.post("/setup/build", status_code=202)
    async def setup_build() -> dict:
        """Build the very first feed now instead of the next morning. Only
        while no feed exists: later builds are the daily cycle's job (and
        POST /admin/run-cycle), so this open endpoint can't be used to run
        paid model calls repeatedly."""
        with connection() as conn:
            if get_meta(conn, "last_cycle_ts") is not None:
                raise HTTPException(
                    status_code=409, detail="Your feed exists already. It refreshes every morning."
                )
        task = getattr(app.state, "build_task", None)
        if task is None or task.done():
            app.state.build_task = asyncio.create_task(run_cycle())
        return {"status": "building"}

    @app.get("/setup/status", response_model=SetupStatus)
    def setup_status() -> SetupStatus:
        task = getattr(app.state, "build_task", None)
        running = task is not None and not task.done()
        with connection() as conn:
            has_feed = get_meta(conn, "last_cycle_ts") is not None
        message = (
            ""
            if running or has_feed
            else "Nothing to show yet. Import bookmarks or pick a few topics, then try again."
        )
        return SetupStatus(running=running, has_feed=has_feed, message=message)

    async def _feed_settings():
        """Settings for feed management: Miniflux (with its API key made on
        demand) when it is set up, else the built-in reader."""
        settings = get_settings()
        if miniflux_configured(settings):
            settings = await ensure_miniflux_token(settings)
        return settings

    @app.get("/feeds", response_model=list[FeedInfo])
    async def feeds_list() -> list[FeedInfo]:
        try:
            feeds = await list_feeds(await _feed_settings())
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Miniflux: {exc}") from exc
        return [FeedInfo(**f) for f in feeds]

    @app.post("/feeds", status_code=201)
    async def feeds_add(body: FeedAdd) -> dict:
        try:
            feed_url = await add_feed(await _feed_settings(), body.url)
        except LookupError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Miniflux: {exc}") from exc
        return {"url": feed_url}

    @app.delete("/feeds/{feed_id}", status_code=204)
    async def feeds_remove(feed_id: int) -> Response:
        try:
            await remove_feed(await _feed_settings(), feed_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Miniflux: {exc}") from exc
        return Response(status_code=204)

    @app.get("/topics", response_model=list[Topic])
    def topics_list() -> list[Topic]:
        return [Topic(**t) for t in list_topics(get_settings())]

    @app.post("/topics/{name}", response_model=Topic)
    def topics_set(name: str, body: TopicUpdate) -> Topic:
        """Toggle an onboarding topic; selected topics arm the anti-bubble
        section (SearXNG fetch + bandit)."""
        try:
            set_topic(get_settings(), name, body.selected)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Topic(name=name, selected=body.selected)

    @app.get("/feed.atom")
    def feed_atom() -> Response:
        return Response(content=render_atom(), media_type="application/atom+xml")

    @app.get("/digest", response_class=PlainTextResponse)
    def digest() -> str:
        return render_markdown()

    @app.post("/admin/run-cycle", response_model=RunCycleResponse)
    async def admin_run_cycle(
        x_admin_token: Annotated[str, Header()] = "",
    ) -> RunCycleResponse:
        """Trigger a full pipeline cycle on demand.

        Each call spends real LLM/embedding credit, so when ADMIN_TOKEN is
        configured the X-Admin-Token header must match. An empty ADMIN_TOKEN
        leaves the route open (local/dev use).
        """
        settings = get_settings()
        if settings.admin_token and not secrets.compare_digest(x_admin_token, settings.admin_token):
            raise HTTPException(status_code=403, detail="X-Admin-Token header required")
        result = await run_cycle()
        return RunCycleResponse(**result)

    @app.get("/api/signals", include_in_schema=False)
    def api_signals(
        linkwarden_ids: str = "",
        authorization: Annotated[str, Header()] = "",
    ) -> list[dict]:
        """Reading signals per Linkwarden link for transcribix (contract v1).
        Its own bearer token; without TRANSCRIBIX_SIGNALS_TOKEN the route is off."""
        settings = get_settings()
        expected = settings.transcribix_signals_token
        if not expected:
            raise HTTPException(status_code=404, detail="Not Found")
        # bytes, so a non-ASCII header is a 401 rather than a TypeError
        if not secrets.compare_digest(authorization.encode(), f"Bearer {expected}".encode()):
            raise HTTPException(status_code=401, detail="bearer token required")
        try:
            ids = [int(part) for part in linkwarden_ids.split(",") if part.strip()]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="linkwarden_ids: integers") from exc
        if len(ids) > MAX_SIGNAL_IDS:
            raise HTTPException(status_code=422, detail=f"at most {MAX_SIGNAL_IDS} linkwarden_ids")
        return link_signals(settings, ids)

    @app.get("/find")
    async def find(q: Annotated[str, Query(max_length=QUERY_MAX_CHARS)] = "") -> dict:
        """The saved Linkwarden links that fit ``q``, by meaning and by word,
        best first (the search box of the Saved panel)."""
        settings = get_settings()
        llm = LLMClient(settings)  # its own client: never queued behind the cycle
        try:
            return await find_links(settings, llm, q)
        finally:
            await llm.aclose()

    # Feedback endpoints share the read endpoints' exposure model (personal
    # deployment): they mutate only local feedback state / the user's own
    # Linkwarden, and the PR-2 HTML page must be able to call them without a
    # token dance. ADMIN_TOKEN stays reserved for credit-spending admin routes.

    def _to_reader(target: str | None) -> RedirectResponse:
        if target is None:
            raise HTTPException(status_code=404, detail="no such item")
        return RedirectResponse(target, status_code=302, headers={"Cache-Control": "no-store"})

    @app.get("/read/saved/{save_id}", include_in_schema=False)
    async def read_saved(save_id: int) -> RedirectResponse:
        """A row of the Saved list, opened in the reader. A save whose feed
        item is gone gets one again: its page is fetched once and the text
        kept (``saved.py``)."""
        return _to_reader(await open_save(get_settings(), save_id))

    @app.get("/read/link/{link_id}", include_in_schema=False)
    async def read_link(link_id: int) -> RedirectResponse:
        """A Linkwarden link (a hit of ``/find``), opened in the reader the
        same way, also when it was saved by hand and never was in the feed."""
        return _to_reader(await open_link(get_settings(), link_id))

    @app.get("/read/{candidate_id}", response_class=HTMLResponse, include_in_schema=False)
    async def read(
        candidate_id: int, section: Literal["curated", "broad"] | None = None
    ) -> Response:
        """Reader view of one feed item; the original page when there is no
        article text to show. The visit itself records nothing: with
        ``READER_LEARN`` the page reports a read of the text to
        ``/read/{id}/opened``. ``section`` is the tab the story was opened
        from; its buttons follow it."""
        settings = get_settings()
        with connection() as conn:
            row = conn.execute(
                "SELECT c.id, c.url, c.title, c.image_url, c.source, c.published_at, "  # noqa: S608
                "p.paywall, p.blocked, "
                f"p.readable, {originals.STANDS_IN} AS free "
                "FROM candidates c LEFT JOIN page_checks p ON p.candidate_id = c.id "
                "WHERE c.id = ?",
                (candidate_id,),
            ).fetchone()
            if row is None or not row["url"].startswith(("http://", "https://")):
                raise HTTPException(status_code=404, detail="no such item")
            key = norm_url(row["url"])
            interest = conn.execute(
                "SELECT value FROM feedback WHERE axis = 'interest' AND url = ? "
                "ORDER BY id DESC LIMIT 1",
                (key,),
            ).fetchone()
            filed = conn.execute(
                "SELECT pdf_turns, pdf_stale FROM saves WHERE url_key = ?", (key,)
            ).fetchone()
            # a link saved by hand in Linkwarden is kept as well
            kept_in = kept_section(conn, settings, key)
            links = originals.sources(conn, candidate_id)
            own = (
                "broad" if (section or served_section(conn, candidate_id)) == "broad" else "curated"
            )
            # the one button that files the story on the other side
            if own == "broad":
                promoted, explored = kept_in == "curated", None
            else:
                promoted, explored = None, kept_in == "broad"
            saved = kept_in == own
            archived = kept_in == "archive"
            prepared = conn.execute(
                "SELECT lang, body, title_tr, body_tr, title_de, body_de FROM articles "
                "WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        item = dict(row)
        # The build's verdict on the page: 1 showable, 0 not, None unknown (it
        # could not be loaded). The page is fetched now only when the build
        # found something to show, or never tried: no wait for a refetch of a
        # page it got nothing from.
        readable = item.pop("readable")
        fetch = readable == 1 or (readable is None and prepared is None)
        translation = None
        body = None
        text = True  # article text, not a video
        if prepared and prepared["body"]:
            # prepared at cycle time: no fetch from the publisher now
            body = prepared["body"]
            if prepared["body_tr"] or prepared["body_de"]:
                translation = {
                    "lang": prepared["lang"],
                    "title": prepared["title_tr"],
                    "body": prepared["body_tr"],
                    "title_de": prepared["title_de"],
                    "body_de": prepared["body_de"],
                }
        elif fetch:
            page = await _page(settings, item)
            if page and page.article:
                item["paywall"] = page.paywall
                body = await asyncio.to_thread(
                    extract_article, page.html, item["url"], item["title"], item["image_url"]
                )
            elif page:
                # no article, but a video we can play without its page
                video = await asyncio.to_thread(find_video, page.html)
                if video:
                    body = video_body(video, item["title"])
                    text = False
                    item["image_url"] = None  # the poster is the picture
        if body is None:
            return RedirectResponse(item["url"], status_code=302)
        return HTMLResponse(
            render_reader(
                item,
                body,
                saved=saved,
                interest=interest[0] if interest else None,
                linkwarden=settings.linkwarden_enabled,
                promoted=promoted,
                explored=explored,
                archived=archived,
                translation=translation,
                chat=settings.chat_enabled,
                second=_second_model(settings),
                # a read of a kept story teaches nothing: the profile counts
                # reads only where there is no save, and a link saved by hand
                # has no save event to tell it so
                learn=settings.reader_learn and text and kept_in is None,
                highlights=load_marks(settings, candidate_id) if text else None,
                pdf={
                    "turns": filed["pdf_turns"] if filed else None,
                    "stale": bool(filed and filed["pdf_stale"]),
                },
                sources=links,
            ),
            headers={"Referrer-Policy": "no-referrer", "Cache-Control": "no-store"},
        )

    def _second_settings(settings: Settings) -> dict | None:
        config = secondopinion.load(settings)
        if config is None:
            return None
        return config.model_dump(exclude={"token"}) | {"token_set": bool(config.token)}

    def _second_model(settings: Settings) -> str:
        config = secondopinion.load(settings) if settings.chat_enabled else None
        return config.model if config else ""

    def _follow(job: ChatJob, job_id: str | None = None) -> StreamingResponse:
        async def events():
            if job_id is not None:
                yield f'data: {{"type": "job", "id": "{job_id}"}}\n\n'
            async for event in job.follow():
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.put("/read/{candidate_id}/highlights", status_code=204, include_in_schema=False)
    async def read_highlights(candidate_id: int, body: MarksRequest) -> Response:
        """Keep the highlighter marks of one text of the story (the page
        sends them all after every change)."""
        settings = get_settings()
        with connection(settings) as conn:
            row = conn.execute(
                "SELECT url FROM candidates WHERE id = ?", (candidate_id,)
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="no such item")
        store_marks(settings, candidate_id, body.variant, body.marks, row["url"])
        return Response(status_code=204)

    @app.post("/read/{candidate_id}/opened", status_code=204, include_in_schema=False)
    def read_opened(
        candidate_id: int, section: Literal["curated", "broad"] | None = None
    ) -> Response:
        """The reader page's report that its text was read (20 s on screen or
        half scrolled past): a small positive signal, once per story. A
        beacon without a body, the tab in the query."""
        settings = get_settings()
        if not settings.reader_learn:
            raise HTTPException(status_code=404, detail="reader learning is off")
        try:
            record_open(settings, candidate_id, section)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail="no such item") from exc
        return Response(status_code=204)

    @app.post("/read/{candidate_id}/chat", include_in_schema=False)
    async def read_chat(candidate_id: int, body: ChatRequest) -> StreamingResponse:
        """One chat message about the story: the answer streamed as
        server-sent events, the first one the job id to follow it again
        with. The server finishes the answer when the page goes away; it is
        held in memory only, and nothing is logged about the talk."""
        settings = get_settings()
        if not settings.chat_enabled:
            raise HTTPException(status_code=404, detail="the reader chat is off")
        if body.messages[-1].role != "user":
            raise HTTPException(status_code=422, detail="the last message must be the user's")
        try:
            item = story(settings, candidate_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail="no such item") from exc

        async def answer():
            llm = LLMClient(settings)  # its own client: never queued behind the cycle
            talk = LLMClient(chatmodel.chat_settings(settings, chatmodel.load(settings)))
            searxng = SearxngClient(settings) if settings.searxng_url else None
            memory = MemoryClient(settings) if settings.memory_enabled else None
            try:
                text = await article_text(settings, item, body.lang, llm)
                notes = await recall(memory, item, body.messages[-1].content)
                system = system_prompt(
                    item, text, search=searxng is not None, notes=notes, remember=memory is not None
                )
                chat = Chat(talk, searxng, system, body.messages, memory=memory, item=item)
                async for event in chat.run():
                    yield event
            except Exception as exc:  # noqa: BLE001 - the page shows it; never the text
                log.warning("reader chat: the model call failed: %s", type(exc).__name__)
                yield {"type": "error"}
            finally:
                await llm.aclose()
                await talk.aclose()
                if searxng is not None:
                    await searxng.aclose()
            yield {"type": "done"}

        job_id, job = start_job(candidate_id, answer())
        return _follow(job, job_id)

    @app.post("/read/{candidate_id}/check", include_in_schema=False)
    async def read_check(candidate_id: int, body: ChatRequest) -> StreamingResponse:
        """A second opinion on the chat's answers from the model set on the
        setup page: the conversation and what the local model had go to it,
        and its verdict comes back like a chat answer (followed the same
        way). Its first event names the model."""
        settings = get_settings()
        config = secondopinion.load(settings) if settings.chat_enabled else None
        if config is None:
            raise HTTPException(status_code=404, detail="no second opinion is set up")
        if body.messages[-1].role != "assistant":
            raise HTTPException(status_code=422, detail="there is no answer to check")
        try:
            item = story(settings, candidate_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail="no such item") from exc

        async def answer():
            local = LLMClient(settings)  # the article as the reader shows it
            other = LLMClient(secondopinion.client_settings(settings, config))
            searxng = SearxngClient(settings) if settings.searxng_url else None
            yield {"type": "by", "model": config.model}
            try:
                text = await article_text(settings, item, body.lang, local)
                system = secondopinion.system_prompt(item, text, config, search=searxng is not None)
                chat = Chat(other, searxng, system, [], sampling={})
                chat.messages.append(
                    {"role": "user", "content": secondopinion.request(body.messages, config)}
                )
                async for event in secondopinion.capped(chat.run(), config.answer_chars):
                    yield event
            except Exception as exc:  # noqa: BLE001 - the page shows it; never the text
                log.warning("second opinion: the model call failed: %s", type(exc).__name__)
                yield {"type": "error"}
            finally:
                await local.aclose()
                await other.aclose()
                if searxng is not None:
                    await searxng.aclose()
            yield {"type": "done"}

        job_id, job = start_job(candidate_id, answer())
        return _follow(job, job_id)

    @app.get("/read/{candidate_id}/chat/{job_id}", include_in_schema=False)
    async def read_chat_job(candidate_id: int, job_id: str) -> StreamingResponse:
        """An answer again, from its first event: for a page that went away
        while the server was writing it. Gone an hour after it was done."""
        job = find_job(candidate_id, job_id) if get_settings().chat_enabled else None
        if job is None:
            raise HTTPException(status_code=404, detail="no such answer")
        return _follow(job)

    @app.post("/feed/{candidate_id}/save", response_model=CaptureResponse)
    async def feed_save(candidate_id: int, body: SaveRequest | None = None) -> CaptureResponse:
        """ "+" capture: save this suggestion into Linkwarden (idempotent).
        A discussion from the reader chat or highlights go to the link as a
        PDF, also when the story was saved before ("Update PDF")."""
        settings = get_settings()
        try:
            result = await capture_candidate(
                settings, candidate_id, section=body.section if body else None
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            # Most common cause: wrong LINKWARDEN_COLLECTION_ID or expired token.
            raise HTTPException(
                status_code=502, detail=f"Linkwarden rejected the save: {exc}"
            ) from exc
        if settings.linkwarden_enabled:
            result["attached"] = await attach_pdf(
                settings,
                candidate_id,
                body.discussion if body else [],
                body.variant if body else None,
                link_id=result.get("linkwarden_id"),
            )
        remember_saved(settings, candidate_id, body.discussion if body else [])
        return CaptureResponse(**result)

    @app.delete("/feed/{candidate_id}/save", response_model=CaptureResponse)
    async def feed_unsave(candidate_id: int) -> CaptureResponse:
        """Undo Save: the story's links leave Linkwarden, its save and
        ``saved`` signal leave the database, its discussion summary leaves
        the memory (idempotent)."""
        settings = get_settings()
        memory_id = summary_memory_id(settings, candidate_id)
        try:
            result = await unsave_candidate(settings, candidate_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail=f"Linkwarden rejected the removal: {exc}"
            ) from exc
        forget_saved(settings, memory_id)
        return CaptureResponse(**result)

    @app.post("/feed/{candidate_id}/promote", response_model=CaptureResponse)
    async def feed_promote(candidate_id: int) -> CaptureResponse:
        """Make an Exploring story a main interest: saved into (or moved to)
        the main collection, where it shapes "For you"."""
        try:
            result = await promote_candidate(get_settings(), candidate_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail=f"Linkwarden rejected the promotion: {exc}"
            ) from exc
        return CaptureResponse(**result)

    @app.post("/feed/{candidate_id}/explore", response_model=CaptureResponse)
    async def feed_explore(candidate_id: int) -> CaptureResponse:
        """Keep a "For you" story as a distraction: saved into (or moved to)
        the Exploring collection, and "less like this" for "For you"."""
        try:
            result = await explore_candidate(get_settings(), candidate_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail=f"Linkwarden rejected the save: {exc}"
            ) from exc
        return CaptureResponse(**result)

    @app.post("/feed/{candidate_id}/archive", response_model=CaptureResponse)
    async def feed_archive(candidate_id: int, body: SaveRequest | None = None) -> CaptureResponse:
        """Keep a story without any effect on the feed: saved into (or moved
        to) the Archive collection. A discussion from the reader chat or
        highlights go to the link as a PDF, like Save."""
        settings = get_settings()
        try:
            result = await archive_candidate(settings, candidate_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail=f"Linkwarden rejected the save: {exc}"
            ) from exc
        if settings.linkwarden_enabled:
            result["attached"] = await attach_pdf(
                settings,
                candidate_id,
                body.discussion if body else [],
                body.variant if body else None,
                link_id=result.get("linkwarden_id"),
            )
        remember_saved(settings, candidate_id, body.discussion if body else [])
        return CaptureResponse(**result)

    @app.post("/feed/{candidate_id}/interest", response_model=FeedbackResponse)
    async def feed_interest(candidate_id: int, body: FeedbackRequest) -> FeedbackResponse:
        return await _record(candidate_id, "interest", body.value, body.section)

    @app.post("/feed/{candidate_id}/mood", response_model=FeedbackResponse)
    async def feed_mood(candidate_id: int, body: FeedbackRequest) -> FeedbackResponse:
        return await _record(candidate_id, "mood", body.value, body.section)

    @app.post("/feed/{candidate_id}/rating", response_model=RatingResponse)
    async def feed_rating(candidate_id: int, body: FeedbackRequest) -> RatingResponse:
        settings = get_settings()
        try:
            value_float = float(body.value)
        except (ValueError, TypeError):
            raise HTTPException(
                status_code=422,
                detail=f"invalid rating value {body.value!r}",
            ) from None
        try:
            value, changed = record_rating(settings, candidate_id, value_float)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return RatingResponse(
            status="recorded" if changed else "existing",
            candidate_id=candidate_id,
            value=value,
            changed=changed,
        )

    async def _record(
        candidate_id: int, axis: str, value: str, section: str | None
    ) -> FeedbackResponse:
        settings = get_settings()
        try:
            url_key = record_feedback(settings, candidate_id, axis, value, section)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        # SQLite is written; the Linkwarden tag mirror is best-effort and its
        # outcome is reported, not raised (durable mirror, not critical path).
        # record_feedback returned the page identity, so a concurrent prune of
        # the candidate row cannot fail the request after the write succeeded.
        mirrored = await mirror_facet_tags(settings, url_key)
        return FeedbackResponse(
            status="recorded",
            candidate_id=candidate_id,
            axis=axis,
            value=value,
            mirrored=mirrored,
        )

    return app
