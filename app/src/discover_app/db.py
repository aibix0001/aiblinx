"""SQLite + sqlite-vec storage layer.

A fresh connection is opened per unit of work (SQLite connections are cheap and
this sidesteps cross-thread/event-loop sharing issues). The ``vec_*`` virtual
tables hold embeddings for brute-force KNN; the raw float32 blob is *also* stored
on the base row so the profile/clustering code can read vectors back reliably
without depending on how vec0 round-trips a SELECT.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import sqlite_vec

from .config import Settings, get_settings

log = logging.getLogger(__name__)


def _connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=10000")
    return conn


@contextmanager
def connection(settings: Settings | None = None) -> Iterator[sqlite3.Connection]:
    settings = settings or get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    conn = _connect(str(settings.db_path))
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS links (
    id           INTEGER PRIMARY KEY,           -- Linkwarden link id
    url          TEXT NOT NULL UNIQUE,
    name         TEXT,
    description  TEXT,
    text_content TEXT,
    tags         TEXT,                          -- JSON array of tag names
    created_at   TEXT,
    updated_at   TEXT,
    embedded     INTEGER NOT NULL DEFAULT 0,
    embedding    BLOB,
    fetched_at   TEXT NOT NULL DEFAULT (datetime('now')),
    collection_id INTEGER                       -- Linkwarden collection (Exploring saves
                                                -- are kept out of the profile by it)
);

CREATE TABLE IF NOT EXISTS candidates (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    source       TEXT NOT NULL,                 -- "hackernews" | "miniflux" | "searxng";
                                                -- "" = brought back for the reader of a
                                                -- saved story (saved.py), never ranked
    url          TEXT NOT NULL UNIQUE,
    title        TEXT,
    snippet      TEXT,
    published_at TEXT,
    embedded     INTEGER NOT NULL DEFAULT 0,
    embedding    BLOB,
    fetched_at   TEXT NOT NULL DEFAULT (datetime('now')),
    topic        TEXT,                          -- bandit arm for searxng candidates
    image_url    TEXT,                          -- title image: page og:image, else the source's
    description  TEXT,                          -- page meta description (card summary fallback)
    enriched     INTEGER NOT NULL DEFAULT 0     -- page fetched once for image/description
);

-- Onboarding topics (IAB Tier-1) = the anti-bubble bandit arms; seeded by
-- init_db, toggled via the /topics endpoints and the /ui picker.
CREATE TABLE IF NOT EXISTS topics (
    name       TEXT PRIMARY KEY,
    selected   INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS profile (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT NOT NULL DEFAULT 'centroid',
    weight     REAL NOT NULL DEFAULT 1.0,        -- derived from the feedback log at
                                                 -- every rebuild, never updated online
    vector     BLOB NOT NULL,                    -- L2-normalized float32 centroid
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS feed_items (
    rank         INTEGER NOT NULL,
    section      TEXT NOT NULL,
    candidate_id INTEGER NOT NULL REFERENCES candidates(id),
    score        REAL NOT NULL,
    reason       TEXT,
    cycle_ts     TEXT NOT NULL,
    PRIMARY KEY (cycle_ts, section, rank)
);

CREATE TABLE IF NOT EXISTS feedback (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER REFERENCES candidates(id) ON DELETE SET NULL,
    url          TEXT NOT NULL,                 -- normalized (urls.norm_url)
    axis         TEXT NOT NULL CHECK (axis IN ('interest', 'mood', 'saved')),
    value        TEXT NOT NULL,
    embedding    BLOB,                          -- copied from the candidate at write
                                                -- time so the signal survives pruning
                                                -- (the weight recompute needs it)
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

-- One 'saved' event per page identity, enforced at the DB so the capture
-- endpoint and the poll's save-detection cannot race each other into
-- double-counting (writers use INSERT OR IGNORE against this index).
CREATE UNIQUE INDEX IF NOT EXISTS feedback_saved_url
    ON feedback(url) WHERE axis = 'saved';

-- Stories read in the reader, one row per page identity: a small implicit
-- signal (``reader_open_weight``) that a save or a vote on the same page
-- overrides. ``section`` is the tab the story was read from.
CREATE TABLE IF NOT EXISTS opens (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER REFERENCES candidates(id) ON DELETE SET NULL,
    url          TEXT NOT NULL UNIQUE,          -- normalized (urls.norm_url)
    section      TEXT NOT NULL,
    embedding    BLOB,                          -- copied from the candidate at write time
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ratings (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER REFERENCES candidates(id) ON DELETE SET NULL,
    url          TEXT NOT NULL,                 -- normalized (urls.norm_url)
    value        REAL NOT NULL CHECK(value BETWEEN -1.0 AND 1.0),
    embedding    BLOB,                          -- copied from the candidate at write time
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

-- One row per bookmark domain the feed sync has tried, so Miniflux discovery
-- runs once per domain instead of every cycle.
CREATE TABLE IF NOT EXISTS feed_domains (
    domain    TEXT PRIMARY KEY,
    status    TEXT NOT NULL
              CHECK (status IN ('subscribed', 'no_feed', 'failed', 'unsubscribed')),
    feed_url  TEXT,
    detail    TEXT,
    tried_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- The local "Saved" list: every Save lands here first, whether or not
-- Linkwarden is connected. Title, image and embedding are copied from the
-- candidate so a save outlives the 14-day candidate prune and keeps feeding
-- the profile. linkwarden_id is set once the save exists in Linkwarden
-- (created there directly, or pushed when Linkwarden is connected later).
CREATE TABLE IF NOT EXISTS saves (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    url           TEXT NOT NULL,                -- as served
    url_key       TEXT NOT NULL UNIQUE,         -- normalized (urls.norm_url)
    title         TEXT,
    image_url     TEXT,
    embedding     BLOB,
    linkwarden_id INTEGER,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    section       TEXT NOT NULL DEFAULT 'curated', -- 'broad': Exploring save, own
                                                  -- collection; 'archive': kept
                                                  -- without any effect on the feed
    -- the PDF aiblinx put into the Linkwarden link: how many discussion
    -- turns it holds (never their text; NULL = no PDF of ours), and whether
    -- the highlights changed since
    pdf_turns     INTEGER,
    pdf_stale     INTEGER NOT NULL DEFAULT 0,
    memory_id     TEXT                          -- the discussion's summary in the
                                                -- reader chat's memory (memory-alpha)
);

-- Highlighter marks in the reader, per story and per text they were made on
-- ('orig', the translation 'tr', or 'de': the German version of a story in a
-- third language, whose 'tr' is the English one). Offsets count characters of the article
-- text; quote, prefix and suffix find a mark again when the text moved.
CREATE TABLE IF NOT EXISTS highlights (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    variant      TEXT NOT NULL CHECK (variant IN ('orig', 'tr', 'de')),
    color        TEXT NOT NULL CHECK (color IN ('yellow', 'green', 'red')),
    start        INTEGER NOT NULL,
    end          INTEGER NOT NULL,
    quote        TEXT NOT NULL,
    prefix       TEXT NOT NULL DEFAULT '',
    suffix       TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS highlights_candidate ON highlights(candidate_id, variant);

-- Records waiting to go to transcribix (linkviews.py): one row per Linkwarden
-- link, so triggers coalesce. discussion holds the turns a Save / Archive /
-- Update PDF carried, only until the row is delivered or fails for good.
-- version is bumped on every upsert: an answer to an older send never drops
-- a newer state.
CREATE TABLE IF NOT EXISTS link_view_outbox (
    linkwarden_id INTEGER PRIMARY KEY,
    op            TEXT NOT NULL CHECK (op IN ('put', 'delete')),
    discussion    TEXT,                         -- JSON turns, or NULL
    updated_at    TEXT NOT NULL,                -- the record's updated_at (ISO, UTC)
    due_at        REAL NOT NULL,                -- epoch seconds
    attempts      INTEGER NOT NULL DEFAULT 0,
    last_error    TEXT,
    state         TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'failed')),
    version       INTEGER NOT NULL DEFAULT 1
);

-- Pages imported on the setup page (browser bookmarks export, pasted URLs):
-- profile points like bookmarks, for installs without Linkwarden. They are
-- not saves, so they are neither listed in Saved nor pushed to Linkwarden.
CREATE TABLE IF NOT EXISTS imports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    url         TEXT NOT NULL,
    url_key     TEXT NOT NULL UNIQUE,           -- normalized (urls.norm_url)
    title       TEXT,
    description TEXT,                           -- page meta description (pasted URLs)
    source      TEXT NOT NULL,                  -- "bookmarks" | "urls"
    embedded    INTEGER NOT NULL DEFAULT 0,
    embedding   BLOB,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- The built-in feed reader's subscriptions (minimal install, no Miniflux).
CREATE TABLE IF NOT EXISTS feeds (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    url       TEXT NOT NULL UNIQUE,
    site      TEXT,
    added_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Reader text of each served item, prepared at cycle time for every item
-- whether or not it is read (so it is no reading log), with a translation
-- into the other of German / English, or into both for a third language.
CREATE TABLE IF NOT EXISTS articles (
    candidate_id INTEGER PRIMARY KEY,
    lang     TEXT,                              -- py3langid's code: "de", "en", "nl", ...;
                                                -- NULL = not told
    body     TEXT,                              -- safe reader HTML; NULL = no prose found
    title_tr TEXT,                              -- plain text
    body_tr  TEXT,                              -- safe reader HTML; NULL = not translated;
                                                -- English unless lang is "en"
    title_de TEXT,                              -- a third language's German version:
    body_de  TEXT                               -- as title_tr / body_tr
);

-- Whether the reader can show a candidate (article text or a playable
-- video), checked once at feed-build time (pipeline/readable.py).
CREATE TABLE IF NOT EXISTS page_checks (
    candidate_id INTEGER PRIMARY KEY,
    readable     INTEGER NOT NULL,
    published    TEXT,  -- the page's own date (YYYY-MM-DD), when it names one
    paywall      INTEGER NOT NULL DEFAULT 0,  -- the text is a paywall's teaser
    blocked      INTEGER NOT NULL DEFAULT 0,  -- the site refused the reader (a bot wall)
    checked_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Stories examined for the outlet they retell (pipeline/originals.py), each
-- once: 'swapped' gave its slot to the report, 'dropped' repeated a served
-- or kept page, 'kept' stayed (with the report linked when one was found).
-- Method 'free': the report replaced a story the reader cannot show.
-- Method 'copy' (pipeline/dedup.py): 'dropped' unexamined, as a copy of the
-- served story at report_url.
CREATE TABLE IF NOT EXISTS originals (
    candidate_id        INTEGER PRIMARY KEY,
    report_url          TEXT,
    report_candidate_id INTEGER,
    primary_url         TEXT,
    method              TEXT,                 -- 'link' | 'search' | 'free' | 'copy' | NULL
    outcome             TEXT NOT NULL,        -- 'kept' | 'swapped' | 'dropped'
    checked_at          TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Served stories each host was the report or primary source of; outlives
-- the candidate prune so the feed sync can follow sites that report first.
CREATE TABLE IF NOT EXISTS original_hosts (
    host    TEXT PRIMARY KEY,                 -- hostname without www.
    stories INTEGER NOT NULL DEFAULT 0
);

-- Ranking penalty of sites the reader cannot show; it recovers 0.2 per
-- failure-free day after last_failure (pipeline/readable.py).
CREATE TABLE IF NOT EXISTS site_penalties (
    site         TEXT PRIMARY KEY,              -- hostname without www.
    penalty      REAL NOT NULL,                 -- as of last_failure, > 0
    last_failure TEXT NOT NULL                  -- ISO date (UTC)
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


def init_db(settings: Settings | None = None) -> None:
    """Create the relational schema and the sqlite-vec virtual tables.

    The vec column width is taken from ``embed_dim`` so it always matches the
    embedding model in use. When the model changes, the database is backed up
    and every vector is re-computed from stored text over the next cycle.
    """
    settings = settings or get_settings()
    dim = int(settings.embed_dim)
    with connection(settings) as conn:
        conn.executescript(SCHEMA)
        # Migration for DBs from before profile weights existed.
        try:
            conn.execute("ALTER TABLE profile ADD COLUMN weight REAL NOT NULL DEFAULT 1.0")
        except sqlite3.OperationalError as exc:
            # only "column already present" is expected; a locked DB or other
            # failure must not silently skip the migration
            if "duplicate column" not in str(exc).lower():
                raise
        # Migrations for older DBs: candidates.topic (bandit arm), the card
        # enrichment columns, and the section / collection markers that keep
        # Exploring feedback out of the main profile.
        for table, column in (
            ("candidates", "topic TEXT"),
            ("candidates", "image_url TEXT"),
            ("candidates", "description TEXT"),
            ("candidates", "enriched INTEGER NOT NULL DEFAULT 0"),
            ("links", "collection_id INTEGER"),
            ("feedback", "section TEXT NOT NULL DEFAULT 'curated'"),
            ("saves", "section TEXT NOT NULL DEFAULT 'curated'"),
            ("saves", "pdf_turns INTEGER"),
            ("saves", "pdf_stale INTEGER NOT NULL DEFAULT 0"),
            ("saves", "memory_id TEXT"),
            ("page_checks", "published TEXT"),
            ("page_checks", "paywall INTEGER NOT NULL DEFAULT 0"),
            ("page_checks", "blocked INTEGER NOT NULL DEFAULT 0"),
            ("articles", "title_de TEXT"),
            ("articles", "body_de TEXT"),
        ):
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
            except sqlite3.OperationalError as exc:
                if "duplicate column" not in str(exc).lower():
                    raise
        # "Save for later" (holds, 0.7.0) was replaced by the Archive save:
        # pipeline/migrate_holds.py files the held stories into Archive at
        # startup and drops the table once it is empty.
        # feed_domains gained the 'unsubscribed' status (user removed the
        # feed; discovery must not re-add it). SQLite cannot alter a CHECK,
        # so an old table is rebuilt once.
        ddl = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'feed_domains'"
        ).fetchone()[0]
        if "unsubscribed" not in ddl:
            conn.execute("ALTER TABLE feed_domains RENAME TO feed_domains_old")
            conn.executescript(SCHEMA)  # recreates feed_domains with the new CHECK
            conn.execute("INSERT INTO feed_domains SELECT * FROM feed_domains_old")
            conn.execute("DROP TABLE feed_domains_old")
        # highlights gained the 'de' variant (the German version of a story in
        # a third language): rebuilt the same way, every mark copied over.
        ddl = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'highlights'"
        ).fetchone()[0]
        if "'de'" not in ddl:
            conn.execute("ALTER TABLE highlights RENAME TO highlights_old")
            # the index went along with the old table: it must be made anew
            conn.execute("DROP INDEX highlights_candidate")
            conn.executescript(SCHEMA)
            conn.execute("INSERT INTO highlights SELECT * FROM highlights_old")
            conn.execute("DROP TABLE highlights_old")
        # Backfill the Saved list from saves recorded before it
        # existed. Those could only happen through Linkwarden, so they are
        # marked as already there (linkwarden_id 0 = "in Linkwarden, id
        # unknown") and never pushed again. INSERT OR IGNORE keeps it idempotent.
        conn.execute(
            "INSERT OR IGNORE INTO saves(url, url_key, title, image_url, embedding, "
            "linkwarden_id, created_at) "
            "SELECT COALESCE(c.url, 'https://' || f.url), f.url, c.title, c.image_url, "
            "f.embedding, 0, f.created_at FROM feedback f "
            "LEFT JOIN candidates c ON c.id = f.candidate_id "
            "WHERE f.axis = 'saved' ORDER BY f.id"
        )
        # Seed the onboarding taxonomy (idempotent). Function-level import:
        # topics.py imports this module at top level.
        from .topics import seed_topics

        seed_topics(conn)
        stored_model = get_meta(conn, "embed_model")
        stored_dim = get_meta(conn, "embed_dim")
    changed = stored_model is not None and (
        stored_model != settings.llm_embed_model or int(stored_dim or 0) != dim
    )
    if changed:
        # Vectors from different models/dims are incompatible. Everything the
        # vectors were made from is still stored, so re-embed rather than
        # wipe: local saves, imports and feedback exist only here.
        backup = _backup(settings, f"{stored_model}@{stored_dim}")
        with connection(settings) as conn:
            _reset_embeddings(conn)
        log.warning(
            "embedding model changed from %s@%s to %s@%d: all vectors are "
            "re-computed over the next cycle; backup of the old database: %s",
            stored_model,
            stored_dim,
            settings.llm_embed_model,
            dim,
            backup,
        )
    with connection(settings) as conn:
        for table in _VEC_TABLES:
            conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} "
                f"USING vec0(embedding float[{dim}] distance_metric=cosine)"
            )
        if stored_model is None or changed:
            set_meta(conn, "embed_model", settings.llm_embed_model)
            set_meta(conn, "embed_dim", str(dim))


_VEC_TABLES = ("vec_links", "vec_imports", "vec_candidates")


def _backup(settings: Settings, label: str) -> Path:
    """Consistent copy of the database next to it (SQLite's online backup)."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9._@-]+", "_", label)
    target = settings.db_path.with_name(f"{settings.db_path.name}.before-{safe}-{stamp}")
    source = _connect(str(settings.db_path))
    dest = sqlite3.connect(str(target))
    try:
        source.backup(dest)
        # one self-contained file, not WAL with -wal/-shm side files
        dest.execute("PRAGMA journal_mode=DELETE")
    finally:
        dest.close()
        source.close()
    return target


def _reset_embeddings(conn: sqlite3.Connection) -> None:
    """Forget every vector so the next cycle re-embeds from stored text:
    bookmarks, imports and candidates via their ``embedded`` flag, saves,
    feedback, ratings and opens via a NULL embedding (``embedding.embed_pending_signals``)."""
    for table in _VEC_TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    for table in ("links", "imports", "candidates"):
        conn.execute(f"UPDATE {table} SET embedded = 0, embedding = NULL")  # noqa: S608
    for table in ("saves", "feedback", "ratings", "opens"):
        conn.execute(f"UPDATE {table} SET embedding = NULL")  # noqa: S608
    conn.execute("DELETE FROM profile")


def get_meta(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
