# How aiblinx works

aiblinx is one FastAPI service (`app/`) with a built-in scheduler and a single
SQLite database (with [sqlite-vec](https://github.com/asg017/sqlite-vec) for
vector search). Everything else is optional and reached over HTTP.

```
 your pages ─┐                                 ┌─▶ phone feed (/ui), Atom, digest
 Linkwarden  │   ┌──────────── discover-app ───┴────────────┐
 imports     ├──▶│ profile ◀─ saves · up/down                │
 saves       │   │ sources: Hacker News · site feeds         │──▶ AI model (embeddings,
             │   │          (built-in or Miniflux) · SearXNG │    optional re-rank)
             └──▶│ rank → diversify → enrich → publish       │
                 └───────────────────────────────────────────┘
```

## What it learns from

The interest profile is built from the pages you keep, one point per page:

- Linkwarden bookmarks, when connected
- pages imported on the setup page (browser bookmarks export, pasted links)
- stories you saved in aiblinx
- stories you upvoted (the latest vote per page counts)

The points are clustered with k-means into interests: about √(points / 2)
clusters, at least 8 and at most 32. Each interest's weight comes from your
taps: a save counts +1, more like this +1, less like this −1, and each signal
loses half its weight every 30 days. A story you read in the reader counts
+0.1 (`READER_OPEN_WEIGHT`): the reader page reports it once the text has
been on screen for 20 seconds or you have scrolled past its middle. Only
stories the reader shows as text count, never a redirect to the original or
a video, and a save or vote on the same story replaces it. A read only
weights an interest; it is never a point of the profile, so what you open
doesn't move the clusters. `READER_LEARN=false` turns this off. Nothing is retrained; the profile is
recomputed from the log every cycle. Votes act on what a story is about, never
on the site it came from.

**Exploring is kept apart.** Every save and vote records the section its story
was shown in. Saves and votes on Exploring stories never enter the interest
profile, the interest weights or feed discovery. Exploring saves go to their
own Linkwarden collection, and links in that collection are not interests
either. Instead, Exploring learns from them: within the topic its bandit
picks, it serves the story closest to what you liked there and furthest from
what you voted down (20% of the time simply the newest, so it keeps
exploring). *Promote* files an Exploring story as a main interest; the compass
on a "For you" story files it under Exploring and counts as less like this
for "For you". Both move an existing save between the two collections.

## The daily cycle

A light poll runs every 15 minutes: it mirrors new Linkwarden bookmarks and
embeds new imports. The full cycle runs once a day (06:00 UTC by default); each
step is isolated, so one failing source never costs you the day's feed.

1. **Ingest:** mirror Linkwarden bookmarks and push local saves made before it
   was connected.
2. **Sync feeds:** for sites you keep at least two pages from, find the site's
   feed (`<link rel="alternate">`, then common paths such as `/feed`) and
   subscribe it, in Miniflux or the built-in reader. Up to 20 new sites a day.
3. **Gather:** fetch Hacker News, the subscribed feeds and, for the topics you
   picked, SearXNG. Drop duplicates, advertorials and stories older than 14
   days, then embed the new ones.
4. **Profile:** rebuild the interest clusters and their weights.
5. **Rank:** shortlist stories close to your interests, minus stories closer
   to one you voted down than to anything you keep. The chat model, if
   configured, re-reads the top 150 against your interests (shown to it as
   titles of pages you keep) and writes one line on why each fits. Stories it
   scores as unrelated are dropped: a thin day gives a shorter feed, not
   filler. Sites the reader cannot show (no article text, no playable video)
   are ranked down: each shortlisted page is checked once, a site's first
   failure costs its stories 0.2 relevance, each further failure 0.1 more,
   and every failure-free day gives 0.2 back. A site here is the host plus
   the page's first directory (`tagesschau.de/tagesthemen`), and a page that
   did not load at all is checked again next build instead. The same check
   reads the page's own publication date (`htmldate`: page metadata,
   structured data, the URL). A story is dated by its listing, so an old page
   posted again on Hacker News looks new; a page dated before the 14-day
   window is dropped, and a page without a date is kept. One story from several sites
   is served once: each story's nearest neighbours (up to three, cosine 0.6
   or more) among the shortlist and everything served before go to the chat
   model, which says from titles and snippets whether a pair is one news
   event. A story served before is not served again; of two copies, the one
   the reader can show wins, else the higher-ranked one. Maximal Marginal
   Relevance then thins out near-duplicates.
6. **Explore:** fill 30% of the slots from your chosen topics, picked by an
   epsilon-greedy bandit (20% exploration) that learns from what you save
   and upvote there, and a little (`READER_OPEN_WEIGHT`) from what you read. The same site penalty applies when a topic's story is picked, and
   a pick that repeats a story served before or chosen for "For you" is
   dropped, as is a pick whose page is dated before the window (the picks'
   pages are checked before the feed is written).
   Without a profile yet, Exploring gets every slot.
7. **Enrich:** read each chosen article's page once for its preview image and
   description.
8. **Publish:** the phone page, an Atom feed and a daily markdown digest.

Card summaries are built from whole sentences of the feed text or the page
description, never cut mid-word, and are left out when they only repeat the
headline.

## Reader view

A tapped story opens at `/read/{id}`. The server fetches the page and
[trafilatura](https://trafilatura.readthedocs.io) extracts the main text,
which is rebuilt from a short list of allowed tags with every string escaped,
so no publisher markup, script or link reaches your browser. The article's
pictures are shown where they stand in the text, with their captions. Like the
title image, they load from the publisher without a referrer. Logos, teasers
for other stories and tracking pixels are left out.
Text only counts as an article when it has real sentences, so a page of menus
is not shown, and, with a chat model configured, when the model confirms it
is the story and not a cookie notice, a block page or an error. A page
without an article but with a directly playable video (schema.org
`VideoObject` or `og:video`, mp4 or webm) shows that video, which loads only
when you press play.

A page that fails this is opened in a headless Chromium (the `browser`
service, `BROWSER_WS_URL`): a browser of its own per page, without images,
media or fonts. It is the full Chromium build in new headless mode and names
itself as plain Chrome, so automatic bot checks such as Cloudflare's "Just a
moment..." page let it through. There DuckDuckGo's
[autoconsent](https://github.com/duckduckgo/autoconsent) accepts the consent
banner (it knows hundreds of consent tools and finds unknown ones by
heuristics), text that web components render inside shadow roots is written
out, and the page is checked again. If a banner still hides the story, the
chat model picks the button that accepts it from the page's clickable
elements, the browser clicks it, and the text is checked again (twice at
most). Anything else redirects to the original; so does a story the feed
build already found unreadable, without fetching it again. Sites that block
automated browsers outright (reuters.com) or want a human to click a check
box (Cloudflare Turnstile) stay unreadable. The result is kept
in memory for six hours, so the build's check, the preparation and an early
read share one fetch.

Each daily cycle prepares the served stories in advance: the text is
extracted the same way and, with a chat model configured, translated between
German and English (`READER_TRANSLATE`, on by default). A prepared story opens
in the language it was published in, with a DE / EN button that swaps in the
translation. The toggle is not remembered; the A− / A+ text size is, per
device, in the browser. Stories are prepared whether or not you read them, so
the stored text says nothing about what you opened; with `READER_LEARN` on,
the read report above does.

Plain text from a `<pre>` (release notes, mailing-list posts) is reflowed to
the screen width; code, tables and diagrams keep their lines. An ASCII box
drawing wider than a phone is redrawn as an SVG at preparation time by a
hosted model (`DIAGRAM_LLM_TOKEN` and `DIAGRAM_LLM_MODEL`, off by default). The
SVG is rebuilt from an allowlist of drawing elements before it is stored, so
no script, style or outside reference reaches the page, and it takes the
reader's light or dark colours. When drawing fails (no credits left, an API
error, an unusable reply), the diagram's place shows a "Diagram not
available" image instead; the article is not drawn again on its own. Without
the hosted model configured, the reader shows the ASCII drawing.

Opening a story writes nothing to the database and is kept out of the access
log; a prepared story is not fetched from the publisher again. The page sends
no referrer.

### Talking about a story

With a chat model configured (`READER_CHAT`, on by default), the reader has a
chat under the article. Each question sends the whole conversation to
`POST /read/{id}/chat`, and the answer streams back as server-sent events. The
server writes the model's context itself: the article as the reader shows it
(in the language on screen), the card summary and the line on why the story
was picked. The page can only send your questions and the earlier answers.

With SearXNG set up, the model has one tool, `web_search`. It gets the top five
results (title, address, snippet) and may search up to three times per
question; the page shows each search with its result links. Nothing fetches
the result pages. After the third search the model gets no tool and a closing
message asking for the answer from what it has. A reply with neither text nor
a search is asked for once more. Without SearXNG, or when the model endpoint does not support
tools, the chat answers from the story alone.

The server writes each answer as a background job, so it finishes even when
you leave the page mid-answer. The stream's first event is the job id; the
page keeps it, and `GET /read/{id}/chat/{job}` replays the answer from its
first event. A job lives in the server's memory only, until an hour after the
answer is done, and nothing about the conversation is logged or written to
the database. The page keeps the conversation on the device (`localStorage`,
key `chat:<story id>`) for 30 days and at most 50 stories, so you can come
back to a story later, see the answer that came in meanwhile and go on
talking. The PDF that Save puts into Linkwarden is described under
"Highlights and the saved PDF" below.

The chat keeps the model's reasoning on and its own sampling settings, with a
presence penalty against loops and no cap on the reply length.

### A second opinion

The local model sometimes misreads a question or answers wrong. The setup
page's "Second opinion" section sets up a second model on any
OpenAI-compatible endpoint: an address, a token and a model, picked from the
endpoint's `/models` list. With one set up, the chat shows "Check answers"
under an answer. It sends the conversation to `POST /read/{id}/check`, and
the server gives the second model what the local model had: the story's
details, the article text in the language on screen and the conversation
with its searches. The second model gives each answer a verdict (Correct,
Partly correct or Wrong), says when a question was misread, and corrects
the answers that are not right. With SearXNG it has the same `web_search`
tool, and it keeps its own sampling settings. Its reply streams and is
followed like a chat answer; its first event names the model.

The reply becomes a turn labelled "Second opinion · <model>". The local
model reads it with the questions that follow, as a message from your side,
and Save puts it into the PDF with that label. transcribix gets it as an
assistant turn whose `by` names the model (cut to 64 characters).

Two limits are set on the same page:

- **Article text** (default 0: all of it). The local model gets the first
  160,000 characters; when the article is longer, the prompt says so, and
  the second model does not hold missing later facts against it.
- **Longest answer** (default 8,000 characters, from 1,000 to 16,000). The
  local model reads the reply with every later question, and a chat turn may
  hold at most 16,000 characters. The prompt asks for a matching number of
  words, and the server cuts the reply at the limit, marked with "[…]".
  8,000 characters (about 2,000 tokens) leaves room for a verdict and
  corrections on several answers.

The settings live in the database (`meta`, keys `second_opinion_*`), not in
the environment. The token never goes back to a page; a field left empty
keeps the stored token, for the address it was entered for only. Pressing
the button sends the article and the conversation to that provider;
nothing about them is logged.

### Highlights and the saved PDF

Selecting text in the article shows a bar under the selection with three
marker colours (yellow, green, red) and an eraser; tapping a mark selects it
again. Marks go over words or whole lines and are kept in the database per
story and per text (`highlights`, the original and the translation apart),
so they are there on the next visit and on other devices. The page sends all
marks of a text with `PUT /read/{id}/highlights` after every change. A mark
is stored by its character offsets in the article text (figures left out)
and by its quote with 32 characters of context, so it is found again when a
page that is extracted live changes a little. Marks go when the story is
pruned (`CANDIDATE_MAX_AGE_DAYS`); a saved story keeps them in its PDF.

When Linkwarden is connected and the story has a discussion or marks,
**Save** (and **Archive**) prints one PDF in the browser service: the story,
the summary and the why-line, the article as the reader shows it (the
language on screen) with its marks in colour, then the conversation with its
searches. It goes into the Linkwarden link's PDF slot. A link has one PDF, so
this one replaces the page PDF Linkwarden would make; the page stays
preserved as a screenshot, a single-file HTML copy and readable text. A save
with neither marks nor a discussion uploads nothing and keeps Linkwarden's
page PDF. A PDF over `PDF_MAX_MB` is printed again without pictures. Without
the browser service, or when printing fails, only a discussion can still go,
as a text PDF without the article.

The upload clears the link's preview picture, so aiblinx sets it again the
way Linkwarden picks one: the story's title image, else Linkwarden's own
screenshot of the page once it exists (within two minutes). For a saved story
whose marks changed or whose discussion grew, **Update the PDF in
Linkwarden** prints it again and replaces the previous one. The database
keeps how many discussion turns the PDF holds (never their text): a device
without the discussion asks before an update would drop it. If the upload
fails, the save still counts and the page says so. Without Linkwarden the
marks stay in aiblinx and the conversation only on the device.

### Views sent to transcribix

With `TRANSCRIBIX_URL` and `TRANSCRIBIX_PUSH_TOKEN` set, aiblinx sends what
it knows about each saved story to transcribix. It sends one record per
Linkwarden link: the highlights of both texts, the interest vote, the section
and collection, the source and the language. Stories that were never saved
are never sent.

- **Triggers.** A highlight change sends the record 10 minutes after the last
  change. Save, Archive, Update PDF, a move between collections and an
  interest vote send it within a minute. Unsave sends a delete.
- **Discussions.** A discussion goes along only when Save, Archive or Update
  PDF carries it from the page. The server keeps it in the outbox row until
  transcribix has it, then deletes it.
- **Outbox.** `link_view_outbox` holds one row per link, so triggers merge
  and a later record always carries the newest discussion. A job sends due
  rows every minute. It retries network errors, 5xx and 429 with backoff up
  to an hour. Any other refusal marks the row failed. A row that changed
  while its request was in flight is kept for the next run.
- **Backfill.** Stories saved before the push was set up are queued once
  with the command below. They go without discussions, because the server
  holds none from the past; Update PDF sends one. `--again` queues every
  save once more.

  ```bash
  docker compose exec -u app discover-app /app/.venv/bin/python -m discover_app.linkviews
  ```

## Data

One SQLite file in `DATA_DIR`: bookmarks, imports, saves, candidate stories and
their vectors, the feedback log, the profile, topics and feed history.

Vectors from different embedding models can't be compared, so the database
records which model built it. When the configured model changes, the app
copies the database next to itself (`discover.db.before-<model>-<time>`),
clears every vector and re-computes them over the next cycle from the stored
text: bookmark and article text, import titles and descriptions, save titles
and URLs. Saves, imports, votes, reads and topics are kept. To undo a change, stop the
app, restore the copy and set the old model again.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/ui` | the phone feed |
| GET | `/setup` | imports, topics, connections, building the first feed |
| POST | `/setup/import` | `{kind: bookmarks\|urls\|opml, content}` |
| POST | `/setup/build` | build the first feed now (only while none exists) |
| GET | `/setup/status` | build progress |
| GET | `/feed` | the current feed as JSON |
| GET | `/feed.atom` | Atom feed (with `APP_PASSWORD`: `?token=` from `/setup`) |
| GET | `/digest` | markdown digest |
| POST | `/feed/{id}/save` | save a story (and to Linkwarden when connected); optional `{discussion}` attaches a chat as PDF, optional `{section}` names the tab |
| DELETE | `/feed/{id}/save` | undo a save: its Linkwarden links are deleted, and its save and `saved` signal go; votes stay |
| POST | `/feed/{id}/interest` | `{value: up\|down, section}` |
| POST | `/feed/{id}/promote` | file an Exploring story as a main interest |
| POST | `/feed/{id}/explore` | file a "For you" story under Exploring, and less like it |
| POST | `/feed/{id}/archive` | file a story under Archive, with no effect on the feed; optional `{discussion}` as with Save |
| GET | `/read/{id}` | reader view (or a redirect to the original) |
| POST | `/read/{id}/opened` | `?section=`: the reader page's report that its text was read (with `READER_LEARN`) |
| POST | `/read/{id}/chat` | `{messages, lang}`: one chat answer about the story, as server-sent events; the first event is the job id |
| GET | `/read/{id}/chat/{job}` | the same answer again from its first event, until an hour after it is done |
| POST | `/read/{id}/check` | `{messages, lang}`: the second model's verdict on the chat's answers, followed like a chat answer |
| POST | `/setup/second-opinion/models` | `{url, token}`: the second-opinion endpoint's model ids |
| PUT / DELETE | `/setup/second-opinion` | keep (`{url, token, model, article_chars, answer_chars}`) or forget the second model |
| GET | `/feed/version` | the current cycle, so an open feed page reloads when a newer one exists |
| GET / POST / DELETE | `/feeds`, `/feeds/{id}` | list, add (`{url}`) and remove subscribed feeds |
| GET / POST | `/topics`, `/topics/{name}` | Exploring topics |
| GET | `/api/signals` | `?linkwarden_ids=1,2`: reading signals per Linkwarden link for transcribix (bearer `TRANSCRIBIX_SIGNALS_TOKEN`; outside the `APP_PASSWORD` login) |
| GET / POST | `/login` | optional login |
| GET | `/healthz` | status and counts |
| POST | `/admin/run-cycle` | run a full cycle now (`X-Admin-Token`) |

## Settings

All settings are environment variables (or `app/.env` for local runs). Empty
values count as unset.

| Variable | Default | Notes |
|---|---|---|
| `OPENROUTER_API_KEY` | — | one-key AI setup; fills every unset `LLM_*` below |
| `LLM_BASE_URL` / `LLM_TOKEN` | hosted NVIDIA NIM / — | any OpenAI-compatible endpoint |
| `LLM_CHAT_MODEL` | preset | re-rank and explanations |
| `LLM_RERANK` | `true` | `false` = no chat model: similarity ranking, no "why" line |
| `LLM_EMBED_BASE_URL` | = `LLM_BASE_URL` | separate embeddings endpoint |
| `LLM_EMBED_MODEL` / `EMBED_DIM` | preset | fixed per database |
| `LLM_EMBED_INPUT_TYPE` | derived | `passage` for NVIDIA's API, none elsewhere |
| `LLM_TIMEOUT_S` / `LLM_MAX_RETRIES` | `180` / `4` | per call; 429/5xx retried with backoff |
| `LINKWARDEN_BASE_URL` / `LINKWARDEN_TOKEN` | — | optional; empty token = saves stay local |
| `LINKWARDEN_COLLECTION_ID` | `1` | where saves land (an id, not a name) |
| `LINKWARDEN_EXPLORE_COLLECTION_ID` | *(empty)* | where Exploring saves land; empty = a collection named "Exploring", created if missing |
| `LINKWARDEN_ARCHIVE_COLLECTION_ID` | *(empty)* | where Archive saves land, with no effect on the feed; empty = a collection named "Archive", created if missing |
| `MINIFLUX_URL` / `MINIFLUX_TOKEN` | `http://miniflux:8080` / — | optional; without a token the built-in reader is used |
| `MINIFLUX_ADMIN_USER` / `MINIFLUX_ADMIN_PASSWORD` | — | lets the app create its own Miniflux API key |
| `SEARXNG_URL` | — | empty = Exploring off |
| `HACKERNEWS_ENABLED` / `HACKERNEWS_LIST` | `true` / `beststories` | |
| `FEED_SYNC_MIN_LINKS` / `FEED_SYNC_PER_CYCLE` | `2` / `20` | |
| `FEED_SIZE` / `BROAD_RATIO` / `EPSILON` | `30` / `0.3` / `0.2` | feed length, Exploring share, bandit exploration |
| `PROFILE_CLUSTERS` | *(adaptive)* | interest clusters; unset = √(profile points / 2), 8–32; a number fixes it |
| `RERANK_TOP_N` | `150` | stories sent to the chat model, 50 per prompt |
| `MIN_SIMILARITY` | `0` (off) | similarity to your interests a story needs; depends on the embedding model |
| `MIN_RELEVANCE` | `0.3` | chat model score a story needs; below it the slot stays empty |
| `FEEDBACK_HALF_LIFE_DAYS` | `30` | decay of taps |
| `CANDIDATE_MAX_AGE_DAYS` | `14` | freshness window, by listing date and by the page's own date |
| `AD_FILTER_PATTERNS` | `anzeige:`, `advertorial`, `sponsored` | title substrings dropped |
| `POLL_CRON` / `CYCLE_CRON` | `7-59/15 * * * *` / `0 6 * * *` | UTC |
| `LINK_TARGET` | `same` | `new` opens articles in a new tab |
| `READER_TRANSLATE` | `true` | translate prepared stories between German and English with the chat model |
| `DIAGRAM_LLM_TOKEN`, `DIAGRAM_LLM_MODEL` | empty | hosted model that redraws wide ASCII diagrams as SVG at preparation time; empty = off. `DIAGRAM_LLM_BASE_URL` defaults to OpenRouter |
| `DIAGRAM_LLM_EFFORT` | empty | OpenRouter `reasoning.effort` for that model; empty = its default. `low` for Claude Haiku 5.5 |
| `BROWSER_WS_URL` | `ws://browser:3000/` in compose, else empty | Playwright server for pages the plain fetch can't read; empty = off |
| `BROWSER_CONCURRENCY` / `BROWSER_TIMEOUT_S` | `3` / `30` | pages rendered at once / page load timeout |
| `PDF_MAX_MB` | `10` | largest PDF Save puts into Linkwarden; a bigger one is printed again without pictures |
| `READER_LEARN` | `true` | a story read in the reader is a small positive signal |
| `READER_OPEN_WEIGHT` | `0.1` | what a read counts, where a save or an upvote counts 1 (0–1) |
| `READER_CHAT` | `true` | chat about a story in the reader; web search with `SEARXNG_URL`; the chat goes into the Linkwarden PDF on save |
| `APP_PASSWORD` | — | optional login |
| `ADMIN_TOKEN` | — | protects `POST /admin/run-cycle` |
| `TRANSCRIBIX_SIGNALS_TOKEN` | — | bearer token for `GET /api/signals`; empty = the route is off |
| `TRANSCRIBIX_URL`, `TRANSCRIBIX_PUSH_TOKEN` | — | push the views of saved stories to transcribix; both empty = off |
| `PUBLIC_BASE_URL` | `http://localhost:8000` | used in the Atom feed |
| `DATA_DIR` | `./data` (`/data` in the image) | database location |
