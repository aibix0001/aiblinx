# Changelog

## 0.12.0

- **Pick the reader chat's model:** the setup page lists the models your
  endpoint offers. A model must answer a test message before it is saved, and
  the next chat message uses it, without a restart. Ranking and translation
  stay on `LLM_CHAT_MODEL`.
- **A readable story no longer gives way to a foreign original.** When the
  original report is in neither German nor English, the story stays and the
  original is linked under its headline.
- **Fixed: some engines rejected the request for translations and scores.**
  They refuse a reply schema that is a list at its top level. aiblinx then
  asked again without the schema, which took longer. The list now sits in an
  object, which vLLM accepts as well.
- **Fixed: a card's summary was garbled.** Some sites, mostly Japanese ones,
  name their text encoding only inside the page. It is now read there.
- **Fixed: cookie dialogs in the article text.** The reader could take a
  consent dialog's legal text for part of the article, and then mistake the
  article's language. It also could not read plain Japanese and Chinese pages
  at all, because their sentences end in marks it did not know.
- **Fixed: a feed stayed silent for good after a short outage.** Miniflux
  gave up on a feed after three failed fetches, until someone refreshed it by
  hand. It now keeps trying.
- **Fixed: two settings had no effect.** Docker Compose did not pass
  `FIND_ORIGINALS` and `FEED_SYNC_MIN_ORIGINALS` to the app.
- **Fixed: a story came up again under another link days later.** The feed
  asks the chat model whether a story repeats one it has shown. Now and then
  the model skipped a pair in its reply, and all later answers went to the
  wrong stories: repeats came through, and new stories were dropped. Each
  answer now names its pair. A story once recognised as a repeat also stays
  out for good.
- **Fixed: a story that links to a document opened the original page.** When
  a headline comments on a policy, a law or a changelog, the reader took
  that document for the wrong text. It now shows it.
- **Fixed: a linked social media post was buried in its thread.** The
  reader started with whatever post came first on the page, so the headline
  seemed to belong to another story. It now starts with the linked post. The
  other posts follow under "Thread", without like counts and dates.
- **Fixed: articles the reader could not find on some news sites.** On a
  page that lists other stories next to the article, the reader took the
  list for the article and then showed nothing. It now reads past such
  lists.
- **A readable page in place of a story without reader text:** when a
  story's page gives the reader no text, the feed now looks for a page of
  the same event that it can show, as it does for a paywalled story. It
  prefers the primary source, such as the company's own post, over another
  outlet's report. The story is linked under the headline as "In place of".
  A tool, a product page or a video keeps its slot.
- **Stories in other languages are read in English and German:** a story
  in a language other than German or English, such as Dutch or French, is
  now translated into both. It opens in English, and the DE / EN button
  switches to German. A cyan chip, for example "NL → EN", marks the text as a
  translation and names the original language on hover. The feed card shows
  the English title. Language detection no longer takes a Dutch story for
  English.
- **A missed morning run is made up:** when the app was down at the time of
  the daily run, or stopped while it ran, the feed stayed a day old. The app
  now notices this when it starts and builds the feed then.
- **Stories on sites that refuse the reader:** a site that turns the reader
  away (a bot wall, such as the one in front of some newspapers) is now
  treated like a paywall. The feed serves another outlet's free report of the
  same event in the story's place and links the story under the headline;
  when there is none, the story's chip is red, so it is clear before the
  click that it opens the original page.
- **Fixed: translations of quoted mail threads.** Paragraphs that hold only a
  sign, such as the `>` lines of a quoted mail, are no longer sent to the
  model. In a long run of them the model wrote one too many, and every later
  paragraph got its neighbour's translation.
- **Fixed: translated articles with missing paragraphs.** With Qwen4 a
  translation could lose a paragraph's quotation, or a whole stretch of
  paragraphs, and still be stored. The request now tells the model how to
  write quotation marks, which removes the cause, and a reply that lost a
  paragraph's text is asked again instead of being kept.
- **Search through a proxy:** `SEARXNG_PROXY` sends SearXNG's requests to the
  search engines through an HTTP proxy, for hosts whose own address the
  engines rate-limit. Empty = direct, as before.
- **Own key for the embedding endpoint:** `LLM_EMBED_TOKEN` gives an embedding
  endpoint that is not the chat endpoint its own key. Without it `LLM_TOKEN`
  is sent to both, as before.
- **Steadier ranking with strict local models:** the model's scores are now
  requested as a fixed-length JSON array (where the endpoint supports JSON
  schemas). A model can no longer answer with broken or empty output and leave
  a batch of stories unscored.
- **Reader chat:** a sentence the model writes before it searches ("I'll search
  for…") no longer runs into the answer.
- **Fixed: discussion summaries never reached the reader memory.** The
  summary of a saved discussion failed on every save (the switch that turns
  the model's reasoning off was passed the wrong way). Discussions saved from
  now on are summarized again; earlier ones are stored on the next "Update PDF".
- **A saved story keeps its reader:** rows of the Saved list and search hits
  now open the reader, not the original page. A saved story is no longer
  pruned after 14 days: its text, its translation and its highlights stay
  until you unsave it. Stories saved before this change, and links saved by
  hand in Linkwarden, come back on the first open: the page is fetched once
  and kept, and the translation is there a minute later. When the page is
  gone, the reader shows the copy Linkwarden made when the link was saved.
  A link saved by hand shows as saved in the reader.
- **Find a saved story:** the Saved panel has a search box (with Linkwarden
  connected). It finds saved links by meaning ("I read something about a
  supply chain attack on a Python package") and by word, over the full text
  of the pages Linkwarden keeps, and shows title, site, date, an excerpt and
  a link to the Linkwarden entry. `GET /find?q=` returns the same as JSON.
  For Qwen3-Embedding and E5 models set `LLM_EMBED_QUERY_PREFIX` (see
  `.env.example`); without it the search by meaning is clearly worse.
- **A free report instead of a paywalled story:** when a story picked for the
  feed sits behind a paywall, the build now searches for another outlet's
  report of the same event and serves the first one the reader can show in
  full. The paywalled page stays one click away: the reader links it under
  the headline as "Paywall", its host on the red chip. When no free report
  is found, the paywalled story stays in the feed with its red chip. Needs
  SearXNG and the chat model, like the search for originals. The free report
  is served under its page's own title, not the search result's cut-off one.
  Its source chip is blue, on the card and in the reader.

## 0.11.0

- **A paywall without a teaser is still marked:** a page that says it is
  paywalled but shows too little free text to read (a headline and one
  sentence) now gets the red paywall chip on its card, and opens the
  publisher's page at once. Before, it counted as plain unreadable and the
  mark was lost.
- **No wait for a page the build could not load:** a story whose page the
  morning build got nothing from (a bot wall, a timeout) now opens the
  publisher's page at once. Before, a page whose check ended as unknown
  (as every blocked page does while `READER_PROXY` is down) was fetched
  again on each click, and the reader showed nothing until that failed too.
- **Paywalled stories are marked:** a story whose page says it is behind a
  paywall (schema.org `isAccessibleForFree: false`) has a red source chip
  on its card. The reader shows the free part and ends with a link to read on at
  the publisher; before, it gave up and sent you to the publisher's page.
  A paywalled original no longer replaces a story that retells it in full.
- **Originals before rewrites:** when a story only retells another outlet's
  article, the feed serves that article instead, found through the story's
  own links or a search for its headline. When the reader can't show the
  original (a paywall), the story stays and the reader names and links the
  original under the headline, next to the primary source (the paper,
  company post or filing) where one is linked. Sites that keep turning up
  as originals are subscribed by the feed sync. `FIND_ORIGINALS=false`
  turns it off.
- **The reader proxy falls back:** while `READER_PROXY` is down (or its
  uplink is), the reader fetches pages directly instead of failing. It
  checks the proxy at most once a minute and logs when it goes down and
  comes back. A page that fails on the direct route meanwhile counts as
  unknown, so it is tried through the proxy again later.
- **Reader fetches through a proxy (optional):** `READER_PROXY` sends every
  page the reader loads, plain and in the browser, through an HTTP proxy.
  On a home or mobile line it gets past bot walls that block datacenter
  addresses: in a test on 93 pages the reader had given up on, the Atlantic,
  CNBC, RTÉ, The Hindu and Perplexity came through, and Cloudflare sites
  loaded in about 1 s instead of 8-14 s.
- **Archived stories keep their discussion up to date:** the reader now
  offers "Update PDF" for an archived story too, and the update keeps it in
  Archive. Archiving with a discussion says whether its PDF reached
  Linkwarden (the message was hidden before).
- **Save works after a busy second opinion:** when one answer ran more than
  nine searches, Save with the discussion failed (and so would the next
  question). The first nine are now kept and the rest dropped.
- **The reader chat remembers (optional):** with `READER_MEMORY_URL`
  pointing at a memory-alpha project of its own, each chat message recalls
  notes from earlier discussions. Ask the chat to remember something and it
  stores a note ("Remembered: …" above its answer). Saving a discussion
  stores a short summary of it; saving it again replaces that summary,
  and Unsave deletes it. Remembered notes stay.
- **Follow-up questions see earlier searches:** the reader page now sends an
  answer's searches back with the history, as the server always expected.
- **Longer articles in the reader chat:** the chat model now gets the first
  160,000 characters of an article, up from 40,000.
- **transcribix knows a second opinion:** a second opinion's turn in a
  pushed discussion carries `by`, the model that wrote it.

## 0.10.0

- **Second opinion in the reader chat:** set up an external model on any
  OpenAI-compatible endpoint on the setup page (address, token, a model
  from its list). "Check answers" sends it the article and the
  conversation; it gives each answer a verdict and corrects the wrong ones.
  Its reply stays in the conversation and the PDF, labelled with the model.
  The article text it gets (default: all of it) and its longest answer
  (default 8,000 characters) are set on the same page.
- **Views sent to transcribix (optional):** with `TRANSCRIBIX_URL` and
  `TRANSCRIBIX_PUSH_TOKEN` set, aiblinx sends transcribix one record per
  saved story: highlights, interest vote, section and collection, and the
  discussion that Save, Archive or Update PDF carries. An outbox retries
  until transcribix has it; Unsave sends a delete. Stories saved earlier
  are queued once with a backfill command. `GET /api/signals`, behind
  `TRANSCRIBIX_SIGNALS_TOKEN`, answers transcribix's reading signals per
  Linkwarden link. Both are off while their settings are empty.

## 0.9.0

- **Buttons light only what is the case:** Save, Save to Exploring, Promote
  and Archive each light only when the story is in their collection; an
  archived story no longer shows Save lit. Save on a story filed elsewhere
  moves it into Save's collection, and a tap on any lit button undoes the
  save.
- **Highlighter in the reader:** select text and mark it yellow, green or
  red; tap a mark to recolour or erase it. Marks are kept per story, on
  every device.
- **One PDF with the article:** a story saved with a discussion or marks
  gets one PDF in Linkwarden: the article as the reader shows it with its
  marks, then the discussion. Before, the PDF held only the discussion.
  "Update the PDF in Linkwarden" prints it again after new marks or turns.
  `PDF_MAX_MB` (default 10) is the size limit; a bigger PDF is printed
  again without pictures.
- **Copy and share the link:** under "Open the original page", "Copy the
  link" copies the story's URL, and "Share…" opens the phone's share sheet,
  for example to add the story to Apple Reminders. Share shows only where
  the browser has a share sheet.

## 0.8.0

- **Archive:** the box button on every card and in the reader saves a story
  into a third Linkwarden collection, "Archive", discussion included, with no
  effect on your feed. `LINKWARDEN_ARCHIVE_COLLECTION_ID` names the
  collection; empty, it is found or created by name.
- **Save for later is gone:** the Bookmarks tab, the paper button and
  `HOLD_DAYS` are replaced by Archive. On the first start after the upgrade,
  every held story is archived, oldest hold first: a link in the Archive
  collection, or a local Archive save without Linkwarden.

## 0.7.0

- **Reads behind cookie banners:** pages the plain fetch can't read (a
  consent banner, text built by scripts, an automatic bot check) are opened
  in a headless browser, a second container `docker compose up -d` now
  starts. Known banners are accepted automatically; for others the chat
  model picks the button that accepts.
- **One story once:** when several sites carry the same story, the feed
  serves it once.
- **Fresh stories only:** a story whose page says it is older than the
  freshness window (14 days) is left out, even when its feed lists it as new.
- **Sites the reader can't show rank lower:** a site whose pages repeatedly
  give the reader no article text is ranked down, in the section where it
  failed.
- **The feed learns from reading:** a story read in the reader (its text
  20 s on screen, or scrolled past its middle) counts 0.1 toward its
  interest, where a save or ↑ counts 1. Only stories shown as text count; a
  save or vote replaces the read. `READER_OPEN_WEIGHT` sets the value,
  `READER_LEARN=false` turns it off.
- **Undo a save:** a second tap on Save takes it back and removes the link
  from Linkwarden.
- **Buttons follow the tab:** Save, votes and the reader count for the tab
  you used, not for an earlier Exploring showing of the same story.
- **Diagrams on a phone:** an ASCII box drawing too wide for the screen can
  be redrawn as SVG by a hosted model (`DIAGRAM_LLM_*`, off by default);
  when that fails the reader shows an error image instead of a broken
  drawing. Plain-text articles wrap to the screen width, diagrams in them
  stay as drawn.
- **Reader fixes:** headings with no text under them are dropped.
- **Chat fix:** after its last web search the chat always answers, instead
  of sometimes showing "No answer came back".

## 0.6.0

- **Save for later:** a paper button on every card and in the reader keeps
  a story in the new Bookmarks tab for 14 days, without teaching your feed
  anything and without adding it to Linkwarden. From the tab, Save it for
  good or Remove it. Unread holds go after 14 days (`HOLD_DAYS`).
- **Icon tabs and buttons:** the tabs are a heart (For you), a globe
  (Exploring) and a sheet of paper (Bookmarks). Card actions are five equal
  icon buttons: Save, Save to Exploring or Promote, Save for later, up, down.
- **Saves weigh less:** a save now counts +1 for its interest, the same as
  ↑, instead of +2.
- **Fade time you can set:** `FEEDBACK_HALF_LIFE_DAYS` (how fast saves and
  votes fade, default 30 days) and `HOLD_DAYS` now reach the app when set in
  `.env`; before, Compose dropped them.
- **"For you" knows what you like:** the ranking model now sees your
  interests (titles of the pages you keep) and your latest ↓, and stories it
  scores below `MIN_RELEVANCE` (0.3) are left out: a thin day gives a shorter
  feed, not filler. A story closer to one you voted down than to anything you
  keep is dropped.
- **Cleaner interests:** bookmarks are embedded from their own text, so a
  site's error, login or cookie page no longer becomes an interest that
  matches everything.

## 0.5.0

- **Leave the chat and come back:** an answer keeps being written when you
  leave the reader for another story, and the discussion stays on your device
  for 30 days. Open the story again to see the answer and go on talking. The
  server holds an answer in memory only, for an hour after it is done.

## 0.4.0

- **Talk about a story:** the reader has a chat under the article. The model
  knows the whole article, as you read it and in the language on screen, plus
  the card summary and why the story was picked. With SearXNG set up, it
  searches the web when the story doesn't have the answer, and shows its
  searches with the result links. Answers stream in as they are written.
  Nothing about the conversation is stored or logged; it lives in the page.
- **Keep the discussion:** with Linkwarden connected, Save attaches the
  conversation to the link as a PDF: the story, the summary, why it was
  picked, and every question and answer with its searches. It takes the
  place of the page PDF Linkwarden makes; the page stays preserved as a
  screenshot and a single-file HTML copy, and the link keeps its preview
  picture. A story saved earlier gets "Attach this discussion".
- The chat text follows the reader's A− / A+ size, and on a phone the
  keyboard stays open after sending.
- `READER_CHAT=false` turns the chat off. `READER_TRANSLATE` now also works
  when set in `.env` with Docker Compose; before, Compose did not pass it on.

## 0.3.0

- **Read in German or English:** each morning aiblinx prepares the day's
  stories in advance and translates them between German and English with your
  chat model. The reader opens a story in its own language, and a DE / EN
  button swaps in the translation. A prepared story is not fetched from the
  publisher again when you open it. `READER_TRANSLATE=false` turns translation
  off (it costs tokens on a paid API).
- **Pictures in the reader:** the article's pictures appear where they stand in
  the text, with their captions. Logos, teasers and tracking pixels are left
  out.
- **Bigger or smaller text:** A− / A+ in the reader, remembered per device.
  Title images are clickable: on a card they open the reader, in the reader
  they open the original page.
- **Home-screen app stays current:** the app added to the home screen now
  loads the newest feed when you return to it, and pulling down at the top
  reloads it.
- The theme button shows the sun in dark mode. The log has one line per
  prepared story with its translation time, and `scripts/bench_translate.py`
  compares chat models on the same stories.

## 0.2.0

- **Read inside aiblinx:** tapping a story opens a clean reader view of the
  article, in the same tab, so swiping back returns to the feed. Video pages
  play their video right there. Pages without readable text open the original.
  Nothing about what you open is recorded, cached or logged, and publishers
  get no referrer.
- **Exploring stays separate:** saves and votes on Exploring stories no longer
  change "For you". They teach Exploring which distractions you like instead,
  and Exploring saves go to their own Linkwarden collection ("Exploring",
  created for you, or set `LINKWARDEN_EXPLORE_COLLECTION_ID`).
- **Move stories between the two:** *Promote* (⌃⌃) on an Exploring story makes
  it a main interest. The compass on a "For you" story saves it to Exploring
  and shows less like it in "For you".
- **Feeds in Setup:** see every feed aiblinx reads, unsubscribe, or add a site.
  A site you unsubscribe is never added back automatically.
- **Finer interests:** the number of interest clusters now grows with your
  profile (8 to 32; `PROFILE_CLUSTERS` still fixes it).
- **New look:** navy and teal colours, and new home-screen icons. Phones cache
  the icon: remove aiblinx from the home screen and add it again to see it.
- Reloading keeps the tab you were on. Headlines no longer show raw `&#34;`
  codes, and summaries that only repeat the headline are left out.

## 0.1.2

- **New wordmark:** *aib* | *linx* in the app header, the setup and login
  pages, and a new home-screen icon. (Phones cache the icon: remove aiblinx
  from the home screen and add it again to see it.)

## 0.1.1

- **Switch AI presets without losing anything:** when the embedding model
  changes, aiblinx backs up its database and re-computes every vector from the
  text it keeps, instead of refusing to start. Saves, imports, votes and topics
  are kept.
- Quieter logs: one summary line instead of a warning per long article.

## 0.1.0

First release: a private, self-hosted Discover feed.

- **Learns from what you keep:** browser bookmarks (import on the setup page),
  [Linkwarden](https://linkwarden.app) bookmarks, and stories you save or
  upvote. Save, more like this and less like this are the only buttons.
- **Finds its own sources:** subscribes to the feeds of the sites you keep,
  plus Hacker News; optional [Miniflux](https://miniflux.app) and
  [SearXNG](https://docs.searxng.org) for an *Exploring* section on topics you
  pick.
- **Phone-first feed:** title images from the articles, a two-to-three
  sentence summary, a line on why each story was picked, light and dark mode,
  and *Add to Home Screen*. Also an Atom feed and a daily digest.
- **One key to start:** an OpenRouter API key configures everything (free
  embeddings, about 5 cents a month for the ranking model, or fully free with
  `LLM_RERANK=false`). Ollama, NVIDIA NIM and any OpenAI-compatible server work
  too.
- **One container:** Miniflux, SearXNG and Ollama are optional Compose
  profiles. Optional password (`APP_PASSWORD`).

Known limitation: the embedding model is fixed once the first feed is built;
switching it keeps your local saves only after a future release adds
re-embedding.
