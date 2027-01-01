"""The setup page (first run and later imports) and the optional login page.

Setup is three independent parts, none required: give the feed something to
learn from (browser bookmarks, pasted URLs, an OPML feed list, or topics), see
what is connected (configured through the environment, so the page shows the
variable to set rather than a form), and build the first feed. Uploads are
read in the browser and posted as JSON, so the app needs no multipart parser.
"""

from __future__ import annotations

import html

from .chat import CONTEXT_CHARS
from .secondopinion import ANSWER_CHARS
from .ui import HEAD_TAGS, THEME_CSS

_TOPIC = (
    '<label class="topic"><input type="checkbox" data-name="{name}" {checked} '
    'onchange="topic(this)"> {label}</label>'
)


def _status_row(name: str, on: bool, detail: str, labels=("Connected", "Not connected")) -> str:
    state = labels[0] if on else labels[1]
    return (
        f'<li><div><b>{html.escape(name)}</b><span class="state{" on" if on else ""}">'
        f"{state}</span></div><p>{detail}</p></li>"
    )


def render_setup(
    *,
    topics: list[dict],
    counts: dict[str, int],
    linkwarden: bool,
    miniflux: bool,
    chat_model: str,
    default_model: str,
    embed_model: str,
    password_on: bool,
    atom_url: str,
    has_feed: bool,
    second: dict | None = None,
    reader_chat: str | None = None,
) -> str:
    """counts: bookmarks, imports, saves, upvotes (what the profile has to go on).
    second: the second-opinion model's settings (url, model, token_set,
    article_chars, answer_chars), None when there is none; the token itself
    never comes to the page. reader_chat: the model picked for the reader
    chat, empty for default_model, None when the chat is off."""
    topic_boxes = "\n".join(
        _TOPIC.format(
            name=html.escape(t["name"], quote=True),
            checked="checked" if t["selected"] else "",
            label=html.escape(t["name"]),
        )
        for t in topics
    )
    known = counts["bookmarks"] + counts["imports"] + counts["saves"] + counts["upvotes"]
    learned = (
        f"The feed learns from {known} page{'s' if known != 1 else ''} so far: "
        f"{counts['bookmarks']} Linkwarden bookmarks, {counts['imports']} imported, "
        f"{counts['saves']} saved, {counts['upvotes']} upvoted."
    )
    connections = "".join(
        [
            _status_row(
                "Linkwarden",
                linkwarden,
                "Your bookmarks shape the feed and saves go there too."
                if linkwarden
                else "Optional. Set <code>LINKWARDEN_BASE_URL</code> and "
                "<code>LINKWARDEN_TOKEN</code> to use your bookmarks. Saves made "
                "before then move over automatically.",
            ),
            _status_row(
                "Miniflux",
                miniflux,
                "Subscribes to the sites you keep and supplies their new articles."
                if miniflux
                else "Optional. Without it, aiblinx reads your sites' feeds itself. For a "
                "full reader app, start the <code>miniflux</code> profile; the API key "
                "is created for you.",
            ),
            _status_row(
                "AI model",
                bool(chat_model or embed_model),
                f"Ranking with <code>{html.escape(chat_model)}</code>, "
                f"embeddings with <code>{html.escape(embed_model)}</code>.",
                labels=("Configured", "Not configured"),
            ),
            _status_row(
                "Password",
                password_on,
                "This page and your feed need the password once per device."
                if password_on
                else "Set <code>APP_PASSWORD</code> if the feed is reachable "
                "from outside your home network.",
                labels=("On", "Off"),
            ),
        ]
    )
    atom = (
        f'<p class="hint">Reader app: <code class="copy">{html.escape(atom_url)}</code></p>'
        if atom_url
        else ""
    )
    build = (
        '<p>Your feed is built. It refreshes every morning.</p><a class="btn" href="/ui">'
        "Open the feed</a>"
        if has_feed
        else "<p>Builds your first feed now instead of waiting for the next morning. "
        'It takes a few minutes.</p><button class="btn" id="build" onclick="build()">'
        'Build my feed</button><p class="hint" id="build-status" role="status"></p>'
    )
    return (
        _SETUP.replace("__HEAD__", HEAD_TAGS)
        .replace("__THEME__", THEME_CSS)
        .replace("__LEARNED__", html.escape(learned))
        .replace("__OPML_BUTTON__", _OPML_BUTTON)
        .replace(
            "__OPML_NOTE__",
            "subscribes every feed in the file through Miniflux."
            if miniflux
            else "subscribes every feed in the file.",
        )
        .replace("__TOPICS__", topic_boxes)
        .replace("__CONNECTIONS__", connections)
        .replace("__ATOM__", atom)
        .replace("__BUILD__", build)
        .replace("__CHAT_MODEL__", _chat_model(reader_chat, default_model))
        .replace("__SECOND__", _second(second))
    )


def _chat_model(picked: str | None, default: str) -> str:
    if picked is None:
        return ""
    option = html.escape(picked, quote=True)
    return _CHAT_MODEL.replace("__CM_DEFAULT__", html.escape(default)).replace(
        "__CM_PICKED__", f'<option value="{option}" selected>{option}</option>' if picked else ""
    )


_CHAT_MODEL = """\
<section>
  <h2>Reader chat</h2>
  <p>The model that answers you in the reader chat. Ranking and translation
  stay on the default.</p>
  <div class="row">
    <select id="cm-model" aria-label="Reader chat model" style="flex: 1; min-width: 0;">
      <option value="">Default (__CM_DEFAULT__)</option>__CM_PICKED__
    </select>
    <button class="btn" id="cm-save" onclick="saveChatModel()">Save</button>
  </div>
  <p class="hint" id="cm-status" role="status"></p>
</section>
"""


def _second(second: dict | None) -> str:
    on = second is not None
    second = second or {}
    model = second.get("model", "")
    return (
        _SECOND.replace("__SO_URL__", html.escape(second.get("url", ""), quote=True))
        .replace(
            "__SO_TOKEN_HINT__",
            "Set. Leave empty to keep it" if second.get("token_set") else "If it needs one",
        )
        .replace(
            "__SO_MODEL__",
            f'<option value="{html.escape(model, quote=True)}">{html.escape(model)}</option>'
            if model
            else '<option value="">Load the models first</option>',
        )
        .replace("__SO_ARTICLE__", str(second.get("article_chars", 0)))
        .replace("__SO_LOCAL__", f"{CONTEXT_CHARS:,}")
        .replace("__SO_ANSWER__", str(second.get("answer_chars", ANSWER_CHARS)))
        .replace("__SO_OFF__", "" if on else " hidden")
        .replace(
            "__SO_STATE__",
            f"On: the reader chat can check its answers with {html.escape(model)}."
            if on
            else "Off.",
        )
    )


_SECOND = """\
<section>
  <h2>Second opinion</h2>
  <p>An external model checks the reader chat's answers when you press "Check
  answers", and corrects the wrong ones. It gets the article and the
  conversation: they leave your network for that provider. Any
  OpenAI-compatible endpoint works.</p>
  <label class="hint" for="so-url">Endpoint</label>
  <input type="url" id="so-url" placeholder="https://api.openai.com/v1" value="__SO_URL__">
  <label class="hint" for="so-token">Token</label>
  <input type="password" id="so-token" autocomplete="off" placeholder="__SO_TOKEN_HINT__">
  <div class="row">
    <button class="btn soft" id="so-load" onclick="loadModels()">Load models</button>
    <select id="so-model" aria-label="Model" style="flex: 1; min-width: 0;">__SO_MODEL__</select>
  </div>
  <label class="hint" for="so-article">Article text it gets, in characters (0: all of it;
  the local model gets the first __SO_LOCAL__)</label>
  <input type="number" id="so-article" min="0" step="1000" value="__SO_ARTICLE__">
  <label class="hint" for="so-answer">Longest answer, in characters (1,000 to 16,000). The
  local model reads it with every later question.</label>
  <input type="number" id="so-answer" min="1000" max="16000" step="1000" value="__SO_ANSWER__">
  <div class="row">
    <button class="btn" id="so-save" onclick="saveSecond()">Save</button>
    <button class="btn soft" onclick="clearSecond()"__SO_OFF__>Turn off</button>
  </div>
  <p class="hint" id="so-status" role="status">__SO_STATE__</p>
</section>"""


def render_login() -> str:
    return _LOGIN.replace("__HEAD__", HEAD_TAGS).replace("__THEME__", THEME_CSS)


_OPML_BUTTON = """\
    <label class="btn soft file">Import OPML feeds
      <input type="file" accept=".opml,.xml,text/xml" onchange="upload(this, 'opml')">
    </label>"""

_BASE_CSS = """
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font-family: var(--font-body);
  -webkit-font-smoothing: antialiased; -webkit-text-size-adjust: 100%;
}
main {
  max-width: 640px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px;
  padding: calc(env(safe-area-inset-top) + 16px) 12px calc(env(safe-area-inset-bottom) + 40px);
}
h1 { margin: 4px 6px 0; font-size: 28px; letter-spacing: -0.02em; }
h1 .wordmark b { font-size: 0.92em; }
h2 { margin: 0; font-size: 19px; }
p { margin: 0; line-height: 1.5; }
code { font-size: 0.9em; background: var(--chip); padding: 1px 5px; border-radius: 5px; }
.lede { margin: 0 6px; color: var(--muted); font-size: 16px; }
section { background: var(--card); border-radius: 24px; padding: 18px; display: flex;
  flex-direction: column; gap: 12px; }
section > p { color: var(--muted); font-size: 15px; }
.hint { color: var(--muted); font-size: 14px; overflow-wrap: anywhere; }
.btn {
  display: inline-flex; align-items: center; justify-content: center; min-height: 48px;
  padding: 0 18px; border: 0; border-radius: 16px; font: inherit; font-size: 15px;
  background: var(--on); color: var(--on-ink); text-decoration: none; cursor: pointer;
  align-self: flex-start;
}
.btn.soft { background: var(--btn); color: var(--btn-ink); }
.btn:disabled { opacity: 0.5; cursor: default; }
.row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
textarea {
  width: 100%; min-height: 96px; border-radius: 14px; border: 1px solid var(--line);
  background: var(--bg); color: var(--ink); font: inherit; font-size: 15px; padding: 10px 12px;
}
input[type="password"], input[type="url"], input[type="number"], select {
  width: 100%; height: 48px; border-radius: 14px; border: 1px solid var(--line);
  background: var(--bg); color: var(--ink); font: inherit; font-size: 16px; padding: 0 12px;
}
ul.feeds { list-style: none; margin: 0; padding: 0; }
ul.feeds li {
  display: flex; align-items: center; gap: 10px; padding: 10px 0;
  border-top: 1px solid var(--line);
}
ul.feeds li:first-child { border-top: 0; }
ul.feeds li div { flex: 1; min-width: 0; }
ul.feeds b { display: block; font-weight: 600; overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; }
ul.feeds span { color: var(--muted); font-size: 14px; }
ul.feeds button { height: 40px; padding: 0 12px; font-size: 14px; flex-shrink: 0; }
label.file { position: relative; }
label.file input { position: absolute; inset: 0; opacity: 0; cursor: pointer; }
label.topic { display: inline-flex; align-items: center; gap: 6px; margin: 4px 14px 4px 0;
  font-size: 15px; }
ul.status { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; }
ul.status li { padding: 10px 0; border-top: 1px solid var(--line); display: flex;
  flex-direction: column; gap: 4px; }
ul.status li:first-child { border-top: 0; padding-top: 0; }
ul.status li div { display: flex; justify-content: space-between; gap: 8px; }
ul.status p { color: var(--muted); font-size: 14px; }
.state { font-size: 13px; color: var(--muted); }
.state.on { color: var(--ink); font-weight: 600; }
a { color: var(--ink); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
"""

_SETUP = (
    """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
__HEAD__
<title>aiblinx setup</title>
<style>
__THEME__"""
    + _BASE_CSS
    + """</style>
</head>
<body>
<main>
<h1><span class="wordmark" aria-label="aiblinx">aib<b>linx</b></span> setup</h1>
<p class="lede">__LEARNED__</p>

<section>
  <h2>Tell it what you like</h2>
  <p>Anything you import becomes part of your interest profile. Nothing is shared.</p>
  <div class="row">
    <label class="btn soft file">Import browser bookmarks
      <input type="file" accept=".html,.htm,text/html" onchange="upload(this, 'bookmarks')">
    </label>
__OPML_BUTTON__
  </div>
  <p class="hint">Bookmarks: in your browser, use Export bookmarks (an HTML file).
  OPML: __OPML_NOTE__</p>
  <label for="urls" class="hint">Or paste links to articles you liked, one or many:</label>
  <textarea id="urls" placeholder="https://…"></textarea>
  <button class="btn soft" onclick="pasteUrls()">Add links</button>
  <p class="hint" id="import-status" role="status"></p>
</section>

<section>
  <h2>Feeds <span class="hint" id="feed-count"></span></h2>
  <p>The sites aiblinx reads new stories from. It also adds sites you keep
  saving from; a site you unsubscribe is never added again automatically.</p>
  <div class="row">
    <input type="url" id="feed-url" placeholder="Site or feed address"
      aria-label="Site or feed address" style="flex: 1; min-width: 0;"
      onkeydown="if (event.key === 'Enter') addFeed()">
    <button class="btn soft" id="feed-add" onclick="addFeed()">Add</button>
  </div>
  <p class="hint" id="feed-status" role="status"></p>
  <ul class="feeds" id="feeds"><li><span>Loading…</span></li></ul>
</section>

<section>
  <h2>Topics to explore</h2>
  <p>Stories on these topics fill the Exploring section, and give a new install
  something to react to on day one.</p>
  <div>__TOPICS__</div>
</section>

<section>
  <h2>Connections</h2>
  <ul class="status">__CONNECTIONS__</ul>
  __ATOM__
</section>

__CHAT_MODEL__
__SECOND__

<section>
  <h2>Your feed</h2>
  __BUILD__
</section>
<p class="hint" style="margin: 0 6px;"><a href="/ui">Back to the feed</a></p>
</main>
<script>
function say(id, msg) { document.getElementById(id).textContent = msg; }
async function send(kind, content) {
  const resp = await fetch('/setup/import', {method: 'POST',
    headers: {'Content-Type': 'application/json'}, body: JSON.stringify({kind, content})});
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.detail || resp.status);
  return data;
}
function report(data) {
  say('import-status', data.message);
}
async function upload(input, kind) {
  const file = input.files[0];
  if (!file) return;
  say('import-status', 'Importing ' + file.name + '…');
  try { report(await send(kind, await file.text())); }
  catch (e) { say('import-status', 'Import failed: ' + e.message); }
  input.value = '';
}
async function pasteUrls() {
  const box = document.getElementById('urls');
  if (!box.value.trim()) return;
  say('import-status', 'Reading the pages…');
  try { report(await send('urls', box.value)); box.value = ''; }
  catch (e) { say('import-status', 'Import failed: ' + e.message); }
}
async function topic(box) {
  box.disabled = true;
  try {
    const resp = await fetch(`/topics/${encodeURIComponent(box.dataset.name)}`, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({selected: box.checked})});
    if (!resp.ok) throw new Error(resp.status);
  } catch (e) { box.checked = !box.checked; }
  finally { box.disabled = false; }
}
async function loadFeeds() {
  const list = document.getElementById('feeds');
  let feeds;
  try {
    const resp = await fetch('/feeds');
    if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || resp.status);
    feeds = await resp.json();
  } catch (e) {
    list.replaceChildren(); say('feed-status', 'Could not load feeds: ' + e.message); return;
  }
  document.getElementById('feed-count').textContent = '· ' + feeds.length;
  list.replaceChildren(...feeds.map(f => {
    const li = document.createElement('li');
    const text = document.createElement('div');
    const title = document.createElement('b'); title.textContent = f.title;
    const site = document.createElement('span'); site.textContent = f.site;
    text.append(title);
    if (f.site !== f.title) text.append(site);
    const btn = document.createElement('button');
    btn.className = 'btn soft'; btn.textContent = 'Unsubscribe';
    btn.onclick = () => removeFeed(f, btn);
    li.append(text, btn);
    return li;
  }));
  if (!feeds.length) {
    const li = document.createElement('li');
    li.innerHTML = '<span>No feeds yet. Add a site above.</span>';
    list.append(li);
  }
}
async function removeFeed(feed, btn) {
  if (!confirm(`Unsubscribe from ${feed.title}?`)) return;
  btn.disabled = true;
  const resp = await fetch(`/feeds/${feed.id}`, {method: 'DELETE'});
  if (resp.ok) { say('feed-status', `Unsubscribed from ${feed.title}.`); loadFeeds(); }
  else { btn.disabled = false; say('feed-status', 'Could not unsubscribe.'); }
}
async function addFeed() {
  const input = document.getElementById('feed-url');
  const button = document.getElementById('feed-add');
  if (!input.value.trim()) return;
  button.disabled = true; say('feed-status', 'Looking for a feed…');
  try {
    const resp = await fetch('/feeds', {method: 'POST',
      headers: {'Content-Type': 'application/json'}, body: JSON.stringify({url: input.value})});
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || resp.status);
    say('feed-status', 'Subscribed to ' + data.url); input.value = ''; loadFeeds();
  } catch (e) { say('feed-status', 'Could not add: ' + e.message); }
  finally { button.disabled = false; }
}
loadFeeds();
function detail(data, status) {
  return typeof data.detail === 'string' ? data.detail : 'check the fields (' + status + ')';
}
function secondEndpoint() {
  return {url: document.getElementById('so-url').value.trim(),
    token: document.getElementById('so-token').value.trim()};
}
async function loadModels() {
  const btn = document.getElementById('so-load'), pick = document.getElementById('so-model');
  btn.disabled = true; say('so-status', 'Loading models…');
  try {
    const resp = await fetch('/setup/second-opinion/models', {method: 'POST',
      headers: {'Content-Type': 'application/json'}, body: JSON.stringify(secondEndpoint())});
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(detail(data, resp.status));
    const keep = pick.value;
    pick.replaceChildren(...data.models.map(id => {
      const option = document.createElement('option');
      option.value = option.textContent = id;
      return option;
    }));
    if (data.models.includes(keep)) pick.value = keep;
    say('so-status', data.models.length + ' models. Pick one and save.');
  } catch (e) { say('so-status', 'Could not load models: ' + e.message); }
  finally { btn.disabled = false; }
}
async function saveSecond() {
  const body = {...secondEndpoint(), model: document.getElementById('so-model').value,
    article_chars: Number(document.getElementById('so-article').value) || 0,
    answer_chars: Number(document.getElementById('so-answer').value) || 8000};
  if (!body.model) { say('so-status', 'Load the models and pick one first.'); return; }
  const resp = await fetch('/setup/second-opinion', {method: 'PUT',
    headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (resp.ok) { location.reload(); return; }
  say('so-status', 'Could not save: ' + detail(await resp.json().catch(() => ({})), resp.status));
}
async function clearSecond() {
  if (!confirm('Turn the second opinion off and forget its token?')) return;
  const resp = await fetch('/setup/second-opinion', {method: 'DELETE'});
  if (resp.ok) location.reload(); else say('so-status', 'Could not turn it off.');
}
async function loadChatModels() {
  const pick = document.getElementById('cm-model');
  if (!pick) return;
  try {
    const resp = await fetch('/setup/chat-model/models');
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(detail(data, resp.status));
    const known = [...pick.options].map(o => o.value);
    pick.append(...data.models.filter(id => !known.includes(id)).map(id => new Option(id, id)));
  } catch (e) { say('cm-status', 'Could not load models: ' + e.message); }
}
loadChatModels();
async function saveChatModel() {
  const btn = document.getElementById('cm-save');
  const model = document.getElementById('cm-model').value;
  btn.disabled = true; say('cm-status', model ? 'Trying ' + model + '…' : 'Saving…');
  try {
    const resp = await fetch('/setup/chat-model', {method: 'PUT',
      headers: {'Content-Type': 'application/json'}, body: JSON.stringify({model})});
    if (!resp.ok) throw new Error(detail(await resp.json().catch(() => ({})), resp.status));
    say('cm-status', 'Saved. Your next chat message uses it.');
  } catch (e) { say('cm-status', 'Not saved. ' + e.message); }
  finally { btn.disabled = false; }
}
async function build() {
  const btn = document.getElementById('build');
  btn.disabled = true;
  say('build-status', 'Building your feed. This takes a few minutes; you can leave this page.');
  const resp = await fetch('/setup/build', {method: 'POST'});
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    say('build-status', data.detail || 'Could not start the build.');
    btn.disabled = false;
    return;
  }
  const poll = setInterval(async () => {
    const s = await (await fetch('/setup/status')).json().catch(() => ({}));
    if (s.running) return;
    clearInterval(poll);
    if (s.has_feed) { location.href = '/ui'; }
    else { say('build-status', s.message || 'The build finished without stories.');
      btn.disabled = false; }
  }, 4000);
}
</script>
</body>
</html>
"""
)

_LOGIN = (
    """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
__HEAD__
<title>aiblinx</title>
<style>
__THEME__"""
    + _BASE_CSS
    + """</style>
</head>
<body>
<main>
<h1><span class="wordmark" aria-label="aiblinx">aib<b>linx</b></span></h1>
<section>
  <form id="login" style="display: flex; flex-direction: column; gap: 12px;">
    <label for="password"><b>Password</b></label>
    <input type="password" id="password" autocomplete="current-password" required autofocus>
    <button class="btn" type="submit">Open my feed</button>
    <p class="hint" id="login-status" role="status"></p>
  </form>
</section>
</main>
<script>
document.getElementById('login').addEventListener('submit', async (e) => {
  e.preventDefault();
  const resp = await fetch('/login', {method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({password: document.getElementById('password').value})});
  if (resp.ok) {
    const next = new URLSearchParams(location.search).get('next') || '/ui';
    location.href = next.startsWith('/') && !next.startsWith('//') ? next : '/ui';
  } else {
    document.getElementById('login-status').textContent = 'That password is not right.';
  }
});
</script>
</body>
</html>
"""
)
