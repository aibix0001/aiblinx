"""Mobile-first feed page: title-image cards with save / up / down.

One column, sized for a phone and centred on wider screens. Each card shows
the linked page's title image across its full width, the source and age, the
title, a two-to-three-sentence summary and the one-line reason it was picked. The only
actions are "save to Linkwarden" and more / less like this — preferences are
learned from those, so there is no rating scale, mood or score on the page.

Light and dark follow the system; the header toggle overrides it per device
(localStorage). Title images are hotlinked from the publisher with no
referrer; one that fails to load, or is a banner rather than a picture, is
dropped client-side and the card simply goes without.
"""

from __future__ import annotations

import html
import json
from datetime import UTC, datetime
from urllib.parse import urlsplit

from .html_text import card_summary
from .langs import lang_name, third_language


def _age(iso_str: str | None) -> str:
    """Relative age ("35 min", "4 h", "2 d") or the date for older items."""
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    minutes = int((datetime.now(UTC) - dt).total_seconds() // 60)
    if minutes < 0:
        return dt.strftime("%d.%m.")
    if minutes < 60:
        return f"{max(minutes, 1)} min"
    if minutes < 24 * 60:
        return f"{minutes // 60} h"
    if minutes < 7 * 24 * 60:
        return f"{minutes // (24 * 60)} d"
    return dt.strftime("%d.%m.")


def _plain(text: str | None) -> str:
    """Feed text for display. Some feeds (via Miniflux) deliver titles with
    HTML entities still encoded ("&#34;"); decode before escaping, so they
    show as characters rather than as the code."""
    return html.unescape(text or "")


def _alnum(text: str) -> str:
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def repeats_title(summary: str, title: str) -> bool:
    """True when the summary says nothing beyond the headline: the same
    words, a cut-off start of it, or it plus a short trailer ("[ mehr ]")."""
    s, t = _alnum(_plain(summary)), _alnum(_plain(title))
    return bool(s and t) and (
        s == t or t.startswith(s) or (s.startswith(t) and len(s) - len(t) <= 12)
    )


def _http(url: str | None) -> str | None:
    return url if url and url.startswith(("http://", "https://")) else None


_ICON_SAVE = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M6 3h12a1 1 0 0 1 1 1v17l-7-4-7 4V4a1 1 0 0 1 1-1z"/><path d="M12 7v6M9 10h6"/>'
    "</svg>"
)
_ICON_UP = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 19V5M5 12l7-7 7 7"/></svg>'
)
_ICON_DOWN = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 5v14M19 12l-7 7-7-7"/></svg>'
)


def _sources(links: list[tuple[str, str]]) -> str:
    """The line under the reader's headline: the original report, the primary
    source, the copy the story was found through, or the story a report
    stands in for (a paywalled or blocked one's host on the red chip), each
    linked by host.
    "_" is escaped so the line can't hold a template placeholder."""
    parts = []
    for label, url in links:
        href, host = _http(url), (urlsplit(url).hostname or "").removeprefix("www.")
        if href and host:
            walled = ' class="chip walled"' if label in ("Paywall", "Blocks the reader") else ""
            parts.append(
                f'<span>{html.escape(label)}: <a{walled} href="{html.escape(href, quote=True)}" '
                f'rel="noreferrer">{html.escape(host)}</a></span>'
            )
    line = f'<p class="sources">{"".join(parts)}</p>\n' if parts else ""
    return line.replace("_", "&#95;")


def _meta(item: dict) -> str:
    """Source chip, "Hacker News" and age: the line above a title. A
    paywalled story's chip is red, and so is that of a story whose site
    refuses the reader; that of a report serving in place of a story the
    reader cannot show is blue (CI teal)."""
    host = (urlsplit(item.get("url") or "").hostname or "").removeprefix("www.")
    meta = [html.escape(host)] if host else []
    if item.get("source") == "hackernews":
        meta.append("Hacker News")
    age = _age(item.get("published_at"))
    if age:
        meta.append(age)
    if item.get("paywall"):
        chip = '<span class="chip walled" title="Paywall">'
    elif item.get("blocked"):
        chip = '<span class="chip walled" title="Blocks the reader: opens the original page">'
    elif item.get("free"):
        chip = '<span class="chip free" title="In place of a story the reader cannot show">'
    else:
        chip = '<span class="chip">'
    line = "".join(
        f"{chip}{m}</span>" if i == 0 and host else f"<span>{m}</span>" for i, m in enumerate(meta)
    )
    if _translated_title(item):
        line += _lang_chip(item["lang"], "en")
    return line


def _translated_title(item: dict) -> str | None:
    """The English title of a feed story in a third language, when it has one."""
    return item.get("title_tr") if third_language(item.get("lang")) else None


def _lang_chip(src: str, dst: str, toggled: bool = False) -> str:
    """The chip of a story in a third language: "NL → EN", the language's name
    on hover. ``toggled``: one chip per version in the reader, swapped along
    with the text by the DE / EN button; the English one shows first."""
    attrs = f' data-lang="{dst}"{" hidden" if dst == "de" else ""}' if toggled else ""
    name = html.escape(lang_name(src))
    return (
        f'<span class="chip lang"{attrs} title="Translated from {name}">'
        f"{html.escape(src.upper())} → {dst.upper()}</span>"
    )


_ICON_PROMOTE = (  # two roofs: lift this story up into the main interests
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M7 12l5-5 5 5M7 18l5-5 5 5"/></svg>'
)


_ICON_ARCHIVE = (  # a box with a lid: keep it in Archive, no effect on the feed
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M3 5h18v4H3zM5 9v11h14V9M10 13h4"/></svg>'
)


_ICON_EXPLORE = (  # a compass: keep it as a distraction, in Exploring
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9"/><path d="M15.5 8.5l-2 5-5 2 2-5z"/></svg>'
)


def _actions(
    saved: bool,
    interest: str | None,
    promoted: bool | None = None,
    explored: bool | None = None,
    archived: bool = False,
) -> str:
    """Five equal icon buttons: Save, one button that files the story on the
    other side, Archive, more, less. Exploring items get Promote (make it a
    main interest, when ``promoted`` is not None), "For you" items get Save
    to Exploring (keep it as a distraction, less like it here, when
    ``explored`` is not None). Archive saves the story into the Archive
    collection, where it has no effect on the feed."""
    other = ""
    if promoted is not None:
        other = f"""
        <button class="vote promote{" on" if promoted else ""}" onclick="promote(this)"
          aria-label="Promote to your main interests" title="Promote to your main interests"
          aria-pressed="{"true" if promoted else "false"}">{_ICON_PROMOTE}</button>"""
    elif explored is not None:
        other = f"""
        <button class="vote explore{" on" if explored else ""}" onclick="explore(this)"
          aria-label="Save to Exploring, less like this here"
          title="Save to Exploring, less like this here"
          aria-pressed="{"true" if explored else "false"}">{_ICON_EXPLORE}</button>"""
    save_label = "Saved" if saved else "Save"
    archive_label = (
        "Archived, no effect on your feed" if archived else "Archive, no effect on your feed"
    )
    return f"""\
<div class="actions">
        <button class="save{" on" if saved else ""}" onclick="save(this)"
          aria-label="{save_label}" title="{save_label}"
          aria-pressed="{"true" if saved else "false"}">{_ICON_SAVE}</button>{other}
        <button class="vote archive{" on" if archived else ""}" onclick="archive(this)"
          aria-label="{archive_label}" title="{archive_label}"
          aria-pressed="{"true" if archived else "false"}">{_ICON_ARCHIVE}</button>
        <button class="vote{" on" if interest == "up" else ""}" onclick="vote(this, 'up')"
          aria-label="More like this" aria-pressed="{"true" if interest == "up" else "false"}">\
{_ICON_UP}</button>
        <button class="vote" onclick="vote(this, 'down')" aria-label="Less like this">\
{_ICON_DOWN}</button>
      </div>"""


def _card(item: dict, new_tab: bool, explore: bool = False) -> str:
    cid = int(item["candidate_id"])
    # The title opens the reader view, which falls back to the page itself;
    # it gets the tab along, so its buttons and Save follow the card's.
    url = f"/read/{cid}{'?section=broad' if explore else ''}" if _http(item.get("url")) else "#"
    meta_html = _meta(item)
    # noreferrer either way: publishers never learn where the reader came from
    link_attrs = 'rel="noopener noreferrer" target="_blank"' if new_tab else 'rel="noreferrer"'
    english = _translated_title(item)
    title_text = english or _plain(item.get("title")) or item.get("url") or ""
    title = html.escape(title_text)
    # a third language's summary is left out: it is not translated
    summary_text = _plain(card_summary(item.get("snippet"), item.get("description")))
    if english:
        summary_text = ""
    summary = "" if repeats_title(summary_text, title_text) else html.escape(summary_text)
    why = html.escape(item.get("reason") or "")
    image = _http(item.get("image_url"))
    figure = (
        f'<img class="hero" src="{html.escape(image, quote=True)}" alt="" loading="lazy" '
        'referrerpolicy="no-referrer" onload="checkImg(this)" onerror="dropImg(this)">'
        if image
        else ""
    )
    if figure and url != "#":
        # the picture opens the reader too; one link per card for screen readers
        figure = (
            f'<a class="hero-link" href="{html.escape(url, quote=True)}" {link_attrs} '
            f'tabindex="-1" aria-hidden="true">{figure}</a>'
        )
    saved = bool(item.get("saved"))
    interest = item.get("interest")
    section = "broad" if explore else "curated"
    return f"""\
<article class="card" id="c{cid}" data-id="{cid}" data-section="{section}"\
{' data-down=""' if interest == "down" else ""}>
  <div class="gone">Less like this, noted.</div>
  <div class="body">
    {figure}
    <div class="text">
      <div class="meta">{meta_html}</div>
      <h2><a href="{html.escape(url, quote=True)}" {link_attrs}>\
{title}</a></h2>
      {f'<p class="summary">{summary}</p>' if summary else ""}
      {f'<p class="why">{why}</p>' if why else ""}
      {
        _actions(
            saved,
            interest,
            promoted=bool(item.get("promoted")) if explore else None,
            explored=None if explore else bool(item.get("explored")),
            archived=bool(item.get("archived")),
        )
    }
    </div>
  </div>
</article>"""


_TOPIC = (
    '<label class="topic"><input type="checkbox" data-name="{name}" {checked} '
    'onchange="topic(this)"> {label}</label>'
)


_FIND = """\
<form class="find" role="search" onsubmit="findSaved(event)">
  <input type="search" id="find-q" maxlength="300" autocomplete="off" enterkeyhint="search"
    placeholder="Find a saved story" aria-label="Find a saved story"
    oninput="if (!this.value) findSaved(event)">
</form>
<div class="panel" id="find-out" hidden></div>
"""


def _saved_row(save: dict, new_tab: bool) -> str:
    # the reader, which keeps a saved story's text (app.read_saved)
    url = f"/read/saved/{int(save['id'])}" if _http(save.get("url")) else "#"
    host = (urlsplit(save.get("url") or "").hostname or "").removeprefix("www.")
    title = html.escape(_plain(save.get("title")) or save.get("url") or "")
    target = ' target="_blank"' if new_tab else ""
    return (
        f'<li><a href="{html.escape(url, quote=True)}" rel="noreferrer"{target}>{title}</a>'
        f"<span>{html.escape(host)}</span></li>"
    )


def render_page(
    items: list[dict],
    topics: list[dict] | None = None,
    broad: list[dict] | None = None,
    new_tab: bool = False,
    saves: list[dict] | None = None,
    linkwarden: bool = False,
    has_profile: bool = True,
    cycle: str = "",
) -> str:
    """items/broad: current-cycle rows (candidate_id, url, title, snippet,
    description, image_url, reason, source, published_at) plus the viewer's
    ``saved`` flag and latest ``interest`` ("up" / "down" / None).
    topics: dicts with name, selected (the exploring-section picker).
    new_tab: open article links in a new tab instead of the feed's own.
    saves: the local Saved list, newest first (id, url, title).
    linkwarden: whether saves also go to Linkwarden (labels and hints).
    has_profile: False until something is saved, upvoted or bookmarked — the
    "For you" section then explains how it starts instead of looking broken."""
    broad = broad or []
    topics = topics or []
    saves = saves or []
    selected = sum(1 for t in topics if t["selected"])
    if has_profile:
        curated_empty = (
            '<p class="empty">Nothing new for you right now. '
            "Check back after the next daily update.</p>"
        )
    else:
        first_step = (
            "Tap <b>Save</b> or <b>↑</b> on stories you like under <b>Exploring</b>."
            if selected
            else "Start by picking a few topics under <b>Exploring</b>, then tap "
            "<b>Save</b> or <b>↑</b> on stories you like."
        )
        curated_empty = (
            '<div class="empty start"><h2>Your feed learns from what you keep</h2>'
            f"<p>{first_step} From the next daily update on, this page fills with "
            "stories like the ones you kept.</p>"
            + (
                ""
                if linkwarden
                else "<p>Using Linkwarden? Connect it and your bookmarks shape this "
                "feed from day one.</p>"
            )
            + '<a class="setup-link" href="/setup">Set up your feed</a></div>'
        )
    broad_empty = (
        '<p class="empty">Nothing here yet. The next cycle fills this feed.</p>'
        if selected
        else '<p class="empty">Pick a few topics below to fill this section.</p>'
    )
    # Open on Exploring while "For you" has nothing to show yet.
    start_broad = not items and bool(broad)
    topic_boxes = "\n".join(
        _TOPIC.format(
            name=html.escape(t["name"], quote=True),
            checked="checked" if t["selected"] else "",
            label=html.escape(t["name"]),
        )
        for t in topics
    )
    saved_note = (
        "Saves also go to your Linkwarden."
        if linkwarden
        else "Kept on this server. Connect Linkwarden and they move there too."
    )
    saved_list = (
        '<ul class="saved-list">' + "".join(_saved_row(x, new_tab) for x in saves) + "</ul>"
        if saves
        else '<p class="empty">Nothing saved yet. Tap Save on a story to keep it here.</p>'
    )
    return (
        # a JS string literal; entities mean nothing inside <script>
        _PAGE.replace("__CYCLE__", json.dumps(cycle).replace("</", "<\\/"))
        .replace("__NEW_TAB__", "true" if new_tab else "false")
        # the search runs over the mirror of the Linkwarden links
        .replace("__FIND__", _FIND if linkwarden else "")
        .replace("__HEAD__", HEAD_TAGS)
        .replace("__THEME__", THEME_CSS)
        .replace("__CARD__", CARD_CSS)
        .replace("__ACTIONS__", ACTIONS_JS)
        .replace("__THEMEBTN__", THEME_BUTTON)
        .replace("__SEL_CURATED__", "false" if start_broad else "true")
        .replace("__SEL_BROAD__", "true" if start_broad else "false")
        .replace("__HID_CURATED__", " hidden" if start_broad else "")
        .replace("__HID_BROAD__", "" if start_broad else " hidden")
        .replace("__SAVED_NOTE__", saved_note)
        .replace("__SAVED_COUNT__", str(len(saves)))
        .replace("__SAVED__", saved_list)
        .replace(
            "__CURATED__",
            "\n".join(_card(i, new_tab) for i in items) or curated_empty,
        )
        .replace(
            "__BROAD__",
            "\n".join(_card(i, new_tab, explore=True) for i in broad) or broad_empty,
        )
        .replace("__TOPICS_SELECTED__", str(selected))
        .replace("__TOPICS__", topic_boxes or "<p>No topics available.</p>")
    )


def render_reader(
    item: dict,
    body: str,
    saved: bool,
    interest: str | None,
    linkwarden: bool,
    promoted: bool | None = None,
    explored: bool | None = None,
    translation: dict | None = None,
    chat: bool = False,
    second: str = "",
    archived: bool = False,
    learn: bool = False,
    highlights: dict | None = None,
    pdf: dict | None = None,
    sources: list[tuple[str, str]] | None = None,
) -> str:
    """The reader page: an article's extracted text, then save / more / less.

    item: the candidate row (id, url, title, image_url, source, published_at,
    paywall). A paywalled story's teaser ends with a link to the rest.
    body: safe HTML from ``reader.extract_article``, inserted as is.
    promoted: None for "For you" items; for Exploring items whether the story
    is already a main interest (adds the Promote button).
    explored: None for Exploring items; for "For you" items whether the story
    is already saved to Exploring (adds the Save to Exploring button).
    archived: whether the story's save is in Archive (no effect on the feed).
    translation: {"lang", "title", "body"} with ``lang`` the article's own
    language ("de" / "en"): both versions go into the page and a DE / EN
    toggle swaps them. The article always opens in its own language. For a
    third language (``langs.third_language``) "title" / "body" are the English
    version and "title_de" / "body_de" the German one: the page holds those
    two only, opens in English, and a chip names the language they come from.
    chat: whether the chat about the story sits under the text; with
    ``linkwarden`` a discussion goes to the saved link as a PDF.
    second: the second-opinion model that "Check answers" asks; "" = none.
    learn: whether the page reports a read of the text (``LEARN_JS``).
    highlights: the story's marks by text (``{"orig": [...], "tr": [...], "de": [...]}``)
    for the highlighter; None = no highlighter (a video).
    pdf: with ``linkwarden``, the saved link's PDF of ours: ``{"turns": n or
    None, "stale": bool}``, for "Update PDF".
    sources: ``(label, url)`` links shown under the headline (``originals.sources``)."""
    url = _http(item.get("url")) or "#"
    image = _http(item.get("image_url"))
    figure = (
        f'<a class="hero-link" href="{html.escape(url, quote=True)}" rel="noreferrer" '
        'tabindex="-1" aria-hidden="true">'
        f'<img class="hero" src="{html.escape(image, quote=True)}" alt="" '
        'referrerpolicy="no-referrer" onload="checkImg(this)" onerror="dropImg(this)"></a>'
        if image and url != "#"
        else ""
    )
    title = html.escape(_plain(item.get("title")) or item.get("url") or "")
    headline, article, lang_button = (
        f"<h1>{title}</h1>",
        f'<div class="article" data-variant="orig">\n{body}\n</div>',
        "",
    )
    chips = ""
    if translation:
        src = translation["lang"]
        tr = (translation["title"], translation["body"])
        if third_language(src):
            # (language, variant, title, body): the English version first
            versions = [
                (lang, variant, html.escape(t), b)
                for lang, variant, (t, b) in (
                    ("en", "tr", tr),
                    ("de", "de", (translation.get("title_de"), translation.get("body_de"))),
                )
                if b
            ]
            toggled = len(versions) > 1
            chips = "".join(_lang_chip(src, lang, toggled) for lang, *_ in versions)
            title = versions[0][2]
        else:
            dst = "en" if src == "de" else "de"
            versions = [(src, "orig", title, body), (dst, "tr", html.escape(tr[0]), tr[1])]
        if len(versions) > 1:
            headline = "".join(
                f'<h1 lang="{lang}" data-lang="{lang}"{" hidden" if i else ""}>{t}</h1>'
                for i, (lang, _, t, _) in enumerate(versions)
            )
            lang_button = (
                f'<button class="icon-btn size" onclick="switchLang(this)" '
                f'aria-label="{_READ_IN[versions[1][0]]}">{versions[1][0].upper()}</button>'
            )
        else:
            headline = f'<h1 lang="{versions[0][0]}">{title}</h1>'
        toggle = len(versions) > 1  # data-lang: what the DE / EN button swaps
        article = "\n".join(
            f'<div class="article" lang="{lang}"{f' data-lang="{lang}"' if toggle else ""} '
            f'data-variant="{variant}"{" hidden" if i else ""}>\n{b}\n</div>'
            for i, (lang, variant, _, b) in enumerate(versions)
        )
    host = html.escape((urlsplit(url).hostname or "").removeprefix("www."))
    paywall = (
        '<p class="paywall">The rest is behind a paywall. '
        f'<a href="{html.escape(url, quote=True)}" rel="noreferrer">Continue at {host} ↗</a></p>'
        if item.get("paywall") and url != "#"
        else ""
    ).replace("_", "&#95;")  # no placeholder can ride in on the host
    data, attach = "", ""
    if highlights is not None:
        data += json_script("hl-data", highlights)
    if linkwarden:
        data += json_script("pdf-data", pdf or {"turns": None, "stale": False})
        attach = (
            '<button class="attach" id="attach" hidden onclick="attach(this)">'
            "Update the PDF in Linkwarden</button>"
        )
    return (
        _READER.replace("__HEAD__", HEAD_TAGS)
        .replace("__MARKCSS__", MARK_CSS)
        .replace("__THEME__", THEME_CSS)
        .replace("__CARD__", CARD_CSS)
        .replace("__ACTIONS__", ACTIONS_JS)
        .replace("__THEMEBTN__", THEME_BUTTON)
        .replace("__ID__", str(int(item["id"])))
        .replace("__SECTION__", "curated" if promoted is None else "broad")
        .replace("__ACTIONBAR__", _actions(saved, interest, promoted, explored, archived))
        .replace("__URL__", html.escape(url, quote=True))
        .replace("__META__", _meta(item) + chips)
        .replace("__FIGURE__", figure)
        .replace("__LANGBTN__", lang_button)
        .replace("__HEADLINE__", headline)
        .replace("__SOURCES__", _sources(sources or []))
        .replace("__PAYWALL__", paywall)
        .replace("__TITLE__", title)
        .replace("__CHAT__", _chat(linkwarden, second) if chat else "")
        .replace("__CHATJS__", FORMAT_JS + CHAT_JS if chat else "")
        .replace("__LEARNJS__", LEARN_JS if learn else "")
        .replace("__HLBAR__", _HLBAR if highlights is not None else "")
        .replace("__LINKSJS__", LINKS_JS)
        .replace("__HLJS__", MARKS_JS + HIGHLIGHT_JS if highlights is not None else "")
        .replace("__PDFJS__", PDF_JS if linkwarden else "")
        .replace("__ATTACH__", attach)
        .replace("__DATA__", data)  # its JSON holds no "__": never scanned again
        .replace("__BODY__", article)  # last: article text is never scanned for placeholders
    )


def json_script(element_id: str, value) -> str:
    """``value`` as a JSON data block. ``<`` is escaped so the text can't end
    the script, ``_`` so it can't hold a template placeholder."""
    text = json.dumps(value, ensure_ascii=False).replace("<", "\\u003c").replace("_", "\\u005f")
    return f'<script type="application/json" id="{element_id}">{text}</script>\n'


_ICON_ERASE = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M6 6l12 12M18 6L6 18"/></svg>'
)
_HLBAR = (
    '<div class="hlbar" id="hlbar" hidden role="toolbar" aria-label="Highlight">'
    + "".join(
        f'<button class="hl-{color}" aria-label="Highlight in {color}" '
        f"onpointerdown=\"hlPress(event, '{color}')\" onclick=\"hlPress(event, '{color}')\">"
        "</button>"
        for color in ("yellow", "green", "red")
    )
    + '<button class="erase" aria-label="Remove the highlight" '
    'onpointerdown="hlPress(event, null)" onclick="hlPress(event, null)">'
    f"{_ICON_ERASE}</button></div>"
)

_READ_IN = {"de": "Read in German", "en": "Read in English"}

_ICON_SEND = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M5 12h14M13 6l6 6-6 6"/></svg>'
)


def _chat(linkwarden: bool, second: str = "") -> str:
    """The chat under the article. The conversation stays on the device for
    30 days; with Linkwarden, Save also puts it into the link's PDF. With a
    second model, "Check answers" asks it for a second opinion."""
    note = (
        "The conversation stays on this device for 30 days. Save puts it into the "
        "Linkwarden link as a PDF, after the article and your highlights, in place "
        "of the page PDF."
        if linkwarden
        else "The conversation stays on this device for 30 days."
    )
    return f"""\
<section class="chat" id="chat" data-linkwarden="{"1" if linkwarden else ""}" \
data-second="{html.escape(second, quote=True)}">
  <h2>Talk about this story</h2>
  <div class="turns" id="turns" aria-live="polite"></div>
  <form class="ask" onsubmit="ask(event)">
    <textarea id="question" rows="2" maxlength="4000" required
      placeholder="Ask about this story" aria-label="Your question"
      onkeydown="askKey(event)"></textarea>
    <button type="submit" id="send" aria-label="Send"
      onmousedown="event.preventDefault()">{_ICON_SEND}</button>
  </form>
  <button type="button" class="check" id="check" hidden onclick="check()"
    title="Ask {html.escape(second, quote=True)} whether the answers are right"
    >Check answers</button>
  <p class="chat-note">{note}</p>
</section>"""


# Shared by every page: theme tokens (light by default, dark by system setting
# or the per-device toggle) and the head tags for the home-screen app.
THEME_CSS = """\
:root {
  /* AIBIX CI: navy, teal / deep teal, slate neutrals; Trebuchet MS + Calibri */
  --bg: #D5DAE3; --bar: rgba(213, 218, 227, 0.88); --card: #FFFFFF; --ink: #1B2A4A;
  --muted: #64748B; --line: #D1D5DB; --chip: #D5DAE3; --btn: #D5DAE3; --btn-ink: #1B2A4A;
  --on: #1B2A4A; --on-ink: #FFFFFF; --save-on: #1A7A82; --save-on-ink: #FFFFFF;
  --img: #D1D5DB; --accent: #2B9EA5; --tr-chip: #CFFAFE; --tr-chip-ink: #155E75;
  --font-body: Calibri, Carlito, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-head: "Trebuchet MS", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #1B2A4A; --bar: rgba(27, 42, 74, 0.88); --card: #1E293B; --ink: #FFFFFF;
    --muted: #D1D5DB; --line: #334155; --chip: #334155; --btn: #334155; --btn-ink: #FFFFFF;
    --on: #FFFFFF; --on-ink: #1B2A4A; --img: #334155;
    --tr-chip: #164E63; --tr-chip-ink: #A5F3FC;
  }
}
:root[data-theme="dark"] {
  --bg: #1B2A4A; --bar: rgba(27, 42, 74, 0.88); --card: #1E293B; --ink: #FFFFFF;
  --muted: #D1D5DB; --line: #334155; --chip: #334155; --btn: #334155; --btn-ink: #FFFFFF;
  --on: #FFFFFF; --on-ink: #1B2A4A; --img: #334155;
  --tr-chip: #164E63; --tr-chip-ink: #A5F3FC;
}
h1, h2, h3, .wordmark { font-family: var(--font-head); }
/* the wordmark: "aib" (the maker's prefix) + "linx" on the teal highlight */
.wordmark { font-weight: 700; letter-spacing: -0.02em; white-space: nowrap; }
.wordmark b {
  font-weight: inherit; background: var(--accent); color: #FFFFFF;
  border-radius: 5px; padding: 0 3px; margin-left: 1px;
}
"""

HEAD_TAGS = """\
<meta name="color-scheme" content="light dark">
<meta name="theme-color" content="#D5DAE3" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#1B2A4A" media="(prefers-color-scheme: dark)">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="apple-touch-icon" href="/icons/icon-180.png">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="aiblinx">
<script>
try { const t = localStorage.getItem('theme'); if (t) document.documentElement.dataset.theme = t; }
catch (e) {}
</script>"""


# The card look and its save / more / less actions, shared by the feed and the
# reader page (whose actions sit in a .card of their own).
CARD_CSS = """\
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font-family: var(--font-body);
  -webkit-font-smoothing: antialiased; -webkit-text-size-adjust: 100%;
}
.card { border-radius: 24px; background: var(--card); overflow: hidden; }
.card .gone { display: none; }
.card[data-down] .body { display: none; }
.card[data-down] .gone {
  display: block; padding: 14px 18px; font-size: 15px; color: var(--muted);
}
.hero-link { display: block; }
.hero {
  display: block; width: 100%; aspect-ratio: 16 / 9; object-fit: cover; background: var(--img);
}
.text { padding: 16px 18px 14px; display: flex; flex-direction: column; gap: 8px; }
.meta {
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
  font-size: 13px; color: var(--muted);
}
.meta span + span::before { content: "·"; margin-right: 8px; }
.meta .chip + span::before { content: none; margin: 0; }
.chip { padding: 3px 8px; border-radius: 7px; background: var(--chip); color: var(--ink); }
.meta .chip.walled { background: #E8636A; color: #FFFFFF; }  /* a paywall: CI coral */
.meta .chip.free { background: #2B9EA5; color: #FFFFFF; }  /* for a paywalled story: CI teal */
/* a story translated from a third language: a soft cyan tint, a note, no alarm */
.meta .chip.lang { background: var(--tr-chip); color: var(--tr-chip-ink); }
.meta span + .chip.lang::before { content: none; margin: 0; }
h2 { margin: 0; font-size: 22px; line-height: 1.18; font-weight: 680; letter-spacing: -0.01em; }
h2 a { color: inherit; text-decoration: none; }
.summary {
  margin: 0; font-size: 17px; line-height: 1.45; color: var(--ink); opacity: 0.86;
}
.why { margin: 0; font-size: 13px; line-height: 1.4; color: var(--muted); }
.actions { display: flex; gap: 8px; padding-top: 6px; }
.actions button {
  height: 48px; border: 0; border-radius: 16px; font: inherit; font-size: 15px;
  display: flex; align-items: center; justify-content: center; gap: 8px; cursor: pointer;
  background: var(--btn); color: var(--btn-ink); transition: background 120ms, color 120ms;
}
.actions button { flex: 1 1 0; min-width: 0; }
.actions .save.on { background: var(--save-on); color: var(--save-on-ink); }
.actions .vote.on { background: var(--on); color: var(--on-ink); }
.actions button:disabled { opacity: 0.6; }
.theme-btn .sun { display: none; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) .theme-btn .moon { display: none; }
  :root:not([data-theme="light"]) .theme-btn .sun { display: block; }
}
:root[data-theme="dark"] .theme-btn .moon { display: none; }
:root[data-theme="dark"] .theme-btn .sun { display: block; }
#ptr {
  position: fixed; left: 50%; top: calc(env(safe-area-inset-top) + 8px); z-index: 3;
  transform: translate(-50%, -60px); opacity: 0; padding: 8px 14px; border-radius: 999px;
  background: var(--on); color: var(--on-ink); font-size: 14px; pointer-events: none;
}
#toast {
  position: fixed; left: 50%; bottom: calc(env(safe-area-inset-bottom) + 20px);
  transform: translateX(-50%); padding: 12px 18px; border-radius: 14px;
  background: var(--on); color: var(--on-ink); font-size: 15px; opacity: 0;
  transition: opacity 160ms; pointer-events: none;
}
#toast.show { opacity: 1; }
"""

# The light/dark toggle for the feed and reader headers. It holds both icons;
# CARD_CSS shows the mode it switches to (moon in light, sun in dark).
THEME_BUTTON = """\
<button class="icon-btn theme-btn" onclick="toggleTheme()" \
aria-label="Switch light or dark mode">\
<svg class="moon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" \
stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">\
<path d="M12 3a9 9 0 1 0 9 9 7 7 0 0 1-9-9z"/></svg>\
<svg class="sun" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" \
stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">\
<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4\
M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg></button>"""

ACTIONS_JS = """\
function toast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg; t.classList.add('show');
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('show'), 2200);
}
function toggleTheme() {
  const root = document.documentElement;
  const dark = root.dataset.theme
    ? root.dataset.theme === 'dark'
    : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('theme', root.dataset.theme); } catch (e) {}
}
async function post(id, path, body, method = 'POST') {
  const resp = await fetch(`/feed/${id}/${path}`, body === undefined ? {method} : {
    method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (!resp.ok) {
    let detail = resp.status;
    try { detail = (await resp.json()).detail || detail; } catch (e) {}
    throw new Error(detail);
  }
  return resp.json();
}
function press(btn, on, label) {
  btn.classList.toggle('on', on); btn.setAttribute('aria-pressed', on);
  if (label) { btn.setAttribute('aria-label', label); btn.title = label; }
}
// every copy of the story's card lights the one button of the collection the
// story is in (curated, broad or archive), or none (null)
function markFiled(id, section) {
  document.querySelectorAll(`.card[data-id="${id}"]`).forEach(card => {
    const own = card.dataset.section;
    card.querySelectorAll('.save')
      .forEach(b => press(b, section === own, section === own ? 'Saved' : 'Save'));
    card.querySelectorAll('.promote').forEach(b => press(b, section === 'curated'));
    card.querySelectorAll('.explore').forEach(b => press(b, section === 'broad'));
    card.querySelectorAll('.archive').forEach(b => press(b, section === 'archive',
      (section === 'archive' ? 'Archived' : 'Archive') + ', no effect on your feed'));
  });
}
// a tap on any lit button undoes the save: its link leaves Linkwarden
async function unsave(card) {
  try {
    await post(card.dataset.id, 'save', undefined, 'DELETE');
    markFiled(card.dataset.id, null);
    if (typeof updateAttach === 'function') updateAttach();
    toast('Save undone');
  } catch (e) { toast('Could not undo the save: ' + e.message); }
}
async function save(btn) {
  const card = btn.closest('.card');
  btn.disabled = true;
  if (btn.classList.contains('on')) { await unsave(card); btn.disabled = false; return; }
  try {
    // the reader chat's discussion goes along, as a PDF for Linkwarden
    const body = typeof saveBody === 'function' ? saveBody() : undefined;
    // the tab Save was pressed in decides the collection
    const result = await post(card.dataset.id, 'save', {...body, section: card.dataset.section});
    markFiled(card.dataset.id, card.dataset.section);
    if (typeof saved === 'function') saved(result);
  } catch (e) { toast('Could not save: ' + e.message); }
  finally { btn.disabled = false; }
}
async function promote(btn) {
  const card = btn.closest('.card');
  btn.disabled = true;
  if (btn.classList.contains('on')) { await unsave(card); btn.disabled = false; return; }
  try {
    await post(card.dataset.id, 'promote');
    markFiled(card.dataset.id, 'curated');
    if (typeof saved === 'function') saved({});
    toast('Now one of your main interests');
  } catch (e) { toast('Could not promote: ' + e.message); }
  finally { btn.disabled = false; }
}
async function explore(btn) {
  const card = btn.closest('.card');
  btn.disabled = true;
  if (btn.classList.contains('on')) { await unsave(card); btn.disabled = false; return; }
  try {
    await post(card.dataset.id, 'explore');
    markFiled(card.dataset.id, 'broad');
    if (typeof saved === 'function') saved({});
    toast('Saved to Exploring, less like this here');
  } catch (e) { toast('Could not save to Exploring: ' + e.message); }
  finally { btn.disabled = false; }
}
async function archive(btn) {
  const card = btn.closest('.card');
  btn.disabled = true;
  if (btn.classList.contains('on')) { await unsave(card); btn.disabled = false; return; }
  try {
    // the reader chat's discussion goes along, as a PDF for Linkwarden
    const body = typeof saveBody === 'function' ? saveBody() : undefined;
    const result = await post(card.dataset.id, 'archive', body);
    markFiled(card.dataset.id, 'archive');
    toast('Archived, no effect on your feed');
    // with a discussion: whether its PDF went along
    if (typeof saved === 'function') saved(result, 'Archived');
  } catch (e) { toast('Could not archive: ' + e.message); }
  finally { btn.disabled = false; }
}
async function vote(btn, value) {
  const card = btn.closest('.card');
  btn.disabled = true;
  try {
    await post(card.dataset.id, 'interest', {value, section: card.dataset.section});
    if (value === 'down') { card.setAttribute('data-down', ''); }
    else {
      btn.classList.add('on'); btn.setAttribute('aria-pressed', 'true');
      toast('More like this');
    }
  } catch (e) { toast('Could not record: ' + e.message); }
  finally { btn.disabled = false; }
}
"""


# The reader chat. The conversation lives in ``turns``, kept on the device
# (localStorage, per story, for CHAT_DAYS); each question sends it whole and
# the answer streams back as server-sent events. The server writes the
# answer as a job that outlives the page: an answer still pending when the
# page went away is fetched again by its job id when the story opens. Model
# text is escaped before the little Markdown it may use (paragraphs, lists,
# bold, http/https links) becomes markup.
# A read, not a glance: the text 20 s on screen (a visible tab, counted per
# second) or its middle scrolled into view. Reported once, with the tab the
# story came from.
LEARN_JS = r"""
(() => {
  const card = document.querySelector('.end .card');
  let sent = false, seconds = 0;
  function read() {
    if (sent) return;
    sent = true;
    clearInterval(timer);
    removeEventListener('scroll', scrolled);
    navigator.sendBeacon(`/read/${card.dataset.id}/opened?section=${card.dataset.section}`);
  }
  function scrolled() {
    const text = document.querySelector('.article:not([hidden])');
    const box = text && text.getBoundingClientRect();
    if (box && box.top + box.height / 2 < innerHeight) read();
  }
  const timer = setInterval(() => {
    if (document.visibilityState === 'visible' && ++seconds >= 20) read();
  }, 1000);
  addEventListener('scroll', scrolled, {passive: true});
})();
"""

# The model's Markdown as HTML, escaped before its few tags: the reader chat
# and the printed PDF both show answers with it.
LINKS_JS = r"""
// the original link, copied or handed to the share sheet (Reminders and the like)
async function copyLink(ev) {
  ev.preventDefault();
  const url = ev.currentTarget.getAttribute('href');
  try { await navigator.clipboard.writeText(url); } catch (e) {
    // plain HTTP has no clipboard API: copy from a hidden field
    const box = document.createElement('textarea');
    box.value = url; box.readOnly = true;
    box.style.position = 'fixed'; box.style.opacity = '0';
    document.body.append(box); box.select(); box.setSelectionRange(0, url.length);
    const copied = document.execCommand('copy'); box.remove();
    if (!copied) { toast('Could not copy the link'); return; }
  }
  toast('Link copied');
}
// a button, not a link: iOS closes the sheet again after a tap on a link
async function shareLink(ev) {
  const h1 = document.querySelector('h1:not([hidden])');
  const url = ev.currentTarget.dataset.url;
  try { await navigator.share({title: h1 ? h1.textContent : document.title, url}); } catch (e) {
    if (e.name !== 'AbortError') toast('Could not share the link');
  }
}
if (navigator.share) document.getElementById('share').hidden = false;
"""

FORMAT_JS = r"""
function esc(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}
function inline(s) {
  return esc(s)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      '<a href="$2" rel="noreferrer" target="_blank">$1</a>')
    .replace(/(^|[\s(])(https?:\/\/[^\s<)]*[^\s<).,;:!?])/g,
      '$1<a href="$2" rel="noreferrer" target="_blank">$2</a>');
}
function fmt(text) {
  return text.trim().split(/\n{2,}/).map(block => {
    const lines = block.split('\n');
    if (lines.every(l => /^\s*([-*]|\d+\.)\s+/.test(l))) {
      const tag = /^\s*\d+\./.test(lines[0]) ? 'ol' : 'ul';
      return `<${tag}>` + lines.map(l =>
        '<li>' + inline(l.replace(/^\s*([-*]|\d+\.)\s+/, '')) + '</li>').join('') + `</${tag}>`;
    }
    return '<p>' + lines.map(l => inline(l.replace(/^#{1,6}\s+/, ''))).join('<br>') + '</p>';
  }).join('');
}
"""

# Marker colours: see-through, so they read on the light and the dark theme
# and print like a highlighter pen on paper.
MARK_CSS = """\
mark.hl {
  color: inherit; border-radius: 3px; padding: 0.05em 0;
  -webkit-box-decoration-break: clone; box-decoration-break: clone;
  print-color-adjust: exact; -webkit-print-color-adjust: exact;
}
.hl-yellow { background: rgba(250, 204, 21, 0.45); }
.hl-green { background: rgba(74, 222, 128, 0.42); }
.hl-red { background: rgba(248, 113, 113, 0.45); }
"""

# Highlighter marks, shared by the reader and the printed PDF. A mark is
# {color, start, end, quote, prefix, suffix}; offsets count characters of the
# article's text without its figures (a picture that fails to load takes its
# caption along). A mark whose offsets no longer hold the quote is searched
# by its context, then by the quote alone if that is unique, else it is not
# drawn.
MARKS_JS = r"""
const HL_CONTEXT = 32;
function hlNodes(root) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
    acceptNode: n => n.nodeName === 'FIGURE' ? NodeFilter.FILTER_REJECT
      : n.nodeType === Node.TEXT_NODE ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP});
  const nodes = [];
  for (let n; (n = walker.nextNode());) nodes.push(n);
  return nodes;
}
function hlText(root) { return hlNodes(root).map(n => n.data).join(''); }
// the text offset of a selection boundary (node, offset)
function hlOffset(root, node, offset) {
  const at = document.createRange();
  at.setStart(node, offset);
  let pos = 0;
  for (const n of hlNodes(root)) {
    if (n === node) return pos + offset;
    if (at.comparePoint(n, 0) >= 0) return pos;
    pos += n.data.length;
  }
  return pos;
}
function hlLocate(text, m) {
  if (text.slice(m.start, m.end) === m.quote) return [m.start, m.end];
  let at = text.indexOf(m.prefix + m.quote + m.suffix);
  if (at >= 0) { at += m.prefix.length; return [at, at + m.quote.length]; }
  at = text.indexOf(m.quote);
  return at >= 0 && text.indexOf(m.quote, at + 1) < 0 ? [at, at + m.quote.length] : null;
}
function hlMake(text, color, start, end) {
  return {color, start, end, quote: text.slice(start, end),
    prefix: text.slice(Math.max(0, start - HL_CONTEXT), start),
    suffix: text.slice(end, end + HL_CONTEXT)};
}
// the marks with [start, end) cut out of them, plus a new mark there in color
function hlCut(text, marks, start, end, color) {
  const out = [];
  for (const m of marks) {
    if (m.end <= start || m.start >= end) { out.push(m); continue; }
    if (m.start < start) out.push(hlMake(text, m.color, m.start, start));
    if (m.end > end) out.push(hlMake(text, m.color, end, m.end));
  }
  if (color) out.push(hlMake(text, color, start, end));
  return out.sort((a, b) => a.start - b.start);
}
// the marks found in the text, and those that are not (kept, not drawn)
function hlFind(text, marks) {
  const found = [], lost = [];
  for (const m of marks) {
    const at = hlLocate(text, m);
    if (at && !found.some(f => f.start < at[1] && at[0] < f.end)) {
      found.push(hlMake(text, m.color, at[0], at[1]));
    } else lost.push(m);
  }
  return [found.sort((a, b) => a.start - b.start), lost];
}
function hlDraw(root, marks) {
  root.querySelectorAll('mark.hl').forEach(el => el.replaceWith(...el.childNodes));
  root.normalize();
  marks.forEach((m, i) => {
    const hits = [];
    let pos = 0;
    for (const n of hlNodes(root)) {
      const a = pos;
      pos += n.data.length;
      if (pos > m.start && a < m.end) {
        hits.push([n, Math.max(m.start - a, 0), Math.min(m.end, pos) - a]);
      }
    }
    for (const [n, s, e] of hits) {
      if (!n.data.slice(s, e).trim()) continue;  // the space between two blocks
      let node = n;
      if (s > 0) node = node.splitText(s);
      if (e - s < node.data.length) node.splitText(e - s);
      const mark = document.createElement('mark');
      mark.className = 'hl hl-' + m.color; mark.dataset.i = i;
      node.replaceWith(mark); mark.append(node);
    }
  });
}
"""

# The highlighter in the reader: select text, pick a colour (or the eraser)
# in the bar under the selection; a tap on a mark selects that mark. The
# marks of each text go to the server as a whole after every change.
HIGHLIGHT_JS = r"""
const hlStory = document.querySelector('.end .card').dataset.id;
const hlTexts = {};  // variant: {root, marks, lost}
{
  const kept = JSON.parse(document.getElementById('hl-data').textContent);
  document.querySelectorAll('.article[data-variant]').forEach(root => {
    const [marks, lost] = hlFind(hlText(root), kept[root.dataset.variant] || []);
    hlTexts[root.dataset.variant] = {root, marks, lost};
    hlDraw(root, marks);
  });
}
const hlBar = document.getElementById('hlbar');
let hlSel = null;  // {v, start, end}: what the bar acts on
function hlShow(rect) {
  hlBar.hidden = false;
  const w = hlBar.offsetWidth, h = hlBar.offsetHeight;
  // under the selection: the phone's own menu sits above it
  let top = rect.bottom + 10;
  if (top + h > innerHeight - 8) top = Math.max(8, rect.top - h - 10);
  hlBar.style.top = top + 'px';
  const left = Math.max(8, rect.left + rect.width / 2 - w / 2);
  hlBar.style.left = Math.min(left, innerWidth - w - 8) + 'px';
}
function hlHide() { hlBar.hidden = true; hlSel = null; }
document.addEventListener('selectionchange', () => {
  const sel = getSelection();
  if (!sel.rangeCount || sel.isCollapsed) { if (hlSel && !hlSel.tap) hlHide(); return; }
  const range = sel.getRangeAt(0);
  const t = Object.entries(hlTexts).find(([, t]) => !t.root.hidden
    && t.root.contains(range.startContainer) && t.root.contains(range.endContainer));
  if (!t) { hlHide(); return; }
  const [v, {root}] = t, text = hlText(root);
  let start = hlOffset(root, range.startContainer, range.startOffset);
  let end = hlOffset(root, range.endContainer, range.endOffset);
  while (start < end && /\s/.test(text[start])) start++;
  while (end > start && /\s/.test(text[end - 1])) end--;
  if (start === end) { hlHide(); return; }
  hlSel = {v, start, end};
  hlShow(range.getBoundingClientRect());
});
document.addEventListener('click', ev => {
  const mark = ev.target.closest && ev.target.closest('mark.hl');
  if (!mark || !getSelection().isCollapsed) return;
  const v = mark.closest('.article').dataset.variant, m = hlTexts[v].marks[+mark.dataset.i];
  hlSel = {v, start: m.start, end: m.end, tap: true};
  hlShow(mark.getBoundingClientRect());
});
document.addEventListener('pointerdown', ev => {
  if (hlSel && hlSel.tap && !hlBar.contains(ev.target)) hlHide();
});
// the bar follows a selection; a tapped mark's bar goes
addEventListener('scroll', () => {
  if (hlBar.hidden) return;
  const sel = getSelection();
  if (hlSel && !hlSel.tap && sel.rangeCount && !sel.isCollapsed) {
    hlShow(sel.getRangeAt(0).getBoundingClientRect());
  } else hlHide();
}, {passive: true});
// pointerdown, before the tap can take the selection away; click for keys
function hlPress(ev, color) {
  if (ev.type === 'click' && ev.detail !== 0) return;
  ev.preventDefault();
  if (!hlSel) return;
  const {v, start, end} = hlSel, t = hlTexts[v];
  t.marks = hlCut(hlText(t.root), t.marks, start, end, color);
  hlDraw(t.root, t.marks);
  getSelection().removeAllRanges();
  hlHide();
  hlStore(v);
}
async function hlStore(v) {
  const t = hlTexts[v];
  try {
    const resp = await fetch(`/read/${hlStory}/highlights`, {
      method: 'PUT', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({variant: v, marks: [...t.marks, ...t.lost]})});
    if (!resp.ok) throw new Error(resp.status);
    if (typeof pdfChanged === 'function') pdfChanged();
  } catch (e) { toast('Could not keep the highlight: ' + e.message); }
}
"""

# With Linkwarden: Save sends the discussion and the text on screen along,
# and the server prints the PDF of the reader view with its highlights.
# "Update PDF" offers a new print of a saved story whose highlights changed
# or whose discussion grew since its PDF.
PDF_JS = r"""
const pdfState = JSON.parse(document.getElementById('pdf-data').textContent);
const pdfStory = document.querySelector('.end .card').dataset.id;
function chatTurns() { return typeof turns === 'undefined' ? [] : turns; }
function shownVariant() {
  const shown = document.querySelector('.article[data-variant]:not([hidden])');
  return shown ? shown.dataset.variant : 'orig';
}
// the PDF goes to the story's link where it is filed: Save or Archive
function filedIn() {
  const on = sel => document.querySelector(sel).classList.contains('on');
  return on('.end .save') ? 'save' : on('.end .archive') ? 'archive' : null;
}
function updateAttach() {
  const btn = document.getElementById('attach');
  btn.hidden = !(filedIn() && (pdfState.stale || chatTurns().length > (pdfState.turns || 0)));
}
function pdfChanged() { pdfState.stale = true; updateAttach(); }
function saveBody() { return {discussion: chatTurns(), variant: shownVariant()}; }
function pdfAttached() { pdfState.turns = chatTurns().length; pdfState.stale = false; }
function saved(result, done = 'Saved') {
  if (result.attached === true) { pdfAttached(); toast(done + ', with a PDF in Linkwarden'); }
  else if (result.attached === false) toast(done + ', but the PDF could not be attached');
  updateAttach();
}
async function attach(btn) {
  // the discussion lives on the device that had it: don't drop it unasked
  if (chatTurns().length < (pdfState.turns || 0) && !confirm(
    'The PDF in Linkwarden holds a discussion that is not on this device. '
    + 'Update it without that discussion?')) return;
  btn.disabled = true;
  try {
    // Save would move an archived story out of Archive
    const result = await post(pdfStory, filedIn(), saveBody());
    if (result.attached) { pdfAttached(); toast('PDF updated in Linkwarden'); }
    else toast('Could not update the PDF');
  } catch (e) { toast('Could not update the PDF: ' + e.message); }
  finally { btn.disabled = false; updateAttach(); }
}
"""

CHAT_JS = r"""
const turns = [];
const chatId = document.querySelector('.end .card').dataset.id;
const CHAT_KEY = 'chat:' + chatId, CHAT_DAYS = 30, CHAT_KEEP = 50;
const SECOND = document.getElementById('chat').dataset.second;
let pending = null;  // {question, job} or {check, job}: the answer the server is writing
function store() {
  try {
    if (turns.length || pending) {
      localStorage.setItem(CHAT_KEY,
        JSON.stringify({turns, pending, at: Date.now()}));
    } else localStorage.removeItem(CHAT_KEY);
  } catch (e) {}
}
// discussions older than CHAT_DAYS go, and all but the newest CHAT_KEEP
function pruneChats() {
  try {
    const chats = [];
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (!key.startsWith('chat:')) continue;
      let at = 0;
      try { at = JSON.parse(localStorage.getItem(key)).at || 0; } catch (e) {}
      chats.push([at, key]);
    }
    chats.sort((a, b) => b[0] - a[0]);
    const old = Date.now() - CHAT_DAYS * 864e5;
    chats.forEach(([at, key], i) => {
      if (i >= CHAT_KEEP || at < old) localStorage.removeItem(key);
    });
  } catch (e) {}
}
function addTurn(cls) {
  const el = document.createElement('div');
  el.className = 'turn ' + cls;
  document.getElementById('turns').append(el);
  return el;
}
function labelSecond(el, model) {
  el.classList.add('second');
  let who = el.querySelector('.who');
  if (!who) { who = document.createElement('div'); who.className = 'who'; el.prepend(who); }
  who.textContent = 'Second opinion · ' + model;
}
// "Check answers" when there is an answer no second opinion has followed
function updateCheck() {
  const last = turns[turns.length - 1];
  const btn = document.getElementById('check');
  btn.hidden = !(SECOND && last && last.role === 'assistant' && !last.by);
  btn.disabled = document.getElementById('send').disabled;
}
async function check() {
  if (document.getElementById('send').disabled) return;
  pending = {check: true, job: null}; store();
  await answer(fetch(`/read/${chatId}/check`, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({messages: turns, lang: chatLang()})}));
}
// an answer's searches and stored notes, above its text
function toolBox(el) {
  let box = el.querySelector('.searches');
  if (!box) {
    box = document.createElement('div'); box.className = 'searches';
    const who = el.querySelector('.who');  // a second opinion's label stays on top
    if (who) who.after(box); else el.prepend(box);
  }
  return box;
}
function showSearch(el, search) {
  const box = toolBox(el);
  const row = document.createElement('div');
  row.textContent = 'Searched: ' + search.query;
  for (const r of search.results) {
    const a = document.createElement('a');
    a.href = r.url; a.rel = 'noreferrer'; a.target = '_blank';
    a.textContent = r.title || r.url;
    row.append(a);
  }
  box.append(row);
}
function showRemembered(el, note, ok = true) {
  const box = toolBox(el);
  const row = document.createElement('div');
  row.textContent = (ok ? 'Remembered: ' : 'Could not remember: ') + note;
  box.append(row);
}
function chatLang() {
  const shown = document.querySelector('.article[data-lang]:not([hidden])');
  return shown ? shown.dataset.lang : null;
}
function askKey(ev) {
  // Enter sends on a keyboard; on a phone it is a new line
  const keyboard = matchMedia('(pointer: fine)').matches;
  if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing && keyboard) {
    ev.preventDefault(); ev.target.form.requestSubmit();
  }
}
async function ask(ev) {
  ev.preventDefault();
  const box = document.getElementById('question'), send = document.getElementById('send');
  const question = box.value.trim();
  if (!question || send.disabled) return;
  // the question field keeps the focus, so a phone keeps its keyboard open
  box.focus({preventScroll: true});
  const mine = addTurn('user'); mine.textContent = question;
  box.value = '';
  const history = turns.map(t => ({role: t.role, content: t.content, by: t.by,
                                   searches: t.searches, remembered: t.remembered}));
  history.push({role: 'user', content: question});
  pending = {question, job: null}; store();
  await answer(fetch(`/read/${chatId}/chat`, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({messages: history, lang: chatLang()})}));
}
function follow() { return fetch(`/read/${chatId}/chat/${pending.job}`, {cache: 'no-store'}); }
// One answer, from the POST that asks or the GET that fetches it again.
// When only the line breaks, the server goes on writing: follow it once
// more, and if that fails too keep it pending for the next visit.
async function answer(request, retry = true) {
  const box = document.getElementById('question'), send = document.getElementById('send');
  send.disabled = true; updateCheck();
  const checking = Boolean(pending.check);
  const bot = addTurn('bot'), text = document.createElement('div');
  text.className = 'text'; text.innerHTML = '<p class="wait">Thinking…</p>'; bot.append(text);
  if (checking) labelSecond(bot, SECOND);
  const reply = {role: 'assistant', content: '', searches: [], remembered: []};
  let failed = false, done = false, gone = false;
  try {
    const resp = await request;
    gone = resp.status === 404;
    if (!resp.ok || !resp.body) throw new Error(resp.status);
    const reader = resp.body.getReader(), decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const {value, done: end} = await reader.read();
      if (end) break;
      buffer += decoder.decode(value, {stream: true});
      let cut;
      while ((cut = buffer.indexOf('\n\n')) >= 0) {
        const line = buffer.slice(0, cut); buffer = buffer.slice(cut + 2);
        if (!line.startsWith('data: ')) continue;
        const event = JSON.parse(line.slice(6));
        if (event.type === 'job') {
          pending.job = event.id; store();
        } else if (event.type === 'by') {
          reply.by = event.model; labelSecond(bot, event.model);
        } else if (event.type === 'text') {
          reply.content += event.text; text.innerHTML = fmt(reply.content);
        } else if (event.type === 'search') {
          reply.searches.push({query: event.query, results: event.results});
          showSearch(bot, event);
          if (!reply.content) text.innerHTML = '<p class="wait">Reading the results…</p>';
        } else if (event.type === 'remember') {
          if (event.ok) reply.remembered.push(event.note);
          showRemembered(bot, event.note, event.ok);
        } else if (event.type === 'error') { failed = true; }
        else if (event.type === 'done') { done = true; }
      }
    }
  } catch (e) {}
  if (!done && !gone && pending.job && retry) {
    bot.remove();
    return answer(follow(), false);
  }
  const question = pending.question;
  if (done && !failed && reply.content.trim()) {
    if (checking) turns.push(reply); else turns.push({role: 'user', content: question}, reply);
    pending = null;
    if (typeof updateAttach === 'function') updateAttach();
  } else if (checking) {
    text.innerHTML = '<p class="failed">No second opinion came back. Try again?</p>';
    if (done || gone || !pending.job) pending = null;
  } else {
    text.innerHTML = '<p class="failed">No answer came back. Ask again?</p>';
    if (!box.value) box.value = question;
    if (done || gone || !pending.job) pending = null;
  }
  store();
  send.disabled = false; updateCheck();
}
// the discussion kept on this device, and an answer still pending
function restoreChat() {
  pruneChats();
  let kept = null;
  try { kept = JSON.parse(localStorage.getItem(CHAT_KEY)); } catch (e) {}
  if (!kept) { updateCheck(); return; }
  for (const turn of kept.turns || []) {
    turns.push(turn);
    const el = addTurn(turn.role === 'user' ? 'user' : 'bot');
    if (turn.role === 'user') { el.textContent = turn.content; continue; }
    const text = document.createElement('div');
    text.className = 'text'; text.innerHTML = fmt(turn.content); el.append(text);
    for (const search of turn.searches || []) showSearch(el, search);
    for (const note of turn.remembered || []) showRemembered(el, note);
    if (turn.by) labelSecond(el, turn.by);
  }
  if (typeof updateAttach === 'function') updateAttach();
  updateCheck();
  pending = kept.pending || null;
  if (pending && pending.job) {
    if (!pending.check) addTurn('user').textContent = pending.question;
    answer(follow());
  } else if (pending && pending.check) {
    pending = null; store();
  } else if (pending) {
    // asked, but the page went before the server took it on
    document.getElementById('question').value = pending.question;
    pending = null; store();
  }
}
restoreChat();
// a page brought back from the back/forward cache has a stale chat
addEventListener('pageshow', e => { if (e.persisted && pending) location.reload(); });
"""


_PAGE = """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
__HEAD__
<title>aiblinx</title>
<script>
// before first paint: a tab remembered in the fragment is shown straight
// away (CSS below), instead of flashing "For you" until the body script runs
if (['broad', 'saved'].includes(location.hash.slice(1))) {
  document.documentElement.dataset.tab = location.hash.slice(1);
}
// in <head>: a cached image can fire onload/onerror before the body script runs
function dropImg(img) { (img.closest('.hero-link') || img).remove(); }
function checkImg(img) {
  // logos and banners are not title pictures
  if (img.naturalWidth < 200 || img.naturalWidth / img.naturalHeight > 3) dropImg(img);
}
</script>
<style>
__THEME__* { box-sizing: border-box; }
__CARD__header {
  position: sticky; top: 0; z-index: 2; background: var(--bar);
  -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
  padding: calc(env(safe-area-inset-top) + 12px) 12px 12px;
}
.bar { max-width: 640px; margin: 0 auto; display: flex; align-items: center; gap: 6px; }
.logo { font-size: 22px; margin-right: auto; }
.tabs { display: flex; gap: 4px; padding: 3px; border-radius: 999px; background: var(--card); }
.tabs button {
  width: 44px; height: 38px; padding: 0; border: 0; border-radius: 999px;
  display: grid; place-items: center;
  background: transparent; color: var(--muted); cursor: pointer;
}
.tabs button[aria-selected="true"] { background: var(--on); color: var(--on-ink); }
.icon-btn {
  width: 42px; height: 42px; flex-shrink: 0; border: 0; border-radius: 999px;
  background: var(--card);
  color: var(--ink); display: grid; place-items: center; cursor: pointer;
}
main {
  max-width: 640px; margin: 0 auto;
  padding: 6px 12px calc(env(safe-area-inset-bottom) + 40px);
}
.panel { display: flex; flex-direction: column; gap: 14px; }
.panel[hidden] { display: none; }
:root[data-tab] #curated { display: none; }
:root[data-tab="broad"] #broad, :root[data-tab="saved"] #saved { display: flex; }
:root[data-tab] .tabs button[data-panel="curated"] { background: transparent; color: var(--muted); }
:root[data-tab="broad"] .tabs button[data-panel="broad"],
:root[data-tab="saved"] .icon-btn[data-panel="saved"] {
  background: var(--on); color: var(--on-ink);
}
details.topics { border-radius: 24px; background: var(--card); padding: 16px 18px; }
details.topics summary { cursor: pointer; font-weight: 600; min-height: 28px; }
.topics p { color: var(--muted); font-size: 14px; }
label.topic {
  display: inline-flex; align-items: center; gap: 6px; margin: 6px 14px 6px 0; font-size: 15px;
}
.empty { text-align: center; color: var(--muted); padding: 48px 16px; }
.empty.start {
  text-align: left; padding: 22px 20px; border-radius: 24px; background: var(--card);
  color: var(--ink); display: flex; flex-direction: column; gap: 10px;
}
.empty.start h2 { font-size: 22px; }
.empty.start p { margin: 0; font-size: 17px; line-height: 1.45; color: var(--muted); }
.setup-link {
  align-self: flex-start; display: inline-flex; align-items: center; min-height: 48px;
  padding: 0 18px; border-radius: 16px; background: var(--on); color: var(--on-ink);
  text-decoration: none; font-size: 15px; margin-top: 4px;
}
.panel-foot { margin: 0 6px; font-size: 14px; }
.panel-foot a { color: var(--muted); }
.icon-btn[aria-selected="true"] { background: var(--on); color: var(--on-ink); }
.saved-head { padding: 8px 6px 0; display: flex; flex-direction: column; gap: 4px; }
.saved-head p { margin: 0; color: var(--muted); font-size: 14px; }
.saved-list {
  list-style: none; margin: 0; padding: 0; border-radius: 24px; background: var(--card);
}
.saved-list li {
  padding: 14px 18px; border-bottom: 1px solid var(--line); display: flex;
  flex-direction: column; gap: 3px;
}
.saved-list li:last-child { border-bottom: 0; }
.saved-list a {
  color: var(--ink); font-weight: 600; font-size: 16px; line-height: 1.3; text-decoration: none;
}
.saved-list span { color: var(--muted); font-size: 13px; }
.saved-list span a { color: inherit; font: inherit; text-decoration: underline; }
.saved-list p { margin: 4px 0 0; color: var(--muted); font-size: 14px; line-height: 1.4; }
.find input {
  width: 100%; height: 48px; padding: 0 18px; border: 0; border-radius: 999px;
  background: var(--card); color: var(--ink); font: inherit; font-size: 16px;
}
.find-note { margin: 0 6px; color: var(--muted); font-size: 14px; }
@media (min-width: 700px) { main { padding-top: 16px; } .panel { gap: 20px; } }
</style>
</head>
<body>
<header>
  <div class="bar">
    <div class="logo wordmark" aria-label="aiblinx">aib<b>linx</b></div>
    <div class="tabs" role="tablist">
      <button role="tab" aria-selected="__SEL_CURATED__" data-panel="curated" onclick="tab(this)"
        aria-label="For you" title="For you">\
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" \
stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">\
<path d="M12 20s-7.5-4.6-7.5-10.2A4.3 4.3 0 0 1 12 7.2a4.3 4.3 0 0 1 7.5 2.6\
C19.5 15.4 12 20 12 20z"/></svg></button>
      <button role="tab" aria-selected="__SEL_BROAD__" data-panel="broad" onclick="tab(this)"
        aria-label="Exploring" title="Exploring">\
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" \
stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">\
<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.6 2.6 3.8 5.6 3.8 9s-1.2 6.4-3.8 9\
M12 3c-2.6 2.6-3.8 5.6-3.8 9s1.2 6.4 3.8 9"/></svg></button>
    </div>
    <button class="icon-btn" data-panel="saved" aria-selected="false" onclick="tab(this)"
      aria-label="Saved stories">\
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" \
stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">\
<path d="M6 3h12a1 1 0 0 1 1 1v17l-7-4-7 4V4a1 1 0 0 1 1-1z"/></svg></button>
    __THEMEBTN__
  </div>
</header>
<main>
<section class="panel" id="curated"__HID_CURATED__>
__CURATED__
</section>
<section class="panel" id="broad"__HID_BROAD__>
__BROAD__
<details class="topics">
  <summary>Exploring topics (__TOPICS_SELECTED__ selected)</summary>
  <p>Selected topics feed this section. Pick a few outside your usual interests.</p>
  __TOPICS__
</details>
</section>
<section class="panel" id="saved" hidden>
__FIND__<div class="panel" id="saved-all">
<div class="saved-head"><h2>Saved · __SAVED_COUNT__</h2><p>__SAVED_NOTE__</p></div>
__SAVED__
</div>
<p class="panel-foot"><a href="/setup">Setup: imports, topics and connections</a></p>
</section>
</main>
<div id="toast" role="status" aria-live="polite"></div>
<div id="ptr" aria-hidden="true">Pull to refresh</div>
<script>
__ACTIONS__// The home-screen app resumes this page instead of loading it again, so it
// checks for a newer daily feed whenever it comes back, and reloads only
// then (a reload keeps the tab: it is in the fragment).
const CYCLE = __CYCLE__;
async function checkFresh() {
  try {
    const resp = await fetch('/feed/version', {cache: 'no-store'});
    if (resp.ok && (await resp.json()).cycle !== CYCLE) location.reload();
  } catch (e) {}
}
addEventListener('pageshow', e => { if (e.persisted) checkFresh(); });
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') checkFresh();
});
// Pull to refresh: standalone web apps on iOS have none of their own.
if (navigator.standalone || matchMedia('(display-mode: standalone)').matches) {
  const ptr = document.getElementById('ptr');
  const PULL = 80;
  let startY = null, pulled = 0;
  addEventListener('touchstart', e => {
    startY = scrollY <= 0 ? e.touches[0].clientY : null;
  }, {passive: true});
  addEventListener('touchmove', e => {
    if (startY === null) return;
    pulled = Math.max(0, e.touches[0].clientY - startY);
    ptr.textContent = pulled > PULL ? 'Release to refresh' : 'Pull to refresh';
    ptr.style.transform = `translate(-50%, ${Math.min(pulled, PULL * 1.5) - 60}px)`;
    ptr.style.opacity = Math.min(1, pulled / PULL);
  }, {passive: true});
  addEventListener('touchend', () => {
    if (startY !== null && pulled > PULL) {
      ptr.textContent = 'Refreshing…';
      location.reload();
      return;
    }
    startY = null; pulled = 0;
    ptr.style.transform = ''; ptr.style.opacity = '';
  });
}
function tab(btn, restoring) {
  document.querySelectorAll('[data-panel]').forEach(b => {
    const on = b === btn;
    b.setAttribute('aria-selected', on);
    document.getElementById(b.dataset.panel).hidden = !on;
  });
  // the open tab lives in the URL fragment, so a reload keeps it; the
  // fragment never reaches the server
  delete document.documentElement.dataset.tab;  // hidden attributes rule from here
  const panel = btn.dataset.panel;
  history.replaceState(null, '', panel === 'curated' ? location.pathname : '#' + panel);
  if (!restoring) window.scrollTo(0, 0);
}
if (['broad', 'saved'].includes(location.hash.slice(1))) {
  tab(document.querySelector(`[data-panel="${location.hash.slice(1)}"]`), true);
}
// Find a saved story: the results take the place of the Saved list until
// the box is cleared.
const NEW_TAB = __NEW_TAB__;
function findLink(href, text) {
  const a = document.createElement('a');
  a.href = href || '#'; a.rel = 'noreferrer'; a.textContent = text;
  if (NEW_TAB) a.target = '_blank';
  return a;
}
async function findSaved(ev) {
  ev.preventDefault();
  const box = document.getElementById('find-q'), q = box.value.trim();
  if (ev.type === 'submit') box.blur();  // a phone puts its keyboard away
  const out = document.getElementById('find-out');
  const all = document.getElementById('saved-all');
  out.hidden = !q; all.hidden = !!q;
  if (!q) return;
  const note = text => {
    const p = document.createElement('p');
    p.className = 'empty'; p.textContent = text;
    out.replaceChildren(p);
  };
  note('Searching…');
  try {
    const resp = await fetch('/find?q=' + encodeURIComponent(q), {cache: 'no-store'});
    if (!resp.ok) throw new Error(resp.status);
    const data = await resp.json();
    if (box.value.trim() !== q) return;  // a newer search is on its way
    if (!data.results.length) return note('Nothing found.');
    const list = document.createElement('ul');
    list.className = 'saved-list';
    for (const r of data.results) {
      const li = document.createElement('li');
      li.append(findLink(r.url && '/read/link/' + r.linkwarden_id, r.title));
      const meta = document.createElement('span');
      meta.append([r.host, r.saved_at, r.collection].filter(Boolean).join(' · ') + ' · ',
        findLink(r.linkwarden_url, 'Linkwarden'));
      li.append(meta);
      if (r.excerpt) {
        const p = document.createElement('p');
        p.textContent = r.excerpt;
        li.append(p);
      }
      list.append(li);
    }
    out.replaceChildren(list);
    if (!data.semantic) {
      const p = document.createElement('p');
      p.className = 'find-note';
      p.textContent = 'Search by meaning is not available right now: these are word matches only.';
      out.prepend(p);
    }
  } catch (e) { note('The search failed. Try again.'); }
}
async function topic(box) {
  box.disabled = true;
  try {
    const resp = await fetch(`/topics/${encodeURIComponent(box.dataset.name)}`, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({selected: box.checked})});
    if (!resp.ok) throw new Error(resp.status);
  } catch (e) { box.checked = !box.checked; toast('Could not update topic'); }
  finally { box.disabled = false; }
}
</script>
</body>
</html>
"""


_READER = """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="referrer" content="no-referrer">
__HEAD__
<title>__TITLE__ · aiblinx</title>
<script>
function dropImg(img) { (img.closest('.hero-link') || img).remove(); }
function checkImg(img) {
  if (img.naturalWidth < 200 || img.naturalWidth / img.naturalHeight > 3) dropImg(img);
}
// a picture in the text goes with its caption when it fails to load or is
// an icon
function dropFig(img) { img.closest('figure').remove(); }
function checkFig(img) { if (img.naturalWidth < 200) dropFig(img); }
// the article text size (A- / A+) is a per-device preference, applied before
// first paint so the text never jumps
const SIZES = [15, 17, 19, 21, 23, 25, 27];
let size = 19;
try { const s = +localStorage.getItem('readerSize'); if (SIZES.includes(s)) size = s; }
catch (e) {}
document.documentElement.style.setProperty('--reader-size', size + 'px');
function fontSize(step) {
  size = SIZES[Math.min(SIZES.length - 1, Math.max(0, SIZES.indexOf(size) + step))];
  document.documentElement.style.setProperty('--reader-size', size + 'px');
  try { localStorage.setItem('readerSize', size); } catch (e) {}
  sizeButtons();
}
function sizeButtons() {
  document.getElementById('smaller').disabled = size === SIZES[0];
  document.getElementById('larger').disabled = size === SIZES[SIZES.length - 1];
}
// DE / EN: swap the article and its translation in place; nothing is saved,
// every article opens in its own language
function switchLang(btn) {
  const show = btn.textContent.toLowerCase();
  document.querySelectorAll('[data-lang]').forEach(el => { el.hidden = el.dataset.lang !== show; });
  const next = show === 'de' ? 'en' : 'de';
  btn.textContent = next.toUpperCase();
  btn.setAttribute('aria-label', next === 'de' ? 'Read in German' : 'Read in English');
}
function back() {
  // back to the feed in history (keeps its scroll position); /ui if opened directly
  if (history.length > 1) history.back(); else location.href = '/ui';
}
</script>
<style>
__THEME__* { box-sizing: border-box; }
__CARD__header {
  position: sticky; top: 0; z-index: 2; background: var(--bar);
  -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
  padding: calc(env(safe-area-inset-top) + 12px) 12px 12px;
}
.bar { max-width: 640px; margin: 0 auto; display: flex; align-items: center; gap: 6px; }
.logo { font-size: 22px; margin-right: auto; }
.icon-btn {
  width: 42px; height: 42px; flex-shrink: 0; border: 0; border-radius: 999px;
  background: var(--card); color: var(--ink); display: grid; place-items: center;
  cursor: pointer;
}
main {
  max-width: 640px; margin: 0 auto;
  padding: 10px 18px calc(env(safe-area-inset-bottom) + 40px);
}
.hero { border-radius: 18px; margin: 16px 0 2px; }
h1 { margin: 12px 0 0; font-size: 30px; line-height: 1.15; font-weight: 720;
  letter-spacing: -0.015em; }
.icon-btn:disabled { opacity: 0.4; cursor: default; }
.icon-btn.size { width: 38px; font: 700 15px var(--font-head); }
.icon-btn.size.up { font-size: 19px; }
.article {
  margin-top: 16px; font-size: var(--reader-size, 19px); line-height: 1.62;
  overflow-wrap: break-word;
}
.article p, .article ul, .article ol, .article blockquote, .article pre { margin: 0 0 1em; }
.article h2 { font-size: 1.21em; margin: 1.4em 0 0.5em; }
.article h3 { font-size: 1.05em; margin: 1.3em 0 0.4em; }
.article figure { margin: 1.4em 0; }
.article figure img {
  display: block; max-width: 100%; height: auto; margin: 0 auto; border-radius: 12px;
  background: var(--img);
}
.article figcaption {
  margin-top: 0.5em; font-size: 0.79em; line-height: 1.45; color: var(--muted);
}
.article blockquote { padding-left: 16px; border-left: 3px solid var(--line); color: var(--muted); }
.article pre {
  padding: 12px 14px; border-radius: 12px; background: var(--chip); overflow-x: auto;
  font-size: 0.79em; line-height: 1.45;
}
/* plain text: monospace, but wrapped to the screen; each <span> is a
   paragraph or list item whose wrapped lines start at column --h */
.article .plain {
  margin: 0 0 1em; font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 0.84em; line-height: 1.5; white-space: pre-wrap; overflow-wrap: anywhere;
}
.article .plain span {
  display: block; padding-left: calc(var(--h, 0) * 1ch); text-indent: calc(var(--h, 0) * -1ch);
}
.article .plain span:empty { height: 1.5em; }
.article .plain .rule { white-space: pre; overflow: hidden; }
/* an ASCII diagram redrawn as SVG: as wide as the screen, not wider than a page */
.article .diagram svg {
  display: block; width: 100%; max-width: 480px; height: auto; margin: 0 auto;
  color: var(--ink);
}
.article .diagram-error svg { color: var(--muted); }
main > .meta .chip { background: var(--card); }  /* on the page, not a card */
.sources { margin: -6px 0 14px; font-size: 13px; color: var(--muted); }
.sources span + span::before { content: "·"; margin: 0 8px; }
.sources a { color: inherit; }
.sources a.walled { background: #E8636A; color: #FFFFFF; text-decoration: none; }  /* CI coral */
.paywall { margin: 20px 0 0; font-size: 15px; color: var(--muted); }
.article .lead { font-size: 1.05em; line-height: 1.5; }
.article .video-info { margin: -4px 0 0; font-size: 0.79em; color: var(--muted); }
.article .player {
  display: block; width: 100%; aspect-ratio: 16 / 9; border-radius: 18px; background: #000;
  margin: 0 0 12px;
}
.chat {
  margin-top: 28px; padding: 16px; border-radius: 24px; background: var(--card);
  display: flex; flex-direction: column; gap: 12px;
}
.chat h2 { margin: 0; font-size: 19px; }
.turns { display: flex; flex-direction: column; gap: 10px; }
.turns:empty { display: none; }
/* the chat follows the article's A- / A+ size */
.turn { font-size: var(--reader-size, 19px); line-height: 1.55; overflow-wrap: break-word; }
.turn p, .turn ul, .turn ol { margin: 0 0 0.6em; }
.turn > :last-child, .turn .text > :last-child { margin-bottom: 0; }
.turn.user {
  align-self: flex-end; max-width: 88%; padding: 10px 14px; border-radius: 18px;
  background: var(--chip); white-space: pre-wrap;
}
.turn.bot a { color: var(--accent); }
.turn.bot .wait, .turn.bot .failed { color: var(--muted); }
.searches { margin: 0 0 8px; font-size: 0.72em; color: var(--muted); }
.searches div { margin-bottom: 4px; }
.searches a { color: var(--muted); display: block; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.ask { display: flex; gap: 8px; align-items: flex-end; }
.ask textarea {
  flex: 1; min-height: 48px; max-height: 40vh; resize: vertical; padding: 12px 14px;
  border: 1px solid var(--line); border-radius: 16px; background: var(--bg); color: var(--ink);
  /* iOS zooms into a field with text under 16 px */
  font: inherit; font-size: max(16px, var(--reader-size, 19px)); line-height: 1.4;
}
.ask button, .attach {
  height: 48px; border: 0; border-radius: 16px; background: var(--btn); color: var(--btn-ink);
  cursor: pointer; font: inherit; font-size: 15px;
}
.ask button { width: 56px; flex-shrink: 0; display: grid; place-items: center; }
.ask button:disabled, .attach:disabled, .check:disabled { opacity: 0.6; }
.check {
  align-self: flex-start; height: 40px; padding: 0 14px; border: 0; border-radius: 14px;
  background: var(--btn); color: var(--btn-ink); cursor: pointer; font: inherit; font-size: 14px;
}
.check[hidden] { display: none; }
.turn.second { border-left: 3px solid var(--accent); padding-left: 12px; }
.turn .who { font-size: 0.72em; color: var(--muted); margin-bottom: 4px; }
.attach { background: var(--save-on); color: var(--save-on-ink); padding: 0 16px; }
__MARKCSS__.hlbar {
  position: fixed; z-index: 5; display: flex; gap: 8px; padding: 8px; border-radius: 999px;
  background: var(--card); box-shadow: 0 6px 24px rgba(0, 0, 0, 0.22);
}
.hlbar[hidden] { display: none; }
.hlbar button {
  width: 36px; height: 36px; border-radius: 999px; border: 2px solid var(--line);
  cursor: pointer; display: grid; place-items: center; color: var(--ink);
}
.hlbar .erase { background: var(--bg); }
.chat-note { margin: 0; font-size: 13px; color: var(--muted); }
.end { margin-top: 28px; display: flex; flex-direction: column; gap: 14px; }
.end .card .actions { padding: 12px; }
.original { color: var(--muted); font-size: 15px; margin: 0 6px; }
.links { display: flex; flex-wrap: wrap; gap: 10px 18px; }
button.original {
  background: none; border: 0; padding: 0; font: inherit; font-size: 15px;
  text-decoration: underline; cursor: pointer;
}
</style>
</head>
<body>
<header>
  <div class="bar">
    <button class="icon-btn" onclick="back()" aria-label="Back to the feed">\
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" \
stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">\
<path d="M15 5l-7 7 7 7"/></svg></button>
    <div class="logo wordmark" aria-label="aiblinx">aib<b>linx</b></div>
    <button class="icon-btn size" id="smaller" onclick="fontSize(-1)" \
aria-label="Smaller text">A−</button>
    <button class="icon-btn size up" id="larger" onclick="fontSize(1)" \
aria-label="Larger text">A+</button>
    __LANGBTN__
    __THEMEBTN__
  </div>
</header>
<main>
<div class="meta">__META__</div>
__HEADLINE__
__SOURCES__
__FIGURE__
__BODY__
__PAYWALL__
__CHAT__
<div class="end">
  __ATTACH__
  <article class="card" data-id="__ID__" data-section="__SECTION__">
    <div class="gone">Less like this, noted.</div>
    <div class="body">__ACTIONBAR__</div>
  </article>
  <div class="links">
    <a class="original" href="__URL__" rel="noreferrer">Open the original page ↗</a>
    <a class="original" href="__URL__" onclick="copyLink(event)">Copy the link</a>
    <button type="button" class="original" data-url="__URL__" id="share" \
onclick="shareLink(event)" hidden>Share…</button>
  </div>
</div>
</main>
<div id="toast" role="status" aria-live="polite"></div>
__HLBAR__
__DATA__
<script>
__ACTIONS__sizeButtons();
__LINKSJS__
__HLJS__
__PDFJS__
__CHATJS__
__LEARNJS__
</script>
</body>
</html>
"""
