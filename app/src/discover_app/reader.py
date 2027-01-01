"""Reader view: an article's main text on an aiblinx page, opened in place of
the publisher's page.

The server fetches the page and trafilatura extracts the main text. Its XML
output is rebuilt through a small tag allowlist with every string escaped, so
no publisher markup or script reaches the reader's browser. The article's
pictures are shown where they stand in the text, with their captions; like
the title image they load from the publisher without a referrer.

Nothing about the visit is kept: no read event, no log line naming the
article — a record of what was opened would be a reading log, and aiblinx
promises no tracking. The extracted text of every served item is prepared at
cycle time (``pipeline.articles``), read or not, so storing it reveals nothing.
"""

from __future__ import annotations

import html
import json
import logging
import re
from itertools import groupby
from urllib.parse import urljoin, urlsplit

import httpx
import trafilatura
from lxml import etree
from lxml import html as lxml_html

from .pipeline.enrich import PAGE_HEADERS

# Whole articles, not just <head> as in enrich — but still bounded.
_MAX_BYTES = 4 * 1024 * 1024
# Less text than this is a teaser, paywall stub or link page: open the original.
MIN_TEXT_CHARS = 400
# Prose has sentences. A page with no article (a video page, say) makes
# trafilatura fall back to the site navigation: hundreds of words and not one
# full stop. Real articles measured 12-28 words per sentence.
MIN_SENTENCES = 3
MAX_WORDS_PER_SENTENCE = 60
# Chinese and Japanese sentences end in marks of their own, without a space.
_SENTENCE_END = re.compile(r"[.!?…][\"'»«“”)\]]*(?:\s|$)|[。！？]")

_BLOCK = {"p": "p", "quote": "blockquote"}
_HEADS = {"h1": "h2", "h2": "h2", "h3": "h3"}  # the page title is the only <h1>
_HEAD_RANK = re.compile(r"<h([2-6])>")
_HI = {"#b": "strong", "#i": "em", "#u": "em", "#t": "code"}


# Plain text in a <pre> (release notes, mailing-list posts) is prose wrapped
# by hand at 72 columns or so. It stays plain text, but its line breaks
# inside a paragraph are joined, so it wraps to the screen. Code keeps its
# lines: code has lines that end in ; { or }, prose next to none. So do
# diagrams and tables: they draw boxes or set text in columns.
_CODE_LINE = re.compile(r"[;{}]\s*$")
_BOX = re.compile("[\u2500-\u257f]")
_COLUMNS = re.compile(r"\S {3,}\S")
_RULE = re.compile(r"\s*([-=~_*#])\1{2,}\s*")  # a heading's underline
_BULLET = re.compile(r"\s*(?:[-*+•]|\d{1,3}[.)])\s+(?=\S)")
# A mark that a quoted paragraph repeats on each of its lines
_QUOTE = re.compile(r"\s*(?:\*\*|>+|\|)(?:\s+|$)")
# A line shorter than this share of the text's width ends where its author
# ended it, not where the next word did not fit.
_FULL_LINE = 0.8


# A picture's place in the text: it goes through the extraction as a word
# and comes back as a <figure>.
_TOKEN = re.compile(r"\s*aiblinxfigure(\d+)x\s*")
# Pictures narrower than this are icons, avatars and tracking pixels.
_MIN_IMAGE_PX = 200
_SIZE = re.compile(r"-\d+x\d+(?=\.\w+$)")
_IMAGE_FILE = re.compile(r"\.(jpe?g|png|webp|gif|avif)$", re.I)
# A teaser is a picture, a link and a few lines; an article is longer.
_TEASER_CHARS = 1000
_ASIDE = {"nav", "aside", "footer"}
_WHOLE = {"html", "body", "main", "article"}
# Wrappers that hold a picture and nothing else
_WRAPPERS = {"a", "picture", "span", "noscript"}


# Publishers mark paywalled articles for search engines with schema.org's
# isAccessibleForFree, in JSON-LD or as microdata.
_PAYWALL = re.compile(
    rb'"isAccessibleForFree"\s*:\s*"?false\b'
    rb'|itemprop=["\']isAccessibleForFree["\'][^>]*content=["\']false\b'
    rb'|content=["\']false["\'][^>]*itemprop=["\']isAccessibleForFree\b',
    re.I,
)


def is_paywalled(page: bytes | str) -> bool:
    """Whether the page says its article is behind a paywall."""
    return bool(_PAYWALL.search(page.encode() if isinstance(page, str) else page))


class _NoReads(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # uvicorn access records: (client, method, path, http version, status)
        args = record.args
        return not (isinstance(args, tuple) and len(args) > 2 and str(args[2]).startswith("/read/"))


def hide_reads_from_access_log() -> None:
    """Keep reader visits out of the access log: a list of opened articles
    is exactly the reading log aiblinx promises not to keep."""
    access = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _NoReads) for f in access.filters):
        access.addFilter(_NoReads())


class Refused(httpx.HTTPError):
    """The server refused the request: a bot wall, a login or a rate limit."""


_REFUSALS = (401, 403, 429)


async def load_html(url: str, timeout_s: float, proxy: str | None = None) -> bytes | None:
    """The page's raw HTML, or None if the server answers with something that
    is not an HTML page. Raises ``httpx.HTTPError`` when the page could not be
    loaded at all (timeout, dropped connection), and its subclass ``Refused``
    when the server refused the request. ``proxy``: the HTTP proxy
    the request leaves through, if any.
    Bytes, not text: many pages declare their charset only in a <meta> tag,
    which trafilatura's own encoding detection reads."""
    if not url.startswith(("http://", "https://")):
        return None
    async with (
        httpx.AsyncClient(
            headers=PAGE_HEADERS, timeout=timeout_s, follow_redirects=True, proxy=proxy
        ) as client,
        client.stream("GET", url) as resp,
    ):
        if resp.status_code in _REFUSALS:
            raise Refused(f"HTTP {resp.status_code}")
        if resp.status_code != 200 or "html" not in resp.headers.get("content-type", ""):
            return None
        body = b""
        async for chunk in resp.aiter_bytes():
            body += chunk
            if len(body) >= _MAX_BYTES:
                break
        return body


async def fetch_html(url: str, timeout_s: float) -> bytes | None:
    """The page's raw HTML, or None if it is not an HTML page or fails to load."""
    try:
        return await load_html(url, timeout_s)
    except httpx.HTTPError:
        return None


def _inline(el: etree._Element) -> str:
    """Escaped text of ``el`` with emphasis kept and every other tag unwrapped."""
    out = [html.escape(el.text or "")]
    for child in el:
        inner = _inline(child)
        if child.tag == "hi" and child.get("rend") in _HI:
            tag = _HI[child.get("rend")]
            inner = f"<{tag}>{inner}</{tag}>"
        elif child.tag == "lb":
            inner = "<br>"
        out.append(inner + html.escape(child.tail or ""))
    return "".join(out)


def _text(el: etree._Element, figures: list[str], out: list[str]) -> str:
    """``_inline`` of ``el``, its pictures moved out in front of the block."""
    text = _inline(el)
    out.extend(figures[int(n)] for n in _TOKEN.findall(text) if int(n) < len(figures))
    return _TOKEN.sub(" ", text).strip()


def _words(text: str) -> str:
    return " ".join(text.split())


def _pre(text: str) -> str:
    if _is_plain_text(text):
        return _plain(text)
    return f"<pre><code>{html.escape(text)}</code></pre>"


def _blocks(parent: etree._Element, figures: list[str], pres: dict[str, str]) -> list[str]:
    """Reader HTML of trafilatura's blocks. ``pres`` holds the text of the
    page's <pre> elements by their words, with their line breaks."""
    out = []
    for el in parent:
        pre = pres.get(_words("".join(el.itertext()))) if el.tag in ("code", "quote") else None
        if pre is not None:
            out.append(_pre(pre))
        elif el.tag in _BLOCK:
            text = _text(el, figures, out)
            if text:
                out.append(f"<{_BLOCK[el.tag]}>{text}</{_BLOCK[el.tag]}>")
        elif el.tag == "head":
            tag = _HEADS.get(el.get("rend") or "", "h3")
            text = _text(el, figures, out)
            if text:
                out.append(f"<{tag}>{text}</{tag}>")
        elif el.tag == "list":
            tag = "ol" if el.get("rend") == "ol" else "ul"
            items = [_text(i, figures, out) for i in el if i.tag == "item"]
            items = "".join(f"<li>{item}</li>" for item in items if item)
            if items:
                out.append(f"<{tag}>{items}</{tag}>")
        elif el.tag == "code":
            out.append(_pre("".join(el.itertext())))
        elif el.tag == "div":
            out.extend(_blocks(el, figures, pres))
        # text the page left outside a paragraph, behind a picture
        tail = html.escape((el.tail or "").strip())
        if tail and _TOKEN.fullmatch(el.text or "") and not len(el):
            out.append(f"<p>{tail}</p>")
    return out


def _is_plain_text(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    code = sum(1 for line in lines if _CODE_LINE.search(line))
    columns = sum(1 for line in lines if _COLUMNS.search(line))
    return (
        _is_prose(text)
        and code * 20 <= len(lines)
        and columns * 10 <= len(lines)
        and not _BOX.search(text)
    )


def _plain(text: str) -> str:
    """Plain text as one <span> per paragraph, list item or heading, its
    line breaks joined. ``--h`` is the column where a line's text starts
    after its indent and list or quote mark; the lines it wraps into start
    there too. An empty <span> is a blank line."""
    lines = [line.rstrip() for line in text.expandtabs().splitlines()]
    lengths = sorted(len(line) for line in lines if line)
    width = lengths[len(lengths) * 9 // 10] if lengths else 0  # a long URL aside
    spans: list[str] = []
    words: list[str] = []
    hang, mark, last = 0, None, ""

    def flush() -> None:
        if words:
            style = f' style="--h:{hang}"' if hang else ""
            spans.append(f"<span{style}>{html.escape(' '.join(words))}</span>")
            words.clear()

    for i, line in enumerate(lines):
        if not line.strip():
            flush()
            if spans and spans[-1] != "<span></span>":
                spans.append("<span></span>")
            continue
        if _RULE.fullmatch(line):
            flush()
            spans.append(f'<span class="rule">{html.escape(line)}</span>')
            continue
        indent = len(line) - len(line.lstrip())
        quote = _QUOTE.match(line)
        rest = line[quote.end() :] if quote else line.lstrip()
        first = rest.split()[0] if rest.strip() else ""
        # the line before broke here because this word did not fit on it
        full = len(last) + 1 + len(first) > width * _FULL_LINE
        heading = i + 1 < len(lines) and _RULE.fullmatch(lines[i + 1])
        if quote and mark:
            same = quote.group().strip() == mark
        else:
            same = not quote and not mark and indent == hang
        if words and same and full and first and not heading and not _BULLET.match(rest):
            words.append(rest.strip())
        else:
            flush()
            start = quote or _BULLET.match(line)
            hang = start.end() if start else indent
            mark = quote.group().strip() if quote else None
            words.append(line)
        last = line
    flush()
    while spans and spans[-1] == "<span></span>":
        spans.pop()
    return '<div class="plain">' + "".join(spans) + "</div>"


def _px(value: str | None) -> int | None:
    return int(value) if value and value.isdigit() else None


def _file(url: str) -> str:
    """The picture's file name without a size ("a-500x333.jpg" is "a.jpg"):
    the same picture has one name at every size and host."""
    return _SIZE.sub("", urlsplit(url).path.rsplit("/", 1)[-1])


def _image_url(img: etree._Element, base: str) -> str | None:
    """The picture's address; a lazy-loading page keeps it in data-src or
    srcset and puts a placeholder in src."""
    for name in ("src", "data-src", "data-lazy-src", "data-original", "srcset", "data-srcset"):
        value = (img.get(name) or "").strip()
        if "srcset" in name:
            value = (value.split(",")[0].split() or [""])[0]
        if value and not value.startswith("data:"):
            url = urljoin(base, value)
            if url.startswith(("http://", "https://")):
                return url
    return None


def _around(el: etree._Element, levels: int):
    """The containers around ``el``, innermost first, that hold less than
    the whole article."""
    for node in list(el.iterancestors())[:levels]:
        if node.tag in _WHOLE:
            return
        yield node


def _is_small(img: etree._Element) -> bool:
    """An icon, an avatar or a tracking pixel, by its declared size."""
    width, height = _px(img.get("width")), _px(img.get("height"))
    return min(width or _MIN_IMAGE_PX, height or _MIN_IMAGE_PX) < _MIN_IMAGE_PX


def _alone(node: etree._Element) -> bool:
    """Whether ``node`` holds one picture at most (small ones and a
    <noscript> copy aside)."""
    images = (i for i in node.iter("img") if i.getparent().tag != "noscript")
    return sum(1 for i in images if not _is_small(i)) <= 1


def _captions(tree: etree._Element) -> list:
    """The elements that describe a picture: a <figcaption> in a figure with
    a picture, or a class named "caption" next to one. Without its picture
    a caption reads as a sentence about something that is not there, and
    trafilatura repeats it for each copy the page holds."""
    found = []
    for el in tree.xpath(
        "//figcaption | //*[contains(translate(@class, 'CAPTION', 'caption'), 'caption')]"
    ):
        if el.find(".//img") is not None:
            continue
        if el.tag == "figcaption":
            # a quote's figure names its speaker there: that is text
            around = list(el.iterancestors("figure"))[:1]
        else:
            around = _around(el, 3)
        if any(node.xpath(".//img | .//picture | .//video") for node in around):
            found.append(el)
    ids = {id(el) for el in found}
    return [el for el in found if not any(id(a) in ids for a in el.iterancestors())]


def _caption_of(img: etree._Element, captions: list) -> etree._Element | None:
    """The caption ``aria-labelledby`` names, else the one that shares a
    container with this picture alone."""
    label = img.get("aria-labelledby")
    for caption in captions:
        if label and caption.get("id") == label:
            return caption
    for node in _around(img, 4):
        if not _alone(node):
            break
        for caption in captions:
            if any(a is node for a in caption.iterancestors()):
                return caption
    return None


def _is_teaser(img: etree._Element, base: str, captions: list) -> bool:
    """Whether the picture stands for another page: a related story, a logo
    or an advertisement. Such a picture is a link to a page, or shares a
    small container with one; an article's own picture links to its larger
    file, if at all."""
    if any(a.tag in _ASIDE for a in img.iterancestors()):
        return True
    ids = {id(el) for el in captions}
    for node in _around(img, 3):
        if (
            node.tag == "p"
            or not _alone(node)
            or len(" ".join(node.text_content().split())) > _TEASER_CHARS
        ):
            break
        for a in node.iter("a"):
            if any(id(c) in ids for c in a.iterancestors()):
                continue  # a caption links to the photographer
            path = urlsplit(urljoin(base, a.get("href") or "")).path
            if path.strip("/") and not _IMAGE_FILE.search(path):
                return True
    return False


def _take_figures(tree: etree._Element, url: str, hero: str | None) -> list[str]:
    """Take the pictures and their captions out of the page before the text
    is extracted: each picture leaves a token where it stood, which comes
    back as a <figure> in ``_blocks``."""
    captions = _captions(tree)
    figures: list[str] = []
    # the title image stands above the article already
    seen = {_file(hero)} if hero else set()
    for img in list(tree.iter("img")):
        if not any(a is tree for a in img.iterancestors()):
            continue  # went with a wrapper that held two copies of a picture
        src = _image_url(img, url)
        name = _file(src) if src else ""
        caption = _caption_of(img, captions)
        alt = " ".join((img.get("alt") or "").split())
        if (
            not src
            or name in seen
            or name.lower().endswith(".svg")
            or _is_small(img)
            # a picture says what it is: by a caption, a description or its size
            or not (caption is not None or alt or _px(img.get("width")))
            or _is_teaser(img, url, captions)
        ):
            continue
        seen.add(name)
        # its parts joined by a space: the credit is often a block of its own
        text = " ".join(" ".join(caption.itertext()).split()) if caption is not None else ""
        figures.append(
            f'<figure><img src="{html.escape(src, quote=True)}" '
            f'alt="{html.escape(alt, quote=True)}" loading="lazy" '
            'referrerpolicy="no-referrer" onload="checkFig(this)" onerror="dropFig(this)">'
            + (f"<figcaption>{html.escape(text)}</figcaption>" if text else "")
            + "</figure>"
        )
        target = img
        while target.getparent().tag in _WRAPPERS:
            target = target.getparent()
        figure = next(target.iterancestors("figure"), None)
        if figure is not None and _alone(figure):
            target = figure  # trafilatura takes a <figure> for a picture and drops it
        # a <p> may not hold another <p>
        inside_p = any(a.tag == "p" for a in target.iterancestors())
        token = etree.Element("span" if inside_p else "p")
        token.text = f" aiblinxfigure{len(figures) - 1}x "
        token.tail = target.tail
        target.getparent().replace(target, token)
    for caption in captions:
        caption.drop_tree()
    return figures


def _is_prose(text: str) -> bool:
    text = text.strip()
    sentences = len(_SENTENCE_END.findall(text))
    return (
        len(text) >= MIN_TEXT_CHARS
        and sentences >= MIN_SENTENCES
        and len(text.split()) <= MAX_WORDS_PER_SENTENCE * sentences
    )


def _main_text(tree: etree._Element, url: str) -> etree._Element | None:
    """The page's main text as trafilatura's <main>, or None when it is not
    prose."""
    xml = trafilatura.extract(
        tree,
        url=url,
        output_format="xml",
        include_images=False,
        include_links=False,
        include_tables=False,
        include_comments=False,
        include_formatting=True,
    )
    if not xml:
        return None
    main = etree.fromstring(xml.encode()).find("main")
    if main is None or not _is_prose(_TOKEN.sub(" ", " ".join(main.itertext()))):
        return None
    return main


# A block of links: this many links or more, and this share of its words in them.
_LINK_BLOCK_LINKS = 3
_LINK_BLOCK_SHARE = 0.8
_LINK_BLOCK_WORDS = 20


def _drop_link_blocks(tree: etree._Element) -> bool:
    """Take the blocks that are lists of links (related stories, teasers,
    menus) out of the page; whether there were any."""
    dropped = False
    for block in list(tree.iter("div", "section", "aside", "nav", "ul", "ol")):
        if not any(a is tree for a in block.iterancestors()):
            continue  # the tree itself, or gone with a block around it
        words = len("".join(block.itertext()).split())
        links = list(block.iter("a"))
        if words < _LINK_BLOCK_WORDS or len(links) < _LINK_BLOCK_LINKS:
            continue
        linked = sum(len("".join(a.itertext()).split()) for a in links)
        if linked >= _LINK_BLOCK_SHARE * words:
            block.drop_tree()
            dropped = True
    return dropped


_DIALOG_KEY = 60  # characters without spaces: a sentence, not a button
# Less than this share of the article's text, and the extraction lost it.
_KEPT_SHARE = 0.8


def _without_dialogs(tree: etree._Element, main: etree._Element, url: str) -> etree._Element | None:
    """``main`` without the text of the page's dialogs. Consent tools leave
    theirs in the page, hidden or not, and their legal text can be longer than
    the article. When it got into ``main``, the page is extracted again
    without the dialogs, which also gives the cleaner text. On some pages the
    extractor then misses the article: there the dialogs' paragraphs are taken
    out of ``main``. A dialog that holds an <article> is left alone."""
    dialogs = [
        dialog
        for dialog in tree.xpath('//*[@role="dialog" or @role="alertdialog"]')
        if dialog.find(".//article") is None
    ]
    legal = _compact(" ".join("".join(dialog.itertext()) for dialog in dialogs))
    dropped = False
    for theirs, run in groupby(list(main), lambda el: _compact("".join(el.itertext())) in legal):
        blocks = list(run)
        # a short line alone (a name, a button) may be the article's own
        if theirs and any(len(_compact("".join(el.itertext()))) >= _DIALOG_KEY for el in blocks):
            for el in blocks:
                main.remove(el)
            dropped = True
    if not dropped:
        return main
    for dialog in dialogs:
        if dialog.getparent() is not None:
            dialog.drop_tree()
    again = _main_text(tree, url)
    article = _compact("".join(main.itertext()))
    if again is not None and len(_compact("".join(again.itertext()))) >= _KEPT_SHARE * len(article):
        return again
    return main if _is_prose(_TOKEN.sub(" ", " ".join(main.itertext()))) else None


# A post on a social network names its author with a handle where an article
# has its headline: "Name (@handle)", some with the network's name after it.
_HANDLE_TITLE = re.compile(r"\(@[\w.@-]+\)(?: on \w+)?\s*$")
_HANDLE = re.compile(r"\s*@\S+\s*")
_POST_KEY = 60  # characters without spaces that tell one post from another
# Less than this many letters around a post is a counter, a date or a button.
_POST_LETTERS = 15


def _compact(text: str) -> str:
    return "".join(text.split()).casefold()


def _post_text(tree: etree._Element) -> str | None:
    """The text of the post the page stands for, by its own metadata, or None
    when the page is not a post. A long post may be cut off there."""
    meta = {el.get("property"): el.get("content") or "" for el in tree.iter("meta")}
    if not _HANDLE_TITLE.search(meta.get("og:title", "")):
        return None
    return meta.get("og:description")


def _post_first(main: etree._Element, post: str) -> None:
    """Start the text with the linked post. The page shows it inside its
    thread: the posts around it follow under a heading, without the counters,
    dates and headings between them. Unchanged when the post is not found."""
    whole = _compact(post)
    key = whole[:_POST_KEY].rstrip("…")
    if not key:
        return
    texts = main.iter("p", "quote", "item")
    first = next((el for el in texts if _compact("".join(el.itertext())).startswith(key)), None)
    if first is None:
        return
    linked = [first]
    after = whole[len(_compact("".join(first.itertext()))) :]
    for el in first.itersiblings():
        # its pictures and its other paragraphs, in their order
        text = _compact(_TOKEN.sub("", "".join(el.itertext())))
        if el.tag == "head" or not after.startswith(text):
            break
        after = after[len(text) :]
        linked.append(el)
    for el in linked:
        el.getparent().remove(el)
        if el.tag == "item":
            el.tag = "p"
    for el in list(main):
        text = "".join(el.itertext())
        letters = sum(c.isalpha() for c in text)
        if el.tag == "head" or (
            not _TOKEN.search(text) and (letters < _POST_LETTERS or _HANDLE.fullmatch(text))
        ):
            main.remove(el)
    if len(main):
        thread = etree.Element("head", rend="h2")
        thread.text = "Thread"
        linked.append(thread)
    main[:0] = linked


def extract_article(
    page_html: bytes | str, url: str, title: str | None = None, image: str | None = None
) -> str | None:
    """Safe HTML body of the page's main text, or None when there is too
    little of it to be worth a reader page. ``image`` is the title image the
    reader shows above it, left out of the text."""
    blocks = extract_blocks(page_html, url, title, image)
    return "\n".join(blocks) if blocks is not None else None


def extract_blocks(
    page_html: bytes | str, url: str, title: str | None = None, image: str | None = None
) -> list[str] | None:
    """``extract_article`` as a list of block elements (<p>, <h2>, <ul> ...)."""
    tree = trafilatura.load_html(page_html)
    if tree is None:
        return None
    post = _post_text(tree)
    figures = _take_figures(tree, url, image)
    # trafilatura may take a <pre> for a quote and run its lines together
    texts = ("".join(pre.itertext()) for pre in tree.iter("pre"))
    pres = {_words(text): text for text in texts if text.strip()}
    main = _main_text(tree, url)
    if main is None and _drop_link_blocks(tree):
        # a list of other stories next to the article can cost it its text
        main = _main_text(tree, url)
    if main is not None:
        main = _without_dialogs(tree, main, url)
    if main is None:
        return None
    if post:
        _post_first(main, post)
    # Most articles repeat their headline as the first heading.
    first = main[0] if len(main) else None
    if (
        first is not None
        and first.tag == "head"
        and title
        and "".join(first.itertext()).strip().casefold() == title.strip().casefold()
    ):
        main.remove(first)
    return _without_empty_heads(_blocks(main, figures, pres))


def _without_empty_heads(blocks: list[str]) -> list[str]:
    """The blocks without the headings that have no text under them: a
    heading followed by one of its rank or higher, or by the end. A page
    that shows only part of itself (a forum's posts off screen, a "Load
    more" button) leaves such headings behind."""
    kept: list[str] = []
    after = 0  # rank of the next kept heading; 9 for text, 0 for the end
    for block in reversed(blocks):
        head = _HEAD_RANK.match(block)
        if head:
            if int(head[1]) >= after:
                continue
            after = int(head[1])
        else:
            after = 9
        kept.append(block)
    return kept[::-1]


# Files a browser plays natively everywhere. HLS (.m3u8) is not among them,
# and iframe players (YouTube & co.) would load their tracking: both open
# the original page instead.
_PLAYABLE = re.compile(r"\.(mp4|m4v|webm)(\?|$)", re.I)
_PLAYABLE_TYPES = {"video/mp4", "video/webm"}


def _first_url(value) -> str | None:
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, dict):
        value = value.get("url") or value.get("contentUrl")
    return value if isinstance(value, str) and value.startswith(("http://", "https://")) else None


def _video_objects(node):
    if isinstance(node, list):
        for item in node:
            yield from _video_objects(item)
    elif isinstance(node, dict):
        kind = node.get("@type")
        if kind == "VideoObject" or (isinstance(kind, list) and "VideoObject" in kind):
            yield node
        for key in ("@graph", "video", "mainEntity", "hasPart"):
            if key in node:
                yield from _video_objects(node[key])


_ISO_DURATION = re.compile(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$")


def _duration(value) -> str | None:
    """ISO 8601 "PT2M14S" as "2:14" (or "1:02:03")."""
    match = _ISO_DURATION.match(value) if isinstance(value, str) else None
    if not match or not any(match.groups()):
        return None
    h, m, s = (int(g or 0) for g in match.groups())
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _author(value) -> str | None:
    """Author name, trimmed to name and first affiliation ("Oliver Sallet,
    ARD Berlin, tagesschau, Das Erste, <date>" → "Oliver Sallet, ARD Berlin")."""
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, dict):
        value = value.get("name")
    if not isinstance(value, str) or not value.strip():
        return None
    return ", ".join(part.strip() for part in value.split(",")[:2])


def find_video(page_html: bytes | str) -> dict | None:
    """``{"src", "poster", "description", "duration", "author"}`` of the
    page's directly playable video (schema.org VideoObject.contentUrl, else
    og:video of a video type), or None."""
    if isinstance(page_html, bytes):
        # lxml falls back to Latin-1 without a charset tag; most pages are UTF-8
        try:
            page_html = page_html.decode("utf-8")
        except UnicodeDecodeError:
            pass
    try:
        doc = lxml_html.fromstring(page_html)
    except (etree.ParserError, ValueError):
        return None
    for script in doc.xpath('//script[@type="application/ld+json"]'):
        try:
            data = json.loads(script.text_content())
        except ValueError:
            continue
        for video in _video_objects(data):
            src = _first_url(video.get("contentUrl"))
            if src and (_PLAYABLE.search(src) or video.get("encodingFormat") in _PLAYABLE_TYPES):
                description = video.get("description")
                return {
                    "src": src,
                    "poster": _first_url(video.get("thumbnailUrl")),
                    "description": description if isinstance(description, str) else None,
                    "duration": _duration(video.get("duration")),
                    "author": _author(video.get("author")),
                }
    meta = {
        el.get("property") or el.get("name"): el.get("content")
        for el in doc.xpath("//meta[@content]")
    }
    src = _first_url(meta.get("og:video:secure_url")) or _first_url(meta.get("og:video"))
    if src and (_PLAYABLE.search(src) or meta.get("og:video:type") in _PLAYABLE_TYPES):
        return {
            "src": src,
            "poster": _first_url(meta.get("og:image")),
            "description": meta.get("og:description"),
            "duration": None,
            "author": None,
        }
    return None


def video_body(video: dict, title: str | None) -> str:
    """Reader body for a video page, under the headline: a short description
    (only when it says more than the headline), the player, then a
    "Video · 2:14 min · author" line."""
    parts = []
    description = (video.get("description") or "").strip()
    if description and description.casefold() != html.unescape(title or "").strip().casefold():
        parts.append(f'<p class="lead">{html.escape(description)}</p>')
    info = ["Video"]
    if video.get("duration"):
        info.append(f"{video['duration']} min")
    if video.get("author"):
        info.append(video["author"])
    poster = f' poster="{html.escape(video["poster"], quote=True)}"' if video["poster"] else ""
    parts.append(
        f'<video class="player" controls preload="none" playsinline{poster} '
        f'src="{html.escape(video["src"], quote=True)}"></video>'
    )
    parts.append(f'<p class="video-info">{html.escape(" · ".join(info))}</p>')
    return "\n".join(parts)
