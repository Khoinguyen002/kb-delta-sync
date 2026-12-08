"""HTML-to-Markdown normalizer and deterministic content-only hasher."""

from __future__ import annotations

import hashlib
import re
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Tag
from markdownify import markdownify as md

from src.chunker import count_words, estimate_chunks
from src.models import CleanedArticle, RawArticle

VIDEO_IFRAME_HOSTS = (
    "youtube.com",
    "www.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
    "youtu.be",
    "vimeo.com",
    "player.vimeo.com",
    "loom.com",
    "www.loom.com",
)

CALLOUT_PREFIXES = ("NOTE", "TIP", "IMPORTANT", "WARNING", "CAUTION")

NOISE_TAGS = ("script", "style", "nav", "footer", "aside", "noscript", "svg", "form", "button")

NOISE_CLASS_PATTERNS = re.compile(
    r"\b(nav|navbar|breadcrumb|sidebar|footer|cookie|banner|advert|promo|social-share)\b",
    re.IGNORECASE,
)


def _normalize_iframe_src(src: str) -> str:
    cleaned = src.strip()
    if cleaned.startswith("//"):
        return f"https:{cleaned}"
    return cleaned


def _is_video_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in VIDEO_IFRAME_HOSTS or any(
        host.endswith(f".{allowed}") for allowed in ("youtube.com", "vimeo.com", "loom.com")
    )


def _normalize_iframes(soup: BeautifulSoup) -> None:
    for iframe in list(soup.find_all("iframe")):
        src = _normalize_iframe_src(str(iframe.get("src") or ""))
        if src and _is_video_url(src):
            paragraph = soup.new_tag("p")
            link = soup.new_tag("a", href=src)
            link.string = "Embedded Video"
            paragraph.append(link)
            iframe.replace_with(paragraph)
        else:
            iframe.decompose()


def _is_callout_table(table: Tag) -> bool:
    rows = table.find_all("tr")
    if not rows:
        return False
    cells = [tr.find_all(["td", "th"], recursive=False) for tr in rows]
    max_cols = max((len(row_cells) for row_cells in cells), default=0)
    if max_cols != 1:
        return False
    total_cells = sum(len(row_cells) for row_cells in cells)
    text_head = table.get_text(" ", strip=True).upper()
    return total_cells <= 2 or any(text_head.startswith(prefix) for prefix in CALLOUT_PREFIXES)


def _normalize_tables(soup: BeautifulSoup) -> None:
    for table in list(soup.find_all("table")):
        if _is_callout_table(table):
            blockquote = soup.new_tag("blockquote")
            for cell in table.find_all(["td", "th"]):
                p = soup.new_tag("p")
                for child in list(cell.contents):
                    p.append(child.extract())
                if p.get_text(strip=True):
                    blockquote.append(p)
            parent = table.parent
            if isinstance(parent, Tag) and parent.name == "figure":
                parent.replace_with(blockquote)
            else:
                table.replace_with(blockquote)
        else:
            # Flatten block paragraphs/line breaks inside data table cells so GFM rows stay single-line.
            for cell in table.find_all(["td", "th"]):
                for br in cell.find_all("br"):
                    br.replace_with(" ")
                for p in list(cell.find_all("p")):
                    p.insert_after(" ")
                    p.unwrap()


def _normalize_code_blocks(soup: BeautifulSoup) -> None:
    for pre in soup.find_all("pre"):
        # Unwrap anchors inside code blocks so URLs remain literal code text.
        for anchor in list(pre.find_all("a")):
            anchor.unwrap()
        _strip_bogus_code_classes(pre)
    for code in soup.find_all("code"):
        for anchor in list(code.find_all("a")):
            anchor.unwrap()
        _strip_bogus_code_classes(code)


def _strip_bogus_code_classes(tag: Tag) -> None:
    classes = tag.get("class")
    if not classes:
        return
    if isinstance(classes, str):
        classes = classes.split()
    filtered = [
        cls
        for cls in classes
        if cls.lower() not in {"language-auto", "lang-auto", "language-none", "hljs"}
    ]
    if filtered:
        tag["class"] = filtered
    else:
        tag.attrs.pop("class", None)


def _extract_code_language(el: Tag) -> str:
    """Callback for markdownify to preserve real language fences while ignoring bogus labels."""
    candidates: list[str] = []
    for node in (el, el.find("code")):
        if not isinstance(node, Tag):
            continue
        classes = node.get("class") or []
        if isinstance(classes, str):
            classes = classes.split()
        candidates.extend(classes)
    for cls in candidates:
        lower = cls.lower()
        if lower.startswith("language-"):
            lang = lower.removeprefix("language-")
            if lang and lang not in {"auto", "none", "plaintext"}:
                return lang
        if lower.startswith("lang-"):
            lang = lower.removeprefix("lang-")
            if lang and lang not in {"auto", "none", "plaintext"}:
                return lang
    return ""


def _strip_noise(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(NOISE_TAGS):
        tag.decompose()

    for tag in list(soup.find_all(True)):
        if tag.attrs is None:
            continue
        classes = " ".join(tag.get("class") or [])
        tag_id = str(tag.get("id") or "")
        role = str(tag.get("role") or "")
        if role.lower() in {"navigation", "banner", "complementary"}:
            tag.decompose()
            continue
        if tag.name in {"div", "section", "ul"} and (
            NOISE_CLASS_PATTERNS.search(classes) or NOISE_CLASS_PATTERNS.search(tag_id)
        ):
            tag.decompose()
            continue
        for attr in ("style", "onclick", "width", "height", "data-mce-style"):
            tag.attrs.pop(attr, None)


def clean_html_to_markdown(body_html: str) -> str:
    """Convert messy Help Center HTML into clean, deterministic Markdown."""
    if not body_html or not body_html.strip():
        return ""

    soup = BeautifulSoup(body_html, "html.parser")
    _strip_noise(soup)
    _normalize_iframes(soup)
    _normalize_tables(soup)
    _normalize_code_blocks(soup)

    raw_md = md(
        str(soup),
        heading_style="ATX",
        bullets="-",
        code_language_callback=_extract_code_language,
    )

    lines = [line.rstrip() for line in raw_md.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    return normalized


def build_canonical_markdown(title: str, html_url: str, body_markdown: str) -> str:
    """Build canonical Markdown strictly from content fields (NEVER including updated_at)."""
    clean_title = " ".join(title.split())
    clean_url = html_url.strip()
    clean_body = body_markdown.strip()
    return f"# {clean_title}\n\nArticle URL: {clean_url}\n\n{clean_body}\n"


def compute_content_hash(canonical_markdown: str) -> str:
    """Compute deterministic SHA-256 hex digest of canonical Markdown."""
    return hashlib.sha256(canonical_markdown.encode("utf-8")).hexdigest()


def clean_article(
    raw: RawArticle,
    *,
    chunk_max_words: int = 300,
    chunk_overlap_words: int = 50,
) -> CleanedArticle:
    """Normalize a RawArticle into a CleanedArticle with deterministic content hash."""
    body_md = clean_html_to_markdown(raw.body_html)
    canonical_md = build_canonical_markdown(raw.title, raw.html_url, body_md)
    content_hash = compute_content_hash(canonical_md)
    return CleanedArticle(
        article_id=raw.article_id,
        slug=raw.slug,
        title=" ".join(raw.title.split()),
        html_url=raw.html_url.strip(),
        markdown=canonical_md,
        content_hash=content_hash,
        estimated_chunks=estimate_chunks(
            canonical_md,
            max_words=chunk_max_words,
            overlap_words=chunk_overlap_words,
        ),
        word_count=count_words(canonical_md),
        updated_at=raw.updated_at,
        edited_at=raw.edited_at,
    )
