"""Tests for HTML cleaning, canonical Markdown hashing, and chunk estimation."""

from __future__ import annotations

from src.chunker import estimate_chunks
from src.cleaner import clean_article, clean_html_to_markdown
from src.models import RawArticle


def _make_raw(body_html: str, *, updated_at: str = "2026-12-01T00:00:00Z") -> RawArticle:
    return RawArticle(
        article_id="360051014713",
        title="How to Use YouTube with OptiSigns",
        html_url="https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
        body_html=body_html,
        updated_at=updated_at,
        edited_at="2026-11-15T00:00:00Z",
        slug="how-to-use-youtube-with-optisigns",
    )


def test_updated_at_bump_does_not_change_content_hash() -> None:
    """Critical regression: vote/comment bumps on updated_at must NOT trigger re-upload."""
    html_body = "<h2>Steps</h2><p>Go to <strong>Files/Assets</strong> and click Apps.</p>"
    a1 = clean_article(_make_raw(html_body, updated_at="2026-12-01T00:00:00Z"))
    a2 = clean_article(_make_raw(html_body, updated_at="2026-12-08T12:34:56Z"))

    assert a1.markdown == a2.markdown
    assert a1.content_hash == a2.content_hash
    assert "2026-12-01" not in a1.markdown
    assert "2026-12-08" not in a2.markdown
    assert a1.markdown.startswith("# How to Use YouTube with OptiSigns\n\nArticle URL: https://")


def test_cleaner_strips_noise_and_preserves_structure_and_relative_links() -> None:
    html_body = """
    <nav class="navbar"><a href="/home">Nav Home</a></nav>
    <div class="advert-banner">Buy Now!</div>
    <script>alert('xss')</script>
    <style>.x { color: red; }</style>
    <h2 style="color: blue">Overview</h2>
    <p>See <a href="/hc/en-us/articles/123-setup">Setup Guide</a> or <a href="#faq">FAQ</a>.</p>
    <iframe src="//www.youtube-nocookie.com/embed/dQw4w9WgXcQ"></iframe>
    <iframe src="https://ads.example.com/tracker"></iframe>
    <figure><table><tbody><tr><td><strong>NOTE:</strong> Unlisted videos work too.</td></tr></tbody></table></figure>
    <pre class="language-auto"><code>curl <a href="https://api.example.com">https://api.example.com</a></code></pre>
    <pre><code class="language-json">{"ok": true}</code></pre>
    <footer>Copyright footer</footer>
    """
    md = clean_html_to_markdown(html_body)

    assert "Nav Home" not in md
    assert "Buy Now!" not in md
    assert "alert(" not in md
    assert "Copyright footer" not in md
    assert "## Overview" in md
    assert "[Setup Guide](/hc/en-us/articles/123-setup)" in md
    assert "[FAQ](#faq)" in md
    assert "[Embedded Video](https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ)" in md
    assert "ads.example.com" not in md
    assert "> **NOTE:** Unlisted videos work too." in md
    assert "language-auto" not in md
    assert "curl https://api.example.com" in md
    assert "```json" in md


def test_cleaner_flattens_multiline_cells_in_data_tables() -> None:
    html_body = """
    <table>
      <thead><tr><th>Plan</th><th>Limit</th></tr></thead>
      <tbody><tr><td><p>Free</p></td><td><p>1 GB<br/>per account</p></td></tr></tbody>
    </table>
    """
    md = clean_html_to_markdown(html_body)
    assert "| Plan | Limit |" in md
    assert "1 GB" in md
    assert "per account" in md


def test_estimate_chunks_window_boundaries() -> None:
    assert estimate_chunks("", 300, 50) == 0
    assert estimate_chunks(" ".join(["w"] * 1), 300, 50) == 1
    assert estimate_chunks(" ".join(["w"] * 300), 300, 50) == 1
    assert estimate_chunks(" ".join(["w"] * 301), 300, 50) == 2
    assert estimate_chunks(" ".join(["w"] * 550), 300, 50) == 2
    assert estimate_chunks(" ".join(["w"] * 551), 300, 50) == 3
