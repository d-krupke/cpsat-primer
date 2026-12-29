"""Tests for what the website needs besides its pages, created in December 2026."""

from pathlib import Path

from book.config import load_config
from book.web_hosting import redirect_page, write_hosting_files

LIVE = "https://example.org/book/"


def _site(folder: Path, *pages: str) -> Path:
    for page in pages:
        (folder / page).write_text("page", encoding="utf-8")
    return folder


def test_redirects_keep_old_links_working(tmp_path: Path):
    """Also from a subfolder, and with the section of the link."""
    site = _site(tmp_path, "new.html")
    redirects = {"old.html": "new.html", "sub/old.html": "new.html"}
    assert not write_hosting_files(site, LIVE, ["new.html"], redirects, "g.html")
    assert 'url=new.html"' in (site / "old.html").read_text()
    assert 'url=../new.html"' in (site / "sub/old.html").read_text()
    assert "location.hash" in redirect_page("old.html", "new.html", LIVE)


def test_wrong_redirects_are_problems(tmp_path: Path):
    """They must neither lead nowhere nor replace a real page."""
    site = _site(tmp_path, "a.html", "b.html")
    redirects = {"old.html": "gone.html", "a.html": "b.html"}
    problems = write_hosting_files(site, LIVE, [], redirects, "g.html")
    assert len(problems) == 2
    assert (site / "a.html").read_text() == "page"


def test_search_engines_get_the_pages_only(tmp_path: Path):
    """Redirects are not pages of their own."""
    site = _site(tmp_path, "new.html")
    write_hosting_files(site, LIVE, ["new.html"], {"old.html": "new.html"}, "g.html")
    text = (site / "sitemap.xml").read_text()
    assert text.count("<loc>") == 2
    assert f"<loc>{LIVE}</loc>" in text and f"<loc>{LIVE}new.html</loc>" in text
    assert f"{LIVE}sitemap.xml" in (site / "robots.txt").read_text()
    assert (site / "g.html").read_text() == "google-site-verification: g.html\n"


def test_configured_redirects_lead_to_chapters():
    config = load_config()
    pages = {info.page for info in config.chapters} | {"index.html"}
    assert set(config.redirects.values()) <= pages
