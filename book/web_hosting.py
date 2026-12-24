"""Files that a public website needs besides its pages. Created in December 2026.

Redirects keep old links working. The sitemap tells search engines which pages
exist, and Google's file proves who owns the site. `book.toml` has the settings.
"""

from collections.abc import Iterable, Mapping
from html import escape
from pathlib import Path


def write_hosting_files(
    target: Path,
    live_url: str,
    pages: Iterable[str],
    redirects: Mapping[str, str],
    google_verification: str,
) -> list[str]:
    """Write everything to the finished site; return redirects that lead nowhere."""
    problems = []
    for old, page in redirects.items():
        if not (target / page).is_file():
            problems.append(f"redirect from {old} to missing page {page}")
        elif (target / old).exists():
            problems.append(f"redirect from {old} would replace a page")
        else:
            file = target / old
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(redirect_page(old, page, live_url), encoding="utf-8")
    urls = [live_url, *(f"{live_url}{page}" for page in pages)]
    (target / "sitemap.xml").write_text(sitemap(urls), encoding="utf-8")
    # Crawlers only read this at the root of a domain, so it matters only if the
    # book moves to its own one. The sitemap is registered with Google directly.
    robots = f"User-agent: *\nAllow: /\n\nSitemap: {live_url}sitemap.xml\n"
    (target / "robots.txt").write_text(robots, encoding="utf-8")
    if google_verification:
        proof = f"google-site-verification: {google_verification}\n"
        (target / google_verification).write_text(proof, encoding="utf-8")
    return problems


def redirect_page(old: str, page: str, live_url: str) -> str:
    """The script keeps the `#section` of a link, which `refresh` would drop."""
    link = escape("../" * old.count("/") + page)
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>This page has moved</title>
<link rel="canonical" href="{escape(live_url + page)}">
<script>location.replace("{link}" + location.hash);</script>
<meta http-equiv="refresh" content="0; url={link}">
<p>This page has moved to <a href="{link}">{link}</a>.</p>
</html>
"""


def sitemap(urls: Iterable[str]) -> str:
    entries = "".join(f"  <url><loc>{escape(url)}</loc></url>\n" for url in urls)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{entries}</urlset>\n"
    )
