"""The website as a whole, see `conftest.py`. Created in December 2026."""

import re
from urllib.parse import urlsplit

from _knapsack_page import example, solve

from book.config import ROOT, load_config


def test_nothing_is_loaded_from_other_servers(browser, url):
    """Readers' addresses stay private and nobody else can break the site."""
    config, requests, errors = load_config(), [], []
    page = browser.new_page()
    page.on("request", lambda request: requests.append(request.url))
    page.on("pageerror", lambda error: errors.append(str(error)))
    for name in ["index.html", *(info.page for info in config.chapters)]:
        page.goto(f"{url}/{name}")
        images = page.locator("img")
        images.evaluate_all("all => all.forEach((i) => (i.loading = 'eager'))")
        page.wait_for_load_state("networkidle")
        broken = "all => all.filter((i) => !i.naturalWidth).map((i) => i.src)"
        assert images.evaluate_all(broken) == [], name
    page.keyboard.press("/")
    page.locator("#search-ui input").fill("knapsack")
    page.locator(".pagefind-ui__result").first.wait_for()
    page.close()
    assert not errors
    foreign = [r for r in requests if not r.startswith((url, "data:", "blob:"))]
    assert foreign == []


def test_solving_stays_on_the_site(browser, url):
    """The solver runs in the background, which has its own requests."""
    with example(browser, url) as page:
        solve(page)
        requests = page.requests
        assert [r for r in requests if not r.startswith((url, "data:", "blob:"))] == []
        assert any("cpsat_core.wasm" in r for r in requests)


def test_old_links_lead_to_the_section(browser, url):
    page = browser.new_page()
    page.goto(f"{url}/chapters/machine_learning.html#somewhere")
    page.wait_for_url(f"{url}/machine_learning.html#somewhere")
    page.close()


def test_missing_page_works_at_any_depth(browser, url):
    """GitHub shows 404.html for `/a/b/c`. Its links and styles still work."""
    live = load_config().live_url
    html = (ROOT / "dist/site/404.html").read_text(encoding="utf-8")
    page = browser.new_page()

    def answer(route):
        path = urlsplit(route.request.url).path.removeprefix(urlsplit(live).path)
        file = ROOT / "dist/site" / path
        if file.is_file():
            route.fulfill(path=file)
        else:
            route.fulfill(status=404, body=html, content_type="text/html")

    page.route(re.compile(re.escape(live)), answer)
    page.goto(f"{live}some/old/page")
    font = "e => getComputedStyle(e).fontFamily"
    assert "Libertinus" in page.locator("h1").evaluate(font)
    page.get_by_role("link", name="All chapters").click()
    page.wait_for_url(f"{live}index.html")
    page.close()
