"""Opens the links of the PDF to the interactive elements, created in December 2026."""

import re

import pytest

from book.config import ROOT

SITE = ROOT / "dist" / "site"
LINKS = [
    f"{page.name}#{anchor}"
    for page in sorted(SITE.glob("*.html"))
    for anchor in re.findall(r'class="widget" id="([^"]+)"', page.read_text("utf-8"))
]


@pytest.mark.parametrize("link", LINKS)
def test_link_shows_the_widget(browser, url: str, link: str):
    """Also once the widgets above it have loaded and changed their height."""
    page = browser.new_page(viewport={"width": 390, "height": 800})
    page.goto(f"{url}/{link}")
    widget = page.locator("#" + link.partition("#")[2])
    # Some examples are folded, so their buttons exist but are not visible.
    widget.locator("button").first.wait_for(state="attached")
    page.wait_for_timeout(1000)
    assert -5 <= widget.evaluate("e => e.getBoundingClientRect().top") <= 100
    page.close()


def test_readers_can_leave_the_linked_widget(browser, url: str):
    """The page must not jump back when something changes its height later."""
    page = browser.new_page()
    page.goto(f"{url}/lns.html#widget-lns")
    page.locator("#widget-lns button").first.wait_for()
    page.mouse.move(400, 400)
    page.mouse.wheel(0, -2000)
    page.wait_for_timeout(500)
    before = page.evaluate("scrollY")
    page.evaluate("""() => {
      const last = document.querySelector("main").lastElementChild;
      last.style.paddingBottom = "500px";
    }""")
    page.wait_for_timeout(300)
    assert page.evaluate("scrollY") == before
    top = "e => e.getBoundingClientRect().top"
    assert page.locator("#widget-lns").evaluate(top) > 500
    page.close()
