"""Unfolding the complete program behind a code block, created in December 2026."""

import pytest

PAGE = "advanced_modelling.html"


@pytest.fixture
def page(browser, url):
    page = browser.new_page()
    page.goto(f"{url}/{PAGE}")
    page.locator(".unfold").first.wait_for()
    yield page
    page.close()


def _meetings(page):
    """A block that needs an earlier one."""
    return page.locator(".listing:has(.unfold)", has_text="# Meeting definitions").first


def test_earlier_code_unfolds_and_folds_again(page):
    listing = _meetings(page)
    button = listing.locator(".unfold")
    assert "Show full code" in button.inner_text()
    assert "def t_to_idx" not in listing.inner_text()
    button.click()
    assert button.get_attribute("aria-expanded") == "true"
    assert "def t_to_idx" in listing.inner_text()
    assert "# Meeting definitions" in listing.inner_text()
    button.click()
    assert "def t_to_idx" not in listing.inner_text()


def test_copy_takes_what_is_visible(page):
    page.evaluate(
        """() => Object.defineProperty(navigator, "clipboard", {
          value: { writeText: async (text) => { window.copied = text; } } })"""
    )
    listing = _meetings(page)
    listing.hover()
    listing.locator(".copy").click()
    assert page.evaluate("copied").startswith("# Meeting definitions")
    listing.locator(".unfold").click()
    listing.locator(".copy").click()
    code = page.evaluate("copied")
    assert code.index("def t_to_idx") < code.index("# Meeting definitions")
    compile(code, "copied", "exec")


def test_the_page_does_not_get_wider_on_a_phone(page):
    page.set_viewport_size({"width": 390, "height": 800})
    _meetings(page).locator(".unfold").click()
    assert page.evaluate("document.documentElement.scrollWidth") <= 390


def test_the_row_is_not_printed(page):
    page.emulate_media(media="print")
    assert not _meetings(page).locator(".unfold").is_visible()


def test_without_javascript_there_is_no_row(browser, url):
    context = browser.new_context(java_script_enabled=False)
    page = context.new_page()
    page.goto(f"{url}/{PAGE}")
    assert not page.locator(".unfold").first.is_visible()
    context.close()
