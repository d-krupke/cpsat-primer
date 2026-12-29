"""Uses the interactive examples like a reader would, created in December 2026.

Optional, because it needs a browser and the finished website:

    uv run --no-sync python -m book web
    uv run --no-sync --with playwright playwright install chromium firefox
    uv run --no-sync --with playwright pytest tests/browser

`_knapsack_page.py` has the steps that the tests of the knapsack are made of.
"""

import threading
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from book.config import ROOT

SITE = ROOT / "dist" / "site"


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture(scope="session")
def url() -> Iterator[str]:
    if not (SITE / "widgets" / "cpsat" / "ortools.js").is_file():
        pytest.skip("needs the website with the solver")
    handler = partial(_Quiet, directory=str(SITE))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}"
        server.shutdown()


@pytest.fixture(scope="session", params=["chromium", "firefox"])
def browser(request):
    api = pytest.importorskip("playwright.sync_api")
    with api.sync_playwright() as playwright:
        browser = getattr(playwright, request.param).launch()
        yield browser
        browser.close()
