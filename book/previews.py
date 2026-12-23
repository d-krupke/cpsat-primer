"""Pictures of the widgets for the PDF, where nobody can click on them.

Created in December 2026. A widget with a `preview.pdf` in its folder, or with
`preview/<argument>.pdf` for an argument, gets this picture above its QR code. This
script takes them from the finished website: it makes the same few moves as a reader
would and marks the next one, so that the picture shows an interesting moment. Run it
after changing the look of a widget and commit the new pictures:

    uv run --no-sync python -m book web
    uv run --no-sync --with playwright python -m book.previews
"""

import random
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from pathlib import Path

from .config import ROOT

SITE = ROOT / "dist" / "site"
WIDGETS = ROOT / "widgets"
WIDTH = 1000
SETTLED = "!document.querySelector('.old, .new, .same, .solving')"

# Marker in the chapter: number of moves, by the name of the problem in the gallery.
# Few enough that something is left to improve.
MOVES = {
    "lns": {"": 45},
    "neighborhoods/knapsack": {"": 5},
    "neighborhoods": {
        "roster": 7,
        "districts": 14,
        "vehicles": 14,
        "budget": 8,
        "triangles": 12,
    },
}

# Puts copies of the pictures on an otherwise empty page: one over the whole width,
# and with several, the others in two columns below it.
SHEET = """(pictures) => {
  const sheet = document.createElement("div");
  sheet.id = "sheet";
  sheet.style = `width: ${pictures.width}px; display: grid; gap: 18px 24px;
    grid-template-columns: 1fr 1fr; background: white`;
  pictures.list.forEach(({ html, title, scope }, i) => {
    const part = document.createElement("div");
    part.className = scope;
    part.style = `margin: 0; padding: 0; border: 0;
      ${i ? "" : "grid-column: 1 / 3"}`;
    part.innerHTML = html;
    part.querySelector("svg").style.margin = 0;
    if (title) {
      const name = document.createElement("p");
      name.textContent = title;
      name.style = "margin: 0 0 6px; font-size: 21px; font-weight: 600";
      part.prepend(name);
    }
    if (i) for (const text of part.querySelectorAll("text"))
      text.style.fontSize = "24px";
    sheet.append(part);
  });
  document.body.replaceChildren(sheet);
  document.documentElement.style = "background: white";
  document.body.style = "margin: 0; background: white; display: block";
  return sheet.getBoundingClientRect().height;
}"""


def preview_of(marker: str) -> Path:
    """Where the picture of `<!-- widget: marker -->` is, if there is one."""
    name, _, argument = marker.partition("/")
    folder = WIDGETS / name
    return (
        folder / "preview" / f"{argument}.pdf" if argument else folder / "preview.pdf"
    )


def _play(root, moves: int) -> None:
    """Click on `moves` places, always the same ones, and point at another one."""
    page, svg = root.page, root.locator("svg")
    svg.evaluate("e => e.scrollIntoView({ block: 'center' })")
    box = svg.bounding_box()
    places = random.Random(3)
    for number in range(1, moves + 2):
        x = box["width"] * places.uniform(0.08, 0.92)
        y = box["height"] * places.uniform(0.12, 0.88)
        page.mouse.move(box["x"] + x, box["y"] + y)
        if number > moves:
            break
        page.mouse.down()
        page.mouse.up()
        page.wait_for_function(
            "([e, n]) => [...e.querySelectorAll('dl dd')].some("
            "d => d.previousSibling?.textContent === 'Moves' && d.textContent == n)",
            arg=[root.element_handle(), number],
        )
        page.wait_for_function(SETTLED)
    page.wait_for_timeout(500)


def _picture(root, title: str) -> dict[str, str]:
    return {
        "html": root.locator("svg").evaluate("e => e.outerHTML"),
        "scope": root.evaluate("e => e.lastElementChild.className"),
        "title": title,
    }


def write_preview(browser, url: str, marker: str) -> Path:
    page = browser.new_page(
        viewport={"width": 1200, "height": 900},
        color_scheme="light",
        reduced_motion="reduce",
    )
    page.goto(f"{url}/lns.html")
    name, _, argument = marker.partition("/")
    which = f"[data-argument={argument}]" if argument else ":not([data-argument])"
    root = page.locator(f"[data-widget={name}]{which}")
    root.evaluate("e => e.scrollIntoView({ block: 'center' })")
    root.locator("svg *").first.wait_for(state="attached")
    pictures = []
    for problem, moves in MOVES[marker].items():
        title = ""
        if problem:
            tab = root.locator(f"nav button[name={problem}]")
            title = tab.inner_text()
            tab.click()
        _play(root, moves)
        pictures.append(_picture(root, title))
    height = page.evaluate(SHEET, {"list": pictures, "width": WIDTH})
    page.emulate_media(media="screen")  # widgets are hidden on paper
    target = preview_of(marker)
    target.parent.mkdir(exist_ok=True)
    page.pdf(
        path=str(target),
        width=f"{WIDTH}px",
        height=f"{int(height) + 2}px",
        print_background=True,
        page_ranges="1",
    )
    page.close()
    return target


def main(markers: list[str]) -> None:
    # Only needed here, so it is no dependency of the project.
    playwright = import_module("playwright.sync_api")

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

    handler = partial(Quiet, directory=str(SITE))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with playwright.sync_playwright() as api:
            browser = api.chromium.launch()
            for marker in markers or MOVES:
                url = f"http://127.0.0.1:{server.server_port}"
                path = write_preview(browser, url, marker)
                size = path.stat().st_size // 1024
                print(f"{path.relative_to(ROOT)}: {size} kB")
            browser.close()
        server.shutdown()


if __name__ == "__main__":
    main(sys.argv[1:])
