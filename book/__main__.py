"""Command line of the book generator, see `book/__init__.py` for usage."""

import argparse
import subprocess
import sys
import time

from .config import ROOT, load_config
from .model import load_book
from .readme import render_readme


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m book", description=__doc__)
    parser.add_argument("output", choices=["readme", "web", "pdf", "all"])
    output = parser.parse_args().output
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    start = time.perf_counter()

    book = load_book(load_config(), hovers=output in ("web", "all"))
    print(
        f"loaded: {len(book.chapters)} chapters, {len(book.built)} to build, "
        f"{book.cards} cards for names in code"
    )
    try:
        if output in ("readme", "all"):
            text = render_readme(book)
            (dist / "README.md").write_text(text, encoding="utf-8")
            print(f"readme: {len(text.splitlines())} lines")
        if output in ("pdf", "all"):
            from .latex import LatexError, build_pdf

            try:
                counts = build_pdf(book, dist / "latex")
            except LatexError as error:
                print(f"pdf: LaTeX failed\n{error}", file=sys.stderr)
                return 1
            print("pdf:", ", ".join(f"{n} {name}" for name, n in counts.items()))
        if output in ("web", "all"):
            from .web import build_search_index, build_site

            counts = build_site(book, dist / "site")
            build_search_index(dist / "site")
            print("web:", ", ".join(f"{n} {name}" for name, n in counts.items()))
    except subprocess.CalledProcessError as error:
        print(f"{error}\n{(error.stdout or '')[-3000:]}{error.stderr or ''}")
        return 1
    print(f"finished in {time.perf_counter() - start:.1f} s")
    for problem in book.problems:
        print(f"PROBLEM {problem}", file=sys.stderr)
    return 1 if book.problems else 0


if __name__ == "__main__":
    sys.exit(main())
