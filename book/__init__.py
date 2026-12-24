"""Generator that turns the chapters into the README, the website, and a PDF.

Created in December 2026 as a trial next to `.scripts/build.py`. Run it from
the repository root; everything is written to the git-ignored `dist/`:

    (cd book && npm ci) && uv venv && uv pip install --group book    # once
    .venv/bin/python -m book all                         # or: readme, web, pdf
    python3 -m http.server -d dist/site                  # look at the website

The PDF needs xelatex, latexmk, and biber.

How it is organized (each step only knows the ones above it):

- `config`   reads `book.toml` (order, titles, parts, sources)
- `callouts` lists the kinds of callouts and how each output shows them
- `parse`    turns one Markdown file into a token stream
- `model`    joins the chapters, resolves links, and reports problems
- `readme`, `web`, `latex`   write one output each

Change `parse` to add a new kind of block, then teach `web` and `latex` to
render it; an output that cannot render something reports it as a problem.
"""
