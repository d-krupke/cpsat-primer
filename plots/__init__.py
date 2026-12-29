"""The primer's data plots: `python -m plots` draws them into `images/`.

Created in December 2026 to replace plots with the defaults of matplotlib and
seaborn, whose code partly was lost. All plots now share the fonts and colors
of the book and of the interactive charts on the website.

Every plot becomes three files with the same name: a PNG for the README, a PDF
for the book, and an SVG that the website puts into the page, where it follows
the light or dark theme.

Add a plot: write a function that returns a figure, using `plots/style.py`, and
list it in `plots/__main__.py`. Numbers come from the chapters, the examples,
or the evaluations if possible, otherwise from `plots/data/`.
"""
