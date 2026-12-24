"""Finds the figures of a chapter and numbers them.

Created in December 2026 for the book generator. Markdown has no captions, so
the chapters use a table: pictures in one row, their captions in the next. Each
picture becomes one `figure` token; those of the same row share a `figures`
token as its children:

    <a name="fig-pwl"></a>

    | ![](...pwl.png) |
    | :-------------: |
    | The caption.    |

`[next figure](#fig-pwl)` then shows the number. Several anchors in front of a
table belong to its figures in the same order.
"""

from collections.abc import Iterator, Sequence

from markdown_it.token import Token


class FigureError(ValueError):
    """The anchors do not fit to the figures."""


def group_figures(tokens: Sequence[Token]) -> list[Token]:
    """Replace every table that consists of pictures and captions."""
    result: list[Token] = []
    i = 0
    while i < len(tokens):
        if tokens[i].type != "table_open":
            result.append(tokens[i])
            i += 1
            continue
        end = next(j for j in range(i, len(tokens)) if tokens[j].type == "table_close")
        rows = _rows(tokens[i : end + 1])
        if _is_figure(rows):
            groups = [
                [_figure(*pair) for pair in zip(pictures, captions)]
                for pictures, captions in zip(rows[::2], rows[1::2])
            ]
            if result and result[-1].type == "anchors":
                figures = [figure for group in groups for figure in group]
                _assign_anchors(result.pop().meta["anchors"], figures)
            result += [Token("figures", "", 0, children=group) for group in groups]
        else:
            result += tokens[i : end + 1]
        i = end + 1
    return result


def number_figures(tokens: Sequence[Token], chapter: int) -> dict[str, str]:
    """Number the figures as LaTeX does and return anchor -> number."""
    numbers: dict[str, str] = {}
    for count, figure in enumerate(_figures(tokens), start=1):
        figure.meta["number"] = f"{chapter}.{count}"
        numbers |= dict.fromkeys(figure.meta["anchors"], figure.meta["number"])
    return numbers


def _figures(tokens: Sequence[Token]) -> Iterator[Token]:
    for token in tokens:
        if token.type == "figures":
            yield from token.children or []


def _figure(picture: Token, caption: Token) -> Token:
    return Token("figure", "", 0, children=[picture, caption], meta={"anchors": []})


def _assign_anchors(anchors: list[str], figures: list[Token]) -> None:
    if len(anchors) > len(figures):
        raise FigureError(f"more anchors than figures: {', '.join(anchors)}")
    for anchor, figure in zip(anchors, figures):
        figure.meta["anchors"].append(anchor)


def _rows(table: Sequence[Token]) -> list[list[Token]]:
    rows: list[list[Token]] = []
    for token in table:
        if token.type == "tr_open":
            rows.append([])
        elif token.type == "inline":
            rows[-1].append(token)
    return rows


def _is_figure(rows: list[list[Token]]) -> bool:
    return len(rows) % 2 == 0 and all(
        _is_picture(cell) == (number % 2 == 0)
        for number, row in enumerate(rows)
        for cell in row
    )


def _is_picture(cell: Token) -> bool:
    """Just an image, possibly inside of a link."""
    kinds = [t.type for t in cell.children or [] if t.type != "text" or t.content]
    return kinds in (["image"], ["link_open", "image", "link_close"])
