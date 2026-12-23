"""Run the code blocks of the chapters that are marked for testing.

Created in November 2026. `book/snippets.py` finds them and documents how to mark
a block; this module executes them.
"""

from typing import Any

from ortools.sat.python import cp_model

from book.snippets import (
    SnippetError,
    documented_snippets,
    execution_order,
    index_snippets,
    parse_markdown,
)

__all__ = [
    "SnippetError",
    "documented_snippets",
    "execution_order",
    "index_snippets",
    "parse_markdown",
    "run_snippet",
]


def run_snippet(snippet_id: str, **predefined: Any) -> dict[str, Any]:
    """Run a snippet after its requirements and return the resulting namespace.

    ``predefined`` names are set before anything runs, e.g. ``__file__`` for
    snippets that write next to the file they assume to live in.
    """
    snippets = documented_snippets()
    if snippets[snippet_id].mode == "compile":
        raise SnippetError(f"{snippet_id} is compile-only and cannot be run")
    # Snippets run like a script, so `if __name__ == "__main__":` blocks execute.
    namespace: dict[str, Any] = {"__name__": "__main__", "cp_model": cp_model}
    namespace.update(predefined)
    for snippet in execution_order(snippets, snippet_id):
        exec(snippet.compile(), namespace)  # noqa: S102 -- running the book is the point
    return namespace
