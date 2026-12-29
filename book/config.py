"""Reads `book.toml`. Created in December 2026 for the book generator."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ChapterInfo:
    """One chapter as described in `book.toml`."""

    id: str
    title: str
    summary: str
    part: str | None = None
    manuscript: Path | None = None  # folder of the LaTeX source, if there is one
    api_notes: bool = True  # explain names of CP-SAT in the code, see `api_notes`
    in_build: bool = True  # False: outside the trial, links go to the live book

    @property
    def path(self) -> str:
        return f"chapters/{self.id}.md"

    @property
    def page(self) -> str:
        return f"{self.id}.html"


@dataclass(frozen=True)
class Insert:
    """A marker added to a chapter while loading it (trial only)."""

    chapter: str
    before: str
    text: str


@dataclass(frozen=True)
class BookConfig:
    title: str
    subtitle: str
    author: str
    live_url: str
    repository: str
    chapters: list[ChapterInfo]
    inserts: list[Insert]
    pdf_style: Path  # the manuscript whose fonts and callouts the PDF uses
    redirects: dict[str, str] = field(default_factory=dict)  # old address -> page
    google_verification: str = ""  # name of the file that Google looks for

    def parts(self) -> list[tuple[str | None, list[ChapterInfo]]]:
        """The chapters grouped by part, in reading order."""
        groups: list[tuple[str | None, list[ChapterInfo]]] = []
        for chapter in self.chapters:
            if not groups or groups[-1][0] != chapter.part:
                groups.append((chapter.part, []))
            groups[-1][1].append(chapter)
        return groups


def load_config(path: Path = ROOT / "book.toml") -> BookConfig:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    trial = data.get("trial")
    chapters = []
    for entry in data["chapters"]:
        is_latex = entry.get("source", "markdown") == "latex"
        chapters.append(
            ChapterInfo(
                id=entry["id"],
                title=entry["title"],
                summary=entry["summary"],
                part=entry.get("part"),
                manuscript=ROOT / entry["manuscript"] if is_latex else None,
                api_notes=entry.get("api_notes", True),
                in_build=trial is None or entry["id"] in trial,
            )
        )
    keys = ("title", "subtitle", "author", "live_url", "repository")
    keys += ("google_verification",)
    return BookConfig(
        **{key: data[key] for key in keys},
        chapters=chapters,
        redirects=data["redirects"],
        pdf_style=ROOT / data["pdf_style"],
        inserts=[Insert(**entry) for entry in data.get("insert", [])],
    )
