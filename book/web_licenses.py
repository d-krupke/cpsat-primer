"""Collects the licenses of what the website ships but the primer did not write.

Created in December 2026. The footer of every page links to the result. When the
website gets another library, font, or foreign image, add it here.
"""

from pathlib import Path

INTRODUCTION = """\
The text and the figures of the CP-SAT Primer are licensed under CC BY 4.0, see
https://creativecommons.org/licenses/by/4.0/, and the code under the MIT license, see
https://github.com/d-krupke/cpsat-primer/blob/main/LICENSE-CODE, unless they say
otherwise. This website also contains the following works of others under their own
licenses.

xkcd 388, "Fuck Grapefruit", by Randall Munroe, https://xkcd.com/388/
  Shown unchanged in the chapter "Coding Patterns".
  CC BY-NC 2.5, https://creativecommons.org/licenses/by-nc/2.5/
  This license does not allow commercial use.

CP-SAT for the browser: or-tools-wasm by Axel Wickman, with Google OR-Tools and others
  https://github.com/Axelwickm/or-tools-wasm, Apache License 2.0
  All licenses: widgets/cpsat/LICENSES.txt

Libertinus, the typeface
  SIL Open Font License 1.1: static/fonts/OFL.txt

The full licenses of the other parts follow.
"""


def write_licenses(target: Path, node_modules: Path) -> None:
    files = {
        "KaTeX, typesets the formulas": node_modules / "katex/LICENSE",
        "Pagefind, the search": node_modules / "pagefind/LICENSE/LICENSE",
        "ripgrep for VS Code, used by Pagefind": node_modules
        / "pagefind/LICENSE/LICENSE-vscode-ripgrep",
    }
    parts = [INTRODUCTION]
    for name, file in files.items():
        parts.append(f"===== {name} =====\n\n{file.read_text('utf-8').strip()}\n")
    (target / "licenses.txt").write_text("\n".join(parts), encoding="utf-8")
