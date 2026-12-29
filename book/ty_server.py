"""Asks the type checker ty what an editor would show for a name in some code.

Created in December 2026 for the hover cards of the website, see `hovers`. This is
a minimal client of the language server protocol: JSON messages with a length in
front, over the standard input and output of `ty server`.
"""

import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ty import find_ty_bin

# Packages are looked up where the book generator runs.
_PROJECT = f"""[project]
name = "snippets"
version = "0"
requires-python = ">=3.12"
[tool.ty.environment]
python = {json.dumps(sys.prefix)}
"""


class TypeServer:
    """Use it as a context manager; `hover` can be called repeatedly."""

    def __enter__(self) -> "TypeServer":
        self._folder = tempfile.TemporaryDirectory()
        self._root = Path(self._folder.name)
        (self._root / "pyproject.toml").write_text(_PROJECT, encoding="utf-8")
        self._count = 0
        self._process = subprocess.Popen(
            [find_ty_bin(), "server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        answer = self._request(
            "initialize",
            {
                "processId": None,
                "rootUri": self._root.as_uri(),
                "workspaceFolders": [{"uri": self._root.as_uri(), "name": "snippets"}],
                "capabilities": {
                    "general": {"positionEncodings": ["utf-8"]},
                    "textDocument": {"hover": {"contentFormat": ["plaintext"]}},
                },
            },
        )
        if answer["capabilities"].get("positionEncoding") != "utf-8":
            raise RuntimeError("ty does not count columns like Python's `ast`")
        self._send({"method": "initialized", "params": {}})
        return self

    def __exit__(self, *_: object) -> None:
        self._process.kill()
        self._process.communicate()
        self._folder.cleanup()

    def hover(self, code: str, places: Sequence[tuple[int, int]]) -> list[str]:
        """The hover text at each place, or an empty string.

        Places are lines and columns as in `ast`: from 1, and from 0 in bytes.
        """
        self._count += 1
        document = {"uri": (self._root / f"snippet_{self._count}.py").as_uri()}
        opened = document | {"languageId": "python", "version": 1, "text": code}
        self._notify("textDocument/didOpen", {"textDocument": opened})
        result = []
        for line, column in places:
            position = {"line": line - 1, "character": column}
            answer = self._request(
                "textDocument/hover", {"textDocument": document, "position": position}
            )
            result.append(answer["contents"]["value"] if answer else "")
        self._notify("textDocument/didClose", {"textDocument": document})
        return result

    def _notify(self, method: str, params: dict) -> None:
        self._send({"method": method, "params": params})

    def _request(self, method: str, params: dict) -> Any:
        self._count += 1
        number = self._count
        self._send({"id": number, "method": method, "params": params})
        while True:
            message = self._receive()
            if "method" in message:
                if "id" in message:  # the server asks for settings; use the defaults
                    items = message.get("params", {}).get("items")
                    result = None if items is None else [None] * len(items)
                    self._send({"id": message["id"], "result": result})
            elif message.get("id") == number:
                if "error" in message:
                    raise RuntimeError(f"ty: {message['error']}")
                return message["result"]

    def _send(self, message: dict) -> None:
        assert self._process.stdin
        data = json.dumps({"jsonrpc": "2.0", **message}).encode()
        self._process.stdin.write(b"Content-Length: %d\r\n\r\n" % len(data) + data)
        self._process.stdin.flush()

    def _receive(self) -> dict:
        assert self._process.stdout
        length = 0
        while line := self._process.stdout.readline().strip():
            name, _, value = line.partition(b":")
            if name.lower() == b"content-length":
                length = int(value)
        if not length:
            raise RuntimeError("the language server of ty has stopped")
        return json.loads(self._process.stdout.read(length))
