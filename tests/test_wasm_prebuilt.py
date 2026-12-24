"""Check the committed CP-SAT for the browser, created in December 2026.

GitHub does not build it, see `wasm/README.md`. So this has to notice a file that
is damaged, outdated, or does not work.
"""

import hashlib
import shutil
import subprocess

import pytest

from book.config import ROOT

WASM = ROOT / "wasm"
PREBUILT = WASM / "prebuilt"


def _checksums(name: str) -> dict[str, str]:
    lines = (PREBUILT / name).read_text(encoding="utf-8").splitlines()
    return {file: checksum for checksum, file in (line.split() for line in lines)}


def _sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_files_are_complete_and_unchanged():
    """Every file is as the build left it, and nothing else is shipped."""
    expected = _checksums("SHA256SUMS")
    files = {path.name for path in PREBUILT.iterdir()}
    assert files == expected.keys() | {"SHA256SUMS", "INPUTS"}
    assert {name: _sha256(PREBUILT / name) for name in expected} == expected


def test_built_from_the_current_sources():
    """If this fails, run `wasm/build.sh` and commit `wasm/prebuilt/`."""
    expected = _checksums("INPUTS")
    assert {name: _sha256(WASM / name) for name in expected} == expected


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_solves_models():
    command = ["node", str(WASM / "test.mjs"), str(PREBUILT)]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
