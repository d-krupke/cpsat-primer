"""Tests for the images of the PDF: small drawings, everything else lossless.

Created in December 2026 together with `book/pdf_images.py`.
"""

from pathlib import Path

import pytest
from PIL import Image

from book.latex import cover_with_art
from book.pdf_images import pdf_name, write_image


def _image(path: Path, color: tuple[int, ...]) -> Path:
    mode = "RGBA" if len(color) == 4 else "RGB"
    Image.new(mode, (40, 20), color).save(path, lossless=True)
    return path


@pytest.mark.parametrize(
    ("file", "color", "expected"),
    [
        ("drawing.webp", (200, 90, 10), "drawing.jpg"),
        ("platypus.webp", (200, 90, 10, 0), "platypus.png"),  # JPEG has no alpha
        ("plot.png", (200, 90, 10), "plot.png"),  # JPEG would blur its lines
        ("animation.gif", (200, 90, 10), "animation.png"),
    ],
)
def test_only_opaque_drawings_become_jpeg(tmp_path, file, color, expected):
    source = _image(tmp_path / file, color)
    assert pdf_name(source) == expected


def test_vector_graphics_keep_their_name():
    assert pdf_name(Path("figure.pdf")) == "figure.pdf"


def test_jpeg_keeps_size_and_colors(tmp_path):
    """At 72 dpi a pixel is 1 bp, which the crop of the cover relies on."""
    source = _image(tmp_path / "drawing.webp", (200, 90, 10))
    write_image(source, tmp_path / "drawing.jpg")
    with Image.open(tmp_path / "drawing.jpg") as image:
        assert (image.format, image.size) == ("JPEG", (40, 20))
        assert image.info["dpi"] == (72, 72)
        pixel = image.getpixel((5, 5))
    assert isinstance(pixel, tuple)
    assert all(abs(a - b) <= 3 for a, b in zip(pixel, (200, 90, 10), strict=True))


def test_transparency_survives(tmp_path):
    source = _image(tmp_path / "platypus.webp", (200, 90, 10, 0))
    write_image(source, tmp_path / "platypus.png")
    with Image.open(tmp_path / "platypus.png") as image:
        assert image.getchannel("A").getextrema() == (0, 0)


def test_cover_uses_the_smaller_art():
    """Only the generator's copy changes; a renamed macro must not go unnoticed."""
    source = r"\newcommand{\coverArt}{jetpack_platypus.png}"
    assert "{jetpack_platypus.jpg}" in cover_with_art(source, "jetpack_platypus.jpg")
    with pytest.raises(ValueError, match="cover art"):
        cover_with_art("no art", "jetpack_platypus.jpg")
