"""Prepares the images of the PDF.

Created in December 2026: xelatex reads neither WebP nor animations, and
drawings stored as PNG made up most of the PDF's size. Opaque WebP drawings and
the cover art therefore become JPEG. Plots, screenshots, and everything
transparent stay lossless.
"""

import shutil
from pathlib import Path

from PIL import Image

_COPIED = (".pdf", ".png")


def _is_opaque(path: Path) -> bool:
    with Image.open(path) as image:
        if not image.has_transparency_data:
            return True
        return image.convert("RGBA").getchannel("A").getextrema()[0] == 255


def pdf_name(path: Path) -> str:
    """The file name of an image in the PDF's sources; its suffix is the format."""
    if path.suffix in _COPIED:
        return path.name
    is_drawing = path.suffix == ".webp" and _is_opaque(path)
    return f"{path.stem}{'.jpg' if is_drawing else '.png'}"


def write_image(source: Path, destination: Path) -> None:
    """Copy or convert an image, unless that has been done already."""
    if destination.exists() and destination.stat().st_mtime > source.stat().st_mtime:
        return
    if source.suffix == destination.suffix:
        shutil.copy(source, destination)
        return
    with Image.open(source) as image:  # a GIF opens at its first frame
        if destination.suffix == ".jpg":
            # LaTeX derives sizes and crops from the resolution: 1 px = 1 bp, as
            # for the PNGs. Full color resolution keeps thin colored lines sharp.
            image.convert("RGB").save(
                destination, quality=90, subsampling=0, optimize=True, dpi=(72, 72)
            )
        else:
            image.convert("RGBA").save(destination)
