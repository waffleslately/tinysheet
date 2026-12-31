"""Convert any user image into a pasteable 28x28 grayscale (0-255) TSV grid for Draw!C4:AD31."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def image_to_grid(
    image_path: str | Path,
    invert: bool = False,
    output_path: str | Path | None = None,
) -> np.ndarray:
    img = Image.open(image_path).convert("L")
    if invert:
        img = ImageOps.invert(img)
    img = img.resize((28, 28), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)
    lines = ["\t".join(str(int(v)) for v in row) for row in arr]
    tsv = "\n".join(lines) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(tsv, encoding="utf-8")
        print(f"Wrote 28x28 pasteable TSV grid -> {out}")
    else:
        print(tsv, end="")
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert an image to a 28x28 TSV grid (0-255) for TinySheet Draw.")
    parser.add_argument("image", help="Path to input image (PNG, JPEG, etc.).")
    parser.add_argument("--invert", action="store_true", help="Invert colors (use for dark object on white background).")
    parser.add_argument("--output", "-o", default=None, help="Optional output TSV path (defaults to stdout).")
    args = parser.parse_args()
    image_to_grid(args.image, invert=args.invert, output_path=args.output)


if __name__ == "__main__":
    main()
