#!/usr/bin/env python3
"""Resize images and masks to a fixed size with bilinear interpolation.

Single-pair example::

    python reize_image_mask.py \
        --image-path input/image.png \
        --mask-path input/mask.png \
        --output-dir resized \
        --size 256 256

Directory example::

    python reize_image_mask.py \
        --image-path dataset/images \
        --mask-path dataset/masks \
        --output-dir dataset_256 \
        --size 256 256

When directories are supplied, files are paired by relative path first and by
filename stem second. Resized images and masks are written to ``images`` and
``masks`` below the output directory. Both inputs use bilinear interpolation,
as requested. For binary masks this intentionally produces intermediate gray
values at boundaries; use nearest-neighbor interpolation if hard labels are
required for training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

from PIL import Image


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
RESAMPLING = getattr(Image, "Resampling", Image)
BILINEAR = RESAMPLING.BILINEAR


def image_files(path: Path) -> list[Path]:
    """Return supported image files below *path*, sorted deterministically."""

    if path.is_file():
        return [path]
    return sorted(
        (item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda item: str(item).lower(),
    )


def pair_inputs(image_path: Path, mask_path: Path) -> list[tuple[Path, Path, Path]]:
    """Create image/mask pairs and return their relative output paths."""

    if image_path.is_file() and mask_path.is_file():
        return [(image_path, mask_path, Path(image_path.name))]
    if image_path.is_file() != mask_path.is_file():
        raise ValueError("--image-path and --mask-path must both be files or both be directories")

    images = image_files(image_path)
    masks = image_files(mask_path)
    if not images:
        raise ValueError(f"No supported image files found in {image_path}")
    if not masks:
        raise ValueError(f"No supported mask files found in {mask_path}")

    by_relative = {item.relative_to(mask_path).as_posix().lower(): item for item in masks}
    by_name = {}
    for item in masks:
        by_name.setdefault(item.stem.lower(), item)

    pairs: list[tuple[Path, Path, Path]] = []
    missing: list[str] = []
    for image in images:
        relative_key = image.relative_to(image_path).as_posix().lower()
        mask = by_relative.get(relative_key)
        if mask is None:
            mask = by_name.get(image.stem.lower())
        if mask is None:
            missing.append(str(image.relative_to(image_path)))
            continue
        pairs.append((image, mask, image.relative_to(image_path)))

    if missing:
        preview = ", ".join(missing[:5])
        suffix = " ..." if len(missing) > 5 else ""
        raise ValueError(f"No matching mask found for {len(missing)} image(s): {preview}{suffix}")
    return pairs


def resize_and_save(source: Path, destination: Path, size: tuple[int, int]) -> None:
    """Resize one file with bilinear interpolation and save it."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        # Pillow cannot apply bilinear filtering to mode 1. Converting to L is
        # also the useful representation when a binary mask is intentionally
        # softened by bilinear interpolation.
        if image.mode == "1":
            image = image.convert("L")
        resized = image.resize(size, resample=BILINEAR)
        try:
            resized.save(destination)
        except (ValueError, OSError):
            # Some source modes cannot be encoded by the original extension.
            # PNG is lossless and supports the grayscale modes used by masks.
            fallback = destination.with_suffix(".png")
            resized.save(fallback)
            print(f"Saved {fallback} because {destination.name} cannot encode this image mode", file=sys.stderr)
        finally:
            resized.close()


def parse_size(values: Iterable[str]) -> tuple[int, int]:
    numbers = [int(value) for value in values]
    if len(numbers) != 2 or any(value <= 0 for value in numbers):
        raise argparse.ArgumentTypeError("size must contain two positive integers: WIDTH HEIGHT")
    return numbers[0], numbers[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-path", required=True, type=Path, help="input image file or directory")
    parser.add_argument("--mask-path", required=True, type=Path, help="input label/mask file or directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="output directory")
    parser.add_argument(
        "--size",
        required=True,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        type=int,
        help="target size, for example --size 256 256",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    size = parse_size(args.size)
    image_path = args.image_path.expanduser().resolve()
    mask_path = args.mask_path.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not image_path.exists():
        parser.error(f"image path does not exist: {image_path}")
    if not mask_path.exists():
        parser.error(f"mask path does not exist: {mask_path}")
    if output_dir == image_path or output_dir == mask_path:
        parser.error("output directory must be different from the input paths")

    try:
        pairs = pair_inputs(image_path, mask_path)
    except ValueError as exc:
        parser.error(str(exc))

    image_output = output_dir / "images"
    mask_output = output_dir / "masks"
    failures: list[str] = []
    for source_image, source_mask, relative_path in pairs:
        image_destination = image_output / relative_path
        mask_destination = mask_output / relative_path
        try:
            resize_and_save(source_image, image_destination, size)
            resize_and_save(source_mask, mask_destination, size)
        except (OSError, ValueError) as exc:
            failures.append(f"{source_image}: {exc}")

    completed = len(pairs) - len(failures)
    print(f"Resized {completed} image/mask pair(s) to {size[0]}x{size[1]}.")
    print(f"Images: {image_output}")
    print(f"Masks:  {mask_output}")
    if failures:
        print("Failures:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
