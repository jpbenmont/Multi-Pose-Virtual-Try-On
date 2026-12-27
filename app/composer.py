"""Image composition utilities: side-by-side comparisons, multi-pose grids, and ZIP export."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def _fit_cover(img: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    return ImageOps.fit(img.convert("RGB"), target_size, method=Image.Resampling.LANCZOS)


def make_comparison_image(
    original: Image.Image,
    generated: Image.Image,
    pose_label: str = "",
) -> Image.Image:
    """Create a crisp side-by-side Before | After image at the exact uploaded dimensions."""
    tw, th = original.size
    orig_rgb = original.convert("RGB")
    gen_rgb = generated.convert("RGB")
    if gen_rgb.size != (tw, th):
        gen_rgb = gen_rgb.resize((tw, th), resample=Image.Resampling.LANCZOS)
    gap = 12
    pad_top = 42
    canvas = Image.new("RGB", (tw * 2 + gap, th + pad_top), (11, 12, 14))
    canvas.paste(orig_rgb, (0, pad_top))
    canvas.paste(gen_rgb, (tw + gap, pad_top))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    title_left = f"ORIGINAL  {f'· {pose_label.upper()}' if pose_label else ''}"
    draw.text((14, 14), title_left, fill=(155, 163, 176), font=font)
    draw.text(
        (tw + gap + 14, 14),
        "TRY-ON RESULT (FASHN VTON v1.5)",
        fill=(242, 243, 245),
        font=font,
    )
    return canvas


def make_multipose_grid(
    garment: Image.Image,
    results: list[tuple[str, Image.Image]],
    cell_size: tuple[int, int] = (384, 576),
) -> Image.Image:
    """Compose a clean multi-pose lookbook contact sheet with the garment tile first."""
    cw, ch = cell_size
    tiles: list[tuple[str, Image.Image]] = [("GARMENT", _fit_cover(garment, cell_size))]
    for label, img in results:
        tiles.append((label.upper(), _fit_cover(img, cell_size)))

    n = len(tiles)
    cols = min(4, max(2, math.ceil(math.sqrt(n))))
    rows = math.ceil(n / cols)
    gap = 14
    label_h = 30
    pad = 20

    width = pad * 2 + cols * cw + (cols - 1) * gap
    height = pad * 2 + rows * (ch + label_h) + (rows - 1) * gap
    sheet = Image.new("RGB", (width, height), (11, 12, 14))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for idx, (label, tile) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        x = pad + c * (cw + gap)
        y = pad + r * (ch + label_h + gap)
        sheet.paste(tile, (x, y))
        draw.rectangle([x, y, x + cw - 1, y + ch - 1], outline=(35, 39, 47), width=1)
        draw.text((x + 6, y + ch + 9), label, fill=(180, 186, 196), font=font)

    return sheet


def build_zip_bundle(zip_path: Path, files: list[tuple[str, Path]]) -> Path:
    """Bundle generated outputs into a clean downloadable ZIP archive."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, file_path in files:
            if file_path.exists():
                zf.write(file_path, arcname=arcname)
    return zip_path
