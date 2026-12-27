"""Build a local 500+ item studio fashion catalog from ceyda/fashion-products-small (512px).

Extracts real white-background e-commerce photos into:
  - tops        (120 items, native FASHN VTON v1.5 try-on)
  - bottoms     (120 items, native FASHN VTON v1.5 try-on)
  - one-pieces  (110 items, native FASHN VTON v1.5 try-on)
  - footwear    (120 items, outfit pairing / lookbook reference)
  - accessories (110 items, outfit pairing / lookbook reference)

Usage:
  .venv\\Scripts\\python.exe scripts\\build_catalog.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow.parquet as pq
from PIL import Image

from app.config import BASE_DIR
from scripts.download_weights import download_parallel

DATASET_SHARD_URL = (
    "https://huggingface.co/datasets/ceyda/fashion-products-small/resolve/main/"
    "data/train-00000-of-00002-357f4cbabe1a8ea6.parquet"
)
CACHE_PARQUET = BASE_DIR / "catalog" / ".cache" / "shard0.parquet"
CATALOG_DIR = BASE_DIR / "catalog"

TARGETS: dict[str, int] = {
    "tops": 120,
    "bottoms": 120,
    "one-pieces": 110,
    "footwear": 120,
    "accessories": 110,
}

# Also extract shard 1 only if any category falls short.
SHARD2_URL = (
    "https://huggingface.co/datasets/ceyda/fashion-products-small/resolve/main/"
    "data/train-00001-of-00002-cbe936f1880f5e72.parquet"
)
CACHE_PARQUET_2 = BASE_DIR / "catalog" / ".cache" / "shard1.parquet"

TOP_TYPES = {
    "Tshirts", "Shirts", "Tops", "Jackets", "Sweaters", "Sweatshirts", "Tunics", "Blazers",
    "Waistcoat", "Shrug", "Camisoles",
}
BOTTOM_TYPES = {
    "Jeans", "Trousers", "Track Pants", "Shorts", "Skirts", "Leggings", "Capris", "Patiala",
    "Salwar", "Churidar", "Jeggings", "Pants",
}
ONE_PIECE_TYPES = {
    "Dresses", "Kurtas", "Kurta Sets", "Sarees", "Jumpsuit", "Suits", "Lehenga Choli",
    "Nightdress", "Robe", "Rompers",
}
FOOTWEAR_SUB = {"Shoes", "Flip Flops", "Sandal"}
ACCESSORY_SUB = {"Watches", "Bags", "Eyewear", "Belts", "Headwear", "Jewellery", "Wallets"}


def map_category(master: str, sub: str, article: str) -> str | None:
    if sub in FOOTWEAR_SUB or master == "Footwear":
        return "footwear"
    if sub in {"Dress", "Saree", "Apparel Set"} or article in ONE_PIECE_TYPES:
        return "one-pieces"
    if article in BOTTOM_TYPES or sub == "Bottomwear":
        return "bottoms"
    if article in TOP_TYPES or sub == "Topwear":
        return "tops"
    if sub in ACCESSORY_SUB or master == "Accessories":
        return "accessories"
    return None


def _process_parquet(
    parquet_path: Path,
    counts: dict[str, int],
    items: list[dict[str, object]],
    seen_ids: set[int],
) -> None:
    pf = pq.ParquetFile(parquet_path)
    print(f"Scanning {parquet_path.name} ({pf.metadata.num_rows} rows)...", flush=True)

    for rg in range(pf.num_row_groups):
        if all(counts[k] >= TARGETS[k] for k in TARGETS):
            return
        table = pf.read_row_group(rg)
        rows = table.to_pylist()
        for row in rows:
            if all(counts[k] >= TARGETS[k] for k in TARGETS):
                return
            master = str(row.get("masterCategory") or "")
            sub = str(row.get("subCategory") or "")
            article = str(row.get("articleType") or "")
            cat = map_category(master, sub, article)
            if cat is None or counts[cat] >= TARGETS[cat]:
                continue

            raw_id = int(row.get("id") or (len(items) + 1))
            if raw_id in seen_ids:
                continue

            img_field = row.get("image")
            img_bytes = img_field.get("bytes") if isinstance(img_field, dict) else None
            if not img_bytes:
                continue

            try:
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            except Exception:
                continue
            if min(img.size) < 160:
                continue

            cat_dir = CATALOG_DIR / cat
            cat_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{raw_id}.jpg"
            out_path = cat_dir / out_name
            img.save(out_path, format="JPEG", quality=88, optimize=True)

            gender = str(row.get("gender") or "Unisex").strip()
            colour = str(row.get("baseColour") or "").strip()
            usage = str(row.get("usage") or "").strip()
            display_type = article or sub or master
            default_name = f"{gender} {display_type} #{raw_id}".strip()
            name = str(row.get("productDisplayName") or default_name).strip()

            items.append(
                {
                    "id": str(raw_id),
                    "name": name,
                    "category": cat,
                    "article_type": display_type,
                    "gender": gender,
                    "colour": colour,
                    "usage": usage,
                    "image_url": f"/catalog/{cat}/{out_name}",
                    "tryon_supported": cat in {"tops", "bottoms", "one-pieces"},
                    "garment_photo_type": "flat-lay",
                }
            )
            seen_ids.add(raw_id)
            counts[cat] += 1


def main() -> None:
    CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    counts = {k: 0 for k in TARGETS}
    items: list[dict[str, object]] = []
    seen_ids: set[int] = set()

    download_parallel(DATASET_SHARD_URL, CACHE_PARQUET, workers=16)
    _process_parquet(CACHE_PARQUET, counts, items, seen_ids)

    if any(counts[k] < TARGETS[k] for k in TARGETS):
        print("Need more items for some categories — fetching shard 1...", flush=True)
        download_parallel(SHARD2_URL, CACHE_PARQUET_2, workers=16)
        _process_parquet(CACHE_PARQUET_2, counts, items, seen_ids)

    index_path = CATALOG_DIR / "index.json"
    index_path.write_text(
        json.dumps({"counts": counts, "total": len(items), "items": items}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[OK] Built catalog with {len(items)} real studio items: {counts}", flush=True)

    # Clean up temporary parquet cache to keep disk tidy.
    for p in (CACHE_PARQUET, CACHE_PARQUET_2):
        p.unlink(missing_ok=True)
    cache_dir = CATALOG_DIR / ".cache"
    if cache_dir.exists():
        try:
            cache_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
