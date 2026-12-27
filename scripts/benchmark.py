"""Benchmark FASHN VTON v1.5 on local GPU across 20 / 30 / 50 timesteps."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from PIL import Image

from app.config import BENCHMARKS_DIR, settings
from app.engine import FashnVtonEngine


def main() -> None:
    engine = FashnVtonEngine(weights_dir=settings.weights_path)
    engine.load()

    person = Image.new("RGB", (576, 864), (210, 200, 195))
    garment = Image.new("RGB", (576, 864), (40, 75, 110))

    results: list[dict[str, object]] = []
    for steps in (20, 30, 50):
        print(f"Benchmarking num_timesteps={steps} ...")
        res = engine.generate(
            person_image=person,
            garment_image=garment,
            category="tops",
            garment_photo_type="flat-lay",
            num_timesteps=steps,
            guidance_scale=1.5,
            segmentation_free=True,
            seed=42,
        )
        row = {
            "num_timesteps": steps,
            "precision": engine.precision,
            "elapsed_s": res.elapsed_s,
            "peak_vram_mb": res.vram_mb,
            "resolution": f"{res.image.size[0]}x{res.image.size[1]}",
        }
        print(f"  -> {row}")
        results.append(row)

    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "model": "fashn-ai/fashn-vton-1.5 (972M pixel-space MMDiT)",
        "results": results,
    }
    out = BENCHMARKS_DIR / "results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved benchmarks to {out}")
    engine.unload()


if __name__ == "__main__":
    main()
