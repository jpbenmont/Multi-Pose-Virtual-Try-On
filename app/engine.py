"""Pluggable Virtual Try-On engine wrapper (FASHN VTON v1.5 + optional Leffa adapter note)."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.config import settings
from app.pose import (
    classify_pose_from_keypoints,
    is_garment_worn_by_model,
    is_grayscale_image,
    lock_background_pixels,
    pad_to_canvas,
    quick_pose_check,
    remap_keypoints_to_original,
    restore_original_size,
)
from app.schemas import PoseAnalysis

logger = logging.getLogger(__name__)


def weights_exist(weights_dir: Path | None = None) -> bool:
    """Return True when the core FASHN VTON v1.5 safetensors and DWPose models exist."""
    wd = weights_dir or settings.weights_path
    core = wd / "model.safetensors"
    dwpose_dir = wd / "dwpose"
    dw = dwpose_dir / "dw-ll_ucoco_384.onnx"
    yx = dwpose_dir / "yolox_l.onnx"
    return core.exists() and dw.exists() and yx.exists()


@dataclass
class TryOnGenerationResult:
    image: Image.Image
    elapsed_s: float
    vram_mb: float | None
    seed: int
    pose: PoseAnalysis


class FashnVtonEngine:
    """Thread-safe wrapper around FASHN VTON v1.5 (972M pixel-space MMDiT)."""

    def __init__(self, weights_dir: Path | None = None) -> None:
        self.weights_dir = weights_dir or settings.weights_path
        self._lock = threading.Lock()
        self._pipeline = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.precision = (
            "bf16"
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else ("fp16" if self.device == "cuda" else "fp32")
        )

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        with self._lock:
            if self._pipeline is not None:
                return
            if not weights_exist(self.weights_dir):
                raise FileNotFoundError(
                    f"Weights missing in '{self.weights_dir}'. "
                    "Run: .venv\\Scripts\\python.exe scripts\\download_weights.py"
                )
            from fashn_vton import TryOnPipeline

            logger.info(
                "Loading FASHN VTON v1.5 from %s on %s [%s]...",
                self.weights_dir,
                self.device,
                self.precision,
            )
            t0 = time.perf_counter()
            self._pipeline = TryOnPipeline(weights_dir=str(self.weights_dir))
            logger.info("FASHN VTON v1.5 ready in %.2fs.", time.perf_counter() - t0)

    def _extract_pose_overlay(self, person_image: Image.Image) -> PoseAnalysis:
        """Best-effort DWPose extraction using the pipeline's internal pose detector."""
        try:
            pipe = self._pipeline
            pose_det = getattr(pipe, "pose_detector", None)
            if pose_det is None:
                return quick_pose_check(person_image)

            img_np = np.array(person_image.convert("RGB"))
            # fashn_vton DWPose expects BGR or RGB depending on version; handle tuple/dict cleanly.
            pose_out = pose_det(img_np)
            if isinstance(pose_out, dict):
                bodies = pose_out.get("bodies", {})
                candidate = bodies.get("candidate")
                if candidate is not None and len(candidate) > 0:
                    h, w = img_np.shape[:2]
                    pts = np.asarray(candidate, dtype=np.float32)
                    if pts.max() <= 1.5:
                        pts[:, 0] *= w
                        pts[:, 1] *= h
                    return classify_pose_from_keypoints(pts, w, h)
        except Exception as exc:
            logger.warning(
                "DWPose overlay extraction failed; falling back to quick_pose_check: %s",
                exc,
            )
        return quick_pose_check(person_image)

    def generate(
        self,
        person_image: Image.Image,
        garment_image: Image.Image,
        category: str = "tops",
        garment_photo_type: str = "auto",
        num_timesteps: int = 30,
        guidance_scale: float = 1.5,
        segmentation_free: bool = False,
        seed: int | None = None,
        hd_upscale: bool = True,
    ) -> TryOnGenerationResult:
        """Run one pixel-space try-on inference and release unused VRAM afterwards."""
        if self._pipeline is None:
            self.load()

        actual_seed = int(seed) if seed is not None else int(time.time() * 1000) % 2_147_483_647
        original_rgb = person_image.convert("RGB")
        garment_rgb = garment_image.convert("RGB")
        original_size = original_rgb.size
        canvas_size = (576, 864)
        padded_person, crop_box = pad_to_canvas(original_rgb, canvas_size=canvas_size)

        # CRITICAL: Detect whether the garment photo has a human model wearing it.
        # Passing a model-worn photo as 'flat-lay' causes skin/arm colors to bleed onto sleeves!
        if garment_photo_type == "auto":
            resolved_type = "model" if is_garment_worn_by_model(garment_rgb) else "flat-lay"
        else:
            # Override incorrect 'flat-lay' flag automatically if a clear human face is visible.
            resolved_type = (
                "model"
                if (garment_photo_type == "flat-lay" and is_garment_worn_by_model(garment_rgb))
                else garment_photo_type
            )
        logger.info(
            "Try-on config: category=%s, garment_photo_type=%s (requested=%s), "
            "segmentation_free=%s, steps=%d, guidance=%.1f, orig_size=%s",
            category,
            resolved_type,
            garment_photo_type,
            segmentation_free,
            num_timesteps,
            guidance_scale,
            original_size,
        )

        with self._lock:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            pose = self._extract_pose_overlay(padded_person)
            pose.keypoints = remap_keypoints_to_original(pose.keypoints, crop_box, original_size)
            if is_grayscale_image(original_rgb) and not pose.quality_warning:
                pose.quality_warning = (
                    "Input photo is black & white — colour photos produce the most realistic blend."
                )

            t0 = time.perf_counter()

            result = self._pipeline(
                person_image=padded_person,
                garment_image=garment_rgb,
                category=category,
                garment_photo_type=resolved_type,
                num_timesteps=int(num_timesteps),
                guidance_scale=float(guidance_scale),
                segmentation_free=bool(segmentation_free),
                seed=actual_seed,
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                torch.cuda.empty_cache()
            else:
                peak_vram = None

            elapsed = round(time.perf_counter() - t0, 2)
            # Strictly restore exact uploaded width x height and aspect ratio.
            out_img = restore_original_size(
                result.images[0],
                crop_box=crop_box,
                canvas_size=canvas_size,
                original_size=original_size,
                sharpen=hd_upscale,
            )
            # Pixel-lock original background, face, hair, watch, and hands so they NEVER shift.
            hp = getattr(self._pipeline, "human_parser", None)
            if hp is not None and not segmentation_free:
                try:
                    out_img = lock_background_pixels(
                        original_rgb=original_rgb,
                        generated_rgb=out_img,
                        parser=hp,
                        category=category,
                    )
                except Exception as exc:
                    logger.warning("Background pixel-lock skipped: %s", exc)
            return TryOnGenerationResult(
                image=out_img,
                elapsed_s=elapsed,
                vram_mb=peak_vram,
                seed=actual_seed,
                pose=pose,
            )

    def unload(self) -> None:
        with self._lock:
            self._pipeline = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
