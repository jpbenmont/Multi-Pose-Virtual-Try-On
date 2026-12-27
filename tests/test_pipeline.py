"""Unit tests for pose estimation, contact sheet grid, comparisons, and job persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from app.composer import build_zip_bundle, make_comparison_image, make_multipose_grid
from app.pose import classify_pose_from_keypoints, quick_pose_check
from app.schemas import TryOnJobRecord
from app.storage import JobStore


def test_classify_pose_front_and_side() -> None:
    # COCO-17: wide shoulders relative to torso height -> Front
    front_kps = np.zeros((17, 3), dtype=np.float32)
    front_kps[5] = [300, 150, 0.99]  # left shoulder
    front_kps[6] = [140, 150, 0.99]  # right shoulder (width=160)
    front_kps[11] = [270, 350, 0.99]
    front_kps[12] = [170, 350, 0.99]  # torso_h=200 -> ratio=0.80
    res_front = classify_pose_from_keypoints(front_kps, 576, 864)
    assert res_front.pose_label == "Front"
    assert res_front.shoulder_ratio >= 0.62

    # Narrow shoulders -> Side
    side_kps = front_kps.copy()
    side_kps[5] = [220, 150, 0.99]
    side_kps[6] = [190, 150, 0.99]  # width=30, torso_h=200 -> ratio=0.15
    res_side = classify_pose_from_keypoints(side_kps, 576, 864)
    assert res_side.pose_label == "Side"
    assert res_side.quality_warning is not None


def test_quick_pose_check_low_res() -> None:
    small = Image.new("RGB", (200, 300), (100, 100, 100))
    assert quick_pose_check(small).quality_warning is not None
    good = Image.new("RGB", (576, 864), (100, 100, 100))
    assert quick_pose_check(good).quality_warning is None


def test_comparison_grid_and_zip(tmp_path: Path) -> None:
    garment = Image.new("RGB", (300, 400), (40, 70, 120))
    person = Image.new("RGB", (300, 400), (200, 180, 170))
    result = Image.new("RGB", (576, 864), (60, 120, 90))

    cmp_img = make_comparison_image(person, result, pose_label="Front")
    assert cmp_img.size[0] > result.size[0] * 2

    grid = make_multipose_grid(garment, [("Front", result), ("3/4 Turn", result)])
    assert grid.size[0] > 700 and grid.size[1] > 500

    p1 = tmp_path / "a.png"
    result.save(p1)
    zip_path = build_zip_bundle(tmp_path / "bundle.zip", [("pose1.png", p1)])
    assert zip_path.exists() and zip_path.stat().st_size > 100


def test_job_store_roundtrip(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    rec = TryOnJobRecord(
        job_id="abc123",
        status="completed",
        created_at="2026-12-27T12:00:00+00:00",
        category="tops",
        garment_photo_type="flat-lay",
        num_timesteps=30,
        guidance_scale=1.5,
        segmentation_free=True,
        seed=42,
        garment_url="/outputs/abc123/garment.png",
        total_poses=2,
        completed_poses=2,
    )
    store.save(rec)
    reloaded = JobStore(tmp_path)
    got = reloaded.get("abc123")
    assert got is not None and got.total_poses == 2 and got.category == "tops"


def test_smart_portrait_crop_and_hd_polish() -> None:
    from app.pose import polish_output_hd, smart_portrait_crop

    wide = Image.new("RGB", (1280, 720), (180, 170, 165))
    cropped = smart_portrait_crop(wide)
    assert cropped.size[0] < cropped.size[1]
    assert abs((cropped.size[0] / cropped.size[1]) - (2.0 / 3.0)) < 0.02

    portrait = Image.new("RGB", (576, 864), (180, 170, 165))
    assert smart_portrait_crop(portrait).size == (576, 864)

    hd = polish_output_hd(portrait, upscale=True)
    assert hd.size == (1152, 1728)
