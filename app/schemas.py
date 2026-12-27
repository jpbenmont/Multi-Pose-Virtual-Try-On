"""Pydantic v2 schemas for PoseFit Studio REST and WebSocket endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Keypoint2D(BaseModel):
    x: float
    y: float
    score: float = 1.0


class PoseAnalysis(BaseModel):
    pose_label: str  # Front | 3/4 Turn | Side | Unknown
    orientation_deg: float = 0.0
    shoulder_ratio: float = 1.0
    quality_warning: str | None = None
    keypoints: list[list[float]] = Field(default_factory=list)  # [[x, y, score], ...]


class PoseResultItem(BaseModel):
    pose_index: int
    pose_name: str
    pose_label: str
    seed: int
    elapsed_s: float
    vram_mb: float | None = None
    input_url: str
    output_url: str
    compare_url: str
    width: int
    height: int
    keypoints: list[list[float]] = Field(default_factory=list)
    quality_warning: str | None = None


class TryOnJobRecord(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at: str
    category: str
    garment_photo_type: str
    num_timesteps: int
    guidance_scale: float
    segmentation_free: bool
    seed: int | None
    garment_url: str
    grid_url: str | None = None
    zip_url: str | None = None
    total_poses: int
    completed_poses: int = 0
    avg_elapsed_s: float | None = None
    peak_vram_mb: float | None = None
    error: str | None = None
    results: list[PoseResultItem] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    engine: str
    model_loaded: bool
    weights_ready: bool
    cuda_available: bool
    gpu_name: str | None
    vram_total_gb: float | None
    precision: str
    active_jobs: int
