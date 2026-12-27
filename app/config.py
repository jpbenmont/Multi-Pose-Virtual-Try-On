"""Application configuration for PoseFit Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
BENCHMARKS_DIR = BASE_DIR / "benchmarks"

CategoryType = Literal["tops", "bottoms", "one-pieces"]
GarmentPhotoType = Literal["model", "flat-lay"]

FASHN_REPO = "fashn-ai/fashn-vton-1.5"
DWPOSE_URL = "https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx"
YOLOX_URL = "https://huggingface.co/yzd-v/DWPose/resolve/main/yolox_l.onnx"


class Settings(BaseSettings):
    """Runtime settings (env prefix: POSEFIT_)."""

    model_config = SettingsConfigDict(env_prefix="POSEFIT_", env_file=".env", extra="ignore")

    weights_dir: str = "weights"
    outputs_dir: str = "outputs"
    default_steps: int = 30
    default_guidance: float = 1.5
    segmentation_free: bool = True
    max_poses_per_job: int = 6
    max_upload_mb: int = 20
    preload_model: bool = False
    host: str = "127.0.0.1"
    port: int = 8001

    @property
    def weights_path(self) -> Path:
        p = Path(self.weights_dir)
        return p if p.is_absolute() else (BASE_DIR / p)

    @property
    def outputs_path(self) -> Path:
        p = Path(self.outputs_dir)
        return p if p.is_absolute() else (BASE_DIR / p)


settings = Settings()
