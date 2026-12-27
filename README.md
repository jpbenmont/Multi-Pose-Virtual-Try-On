# PoseFit Studio — Multi-Pose Virtual Try-On

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20CUDA%20BF16-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSockets-009688?logo=fastapi&logoColor=white)
![Model](https://img.shields.io/badge/FASHN%20VTON-v1.5%20MMDiT-1f2937)
![License](https://img.shields.io/badge/Apache--2.0%20Weights-MIT%20Code-blue)

A full-stack **multi-pose virtual try-on studio** powered by **FASHN VTON v1.5** (**972M pixel-space MMDiT**), **DWPose + YOLOX**, **PyTorch CUDA BF16**, and **FastAPI WebSockets**.

Upload one garment (`tops`, `bottoms`, or `one-pieces`) and **1–6 person poses** (front, 3/4 turn, side), inspect live generation progress, drag an interactive **before/after split slider**, toggle **DWPose skeleton overlays**, compare **maskless vs. masked** inference, and export high-resolution PNGs, a **multi-pose lookbook grid**, or a complete **ZIP bundle** — running locally on an **8 GB RTX 4060**.

---

## Architecture

```mermaid
flowchart LR
    A["Garment + 1–6 Pose Photos"] -->|"REST POST /api/tryon"| B["FastAPI Async Job Runner"]
    B --> C["Pose Analysis\nYOLOX + DWPose\n(Front / 3/4 / Side)"]
    C --> D["FASHN VTON v1.5\n972M Pixel-Space MMDiT\nBF16 CUDA · 576×864"]
    D --> E["Lookbook Composer\nSide-by-Side · Contact Grid · ZIP"]
    D -->|"WebSocket /ws/jobs/{id}"| F["Obsidian Studio UI\nSplit Slider · Skeleton Overlay"]
```

---

## Key Features
- **Pixel-Space MMDiT (`fashn-ai/fashn-vton-1.5`):** Bypasses VAE latent bottlenecks so logos, stripes, and fabric weave remain sharp.
- **Multi-Pose Batch Try-On:** Process up to 6 different poses for the same garment in one run with automatic CUDA cache cleanup between poses to fit **8 GB VRAM** safely.
- **Maskless & Masked Modes:** Toggle `segmentation_free` on/off for clean ablation comparisons (`fashn-human-parser`).
- **DWPose Orientation & Quality Checks:** Estimates pose angle (`Front`, `3/4 Turn`, `Side`), flags low-resolution or extreme-profile inputs, and renders a toggleable DWPose skeleton overlay.
- **Studio Exports:** Download individual try-on PNGs, side-by-side comparison PNGs, a multi-pose **lookbook contact sheet**, or a complete **ZIP archive**.
- **Engineering Polish:** `uv` + `pyproject.toml`, Pydantic v2, `.env.example`, Ruff linting, `pytest`, Docker, GitHub Actions CI, local benchmarking script, and [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md).

---

## Quick Start

### 1. Environment Setup (`uv`)
```powershell
uv venv --python 3.12 .venv
git clone --depth 1 https://github.com/fashn-AI/fashn-vton-1.5.git vendor\fashn-vton-1.5
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe fastapi "uvicorn[standard]" python-multipart pydantic pydantic-settings pillow "numpy>=1.26.4,<2.3" opencv-python-headless safetensors huggingface-hub einops tqdm matplotlib fashn-human-parser onnxruntime websockets pytest httpx ruff
uv pip install --python .venv\Scripts\python.exe --no-deps -e vendor\fashn-vton-1.5
```

### 2. Download Weights (~2.3 GB, Apache-2.0) & Build 580-Item Wardrobe Catalog
```powershell
.venv\Scripts\python.exe scripts\download_weights.py
.venv\Scripts\python.exe scripts\build_catalog.py
```

### 3. Run PoseFit Studio
```powershell
.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8001
```
Open **http://127.0.0.1:8001** (API docs: **http://127.0.0.1:8001/docs**).

### 4. Benchmark, Lint & Test
```powershell
.venv\Scripts\python.exe scripts\benchmark.py
.venv\Scripts\ruff.exe check app scripts tests
.venv\Scripts\pytest.exe -v
```

---

## Hardware Benchmarks

Measured locally on **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)**, `576×864` resolution, `PyTorch 2.11.0+cu128`, `bfloat16` (`scripts/benchmark.py`):

<!-- BENCHMARK_TABLE_START -->
| Timesteps | Precision | Resolution | Time / Pose | Peak VRAM |
| :--- | :--- | :--- | ---: | ---: |
| **20** *(Fast)* | `bf16` | `576×864` | **35.80 s** | **3,027.1 MB** |
| **30** *(Balanced)* | `bf16` | `576×864` | **51.97 s** | **3,027.1 MB** |
| **50** *(Studio)* | `bf16` | `576×864` | **86.49 s** | **3,027.1 MB** |
<!-- BENCHMARK_TABLE_END -->

*Fits comfortably inside 8 GB VRAM (~3.0 GB peak allocated during diffusion sampling). DWPose/YOLOX ONNX preprocessors run on CPU when `onnxruntime` CPU wheel is used; main 972M pixel-space MMDiT executes on CUDA BF16.*

---

## Credits & Third-Party Licenses
Application source code is released under the **MIT License** ([LICENSE](LICENSE)). Pretrained weights are governed by their respective licenses:

| Component | Source | License |
| :--- | :--- | :--- |
| **FASHN VTON v1.5** | [fashn-AI/fashn-vton-1.5](https://github.com/fashn-AI/fashn-vton-1.5) / [HF](https://huggingface.co/fashn-ai/fashn-vton-1.5) | **Apache-2.0** |
| **DWPose & YOLOX** | [yzd-v/DWPose](https://huggingface.co/yzd-v/DWPose) | **Apache-2.0** |
| **Human Parser** *(masked mode)* | `fashn-human-parser` | **Apache-2.0** |

**Note on single-photo Pose Transfer:** Synthesizing brand-new body poses from a single photo (e.g., via [`franciszzj/Leffa`](https://github.com/franciszzj/Leffa), MIT) typically requires 12–16 GB+ VRAM and is documented as a cloud-GPU extension in [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md).
