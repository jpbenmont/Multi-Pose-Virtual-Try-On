# PoseFit Studio — Multi-Pose Virtual Try-On

[![CI](https://github.com/jpbenmont/Multi-Pose-Virtual-Try-On/actions/workflows/ci.yml/badge.svg)](https://github.com/jpbenmont/Multi-Pose-Virtual-Try-On/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20CUDA%20BF16-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSockets-009688?logo=fastapi&logoColor=white)
![Model](https://img.shields.io/badge/FASHN%20VTON-v1.5%20MMDiT-1f2937)
![Catalog](https://img.shields.io/badge/Wardrobe-580%20Studio%20Items-334155)
![License](https://img.shields.io/badge/Apache--2.0%20Weights-MIT%20Code-blue)

A full-stack **multi-pose virtual try-on studio** powered by **FASHN VTON v1.5** (**972M pixel-space MMDiT**), **DWPose + YOLOX**, **PyTorch CUDA BF16**, and **FastAPI WebSockets** — running locally on an **8 GB RTX 4060 Laptop GPU** (~3.0 GB peak VRAM).

Upload a photo (or capture one live using the webcam silhouette guide), pick from **580 preloaded real studio wardrobe items** (or upload your own garment), watch a live scanline loading overlay with WebSocket progress, and inspect the result on an interactive **Before / After split slider** — with **exact original photo dimensions & aspect ratio preserved**.

---

*Originally conceived as a 2024–2025 college virtual try-on project and rebuilt cleanly with the newer **FASHN VTON v1.5** pixel-space MMDiT backbone, exact-size lossless pad/unpad restoration, semantic background pixel-locking (`frame_diff = 0.0000`), a **580-item studio catalog**, a **Live Fitting Room**, and a companion **Chrome Extension**.*

---

## Live Fitting Room & Chrome Extension (Anywear-Style Workflow)
- **Live Fitting Room tab:** 30 FPS mirrored webcam preview side-by-side with auto-refreshing, pixel-locked **FASHN VTON v1.5** try-on renders (runs 100% locally on an 8 GB RTX 4060 — ~22s @ 12 steps / ~36s @ 20 steps per refresh; note that true 24 FPS video diffusion requires cloud datacenter GPUs like H100s).
- **Manifest V3 Chrome Extension (`chrome-extension/`):**
  1. Open `chrome://extensions` → enable **Developer mode**
  2. Click **Load unpacked** → select `chrome-extension/`
  3. Right-click any clothing photo on any shopping website → **`Try on with PoseFit Studio`**

---

## Architecture

```mermaid
flowchart LR
    A["User Photo(s) / Live Webcam\n(Exact orig_w × orig_h)"] -->|"Lossless Pad (576×864)"| B["FastAPI Async Job Runner"]
    C["580-Item Studio Catalog\n(or Custom Garment)"] --> B
    B --> D["YOLOX + DWPose\n(Pose Angle + Skeleton)"]
    D --> E["FASHN VTON v1.5\n972M Pixel-Space MMDiT\nBF16 CUDA"]
    E -->|"Unpad → Exact orig_w × orig_h"| F["Lookbook Composer\nCompare PNG · Grid · ZIP"]
    E -->|"WebSocket /ws/jobs/{id}"| G["Obsidian Studio UI\nSplit Slider · DWPose Overlay"]
```

---

## Key Features
- **Pixel-Space MMDiT (`fashn-ai/fashn-vton-1.5`):** Runs directly in RGB pixel space (no VAE latent blur) so logos, prints, stripes, and fabric weave stay sharp.
- **Strict Exact-Size Preservation:** Lossless **letterbox-pad → infer → unpad → restore** pipeline keeps 100% of the user's uploaded `(width, height)` and aspect ratio untouched (`1920×1080 → 1920×1080`, `1080×1350 → 1080×1350`, `800×800 → 800×800`). DWPose keypoints remap accurately back to original coordinates.
- **580-Item Preloaded Real Wardrobe Catalog (`scripts/build_catalog.py`):**
  - **Tops:** 120 items *(native AI try-on)*
  - **Bottoms:** 120 items *(native AI try-on)*
  - **One-Pieces (Dresses / Sarees):** 110 items *(native AI try-on)*
  - **Footwear:** 120 items *(lookbook styling moodboard)*
  - **Accessories:** 110 items *(lookbook styling moodboard)*
  - Filterable by **Gender** (`All`, `Men`, `Women`, `Unisex`), dynamic **Colour**, instant **Search**, and deterministic **Sort** (`Curated`, `Gender`, `Type`, `Colour`, `Name A–Z`).
- **Effortless 3-Step Obsidian Studio UI:**
  1. **Upload Your Photo(s)** (1–6 poses) or click **Take webcam photo** (mirrored `2:3` body silhouette guide + `3s Timer`).
  2. **Pick Any Outfit** from the sorted wardrobe grid (or **Upload custom**).
  3. **Click `Try On Selected Item`** → auto-navigates to the Result stage with a studio **scanline loading overlay + live timer**, then reveals the interactive **Before / After split slider**, **DWPose skeleton toggle**, **Maskless vs. Masked** ablation toggle, **Lookbook Contact Sheet**, and **ZIP download**.

---

## Quick Start

### 1. Environment Setup (`uv`)
```powershell
uv venv --python 3.12 .venv
git clone --depth 1 https://github.com/fashn-AI/fashn-vton-1.5.git vendor\fashn-vton-1.5
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe fastapi "uvicorn[standard]" python-multipart pydantic pydantic-settings pillow "numpy>=1.26.4,<2.3" opencv-python-headless safetensors huggingface-hub einops tqdm matplotlib fashn-human-parser onnxruntime websockets pyarrow pytest httpx ruff
uv pip install --python .venv\Scripts\python.exe --no-deps -e vendor\fashn-vton-1.5
```

### 2. Download Weights (~2.2 GB, Apache-2.0) & Build 580-Item Catalog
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

### 5. Docker
```bash
docker build -t posefit-studio .
docker run -p 8001:8001 -v ./weights:/app/weights -v ./catalog:/app/catalog posefit-studio
```

---

## Hardware Benchmarks

Measured locally on **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)**, `576×864` internal canvas, `PyTorch 2.11.0+cu128`, `bfloat16` (`scripts/benchmark.py`):

| Timesteps | Precision | Internal Canvas | Time / Pose | Peak VRAM |
| :--- | :--- | :--- | ---: | ---: |
| **20** *(Fast)* | `bf16` | `576×864` | **35.80 s** | **3,027.1 MB** |
| **30** *(Balanced)* | `bf16` | `576×864` | **51.97 s** | **3,027.1 MB** |
| **50** *(Studio)* | `bf16` | `576×864` | **86.49 s** | **3,027.1 MB** |

*Fits comfortably inside 8 GB VRAM (~3.0 GB allocated during sampling). DWPose/YOLOX ONNX preprocessors run on CPU when using the CPU `onnxruntime` wheel; the main 972M pixel-space MMDiT runs on CUDA BF16.*

---

## API Endpoints
| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/health` | `GET` | GPU, VRAM, precision, and weights readiness |
| `/api/catalog` | `GET` | Query 580-item wardrobe (`category`, `gender`, `colour`, `q`, `sort`) |
| `/api/tryon` | `POST` | Launch async multi-pose try-on job (catalog ID or custom garment upload) |
| `/ws/jobs/{job_id}` | `WS` | Live progress updates per pose |
| `/api/jobs` | `GET` | Recent saved lookbook runs |
| `/api/jobs/{job_id}` | `GET` | Fetch metadata & URLs for a single run |
| `/api/skeleton` | `GET` | DWPose COCO-18 skeleton edge topology |
| `/api/benchmarks` | `GET` | Measured hardware benchmark results |

---

## Credits & Third-Party Licenses
Application source code is released under the **MIT License** ([LICENSE](LICENSE)). Pretrained weights and catalog dataset are governed by their original authors:

| Component | Source | License |
| :--- | :--- | :--- |
| **FASHN VTON v1.5** | [fashn-AI/fashn-vton-1.5](https://github.com/fashn-AI/fashn-vton-1.5) / [HF](https://huggingface.co/fashn-ai/fashn-vton-1.5) | **Apache-2.0** |
| **DWPose & YOLOX** | [yzd-v/DWPose](https://huggingface.co/yzd-v/DWPose) | **Apache-2.0** |
| **Human Parser** *(masked mode)* | `fashn-human-parser` | **Apache-2.0** |
| **Wardrobe Catalog Dataset** | [ceyda/fashion-products-small](https://huggingface.co/datasets/ceyda/fashion-products-small) | See dataset card |

**Note on Footwear & Accessories:** FASHN VTON v1.5 natively generates `tops`, `bottoms`, and `one-pieces`. Footwear and Accessories are browsable in the **Lookbook Styling** moodboard and clearly labeled so users never get distorted outputs. Synthesizing brand-new body poses from a single photo (e.g., [`franciszzj/Leffa`](https://github.com/franciszzj/Leffa), MIT) typically needs 12–16 GB+ VRAM and is documented as a cloud-GPU extension in [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md).
