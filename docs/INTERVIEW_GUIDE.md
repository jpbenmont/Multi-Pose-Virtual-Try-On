# PoseFit Studio — Interview & Architecture Guide

A crisp walkthrough of the engineering decisions behind **Multi-Pose Virtual Try-On** so you can explain every layer clearly.

---

## 1. The 30-Second Pitch
> "I built **PoseFit Studio**, a full-stack multi-pose virtual try-on web app powered by **FASHN VTON v1.5** — a 972M-parameter **pixel-space Multimodal Diffusion Transformer (MMDiT)** — paired with **DWPose** and **YOLOX** for pose analysis. Users upload a garment and up to 6 person poses (front, 3/4, side), monitor live generation over WebSockets, drag a before/after split slider, toggle DWPose skeletons, switch between maskless and masked inference, and export a multi-pose lookbook contact sheet or ZIP bundle — all running locally on an **RTX 4060 (8 GB VRAM)** in BF16."

---

## 2. Key Technical Decisions

### Why Pixel-Space MMDiT (`FASHN VTON v1.5`) instead of Latent U-Net (`IDM-VTON` / `OOTDiffusion`)?
- Traditional latent diffusion models encode images through a VAE bottleneck, which softens fine garment logos, text, and woven textures.
- **FASHN VTON v1.5** operates directly in **pixel space** with a 972M MMDiT (patch size 12×12, double-stream + single-stream attention blocks), preserving crisp detail without heavy dual-UNet VRAM bloat.

### Why `segmentation_free=True` (Maskless Mode)?
- Traditional hard segmentation masks clip loose sleeves, jackets, and hair and erase tattoos or unswapped accessories.
- Maskless mode lets the transformer infer natural garment boundaries directly while keeping identity, hands, and unswapped clothing intact. We expose a toggle so users can run side-by-side ablations against masked mode (`fashn-human-parser`).

### How does it fit in 8 GB VRAM?
- Native `bfloat16` precision on RTX 40-series Tensor Cores.
- Sequential pose processing with `torch.cuda.empty_cache()` between poses inside `app/engine.py` so multi-pose batches never OOM.
- Async FastAPI background jobs + WebSocket progress streaming keep the UI responsive during diffusion sampling.

### Honest Scope Note on "Multi-Pose"
- Local **8 GB VRAM** runs **Multi-Pose Batch Try-On** (same garment transferred across multiple uploaded poses).
- Full *single-image Pose Transfer* (synthesizing a brand-new body pose from 1 photo via `franciszzj/Leffa` + DensePose + SCHP) needs ~12–16 GB VRAM and is documented as a pluggable cloud-GPU extension.

---

### How do you preserve the user's exact photo size & aspect ratio?
We use a lossless **pad → infer → unpad → restore** pipeline (`app/pose.py`). Every uploaded image is letterbox-padded onto FASHN VTON's native `576×864` canvas (zero cropping or stretching), then unpadded and Lanczos-resized strictly back to the user's exact `(orig_w, orig_h)` after generation. DWPose keypoints remap into the exact original pixel space as well.

### Likely Future Upgrades
- Integrate **`franciszzj/Leffa`** (MIT) behind a cloud worker for single-photo → novel-pose generation.
- Add **video virtual try-on** (spatiotemporal DiT models like `MagicTryOn`) and **garment-category auto-detection**.
- Export DWPose/YOLOX to TensorRT or CUDA ONNX Runtime for lower preprocessing latency.
