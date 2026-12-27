"""FastAPI server for PoseFit Studio — Multi-Pose Virtual Try-On."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.composer import build_zip_bundle, make_comparison_image, make_multipose_grid
from app.config import BASE_DIR, BENCHMARKS_DIR, STATIC_DIR, settings
from app.engine import FashnVtonEngine, weights_exist
from app.pose import BODY_EDGES, load_rgb_image
from app.schemas import HealthResponse, PoseResultItem, TryOnJobRecord
from app.storage import JobStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("posefit")


class AppState:
    engine: FashnVtonEngine
    store: JobStore
    subscribers: dict[str, set[WebSocket]]


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.engine = FashnVtonEngine(weights_dir=settings.weights_path)
    state.store = JobStore(outputs_dir=settings.outputs_path)
    state.subscribers = {}
    if settings.preload_model and weights_exist(settings.weights_path):
        try:
            state.engine.load()
        except Exception as exc:
            logger.warning("Model preload skipped: %s", exc)
    logger.info("PoseFit Studio ready at http://%s:%d", settings.host, settings.port)
    yield
    state.engine.unload()


app = FastAPI(
    title="PoseFit Studio API",
    description=(
        "Multi-Pose Virtual Try-On Studio powered by FASHN VTON v1.5 "
        "(972M pixel-space MMDiT, Apache-2.0) and DWPose."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
settings.outputs_path.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(settings.outputs_path)), name="outputs")
CATALOG_DIR = BASE_DIR / "catalog"
CATALOG_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/catalog", StaticFiles(directory=str(CATALOG_DIR)), name="catalog")


def _load_catalog() -> dict[str, object]:
    index_path = CATALOG_DIR / "index.json"
    if not index_path.exists():
        return {"counts": {}, "total": 0, "items": []}
    return json.loads(index_path.read_text(encoding="utf-8"))


def _find_catalog_item(item_id: str) -> dict[str, object] | None:
    data = _load_catalog()
    for item in data.get("items", []):
        if str(item.get("id")) == str(item_id):
            return item
    return None


async def _broadcast(job_id: str, payload: dict[str, object]) -> None:
    sockets = list(state.subscribers.get(job_id, set()))
    dead: list[WebSocket] = []
    for ws in sockets:
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        state.subscribers.get(job_id, set()).discard(ws)


@app.get("/", include_in_schema=False)
async def dashboard() -> FileResponse:
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Studio UI not found.")
    return FileResponse(str(index))


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    cuda_ok = torch.cuda.is_available()
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        if cuda_ok
        else None
    )
    return HealthResponse(
        status="ok",
        engine="FASHN VTON v1.5 (972M pixel-space MMDiT)",
        model_loaded=state.engine.is_loaded,
        weights_ready=weights_exist(settings.weights_path),
        cuda_available=cuda_ok,
        gpu_name=torch.cuda.get_device_name(0) if cuda_ok else None,
        vram_total_gb=vram_gb,
        precision=state.engine.precision,
        active_jobs=state.store.active_count(),
    )


@app.get("/api/skeleton")
async def skeleton_meta() -> dict[str, object]:
    return {"edges": [list(e) for e in BODY_EDGES]}


@app.get("/api/catalog")
async def get_catalog(
    category: str | None = None,
    gender: str | None = None,
    colour: str | None = None,
    q: str | None = None,
    sort: str = "curated",
    limit: int = 200,
) -> JSONResponse:
    data = _load_catalog()
    all_items = list(data.get("items", []))
    # Collect available colours for the selected category so filter UI stays clean.
    scoped = (
        [i for i in all_items if i.get("category") == category]
        if (category and category != "all")
        else all_items
    )
    colours = sorted({str(i.get("colour", "")).strip() for i in scoped if i.get("colour")})

    items = list(scoped)
    if gender and gender.lower() != "all":
        g_low = gender.lower()
        items = [i for i in items if g_low == str(i.get("gender", "")).strip().lower()]
    if colour and colour.lower() != "all":
        c_low = colour.lower()
        items = [i for i in items if c_low == str(i.get("colour", "")).strip().lower()]
    if q and q.strip():
        needle = q.strip().lower()
        items = [
            i
            for i in items
            if needle in str(i.get("name", "")).lower()
            or needle in str(i.get("colour", "")).lower()
            or needle in str(i.get("article_type", "")).lower()
            or needle in str(i.get("gender", "")).lower()
        ]

    # Deterministic, clean sorting for every view.
    gender_rank = {"men": 0, "women": 1, "unisex": 2, "boys": 3, "girls": 4}
    if sort == "colour":
        items.sort(
            key=lambda i: (
                str(i.get("colour") or "zzz").lower(),
                gender_rank.get(str(i.get("gender", "")).lower(), 9),
                str(i.get("name", "")).lower(),
            )
        )
    elif sort == "name":
        items.sort(key=lambda i: str(i.get("name", "")).lower())
    elif sort == "type":
        items.sort(
            key=lambda i: (
                str(i.get("article_type", "")).lower(),
                gender_rank.get(str(i.get("gender", "")).lower(), 9),
                str(i.get("name", "")).lower(),
            )
        )
    elif sort == "gender":
        items.sort(
            key=lambda i: (
                gender_rank.get(str(i.get("gender", "")).lower(), 9),
                str(i.get("colour") or "zzz").lower(),
                str(i.get("name", "")).lower(),
            )
        )
    else:
        # Curated default: Men -> Women -> Unisex, grouped by article type & colour.
        items.sort(
            key=lambda i: (
                gender_rank.get(str(i.get("gender", "")).lower(), 9),
                str(i.get("article_type", "")).lower(),
                str(i.get("colour") or "zzz").lower(),
                int(i["id"]) if str(i.get("id", "")).isdigit() else 0,
            )
        )

    return JSONResponse(
        {
            "total": data.get("total", 0),
            "counts": data.get("counts", {}),
            "colours": colours,
            "filtered": len(items),
            "items": items[: max(1, min(600, limit))],
        }
    )


@app.get("/api/benchmarks")
async def get_benchmarks() -> JSONResponse:
    path = BENCHMARKS_DIR / "results.json"
    if not path.exists():
        return JSONResponse({"available": False, "results": []})
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/jobs", response_model=list[TryOnJobRecord])
async def list_jobs() -> list[TryOnJobRecord]:
    return state.store.list_recent(limit=20)


@app.get("/api/jobs/{job_id}", response_model=TryOnJobRecord)
async def get_job(job_id: str) -> TryOnJobRecord:
    rec = state.store.get(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return rec


async def _run_tryon_job(
    job_id: str,
    garment_path: Path,
    pose_paths: list[tuple[int, str, Path]],
    category: str,
    garment_photo_type: str,
    num_timesteps: int,
    guidance_scale: float,
    segmentation_free: bool,
    base_seed: int | None,
    hd_upscale: bool = True,
) -> None:
    record = state.store.get(job_id)
    if record is None:
        return
    record.status = "running"
    state.store.save(record)
    await _broadcast(job_id, {"event": "status", "status": "running", "completed": 0})

    jdir = state.store.job_dir(job_id)
    garment_img = load_rgb_image(garment_path)
    zip_files: list[tuple[str, Path]] = [("garment.png", garment_path)]
    grid_items: list[tuple[str, object]] = []
    elapsed_list: list[float] = []
    vram_list: list[float] = []

    try:
        for idx, pose_name, p_path in pose_paths:
            await _broadcast(
                job_id,
                {
                    "event": "progress",
                    "pose_index": idx,
                    "pose_name": pose_name,
                    "completed": record.completed_poses,
                    "total": record.total_poses,
                    "message": f"Generating pose {idx + 1}/{record.total_poses} ({pose_name})…",
                },
            )
            person_img = load_rgb_image(p_path)
            pose_seed = (base_seed + idx) if base_seed is not None else None

            res = await asyncio.to_thread(
                state.engine.generate,
                person_img,
                garment_img,
                category,
                garment_photo_type,
                num_timesteps,
                guidance_scale,
                segmentation_free,
                pose_seed,
                hd_upscale,
            )

            out_path = jdir / f"result_{idx:02d}.png"
            cmp_path = jdir / f"compare_{idx:02d}.png"
            res.image.save(out_path, format="PNG")
            cmp_img = make_comparison_image(person_img, res.image, pose_label=res.pose.pose_label)
            cmp_img.save(cmp_path, format="PNG")

            pose_slug = res.pose.pose_label.replace(" ", "_")
            zip_files.append((f"pose_{idx + 1}_{pose_slug}.png", out_path))
            zip_files.append((f"compare_{idx + 1}.png", cmp_path))
            grid_items.append((f"Pose {idx + 1} · {res.pose.pose_label}", res.image))
            elapsed_list.append(res.elapsed_s)
            if res.vram_mb is not None:
                vram_list.append(res.vram_mb)

            item = PoseResultItem(
                pose_index=idx,
                pose_name=pose_name,
                pose_label=res.pose.pose_label,
                seed=res.seed,
                elapsed_s=res.elapsed_s,
                vram_mb=res.vram_mb,
                input_url=f"/outputs/{job_id}/{p_path.name}",
                output_url=f"/outputs/{job_id}/{out_path.name}",
                compare_url=f"/outputs/{job_id}/{cmp_path.name}",
                width=res.image.size[0],
                height=res.image.size[1],
                keypoints=res.pose.keypoints,
                quality_warning=res.pose.quality_warning,
            )
            record.results.append(item)
            record.completed_poses += 1
            record.avg_elapsed_s = round(sum(elapsed_list) / len(elapsed_list), 2)
            record.peak_vram_mb = round(max(vram_list), 1) if vram_list else None
            state.store.save(record)
            await _broadcast(
                job_id,
                {
                    "event": "pose_done",
                    "item": item.model_dump(),
                    "completed": record.completed_poses,
                    "total": record.total_poses,
                },
            )

        # Compose multi-pose contact sheet grid and ZIP archive
        grid_path = jdir / "lookbook_grid.png"
        grid_img = make_multipose_grid(garment_img, grid_items)  # type: ignore[arg-type]
        grid_img.save(grid_path, format="PNG")
        zip_files.append(("lookbook_grid.png", grid_path))

        zip_path = jdir / f"posefit_{job_id[:8]}.zip"
        build_zip_bundle(zip_path, zip_files)

        record.grid_url = f"/outputs/{job_id}/{grid_path.name}"
        record.zip_url = f"/outputs/{job_id}/{zip_path.name}"
        record.status = "completed"
        state.store.save(record)
        await _broadcast(job_id, {"event": "completed", "job": record.model_dump()})
    except Exception as exc:
        logger.exception("Try-on job %s failed: %s", job_id, exc)
        record.status = "failed"
        record.error = str(exc)
        state.store.save(record)
        await _broadcast(job_id, {"event": "failed", "error": str(exc)})


@app.post("/api/tryon", response_model=TryOnJobRecord)
async def create_tryon_job(
    poses: list[UploadFile] = File(...),
    garment: UploadFile | None = File(None),
    garment_catalog_id: str | None = Form(None),
    garment_url: str | None = Form(None),
    category: str = Form("tops"),
    garment_photo_type: str = Form("auto"),
    num_timesteps: int = Form(30),
    guidance_scale: float = Form(1.5),
    segmentation_free: bool = Form(False),
    hd_upscale: bool = Form(True),
    seed: int | None = Form(None),
) -> TryOnJobRecord:
    if category not in {"tops", "bottoms", "one-pieces"}:
        raise HTTPException(
            status_code=400,
            detail="Try-on currently supports tops, bottoms, and one-pieces.",
        )
    if garment_photo_type not in {"auto", "model", "flat-lay"}:
        raise HTTPException(status_code=400, detail="Invalid garment_photo_type.")
    if garment is None and not garment_catalog_id and not garment_url:
        raise HTTPException(status_code=400, detail="Select a catalog item or upload a garment.")
    if not poses:
        raise HTTPException(status_code=400, detail="Upload at least one person pose image.")
    if len(poses) > settings.max_poses_per_job:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {settings.max_poses_per_job} poses per batch.",
        )

    num_timesteps = max(10, min(60, int(num_timesteps)))
    guidance_scale = max(1.0, min(4.0, float(guidance_scale)))
    max_bytes = settings.max_upload_mb * 1024 * 1024

    job_id = uuid.uuid4().hex[:12]
    jdir = state.store.job_dir(job_id)
    garment_path = jdir / "garment.png"

    if garment_url:
        import urllib.request

        if not garment_url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="Invalid garment URL.")
        try:
            req = urllib.request.Request(
                garment_url, headers={"User-Agent": "PoseFitStudio/1.0"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                g_bytes = resp.read(max_bytes + 1)
            if len(g_bytes) > max_bytes:
                raise HTTPException(status_code=413, detail="Garment image exceeds upload limit.")
            load_rgb_image(g_bytes).save(garment_path, format="PNG")
            garment_photo_type = "auto"
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Could not fetch garment URL: {exc}"
            ) from exc
    elif garment_catalog_id:
        item = _find_catalog_item(garment_catalog_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Selected catalog item not found.")
        if not item.get("tryon_supported"):
            raise HTTPException(
                status_code=400,
                detail=(
                    "This category is for lookbook styling; "
                    "try-on supports Tops, Bottoms & One-Pieces."
                ),
            )
        rel_url = str(item["image_url"]).lstrip("/")
        src_path = BASE_DIR / rel_url
        if not src_path.exists():
            raise HTTPException(status_code=404, detail="Catalog image file missing.")
        load_rgb_image(src_path).save(garment_path, format="PNG")
        category = str(item["category"])
        garment_photo_type = "auto"
    else:
        assert garment is not None
        g_bytes = await garment.read()
        if len(g_bytes) > max_bytes:
            raise HTTPException(status_code=413, detail="Garment image exceeds upload limit.")
        load_rgb_image(g_bytes).save(garment_path, format="PNG")

    saved_poses: list[tuple[int, str, Path]] = []
    for idx, p_file in enumerate(poses):
        p_bytes = await p_file.read()
        if len(p_bytes) > max_bytes:
            raise HTTPException(status_code=413, detail=f"Pose {idx + 1} exceeds upload limit.")
        p_path = jdir / f"input_{idx:02d}.png"
        load_rgb_image(p_bytes).save(p_path, format="PNG")
        saved_poses.append((idx, p_file.filename or f"pose_{idx + 1}.png", p_path))

    record = TryOnJobRecord(
        job_id=job_id,
        status="queued",
        created_at=datetime.now(UTC).isoformat(),
        category=category,
        garment_photo_type=garment_photo_type,
        num_timesteps=num_timesteps,
        guidance_scale=guidance_scale,
        segmentation_free=segmentation_free,
        seed=seed,
        garment_url=f"/outputs/{job_id}/garment.png",
        total_poses=len(saved_poses),
    )
    state.store.save(record)

    asyncio.create_task(
        _run_tryon_job(
            job_id=job_id,
            garment_path=garment_path,
            pose_paths=saved_poses,
            category=category,
            garment_photo_type=garment_photo_type,
            num_timesteps=num_timesteps,
            guidance_scale=guidance_scale,
            segmentation_free=segmentation_free,
            base_seed=seed,
            hd_upscale=hd_upscale,
        )
    )
    return record


@app.websocket("/ws/jobs/{job_id}")
async def job_progress_ws(ws: WebSocket, job_id: str) -> None:
    await ws.accept()
    state.subscribers.setdefault(job_id, set()).add(ws)
    try:
        current = state.store.get(job_id)
        if current is not None:
            await ws.send_json({"event": "snapshot", "job": current.model_dump()})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        state.subscribers.get(job_id, set()).discard(ws)
