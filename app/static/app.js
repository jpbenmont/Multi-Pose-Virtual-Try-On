const el = (id) => document.getElementById(id);

let poseFiles = [];
let selectedItem = null; // catalog item object
let customGarmentFile = null;
let stylingPicks = [];
let activeCategory = "tops";
let catalogCounts = {};
let activeJob = null;
let activeResult = null;
let skeletonEdges = [];
let jobWs = null;
let draggingSplit = false;
let camStream = null;
let genTimerHandle = null;
let genStartMs = 0;
let liveStream = null;
let liveRunning = false;
let liveBusy = false;
let liveTimerHandle = null;
let liveStartMs = 0;
let externalGarmentUrl = null;

function startGenOverlay(label = "Generating try-on…") {
  el("gen-label").textContent = label;
  el("gen-timer").textContent = "0.0s";
  el("gen-overlay").classList.remove("hidden");
  genStartMs = performance.now();
  if (genTimerHandle) clearInterval(genTimerHandle);
  genTimerHandle = setInterval(() => {
    const secs = (performance.now() - genStartMs) / 1000;
    el("gen-timer").textContent = `${secs.toFixed(1)}s`;
  }, 100);
}

function stopGenOverlay() {
  if (genTimerHandle) {
    clearInterval(genTimerHandle);
    genTimerHandle = null;
  }
  el("gen-overlay").classList.add("hidden");
}

async function init() {
  try {
    const [hRes, sRes, jRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/skeleton"),
      fetch("/api/jobs"),
    ]);
    const health = await hRes.json();
    el("status-dot").classList.toggle("ready", health.weights_ready);
    const gpu = (health.gpu_name || "CPU").replace("NVIDIA GeForce ", "");
    el("sys-meta").textContent = `${gpu} · ${health.precision.toUpperCase()}`;

    skeletonEdges = (await sRes.json()).edges || [];
    renderHistory(await jRes.json());
    await loadCatalog("tops");

    // Support Chrome extension handoff: /?garment_url=...&mode=live
    const params = new URLSearchParams(window.location.search);
    const gUrl = params.get("garment_url");
    if (gUrl) {
      externalGarmentUrl = gUrl;
      selectedItem = null;
      customGarmentFile = null;
      el("selected-img").src = gUrl;
      el("selected-img").classList.remove("hidden");
      el("selected-name").textContent = "Web garment (Chrome Ext)";
      el("selected-sub").textContent = "Ready from shopping site";
      updateSteps();
    }
    if (params.get("mode") === "live") {
      switchView("live");
    }
  } catch (err) {
    el("sys-meta").textContent = "Server unreachable";
    console.error(err);
  }
}

function switchView(view) {
  const isWardrobe = view === "wardrobe";
  const isLive = view === "live";
  const isResult = view === "result";
  el("tab-wardrobe").classList.toggle("active", isWardrobe);
  el("tab-live").classList.toggle("active", isLive);
  el("tab-result").classList.toggle("active", isResult);
  el("view-wardrobe").classList.toggle("hidden", !isWardrobe);
  el("view-live").classList.toggle("hidden", !isLive);
  el("view-result").classList.toggle("hidden", !isResult);
  if (isResult) drawSkeleton();
}

function updateSteps() {
  el("step-1-pill").classList.toggle("done", poseFiles.length > 0);
  el("step-2-pill").classList.toggle("done", Boolean(selectedItem || customGarmentFile));
  el("step-3-pill").classList.toggle("active", poseFiles.length > 0 && Boolean(selectedItem || customGarmentFile));
}

async function loadCatalog(category = activeCategory) {
  activeCategory = category;
  document.querySelectorAll(".cat-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.cat === category);
  });
  const isTryOn = ["tops", "bottoms", "one-pieces"].includes(category);
  el("cat-note").classList.toggle("hidden", isTryOn);

  const gender = el("gender-filter").value;
  const colour = el("colour-filter").value;
  const sort = el("sort-select").value;
  const q = el("search-input").value.trim();
  const params = new URLSearchParams({ category, gender, sort, limit: "200" });
  if (colour && colour !== "all") params.set("colour", colour);
  if (q) params.set("q", q);

  const res = await fetch(`/api/catalog?${params.toString()}`);
  const data = await res.json();
  catalogCounts = data.counts || {};
  el("catalog-total").textContent = data.total ? `(${data.total})` : "";

  const colSel = el("colour-filter");
  const availColours = data.colours || [];
  colSel.classList.toggle("hidden", availColours.length === 0);
  if (availColours.length > 0 && colSel.options.length <= 1) {
    colSel.innerHTML = `<option value="all">All colours</option>` +
      availColours.map((c) => `<option value="${c}">${c}</option>`).join("");
  }

  document.querySelectorAll(".cat-btn").forEach((btn) => {
    const c = btn.dataset.cat;
    const base = c === "one-pieces" ? "One-Pieces" : c.charAt(0).toUpperCase() + c.slice(1);
    btn.textContent = catalogCounts[c] ? `${base} (${catalogCounts[c]})` : base;
  });

  const grid = el("catalog-grid");
  if (!data.items || data.items.length === 0) {
    grid.innerHTML = `<p class="muted-xs">No items found. Run <code>scripts/build_catalog.py</code> or adjust filters.</p>`;
    return;
  }

  grid.innerHTML = "";
  for (const item of data.items) {
    const card = document.createElement("button");
    card.type = "button";
    const isSel = selectedItem && selectedItem.id === item.id;
    card.className = `item-card${isSel ? " selected" : ""}`;
    card.innerHTML = `
      <div class="item-img-wrap">
        <img src="${item.image_url}" alt="${item.name}" loading="lazy" />
        ${item.tryon_supported ? "" : '<span class="item-badge">LOOKBOOK</span>'}
      </div>
      <div class="item-meta">
        <span class="item-title" title="${item.name}">${item.name}</span>
        <span class="item-sub">${item.gender}${item.colour ? ` · ${item.colour}` : ""}</span>
      </div>
    `;
    card.onclick = () => selectCatalogItem(item, card);
    grid.appendChild(card);
  }
}

function selectCatalogItem(item, cardEl) {
  if (!item.tryon_supported) {
    if (!stylingPicks.some((p) => p.id === item.id)) {
      stylingPicks.push(item);
      renderStylingPicks();
    }
    return;
  }
  selectedItem = item;
  customGarmentFile = null;
  document.querySelectorAll(".item-card").forEach((c) => c.classList.remove("selected"));
  cardEl.classList.add("selected");

  el("selected-img").src = item.image_url;
  el("selected-img").classList.remove("hidden");
  el("selected-name").textContent = item.name;
  el("selected-sub").textContent = `${item.category} · ${item.gender}${item.colour ? ` · ${item.colour}` : ""}`;
  updateSteps();
}

function renderStylingPicks() {
  const panel = el("styling-panel");
  const strip = el("styling-strip");
  panel.classList.toggle("hidden", stylingPicks.length === 0);
  strip.innerHTML = stylingPicks
    .map((p) => `<div class="styling-chip" title="${p.name}"><img src="${p.image_url}" alt="${p.name}" /></div>`)
    .join("");
}

function renderPoseTray() {
  el("pose-count").textContent = `${poseFiles.length} / 6`;
  const has = poseFiles.length > 0;
  el("photo-empty").classList.toggle("hidden", has);
  el("pose-tray").classList.toggle("hidden", !has);

  const tray = el("pose-tray");
  tray.innerHTML = "";
  poseFiles.forEach((file, idx) => {
    const div = document.createElement("div");
    div.className = "pose-thumb";
    const img = document.createElement("img");
    img.src = URL.createObjectURL(file);
    const btn = document.createElement("button");
    btn.className = "pose-remove";
    btn.textContent = "×";
    btn.onclick = (e) => {
      e.preventDefault();
      e.stopPropagation();
      poseFiles.splice(idx, 1);
      renderPoseTray();
    };
    div.appendChild(img);
    div.appendChild(btn);
    tray.appendChild(div);
  });
  updateSteps();
}

function setSplitPercent(pct) {
  const c = Math.max(2, Math.min(98, pct));
  el("cmp-before-clip").style.clipPath = `inset(0 ${100 - c}% 0 0)`;
  el("split-handle").style.left = `${c}%`;
}

function showResult(job, item) {
  activeJob = job;
  activeResult = item;
  switchView("result");

  el("stage-empty").classList.add("hidden");
  el("gen-overlay").classList.add("hidden");
  el("cmp-after").src = item.output_url;
  el("cmp-before").src = item.input_url;
  el("cmp-after").classList.remove("hidden");
  el("cmp-before-clip").classList.remove("hidden");
  el("split-handle").classList.remove("hidden");
  el("tag-before").classList.remove("hidden");
  el("tag-after").textContent = "AFTER";
  el("tag-after").classList.remove("hidden");
  setSplitPercent(50);

  el("active-meta").textContent = `${item.pose_label} · ${item.width}×${item.height} (exact) · ${item.elapsed_s}s · seed ${item.seed}`;

  const warn = el("pose-warning");
  if (item.quality_warning) {
    warn.textContent = item.quality_warning;
    warn.classList.remove("hidden");
  } else {
    warn.classList.add("hidden");
  }

  el("dl-single").href = item.output_url;
  el("dl-single").classList.remove("hidden");
  el("dl-compare").href = item.compare_url;
  el("dl-compare").classList.remove("hidden");
  if (job.grid_url) { el("dl-grid").href = job.grid_url; el("dl-grid").classList.remove("hidden"); }
  if (job.zip_url) { el("dl-zip").href = job.zip_url; el("dl-zip").classList.remove("hidden"); }

  const strip = el("results-strip");
  strip.classList.toggle("hidden", !job.results || job.results.length <= 1);
  strip.innerHTML = "";
  (job.results || []).forEach((it) => {
    const thumb = document.createElement("div");
    thumb.className = `res-thumb${it.pose_index === item.pose_index ? " active" : ""}`;
    thumb.innerHTML = `<img src="${it.output_url}" alt="${it.pose_label}" /><span class="mono">${it.pose_label}</span>`;
    thumb.onclick = () => showResult(job, it);
    strip.appendChild(thumb);
  });

  drawSkeleton();
}

function renderHistory(jobs) {
  el("history-count").textContent = `${jobs.length} saved`;
  const list = el("history-list");
  if (!jobs.length) {
    list.innerHTML = `<span class="muted-xs">Your generated try-ons save here automatically.</span>`;
    return;
  }
  list.innerHTML = "";
  jobs.forEach((job) => {
    const btn = document.createElement("button");
    btn.className = "hist-item mono";
    btn.textContent = `${job.category} · ${job.completed_poses}/${job.total_poses} · ${job.status}`;
    btn.onclick = () => {
      if (job.results && job.results.length > 0) showResult(job, job.results[0]);
    };
    list.appendChild(btn);
  });
}

function drawSkeleton() {
  const canvas = el("skeleton-canvas");
  const show = el("toggle-skeleton").checked && activeResult?.keypoints?.length > 0;
  canvas.classList.toggle("hidden", !show);
  if (!show) return;

  const stage = el("compare-stage");
  const w = stage.clientWidth;
  const h = stage.clientHeight;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);

  const img = el("cmp-after");
  if (!img.naturalWidth || !img.naturalHeight) return;
  const scale = Math.min(w / img.naturalWidth, h / img.naturalHeight);
  const ox = (w - img.naturalWidth * scale) * 0.5;
  const oy = (h - img.naturalHeight * scale) * 0.5;
  const kps = activeResult.keypoints;

  ctx.strokeStyle = "rgba(52, 211, 153, 0.72)";
  ctx.lineWidth = 1.5;
  for (const [a, b] of skeletonEdges) {
    if (!kps[a] || !kps[b] || kps[a][2] < 0.25 || kps[b][2] < 0.25) continue;
    ctx.beginPath();
    ctx.moveTo(kps[a][0] * scale + ox, kps[a][1] * scale + oy);
    ctx.lineTo(kps[b][0] * scale + ox, kps[b][1] * scale + oy);
    ctx.stroke();
  }
  ctx.fillStyle = "#f2f3f5";
  for (const pt of kps) {
    if (pt[2] < 0.25) continue;
    ctx.beginPath();
    ctx.arc(pt[0] * scale + ox, pt[1] * scale + oy, 2.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

async function runTryOn() {
  if (poseFiles.length === 0) return alert("Step 1: Upload at least one photo of yourself first.");
  if (!selectedItem && !customGarmentFile) {
    return alert("Step 2: Click a Top, Bottom, or One-Piece from the Wardrobe Catalog.");
  }

  const btn = el("btn-run");
  btn.disabled = true;
  btn.textContent = "Generating…";

  // Immediately navigate to the Try-On Result page so the user watches live progress.
  switchView("result");
  el("progress-strip").classList.remove("hidden");
  el("progress-fill").style.width = "10%";
  el("progress-text").textContent = "Uploading & starting try-on…";
  el("active-meta").textContent = `Generating ${poseFiles.length} pose${poseFiles.length > 1 ? "s" : ""}…`;
  el("pose-warning").classList.add("hidden");
  el("dl-single").classList.add("hidden");
  el("dl-compare").classList.add("hidden");
  el("dl-grid").classList.add("hidden");
  el("dl-zip").classList.add("hidden");
  // Show the user's uploaded photo on the stage immediately while generating.
  const previewUrl = URL.createObjectURL(poseFiles[0]);
  el("stage-empty").classList.add("hidden");
  el("cmp-after").src = previewUrl;
  el("cmp-after").classList.remove("hidden");
  el("cmp-before-clip").classList.add("hidden");
  el("split-handle").classList.add("hidden");
  el("tag-before").classList.add("hidden");
  el("tag-after").textContent = "GENERATING…";
  el("tag-after").classList.remove("hidden");
  startGenOverlay(`Generating ${poseFiles.length} pose${poseFiles.length > 1 ? "s" : ""}…`);

  const form = new FormData();
  poseFiles.forEach((f) => form.append("poses", f));
  if (customGarmentFile) {
    form.append("garment", customGarmentFile);
    form.append("category", ["tops", "bottoms", "one-pieces"].includes(activeCategory) ? activeCategory : "tops");
    form.append("garment_photo_type", "auto");
  } else if (externalGarmentUrl) {
    form.append("garment_url", externalGarmentUrl);
    form.append("category", ["tops", "bottoms", "one-pieces"].includes(activeCategory) ? activeCategory : "tops");
    form.append("garment_photo_type", "auto");
  } else {
    form.append("garment_catalog_id", selectedItem.id);
    form.append("category", selectedItem.category);
    form.append("garment_photo_type", "auto");
  }
  form.append("num_timesteps", el("steps-select").value);
  form.append("guidance_scale", el("guidance-slider").value);
  form.append("segmentation_free", el("maskless-toggle").checked ? "true" : "false");
  form.append("hd_upscale", el("hd-toggle").checked ? "true" : "false");

  try {
    const res = await fetch("/api/tryon", { method: "POST", body: form });
    const job = await res.json();
    if (!res.ok) throw new Error(job.detail || "Failed to start job");
    activeJob = job;

    if (jobWs) jobWs.close();
    const proto = location.protocol === "https:" ? "wss" : "ws";
    jobWs = new WebSocket(`${proto}://${location.host}/ws/jobs/${job.job_id}`);
    jobWs.onmessage = async (event) => {
      const msg = JSON.parse(event.data);
      if (msg.event === "progress") {
        el("progress-fill").style.width = `${Math.max(12, Math.round((msg.completed / Math.max(1, msg.total)) * 100))}%`;
        el("progress-text").textContent = msg.message;
        el("gen-label").textContent = msg.message;
        el("gen-overlay").classList.remove("hidden");
      } else if (msg.event === "pose_done") {
        activeJob.results.push(msg.item);
        el("progress-fill").style.width = `${Math.round((msg.completed / msg.total) * 100)}%`;
        el("progress-text").textContent = `Done ${msg.completed}/${msg.total}`;
        showResult(activeJob, msg.item);
        if (msg.completed < msg.total) {
          el("gen-label").textContent = `Pose ${msg.completed}/${msg.total} done · next pose…`;
          el("gen-overlay").classList.remove("hidden");
        }
      } else if (msg.event === "completed") {
        stopGenOverlay();
        el("progress-fill").style.width = "100%";
        el("progress-text").textContent = `Ready · avg ${msg.job.avg_elapsed_s}s/pose`;
        if (msg.job.results.length > 0) showResult(msg.job, msg.job.results[0]);
        btn.disabled = false;
        btn.textContent = "Try On Selected Item";
        renderHistory(await (await fetch("/api/jobs")).json());
      } else if (msg.event === "failed") {
        stopGenOverlay();
        el("progress-text").textContent = `Error: ${msg.error}`;
        btn.disabled = false;
        btn.textContent = "Try On Selected Item";
      }
    };
  } catch (err) {
    stopGenOverlay();
    el("progress-text").textContent = `Error: ${err.message}`;
    btn.disabled = false;
    btn.textContent = "Try On Selected Item";
  }
}

// Events
el("tab-wardrobe").addEventListener("click", () => switchView("wardrobe"));
el("tab-live").addEventListener("click", () => switchView("live"));
el("tab-result").addEventListener("click", () => switchView("result"));

function stopLiveTimer() {
  if (liveTimerHandle) {
    clearInterval(liveTimerHandle);
    liveTimerHandle = null;
  }
  el("live-gen-overlay").classList.add("hidden");
}

function startLiveTimer(label) {
  el("live-gen-label").textContent = label;
  el("live-gen-timer").textContent = "0.0s";
  el("live-gen-overlay").classList.remove("hidden");
  liveStartMs = performance.now();
  if (liveTimerHandle) clearInterval(liveTimerHandle);
  liveTimerHandle = setInterval(() => {
    el("live-gen-timer").textContent = `${((performance.now() - liveStartMs) / 1000).toFixed(1)}s`;
  }, 100);
}

async function captureAndRunLiveFrame() {
  if (!liveRunning || liveBusy) return;
  const v = el("live-video");
  if (!v.videoWidth || !v.videoHeight) return;
  if (!selectedItem && !customGarmentFile && !externalGarmentUrl) {
    el("live-status").textContent = "Pick a garment from Wardrobe Catalog first";
    setTimeout(captureAndRunLiveFrame, 2000);
    return;
  }

  liveBusy = true;
  startLiveTimer("Rendering live frame…");
  el("live-status").textContent = "Rendering pixel-locked try-on…";

  const c = document.createElement("canvas");
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  const ctx = c.getContext("2d");
  ctx.translate(c.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(v, 0, 0, c.width, c.height);

  const blob = await new Promise((resolve) => c.toBlob(resolve, "image/jpeg", 0.92));
  const form = new FormData();
  form.append("poses", new File([blob], "live_frame.jpg", { type: "image/jpeg" }));
  if (customGarmentFile) {
    form.append("garment", customGarmentFile);
    form.append("category", ["tops", "bottoms", "one-pieces"].includes(activeCategory) ? activeCategory : "tops");
  } else if (externalGarmentUrl) {
    form.append("garment_url", externalGarmentUrl);
    form.append("category", ["tops", "bottoms", "one-pieces"].includes(activeCategory) ? activeCategory : "tops");
  } else {
    form.append("garment_catalog_id", selectedItem.id);
    form.append("category", selectedItem.category);
  }
  form.append("garment_photo_type", "auto");
  form.append("num_timesteps", el("live-steps").value);
  form.append("guidance_scale", "1.5");
  form.append("segmentation_free", "false");
  form.append("hd_upscale", "true");

  try {
    const res = await fetch("/api/tryon", { method: "POST", body: form });
    const job = await res.json();
    if (!res.ok) throw new Error(job.detail || "Job failed");

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/jobs/${job.job_id}`);
    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.event === "pose_done") {
        stopLiveTimer();
        el("live-out-empty").classList.add("hidden");
        el("live-output").src = `${msg.item.output_url}?t=${Date.now()}`;
        el("live-output").classList.remove("hidden");
        el("live-out-tag").textContent = `LIVE TRY-ON · ${msg.item.elapsed_s}s · ${msg.item.width}×${msg.item.height}`;
        el("live-status").textContent = `Updated (${msg.item.elapsed_s}s)`;
      } else if (msg.event === "completed") {
        ws.close();
        liveBusy = false;
        if (liveRunning && el("live-auto").checked) {
          setTimeout(captureAndRunLiveFrame, 800);
        }
      } else if (msg.event === "failed") {
        ws.close();
        stopLiveTimer();
        liveBusy = false;
        el("live-status").textContent = `Error: ${msg.error}`;
      }
    };
  } catch (err) {
    stopLiveTimer();
    liveBusy = false;
    el("live-status").textContent = `Error: ${err.message}`;
  }
}

async function startLiveFittingRoom() {
  try {
    liveStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    el("live-video").srcObject = liveStream;
    el("live-cam-empty").classList.add("hidden");
    liveRunning = true;
    el("btn-live-start").classList.add("hidden");
    el("btn-live-stop").classList.remove("hidden");
    el("live-status").textContent = "Live camera active";
    setTimeout(captureAndRunLiveFrame, 600);
  } catch (err) {
    alert(`Could not open webcam: ${err.message}`);
  }
}

function stopLiveFittingRoom() {
  liveRunning = false;
  stopLiveTimer();
  if (liveStream) {
    liveStream.getTracks().forEach((t) => t.stop());
    liveStream = null;
  }
  el("live-video").srcObject = null;
  el("live-cam-empty").classList.remove("hidden");
  el("btn-live-start").classList.remove("hidden");
  el("btn-live-stop").classList.add("hidden");
  el("live-status").textContent = "Stopped";
}

el("btn-live-start").addEventListener("click", startLiveFittingRoom);
el("btn-live-stop").addEventListener("click", stopLiveFittingRoom);
document.querySelectorAll(".cat-btn").forEach((b) => {
  b.addEventListener("click", () => {
    el("colour-filter").innerHTML = `<option value="all">All colours</option>`;
    loadCatalog(b.dataset.cat);
  });
});
el("gender-filter").addEventListener("change", () => loadCatalog(activeCategory));
el("colour-filter").addEventListener("change", () => loadCatalog(activeCategory));
el("sort-select").addEventListener("change", () => loadCatalog(activeCategory));

async function openCamModal() {
  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    el("cam-video").srcObject = camStream;
    el("cam-modal").classList.remove("hidden");
  } catch (err) {
    alert(`Could not open webcam: ${err.message}`);
  }
}

function closeCamModal() {
  if (camStream) {
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
  }
  el("cam-video").srcObject = null;
  el("cam-countdown").classList.add("hidden");
  el("cam-modal").classList.add("hidden");
}

function snapWebcamFrame() {
  const v = el("cam-video");
  if (!v.videoWidth || !v.videoHeight) return;
  // Preserve exact camera aspect ratio & dimensions (zero forced crop).
  const c = document.createElement("canvas");
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  const ctx = c.getContext("2d");
  ctx.translate(c.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(v, 0, 0, c.width, c.height);
  c.toBlob((blob) => {
    if (!blob) return;
    const f = new File([blob], `webcam_pose_${poseFiles.length + 1}.jpg`, { type: "image/jpeg" });
    poseFiles = [...poseFiles, f].slice(0, 6);
    renderPoseTray();
    closeCamModal();
  }, "image/jpeg", 0.94);
}

el("btn-open-cam").addEventListener("click", openCamModal);
el("btn-close-cam").addEventListener("click", closeCamModal);
el("btn-cam-snap").addEventListener("click", snapWebcamFrame);
el("btn-cam-timer").addEventListener("click", () => {
  const cd = el("cam-countdown");
  let n = 3;
  cd.textContent = String(n);
  cd.classList.remove("hidden");
  const timer = setInterval(() => {
    n -= 1;
    if (n <= 0) {
      clearInterval(timer);
      cd.classList.add("hidden");
      snapWebcamFrame();
    } else {
      cd.textContent = String(n);
    }
  }, 1000);
});
let searchDebounce = null;
el("search-input").addEventListener("input", () => {
  clearTimeout(searchDebounce);
  searchDebounce = setTimeout(() => loadCatalog(activeCategory), 200);
});

el("poses-input").addEventListener("change", (e) => {
  poseFiles = [...poseFiles, ...Array.from(e.target.files || [])].slice(0, 6);
  renderPoseTray();
  e.target.value = "";
});

el("custom-garment-input").addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  customGarmentFile = file;
  selectedItem = null;
  document.querySelectorAll(".item-card").forEach((c) => c.classList.remove("selected"));
  el("selected-img").src = URL.createObjectURL(file);
  el("selected-img").classList.remove("hidden");
  el("selected-name").textContent = file.name;
  el("selected-sub").textContent = "Custom uploaded garment";
  updateSteps();
});

el("guidance-slider").addEventListener("input", (e) => {
  el("guidance-val").textContent = Number(e.target.value).toFixed(1);
});
el("toggle-skeleton").addEventListener("change", drawSkeleton);
el("btn-run").addEventListener("click", runTryOn);
el("btn-clear-styling").addEventListener("click", () => {
  stylingPicks = [];
  renderStylingPicks();
});
el("btn-reset").addEventListener("click", () => {
  poseFiles = [];
  selectedItem = null;
  customGarmentFile = null;
  stylingPicks = [];
  renderPoseTray();
  renderStylingPicks();
  el("selected-img").classList.add("hidden");
  el("selected-name").textContent = "None selected";
  el("selected-sub").textContent = "Click any item from the wardrobe →";
  document.querySelectorAll(".item-card").forEach((c) => c.classList.remove("selected"));
  switchView("wardrobe");
});

const stage = el("compare-stage");
el("split-handle").addEventListener("pointerdown", () => (draggingSplit = true));
window.addEventListener("pointerup", () => (draggingSplit = false));
window.addEventListener("pointermove", (e) => {
  if (!draggingSplit) return;
  const rect = stage.getBoundingClientRect();
  setSplitPercent(((e.clientX - rect.left) / rect.width) * 100);
});
window.addEventListener("resize", drawSkeleton);

init();
