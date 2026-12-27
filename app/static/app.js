const el = (id) => document.getElementById(id);

let selectedCategory = "tops";
let garmentFile = null;
let poseFiles = [];
let activeJob = null;
let activeResult = null;
let skeletonEdges = [];
let jobWs = null;
let draggingSplit = false;

async function init() {
  try {
    const [hRes, sRes, jRes, bRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/skeleton"),
      fetch("/api/jobs"),
      fetch("/api/benchmarks"),
    ]);
    const health = await hRes.json();
    const dot = el("status-dot");
    dot.classList.toggle("ready", health.weights_ready);
    const gpu = (health.gpu_name || "CPU").replace("NVIDIA GeForce ", "");
    el("sys-meta").textContent = `${gpu} · ${health.precision.toUpperCase()} · ${health.weights_ready ? "Weights ready" : "Weights missing"}`;

    skeletonEdges = (await sRes.json()).edges || [];
    renderHistory(await jRes.json());

    const bench = await bRes.json();
    if (bench && bench.results && bench.results.length > 0) {
      el("bench-panel").classList.remove("hidden");
      el("bench-gpu").textContent = bench.gpu_name || "GPU";
      el("bench-body").innerHTML = bench.results
        .map(
          (r) => `
        <tr>
          <td>${r.num_timesteps} steps</td>
          <td>${r.precision.toUpperCase()}</td>
          <td>${r.resolution}</td>
          <td class="num">${r.elapsed_s}s</td>
          <td class="num">${r.peak_vram_mb ? `${r.peak_vram_mb} MB` : "CPU"}</td>
        </tr>`
        )
        .join("");
    }
  } catch (err) {
    el("sys-meta").textContent = "Backend unreachable";
    console.error(err);
  }
}

function renderPoseTray() {
  el("pose-count").textContent = `${poseFiles.length} / 6`;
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
      poseFiles.splice(idx, 1);
      renderPoseTray();
    };
    div.appendChild(img);
    div.appendChild(btn);
    tray.appendChild(div);
  });
}

function setSplitPercent(pct) {
  const clamped = Math.max(2, Math.min(98, pct));
  el("cmp-before-clip").style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
  el("split-handle").style.left = `${clamped}%`;
}

function showResult(job, item) {
  activeJob = job;
  activeResult = item;

  el("stage-empty").classList.add("hidden");
  el("cmp-after").src = item.output_url;
  el("cmp-before").src = item.input_url;
  el("cmp-after").classList.remove("hidden");
  el("cmp-before-clip").classList.remove("hidden");
  el("split-handle").classList.remove("hidden");
  el("tag-before").classList.remove("hidden");
  el("tag-after").classList.remove("hidden");
  setSplitPercent(50);

  el("active-meta").textContent = `${item.pose_label} · ${item.elapsed_s}s · seed ${item.seed}${item.vram_mb ? ` · ${item.vram_mb} MB` : ""}`;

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
  if (job.grid_url) {
    el("dl-grid").href = job.grid_url;
    el("dl-grid").classList.remove("hidden");
  }
  if (job.zip_url) {
    el("dl-zip").href = job.zip_url;
    el("dl-zip").classList.remove("hidden");
  }

  renderResultsStrip(job);
  drawSkeleton();
}

function renderResultsStrip(job) {
  const strip = el("results-strip");
  if (!job || !job.results || job.results.length === 0) {
    strip.classList.add("hidden");
    return;
  }
  strip.classList.remove("hidden");
  strip.innerHTML = "";
  job.results.forEach((item) => {
    const card = document.createElement("div");
    card.className = `res-thumb${activeResult && activeResult.pose_index === item.pose_index ? " active" : ""}`;
    card.innerHTML = `<img src="${item.output_url}" alt="${item.pose_label}" /><span class="mono">${item.pose_label}</span>`;
    card.onclick = () => showResult(job, item);
    strip.appendChild(card);
  });
}

function renderHistory(jobs) {
  el("history-count").textContent = `${jobs.length} saved`;
  const list = el("history-list");
  if (!jobs.length) {
    list.innerHTML = `<span class="muted-xs">Completed multi-pose batches appear here automatically.</span>`;
    return;
  }
  list.innerHTML = "";
  jobs.forEach((job) => {
    const btn = document.createElement("button");
    btn.className = "hist-item mono";
    btn.textContent = `${job.category} · ${job.completed_poses}/${job.total_poses} poses · ${job.status}`;
    btn.onclick = () => {
      if (job.results && job.results.length > 0) showResult(job, job.results[0]);
    };
    list.appendChild(btn);
  });
}

function drawSkeleton() {
  const canvas = el("skeleton-canvas");
  const show = el("toggle-skeleton").checked && activeResult && activeResult.keypoints?.length > 0;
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
  if (!garmentFile) return alert("Please select a garment photo first.");
  if (poseFiles.length === 0) return alert("Please add at least one person pose photo.");

  const btn = el("btn-run");
  btn.disabled = true;
  btn.textContent = "Running…";
  el("progress-strip").classList.remove("hidden");
  el("progress-fill").style.width = "8%";
  el("progress-text").textContent = "Uploading garment & poses…";

  const form = new FormData();
  form.append("garment", garmentFile);
  poseFiles.forEach((f) => form.append("poses", f));
  form.append("category", selectedCategory);
  form.append("garment_photo_type", el("garment-type").value);
  form.append("num_timesteps", el("steps-select").value);
  form.append("guidance_scale", el("guidance-slider").value);
  form.append("segmentation_free", el("maskless-toggle").checked ? "true" : "false");
  const seed = el("seed-input").value.trim();
  if (seed !== "") form.append("seed", seed);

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
        const pct = Math.max(10, Math.round((msg.completed / Math.max(1, msg.total)) * 100));
        el("progress-fill").style.width = `${pct}%`;
        el("progress-text").textContent = msg.message;
      } else if (msg.event === "pose_done") {
        activeJob.results.push(msg.item);
        el("progress-fill").style.width = `${Math.round((msg.completed / msg.total) * 100)}%`;
        el("progress-text").textContent = `Completed ${msg.completed}/${msg.total} poses`;
        showResult(activeJob, msg.item);
      } else if (msg.event === "completed") {
        el("progress-fill").style.width = "100%";
        el("progress-text").textContent = `Done · ${msg.job.completed_poses} poses · avg ${msg.job.avg_elapsed_s}s/pose`;
        if (msg.job.results.length > 0) showResult(msg.job, msg.job.results[0]);
        btn.disabled = false;
        btn.textContent = "Generate Try-On";
        renderHistory(await (await fetch("/api/jobs")).json());
      } else if (msg.event === "failed") {
        el("progress-text").textContent = `Error: ${msg.error}`;
        btn.disabled = false;
        btn.textContent = "Generate Try-On";
      }
    };
  } catch (err) {
    el("progress-text").textContent = `Error: ${err.message}`;
    btn.disabled = false;
    btn.textContent = "Generate Try-On";
  }
}

// Wire events
el("garment-input").addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  garmentFile = file;
  el("garment-preview").src = URL.createObjectURL(file);
  el("garment-preview").classList.remove("hidden");
  el("garment-empty").classList.add("hidden");
});

el("poses-input").addEventListener("change", (e) => {
  const files = Array.from(e.target.files || []);
  poseFiles = [...poseFiles, ...files].slice(0, 6);
  renderPoseTray();
  e.target.value = "";
});

document.querySelectorAll(".seg").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    selectedCategory = btn.dataset.cat;
  });
});

el("guidance-slider").addEventListener("input", (e) => {
  el("guidance-val").textContent = Number(e.target.value).toFixed(1);
});
el("steps-select").addEventListener("change", (e) => {
  const v = Number(e.target.value);
  el("steps-note").textContent = v <= 20 ? "Fast" : v >= 50 ? "Studio" : "Balanced";
});
el("toggle-skeleton").addEventListener("change", drawSkeleton);
el("btn-run").addEventListener("click", runTryOn);
el("btn-new").addEventListener("click", () => {
  garmentFile = null;
  poseFiles = [];
  el("garment-preview").classList.add("hidden");
  el("garment-empty").classList.remove("hidden");
  renderPoseTray();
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
