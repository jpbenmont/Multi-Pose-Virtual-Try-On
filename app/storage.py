"""Lightweight local JSON persistence for try-on job history and outputs."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from app.schemas import TryOnJobRecord


class JobStore:
    """Stores job records on disk under outputs/<job_id>/metadata.json."""

    def __init__(self, outputs_dir: Path) -> None:
        self.outputs_dir = outputs_dir
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, TryOnJobRecord] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        for meta in sorted(self.outputs_dir.glob("*/metadata.json"), reverse=True)[:40]:
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                rec = TryOnJobRecord.model_validate(data)
                self._jobs[rec.job_id] = rec
            except Exception:
                continue

    def job_dir(self, job_id: str) -> Path:
        path = self.outputs_dir / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save(self, record: TryOnJobRecord) -> None:
        with self._lock:
            self._jobs[record.job_id] = record
            meta_path = self.job_dir(record.job_id) / "metadata.json"
            meta_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")

    def get(self, job_id: str) -> TryOnJobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_recent(self, limit: int = 20) -> list[TryOnJobRecord]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda r: r.created_at, reverse=True)
            return items[:limit]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for r in self._jobs.values() if r.status in {"queued", "running"})
