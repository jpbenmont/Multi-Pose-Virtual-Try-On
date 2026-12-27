"""Resumable multi-threaded IPv4 downloader for FASHN VTON v1.5 + DWPose/YOLOX weights."""

from __future__ import annotations

import argparse
import concurrent.futures
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DWPOSE_URL, FASHN_REPO, YOLOX_URL, settings

# Avoid NAT64 IPv6 hangs on some ISPs.
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _ipv4_getaddrinfo


def download_parallel(
    url: str,
    dest: Path,
    workers: int = 16,
    chunk_size: int = 4 * 1024 * 1024,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    parts_dir = dest.parent / f".{dest.name}.parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "PoseFitStudio/1.0"}), timeout=30
    ) as resp:
        final_url = resp.geturl()
        total_size = int(resp.headers.get("Content-Length") or 0)

    if total_size <= 0:
        with urllib.request.urlopen(final_url, timeout=60) as resp:
            dest.write_bytes(resp.read())
        return

    if dest.exists() and dest.stat().st_size == total_size:
        print(f"[SKIP] {dest.name} already complete ({total_size / (1024 * 1024):.1f} MB)")
        return

    ranges: list[tuple[int, int, int]] = []
    idx = 0
    for start in range(0, total_size, chunk_size):
        end = min(start + chunk_size - 1, total_size - 1)
        ranges.append((idx, start, end))
        idx += 1

    lock = threading.Lock()
    done_bytes = 0
    last_print = [0.0]
    t0 = time.perf_counter()

    def fetch(item: tuple[int, int, int]) -> None:
        nonlocal done_bytes
        part_idx, start, end = item
        expected = end - start + 1
        part_path = parts_dir / f"part_{part_idx:04d}.bin"
        if part_path.exists() and part_path.stat().st_size == expected:
            with lock:
                done_bytes += expected
            return

        for attempt in range(1, 6):
            try:
                req = urllib.request.Request(
                    final_url,
                    headers={"Range": f"bytes={start}-{end}", "User-Agent": "PoseFitStudio/1.0"},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                if len(data) != expected:
                    raise OSError(f"Short read {len(data)} != {expected}")
                part_path.write_bytes(data)
                with lock:
                    done_bytes += expected
                    now = time.perf_counter()
                    if now - last_print[0] >= 5.0 or done_bytes == total_size:
                        pct = (done_bytes / total_size) * 100.0
                        speed = (done_bytes / (1024 * 1024)) / max(0.1, now - t0)
                        print(
                            f"  {dest.name}: {pct:5.1f}% "
                            f"({done_bytes / (1024 * 1024):.1f}/"
                            f"{total_size / (1024 * 1024):.1f} MB) @ {speed:.2f} MB/s",
                            flush=True,
                        )
                        last_print[0] = now
                return
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(1.5 * attempt)

    print(
        f"Downloading {dest.name} ({total_size / (1024 * 1024):.1f} MB, "
        f"{len(ranges)} chunks, {workers} workers)...",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(fetch, ranges))

    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with tmp.open("wb") as out_f:
        for part_idx, _, _ in ranges:
            out_f.write((parts_dir / f"part_{part_idx:04d}.bin").read_bytes())
    tmp.replace(dest)

    for pf in parts_dir.glob("*.bin"):
        pf.unlink(missing_ok=True)
    parts_dir.rmdir()
    print(f"[DONE] {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FASHN VTON v1.5 + DWPose weights.")
    parser.add_argument("--weights-dir", type=Path, default=settings.weights_path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    wd: Path = args.weights_dir
    dw_dir = wd / "dwpose"
    dw_dir.mkdir(parents=True, exist_ok=True)

    fashn_url = f"https://huggingface.co/{FASHN_REPO}/resolve/main/model.safetensors"
    download_parallel(fashn_url, wd / "model.safetensors", workers=args.workers)
    download_parallel(DWPOSE_URL, dw_dir / "dw-ll_ucoco_384.onnx", workers=args.workers)
    download_parallel(YOLOX_URL, dw_dir / "yolox_l.onnx", workers=args.workers)
    print("\n[OK] All PoseFit Studio weights ready in", wd)


if __name__ == "__main__":
    main()
