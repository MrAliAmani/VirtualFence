"""Prepare custom crowd videos for CVAT annotation.

Reads MP4 files from a source directory, extracts frames at a configurable FPS,
optionally resizes them, and creates per-clip ZIP archives ready to upload to CVAT.

Usage:
    python scripts/prep_custom_clips.py \
        --input-dir data/custom/videos \
        --frames-dir data/custom/frames \
        --zip-dir data/custom/zips \
        --fps 2 --max-dim 1280

Dependencies:
    - ffmpeg/ffprobe binaries available on PATH.
    - tqdm (for progress reporting).

The script preserves the base filename (without extension) as the clip ID.
Frames are named using zero-padded indices (e.g., 000001.jpg).
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
from pathlib import Path

from tqdm import tqdm


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frames from crowd videos and zip them for CVAT uploads.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/custom/videos"), help="Directory with source MP4 files.")
    parser.add_argument("--frames-dir", type=Path, default=Path("data/custom/frames"), help="Output directory for extracted frames.")
    parser.add_argument("--zip-dir", type=Path, default=Path("data/custom/zips"), help="Directory to store per-clip ZIP archives.")
    parser.add_argument("--fps", type=float, default=2.0, help="Frame extraction rate (frames per second).")
    parser.add_argument("--max-dim", type=int, default=1280, help="Resize longer side to this many pixels (0 to skip resize).")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract frames and recreate ZIP even if already exists.")
    parser.add_argument("--skip-zip", action="store_true", help="Skip ZIP creation (only extract frames).")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_frames(video_path: Path, frames_dir: Path, fps: float, max_dim: int, overwrite: bool) -> None:
    if frames_dir.exists() and not overwrite:
        logger.info("Frames already exist for %s; skipping extraction.", video_path.name)
        return
    if frames_dir.exists() and overwrite:
        shutil.rmtree(frames_dir)
    ensure_dir(frames_dir)

    scale_filter = f"scale='if(gt(iw,ih),{max_dim},-1)':'if(gt(ih,iw),{max_dim},-1)'" if max_dim > 0 else "scale=iw:ih"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps},{scale_filter}",
        str(frames_dir / "%06d.jpg"),
    ]
    logger.info("Extracting frames from %s", video_path.name)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error("ffmpeg failed for %s: %s", video_path.name, result.stderr)
        raise RuntimeError(f"ffmpeg failed for {video_path}")


def create_zip(frames_dir: Path, zip_path: Path, overwrite: bool) -> None:
    if zip_path.exists():
        if overwrite:
            zip_path.unlink()
        else:
            logger.info("ZIP already exists for %s; skipping.", frames_dir.name)
            return
    ensure_dir(zip_path.parent)
    shutil.make_archive(zip_path.with_suffix(""), "zip", root_dir=frames_dir)
    logger.info("Created %s", zip_path)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    ensure_dir(args.frames_dir)
    ensure_dir(args.zip_dir)

    videos = sorted([p for p in args.input_dir.glob("*.mp4") if p.is_file()])
    if not videos:
        logger.warning("No MP4 files found in %s", args.input_dir)
        return

    for video in tqdm(videos, desc="Processing videos"):
        clip_id = video.stem
        clip_frames_dir = args.frames_dir / clip_id
        extract_frames(video, clip_frames_dir, args.fps, args.max_dim, args.overwrite)
        if not args.skip_zip:
            zip_path = args.zip_dir / f"{clip_id}.zip"
            create_zip(clip_frames_dir, zip_path, args.overwrite)


if __name__ == "__main__":
    main()
