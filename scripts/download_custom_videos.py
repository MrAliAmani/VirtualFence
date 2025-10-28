"""Download crowd clips listed in data/custom/custom_data.csv and bundle them into a zip archive.

Usage:
    python scripts/download_custom_videos.py \
        --csv data/custom/custom_data.csv \
        --output-dir data/custom/videos \
        --zip-path data/custom/custom_clips.zip

Requires:
    - yt-dlp (installed via pip).
    - requests (for Pexels direct downloads).
    - tqdm for progress bars (optional but recommended).

The script detects whether a URL is from YouTube or Pexels. YouTube URLs are downloaded using
yt-dlp at 720p where possible. Pexels download URLs are fetched directly.
"""
from __future__ import annotations

import argparse
import csv
import logging
import mimetypes
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download custom crowd videos and zip them.")
    parser.add_argument("--csv", type=Path, default=Path("data/custom/custom_data.csv"), help="CSV file containing a column 'URL'.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/custom/videos"), help="Directory to store downloaded videos.")
    parser.add_argument("--zip-path", type=Path, default=Path("data/custom/custom_clips.zip"), help="Path to store the zipped archive.")
    parser.add_argument("--yt-format", default="best[height<=720]", help="yt-dlp format selection string.")
    parser.add_argument("--overwrite", action="store_true", help="Re-download even if file already exists.")
    parser.add_argument("--skip-zip", action="store_true", help="Skip zipping the output directory.")
    return parser.parse_args()


def read_urls(csv_path: Path) -> Iterable[str]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "URL" not in reader.fieldnames:
            raise ValueError("CSV must contain a 'URL' column")
        for row in reader:
            url = row.get("URL", "").strip()
            if url:
                yield url


def download_youtube(url: str, output_dir: Path, yt_format: str, overwrite: bool) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-f",
        yt_format,
        "--no-warnings",
        "--no-progress",
        "--newline",
        "--restrict-filenames",
        "--output",
        str(output_dir / "%(title)s_%(id)s.%(ext)s"),
        url,
    ]
    if overwrite:
        cmd.insert(-1, "--force-overwrites")
    logger.debug("Running yt-dlp: %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        logger.error("yt-dlp failed for %s: %s", url, proc.stderr)
        raise RuntimeError(f"yt-dlp failed for {url}: {proc.stderr}")
    # yt-dlp prints downloaded file path in stdout lines ending with .mp4 etc.
    last_line = proc.stdout.strip().splitlines()[-1]
    path = last_line.strip()
    if not Path(path).exists():
        # attempt to glob newest file
        candidates = sorted(output_dir.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            raise RuntimeError(f"Could not locate downloaded file for {url}")
        return candidates[0]
    return Path(path)


def download_file(url: str, output_dir: Path, overwrite: bool) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    suffix = mimetypes.guess_extension(response.headers.get("Content-Type", "video/mp4")) or ".mp4"
    filename = url.rstrip("/").split("/")[-1]
    if not filename:
        filename = "pexels_clip"
    if not filename.endswith(suffix):
        filename = f"{filename}{suffix}"
    target = output_dir / filename
    if target.exists() and not overwrite:
        logger.info("Skipping existing file %s", target)
        return target
    with target.open("wb") as f:
        for chunk in tqdm(response.iter_content(chunk_size=8192), desc=filename):
            if chunk:
                f.write(chunk)
    return target


def zip_directory(source_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(zip_path.with_suffix(""), "zip", root_dir=source_dir)
    logger.info("Created archive %s", zip_path)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    urls = list(read_urls(args.csv))
    if not urls:
        logger.warning("No URLs found in %s", args.csv)
        return

    logger.info("Found %d URLs", len(urls))
    downloaded = []
    for url in urls:
        try:
            if "youtube.com" in url or "youtu.be" in url:
                path = download_youtube(url, args.output_dir, args.yt_format, args.overwrite)
            elif "pexels.com" in url:
                path = download_file(url, args.output_dir, args.overwrite)
            else:
                logger.warning("Unknown provider for %s; skipping", url)
                continue
            downloaded.append(path)
            logger.info("Downloaded %s", path.name)
        except Exception as exc:
            logger.error("Failed to download %s: %s", url, exc)

    if downloaded and not args.skip_zip:
        zip_directory(args.output_dir, args.zip_path)


if __name__ == "__main__":
    main()
