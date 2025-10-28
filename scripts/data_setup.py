"""Dataset preparation script for OmniVLM experiments.

Downloads and extracts:

* CrowdHuman (from Hugging Face dataset repo)
* MOT17 (requires MOTChallenge credentials)
* Custom COCO clips stored as `custom_clip_*_coco.zip`

Example:

    python data_setup.py \
        --crowdhuman-dir d:/datasets/crowdhuman \
        --mot17-dir d:/datasets/mot17 \
        --custom-zip-root d:/Projects/VirtualFence/data/annotations \
        --custom-output d:/datasets/custom_data

Environment variables:
    MOTCHALLENGE_USERNAME - MOTChallenge account username
    MOTCHALLENGE_PASSWORD - MOTChallenge account password
"""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path
from typing import Iterable, Optional

import requests
from huggingface_hub import snapshot_download
from tqdm.auto import tqdm


def extract_zip(archive: Path, destination: Path) -> None:
    """Extract *archive* into *destination*."""
    print(f"Extracting {archive.name} → {destination}")
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(destination)


def extract_nested_archives(root: Path) -> None:
    """Recursively extract ZIP archives under *root*."""
    pending: Iterable[Path] = list(root.rglob("*.zip"))
    for archive in list(pending):
        destination = archive.parent
        extract_zip(archive, destination)
        archive.unlink()
        extract_nested_archives(destination)


def prepare_crowdhuman(target_dir: Path, cache_dir: Path | None = None) -> None:
    """Download and extract CrowdHuman into *target_dir*."""

    if (target_dir / "Images").exists():
        print(f"[skip] CrowdHuman already prepared at {target_dir}")
        return

    download_dir = cache_dir or target_dir.parent / "crowdhuman_raw"
    download_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id="sshao0516/CrowdHuman",
        repo_type="dataset",
        local_dir=str(download_dir),
        resume_download=True,
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    for odgt in download_dir.glob("*.odgt"):
        shutil.copy2(odgt, target_dir / odgt.name)

    for archive in download_dir.glob("*.zip"):
        extract_zip(archive, target_dir)
        archive.unlink()

    extract_nested_archives(target_dir)
    shutil.rmtree(download_dir, ignore_errors=True)
    print(f"CrowdHuman ready under {target_dir}")


def stream_download(url: str, destination: Path, auth: tuple[str, str]) -> None:
    """Stream *url* to *destination* with HTTP basic auth and progress reporting."""

    response = requests.get(url, stream=True, auth=auth, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with destination.open("wb") as f_out, tqdm(total=total, unit="B", unit_scale=True, desc=destination.name) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f_out.write(chunk)
                bar.update(len(chunk))


def prepare_mot17(target_dir: Path, external_zip: Optional[Path] = None) -> None:
    """Guide user to download MOT17 manually and extract if available."""

    if any(target_dir.glob("MOT17*")):
        print(f"[skip] MOT17 already prepared at {target_dir}")
        return

    candidate_archives = [archive for archive in (
        external_zip,
        target_dir / "MOT17.zip",
    ) if archive]

    for archive in candidate_archives:
        if archive.exists():
            print(f"Extracting manually provided archive {archive}")
            extract_zip(archive, target_dir)
            archive.unlink(missing_ok=True)
            print(f"MOT17 ready under {target_dir}")
            return

    locations = {path.parent.resolve() for path in candidate_archives if path}
    locations.add(target_dir.resolve())
    location_msg = ", ".join(sorted(str(loc) for loc in locations))
    print(
        "[info] MOT17 not found. Download https://motchallenge.net/data/MOT17.zip (or MOT17Det.zip) "
        "and place the archive in one of these locations: "
        f"{location_msg}. The script will extract it on the next run."
    )


def prepare_custom_coco(zip_root: Path, target_root: Path) -> None:
    """Extract custom clip archives (COCO + MOT) into *target_root*."""

    patterns = ("custom_clip_*_coco.zip", "custom_clip_*_mot.zip")
    archives: list[Path] = []
    for pattern in patterns:
        archives.extend(sorted(zip_root.rglob(pattern)))

    if not archives:
        print(f"[warn] No custom clip archives found under {zip_root}")
        return

    target_root.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        destination = target_root / archive.stem
        if destination.exists():
            print(f"[skip] {destination} already extracted")
            continue
        print(f"Extracting {archive.name} → {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        extract_zip(archive, destination)

    clips = [p.name for p in target_root.iterdir() if p.is_dir()]
    print(f"Custom clips extracted ({len(clips)}): {clips}")


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""

    parser = argparse.ArgumentParser(description="Download and prepare datasets for OmniVLM")
    parser.add_argument("--crowdhuman-dir", type=Path, required=True, help="Output directory for CrowdHuman")
    parser.add_argument("--mot17-dir", type=Path, required=True, help="Output directory for MOT17")
    parser.add_argument(
        "--custom-zip-root",
        type=Path,
        default=Path("data/custom/annotations"),
        help="Directory containing custom_clip_*_coco.zip archives",
    )
    parser.add_argument(
        "--custom-output",
        type=Path,
        default=Path("data/custom/extracted"),
        help="Extraction directory for custom COCO clips",
    )
    parser.add_argument(
        "--mot17-zip",
        type=Path,
        default=Path("d:/datasets/MOT17.zip"),
        help="Optional absolute path to MOT17 archive if stored outside target dir",
    )
    parser.add_argument(
        "--crowdhuman-cache",
        type=Path,
        default=None,
        help="Optional cache directory for raw CrowdHuman archives",
    )
    return parser.parse_args()


def main() -> None:
    """Entrypoint for the CLI."""

    args = parse_args()
    prepare_crowdhuman(args.crowdhuman_dir, args.crowdhuman_cache)
    prepare_mot17(args.mot17_dir, args.mot17_zip)
    prepare_custom_coco(args.custom_zip_root, args.custom_output)


if __name__ == "__main__":
    main()
