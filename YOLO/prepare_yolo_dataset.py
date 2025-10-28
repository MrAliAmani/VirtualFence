"""Prepare a unified YOLO dataset for the VirtualFence project.

This script copies or converts multiple pedestrian datasets into a single
YOLO-format directory under ``data/yolo_data`` (configurable).

Sources handled:

* Custom clips already stored in YOLO format (``images/`` + ``labels/``).
* CrowdHuman COCO-style annotations (keeps only the ``person`` class).
* MOT17 sequences (converts ``gt.txt`` tracking annotations).

Usage
-----
Run from the project root:

    python YOLO/prepare_yolo_dataset.py \
        --output-dir data/yolo_data \
        --custom-dir data/custom/custom_data \
        --crowdhuman-images data/crowdhuman/images \
        --crowdhuman-annotations data/crowdhuman/CrowdHuman_train.json \
        --mot-root data/MOT17

Optional flags allow controlling split ratios and random seed.
"""
from __future__ import annotations

import argparse
import configparser
import csv
import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from tqdm import tqdm

# File extensions considered as images
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class SplitConfig:
    """Train/val/test ratios with helper methods."""

    train: float
    val: float
    test: float

    @classmethod
    def from_ratio(cls, ratio: Sequence[float]) -> "SplitConfig":
        if len(ratio) == 2:
            train, val = ratio
            test = 1.0 - train - val
        elif len(ratio) == 3:
            train, val, test = ratio
        else:
            raise ValueError("Split ratio must contain 2 or 3 values")
        if min(train, val, test) < 0:
            raise ValueError("Split ratios must be non-negative")
        total = train + val + test
        if total <= 0:
            raise ValueError("Split ratios sum must be positive")
        return cls(train / total, val / total, test / total)

    def partition(self, items: Sequence) -> Dict[str, List]:
        total = len(items)
        train_end = int(total * self.train)
        val_end = train_end + int(total * self.val)
        return {
            "train": list(items[:train_end]),
            "val": list(items[train_end:val_end]),
            "test": list(items[val_end:]),
        }


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def create_yolo_dirs(root: Path) -> Dict[str, Tuple[Path, Path]]:
    layout: Dict[str, Tuple[Path, Path]] = {}
    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        label_dir = root / "labels" / split
        ensure_dir(img_dir)
        ensure_dir(label_dir)
        layout[split] = (img_dir, label_dir)
    return layout


def normalise_bbox(x: float, y: float, w: float, h: float, width: int, height: int) -> Tuple[float, float, float, float]:
    xc = (x + w / 2.0) / width
    yc = (y + h / 2.0) / height
    return xc, yc, w / width, h / height


def clamp_bbox(x: float, y: float, w: float, h: float, width: int, height: int) -> Tuple[float, float, float, float] | None:
    """Clamp an (x, y, w, h) box to image bounds; return None if degenerate."""

    x1 = max(0.0, min(x, float(width)))
    y1 = max(0.0, min(y, float(height)))
    x2 = max(0.0, min(x + w, float(width)))
    y2 = max(0.0, min(y + h, float(height)))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2 - x1, y2 - y1


def iter_image_files(directory: Path) -> Iterable[Path]:
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def convert_custom_coco_clips(custom_root: Path, layout: Dict[str, Tuple[Path, Path]], ratio: SplitConfig, seed: int) -> None:
    """Convert COCO-annotated clips to YOLO format."""
    if not custom_root.exists():
        print(f"[custom-coco] Missing directory: {custom_root}")
        return
    
    coco_clips = sorted([d for d in custom_root.iterdir() if d.is_dir() and "_coco" in d.name])
    if not coco_clips:
        print("[custom-coco] No COCO clips found")
        return
    
    random.Random(seed).shuffle(coco_clips)
    partitions = ratio.partition(coco_clips)
    
    for split, clips in partitions.items():
        dest_img_dir, dest_label_dir = layout[split]
        copied = 0
        for clip_dir in tqdm(clips, desc=f"coco->{split}"):
            ann_file = clip_dir / "annotations" / "instances_default.json"
            img_dir = clip_dir / "images" / "default"
            if not ann_file.exists() or not img_dir.exists():
                continue
            
            with ann_file.open() as f:
                coco = json.load(f)
            
            anns_by_image = defaultdict(list)
            for ann in coco.get("annotations", []):
                if ann.get("category_id") == 1:  # person only
                    anns_by_image[ann["image_id"]].append(ann)
            
            for img in coco.get("images", []):
                if img["id"] not in anns_by_image:
                    continue
                src_img = img_dir / img["file_name"]
                if not src_img.exists():
                    continue
                
                frame_name = f"{clip_dir.name}_{img['file_name']}"
                dest_img = dest_img_dir / frame_name
                ensure_dir(dest_img.parent)
                shutil.copy2(src_img, dest_img)
                copied += 1
                
                label_path = dest_label_dir / frame_name.replace(".jpg", ".txt")
                ensure_dir(label_path.parent)
                with label_path.open("w") as lf:
                    for ann in anns_by_image[img["id"]]:
                        x, y, w, h = ann["bbox"]
                        clamped = clamp_bbox(x, y, w, h, img["width"], img["height"])
                        if clamped is None:
                            continue
                        x_c, y_c, w_c, h_c = clamped
                        xc, yc, nw, nh = normalise_bbox(x, y, w, h, img["width"], img["height"])
                        lf.write(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")
        print(f"[custom-coco] {split}: copied {copied} images")


def convert_custom_mot_clips(custom_root: Path, layout: Dict[str, Tuple[Path, Path]], ratio: SplitConfig, seed: int) -> None:
    """Convert MOT-annotated clips to YOLO format."""
    if not custom_root.exists():
        print(f"[custom-mot] Missing directory: {custom_root}")
        return
    
    mot_clips = sorted([d for d in custom_root.iterdir() if d.is_dir() and "_mot" in d.name])
    if not mot_clips:
        print("[custom-mot] No MOT clips found")
        return
    
    random.Random(seed).shuffle(mot_clips)
    partitions = ratio.partition(mot_clips)
    
    for split, clips in partitions.items():
        dest_img_dir, dest_label_dir = layout[split]
        copied = 0
        for clip_dir in tqdm(clips, desc=f"mot->{split}"):
            img_dir = clip_dir / "img1"
            gt_file = clip_dir / "gt" / "gt.txt"
            if not img_dir.exists() or not gt_file.exists():
                continue
            
            # Get image dimensions from first frame
            first_img = next(img_dir.glob("*.jpg"), None)
            if not first_img:
                continue
            from PIL import Image
            with Image.open(first_img) as im:
                width, height = im.size
            
            frame_boxes = defaultdict(list)
            with gt_file.open() as fh:
                reader = csv.reader(fh)
                for row in reader:
                    if len(row) < 9:
                        continue
                    frame_id, _, x, y, w, h, conf, cls_id, _ = row[:9]
                    if int(cls_id) != 1 or float(conf) <= 0:
                        continue
                    clamped = clamp_bbox(float(x), float(y), float(w), float(h), width, height)
                    if clamped is None:
                        continue
                    cx, cy, cw, ch = clamped
                    box = normalise_bbox(cx, cy, cw, ch, width, height)
                    frame_boxes[int(frame_id)].append(box)
            
            for frame_idx, boxes in frame_boxes.items():
                src_img = img_dir / f"{frame_idx:06d}.jpg"
                if not src_img.exists():
                    continue
                
                frame_name = f"{clip_dir.name}_{frame_idx:06d}.jpg"
                dest_img = dest_img_dir / frame_name
                ensure_dir(dest_img.parent)
                shutil.copy2(src_img, dest_img)
                copied += 1
                
                label_path = dest_label_dir / frame_name.replace(".jpg", ".txt")
                ensure_dir(label_path.parent)
                with label_path.open("w") as lf:
                    for xc, yc, w, h in boxes:
                        lf.write(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
        print(f"[custom-mot] {split}: copied {copied} images")


def convert_crowdhuman_odgt(root_dir: Path, layout: Dict[str, Tuple[Path, Path]], ratio: SplitConfig, seed: int) -> None:
    """Convert CrowdHuman ODGT annotations to YOLO format."""
    if not root_dir.exists():
        print("[crowdhuman] Missing root directory")
        return
    
    # Find images
    img_dirs = []
    for subdir in ["Images", "images_test"]:
        d = root_dir / subdir
        if d.exists():
            img_dirs.append(d)
    
    if not img_dirs:
        print("[crowdhuman] No image directories found")
        return
    
    # Parse ODGT annotations
    ann_file = root_dir / "annotation_train.odgt"
    if not ann_file.exists():
        print("[crowdhuman] annotation_train.odgt missing")
        return
    
    records = []
    with ann_file.open() as fh:
        for line in fh:
            records.append(json.loads(line.strip()))
    
    random.Random(seed).shuffle(records)
    partitions = ratio.partition(records)
    
    for split, items in partitions.items():
        dest_img_dir, dest_label_dir = layout[split]
        copied = 0
        for rec in tqdm(items, desc=f"crowdhuman->{split}"):
            img_id = rec["ID"]
            # Try to find image in any of the image directories
            src_img = None
            for img_dir in img_dirs:
                candidate = img_dir / f"{img_id}.jpg"
                if candidate.exists():
                    src_img = candidate
                    break
            if not src_img:
                continue
            
            from PIL import Image
            with Image.open(src_img) as im:
                width, height = im.size
            
            dest_img = dest_img_dir / f"{img_id}.jpg"
            ensure_dir(dest_img.parent)
            shutil.copy2(src_img, dest_img)
            copied += 1
            
            label_path = dest_label_dir / f"{img_id}.txt"
            ensure_dir(label_path.parent)
            with label_path.open("w") as lf:
                for ann in rec.get("gtboxes", []):
                    if ann.get("tag") != "person":
                        continue
                    fbox = ann.get("fbox")  # full body box
                    if not fbox:
                        continue
                    x, y, w, h = fbox
                    clamped = clamp_bbox(float(x), float(y), float(w), float(h), width, height)
                    if clamped is None:
                        continue
                    cx, cy, cw, ch = clamped
                    xc, yc, nw, nh = normalise_bbox(cx, cy, cw, ch, width, height)
                    lf.write(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")
        print(f"[crowdhuman] {split}: copied {copied} images")


def read_seqinfo(seq_dir: Path) -> Tuple[int, int]:
    seqinfo = seq_dir / "seqinfo.ini"
    if not seqinfo.exists():
        raise FileNotFoundError(f"seqinfo.ini missing in {seq_dir}")
    parser = configparser.ConfigParser()
    parser.read(seqinfo)
    width = parser.getint("Sequence", "imWidth")
    height = parser.getint("Sequence", "imHeight")
    return width, height


def convert_mot17(mot_root: Path, layout: Dict[str, Tuple[Path, Path]], ratio: SplitConfig, seed: int) -> None:
    if not mot_root.exists():
        print("[mot17] Root directory missing, skipping")
        return

    sequences = [seq for seq in mot_root.iterdir() if seq.is_dir()]
    if not sequences:
        print("[mot17] No sequences found, skipping")
        return

    random.Random(seed).shuffle(sequences)
    partitions = ratio.partition(sequences)

    for split, seqs in partitions.items():
        dest_img_dir, dest_label_dir = layout[split]
        for seq in tqdm(seqs, desc=f"mot17->{split}"):
            img_dir = seq / "img1"
            gt_file = seq / "gt" / "gt.txt"
            if not img_dir.exists() or not gt_file.exists():
                continue
            width, height = read_seqinfo(seq)

            frame_to_boxes: Dict[int, List[Tuple[float, float, float, float]]] = defaultdict(list)
            with gt_file.open() as fh:
                reader = csv.reader(fh)
                for row in reader:
                    frame_id, _, x, y, w, h, conf, cls_id, _ = row
                    if int(cls_id) != 1 or float(conf) <= 0:
                        continue
                    box = normalise_bbox(float(x), float(y), float(w), float(h), width, height)
                    frame_to_boxes[int(frame_id)].append(box)

            for frame_idx, boxes in frame_to_boxes.items():
                src_img = img_dir / f"{frame_idx:06d}.jpg"
                if not src_img.exists():
                    continue
                frame_name = f"{seq.name}_{frame_idx:06d}.jpg"
                dest_img = dest_img_dir / frame_name
                ensure_dir(dest_img.parent)
                shutil.copy2(src_img, dest_img)

                label_path = dest_label_dir / frame_name.replace(".jpg", ".txt")
                ensure_dir(label_path.parent)
                with label_path.open("w") as lf:
                    for xc, yc, w, h in boxes:
                        lf.write(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare unified YOLO dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("data/yolo_data"), help="Destination YOLO dataset root")
    parser.add_argument("--custom-dir", type=Path, default=Path("data/custom/custom_data"), help="Custom clips root (contains _coco and _mot folders)")
    parser.add_argument("--custom-ratio", type=float, nargs="*", default=(0.8, 0.1, 0.1), help="train/val/test ratio for custom clips")
    parser.add_argument("--crowdhuman-root", type=Path, default=Path("data/crowdhuman"), help="CrowdHuman root directory")
    parser.add_argument("--crowdhuman-ratio", type=float, nargs="*", default=(0.8, 0.1, 0.1), help="train/val/test ratio for CrowdHuman")
    parser.add_argument("--mot-root", type=Path, default=Path("data/MOT17"), help="MOT17 root directory")
    parser.add_argument("--mot-ratio", type=float, nargs="*", default=(0.9, 0.1, 0.0), help="train/val/test ratio for MOT17 sequences")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    layout = create_yolo_dirs(args.output_dir)

    print("[custom-coco] Converting COCO clips…")
    custom_ratio = SplitConfig.from_ratio(args.custom_ratio)
    convert_custom_coco_clips(args.custom_dir, layout, custom_ratio, args.seed)
    
    print("[custom-mot] Converting MOT clips…")
    convert_custom_mot_clips(args.custom_dir, layout, custom_ratio, args.seed)

    print("[crowdhuman] Converting ODGT annotations…")
    crowdhuman_ratio = SplitConfig.from_ratio(args.crowdhuman_ratio)
    convert_crowdhuman_odgt(args.crowdhuman_root, layout, crowdhuman_ratio, args.seed)

    print("[mot17] Converting tracking annotations…")
    mot_ratio = SplitConfig.from_ratio(args.mot_ratio)
    convert_mot17(args.mot_root, layout, mot_ratio, args.seed)

    print(f"✅ Unified dataset ready at {args.output_dir}")


if __name__ == "__main__":
    main()
