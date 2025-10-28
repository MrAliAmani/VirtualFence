"""Prepare dataset for RT-DETR training from multiple sources.

Converts and merges CrowdHuman, MOT17, CityPersons, and custom annotations
into YOLO format for RT-DETR training.

Usage:
    python RT_DETR/prepare_rtdetr_dataset.py \
        --crowdhuman data/crowdhuman \
        --mot17 data/mot17 \
        --custom data/custom \
        --output data \
        --split 0.7 0.15 0.15
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import yaml
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare RT-DETR dataset")
    parser.add_argument("--crowdhuman", type=Path, help="CrowdHuman dataset directory")
    parser.add_argument("--mot17", type=Path, help="MOT17 dataset directory")
    parser.add_argument("--citypersons", type=Path, help="CityPersons dataset directory")
    parser.add_argument("--custom", type=Path, help="Custom dataset directory (COCO format)")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--split", nargs=3, type=float, default=[0.7, 0.15, 0.15], 
                       help="Train/val/test split ratios")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def convert_coco_to_yolo(coco_json: Path, images_dir: Path, output_dir: Path) -> List[Tuple[Path, Path]]:
    """Convert COCO format annotations to YOLO format.
    
    Returns:
        List of (image_path, label_path) tuples
    """
    with coco_json.open() as f:
        coco = json.load(f)
    
    # Create output directories
    output_images = output_dir / "images"
    output_labels = output_dir / "labels"
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)
    
    # Build image id to filename map
    image_map = {img["id"]: img for img in coco["images"]}
    
    # Group annotations by image
    annotations_by_image: Dict[int, List] = {}
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)
    
    pairs = []
    for img_id, anns in tqdm(annotations_by_image.items(), desc="Converting COCO to YOLO"):
        img_info = image_map[img_id]
        img_filename = img_info["file_name"]
        img_width = img_info["width"]
        img_height = img_info["height"]
        
        # Source image path
        src_img = images_dir / img_filename
        if not src_img.exists():
            continue
        
        # Destination paths
        dst_img = output_images / img_filename
        dst_label = output_labels / f"{Path(img_filename).stem}.txt"
        
        # Copy image
        shutil.copy2(src_img, dst_img)
        
        # Write YOLO format labels
        with dst_label.open("w") as f:
            for ann in anns:
                # COCO bbox: [x, y, width, height]
                x, y, w, h = ann["bbox"]
                
                # Convert to YOLO format (normalized center coordinates)
                x_center = (x + w / 2) / img_width
                y_center = (y + h / 2) / img_height
                w_norm = w / img_width
                h_norm = h / img_height
                
                # Class 0 = person
                f.write(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
        
        pairs.append((dst_img, dst_label))
    
    return pairs


def split_dataset(pairs: List[Tuple[Path, Path]], split_ratios: List[float], seed: int, output_dir: Path) -> None:
    """Split dataset into train/val/test sets."""
    import random
    
    random.seed(seed)
    random.shuffle(pairs)
    
    n = len(pairs)
    train_ratio, val_ratio, test_ratio = split_ratios
    
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train_pairs = pairs[:train_end]
    val_pairs = pairs[train_end:val_end]
    test_pairs = pairs[val_end:]
    
    # Create split directories
    for split_name, split_pairs in [("train", train_pairs), ("val", val_pairs), ("test", test_pairs)]:
        split_img_dir = output_dir / split_name / "images"
        split_lbl_dir = output_dir / split_name / "labels"
        split_img_dir.mkdir(parents=True, exist_ok=True)
        split_lbl_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path, lbl_path in tqdm(split_pairs, desc=f"Creating {split_name} split"):
            dst_img = split_img_dir / img_path.name
            dst_lbl = split_lbl_dir / lbl_path.name
            
            shutil.copy2(img_path, dst_img)
            shutil.copy2(lbl_path, dst_lbl)
    
    print(f"\n✅ Dataset split complete:")
    print(f"   Train: {len(train_pairs)} images")
    print(f"   Val:   {len(val_pairs)} images")
    print(f"   Test:  {len(test_pairs)} images")


def create_dataset_yaml(output_dir: Path) -> None:
    """Create dataset YAML configuration."""
    yaml_content = {
        "path": str(output_dir.absolute()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {0: "person"}
    }
    
    yaml_path = output_dir.parent / "RT_DETR" / "virtual_fence.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    
    with yaml_path.open("w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    
    print(f"✅ Dataset YAML created: {yaml_path}")


def main() -> None:
    args = parse_args()
    
    # Temporary directory for merged data
    temp_dir = args.output / "temp_merged"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    all_pairs = []
    
    # Process CrowdHuman
    if args.crowdhuman and args.crowdhuman.exists():
        print("Processing CrowdHuman dataset...")
        crowdhuman_coco = args.crowdhuman / "annotations" / "train.json"
        crowdhuman_images = args.crowdhuman / "images"
        if crowdhuman_coco.exists():
            pairs = convert_coco_to_yolo(crowdhuman_coco, crowdhuman_images, temp_dir)
            all_pairs.extend(pairs)
            print(f"  Added {len(pairs)} images from CrowdHuman")
    
    # Process MOT17
    if args.mot17 and args.mot17.exists():
        print("Processing MOT17 dataset...")
        mot17_coco = args.mot17 / "annotations" / "train.json"
        mot17_images = args.mot17 / "images"
        if mot17_coco.exists():
            pairs = convert_coco_to_yolo(mot17_coco, mot17_images, temp_dir)
            all_pairs.extend(pairs)
            print(f"  Added {len(pairs)} images from MOT17")
    
    # Process CityPersons
    if args.citypersons and args.citypersons.exists():
        print("Processing CityPersons dataset...")
        citypersons_coco = args.citypersons / "annotations" / "train.json"
        citypersons_images = args.citypersons / "images"
        if citypersons_coco.exists():
            pairs = convert_coco_to_yolo(citypersons_coco, citypersons_images, temp_dir)
            all_pairs.extend(pairs)
            print(f"  Added {len(pairs)} images from CityPersons")
    
    # Process custom dataset
    if args.custom and args.custom.exists():
        print("Processing custom dataset...")
        custom_coco = args.custom / "annotations.json"
        custom_images = args.custom / "images"
        if custom_coco.exists():
            pairs = convert_coco_to_yolo(custom_coco, custom_images, temp_dir)
            all_pairs.extend(pairs)
            print(f"  Added {len(pairs)} images from custom data")
    
    if not all_pairs:
        print("⚠️  No datasets found or processed. Exiting.")
        return
    
    print(f"\n📊 Total images collected: {len(all_pairs)}")
    
    # Split dataset
    print("\nSplitting dataset into train/val/test...")
    split_dataset(all_pairs, args.split, args.seed, args.output)
    
    # Clean up temp directory
    shutil.rmtree(temp_dir)
    
    # Create dataset YAML
    create_dataset_yaml(args.output)
    
    print("\n✅ Dataset preparation complete!")
    print(f"   Output directory: {args.output}")


if __name__ == "__main__":
    main()
