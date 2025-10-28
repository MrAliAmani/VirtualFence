"""Train YOLOv8 for VirtualFence person detection with comprehensive logging.

Usage:
    python YOLO/train_yolo.py --config YOLO/train_config.yaml

Or with CLI overrides:
    python YOLO/train_yolo.py --model yolov8n.pt --epochs 100 --device 0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO for VirtualFence")
    parser.add_argument("--config", type=Path, help="Training config YAML")
    parser.add_argument("--model", default="yolov8n.pt", help="Base model")
    parser.add_argument("--data", type=Path, default=Path("YOLO/virtual_fence.yaml"), help="Dataset YAML")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=12, help="Batch size")
    parser.add_argument("--device", default="0", help="Device (cpu, 0, 0,1)")
    parser.add_argument("--workers", type=int, default=2, help="Number of dataloader worker processes")
    parser.add_argument("--project", type=Path, default=Path("YOLO/runs"), help="Project folder")
    parser.add_argument("--name", default="virtfence_yolov8n", help="Experiment name")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.001, help="Final learning rate")
    parser.add_argument("--optimizer", default="SGD", choices=["SGD", "Adam", "AdamW"], help="Optimizer")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience")
    return parser.parse_args()

def adjust_for_memory(args: argparse.Namespace) -> None:
    """Clamp batch/workers for smaller GPUs to reduce OOM risk."""

    if args.device in {"cpu", "mps"} or not torch.cuda.is_available():
        return

    try:
        device_ids = [int(d.strip()) for d in str(args.device).split(",")]
    except ValueError:
        return

    try:
        min_mem = min(torch.cuda.get_device_properties(d).total_memory for d in device_ids)
    except (AssertionError, RuntimeError):
        return

    threshold = 7 * 1024**3
    if min_mem <= threshold:
        if args.batch > 12:
            print(f"⚠️ Detected <=7GB GPU memory; reducing batch from {args.batch} to 12.")
            args.batch = 12
        if args.workers > 2:
            print(f"⚠️ Detected <=7GB GPU memory; reducing dataloader workers from {args.workers} to 2.")
            args.workers = 2


def load_config(config_path: Path) -> dict:
    if not config_path or not config_path.exists():
        return {}
    with config_path.open() as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    adjust_for_memory(args)
    
    # Load config if provided, CLI args override
    config = load_config(args.config) if args.config else {}
    
    model = YOLO(args.model)
    
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        lr0=args.lr0,
        lrf=args.lrf,
        optimizer=args.optimizer,
        patience=args.patience,
        augment=True,
        mosaic=1.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        plots=True,
        save=True,
        save_period=10,
        verbose=True,
    )
    
    best_weights = args.project / args.name / "weights" / "best.pt"
    print(f"\n✅ Training complete. Best weights: {best_weights}")
    print(f"📊 View metrics: tensorboard --logdir {args.project}")


if __name__ == "__main__":
    main()
