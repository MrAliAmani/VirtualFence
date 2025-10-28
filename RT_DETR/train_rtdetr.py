"""Train RT-DETR v2 for VirtualFence person detection with comprehensive logging.

Usage:
    python RT_DETR/train_rtdetr.py --config RT_DETR/train_config.yaml

Or with CLI overrides:
    python RT_DETR/train_rtdetr.py --model rtdetr.pt --epochs 100 --device 0
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml
from ultralytics import RTDETR


def resolve_model_path(model_arg: str) -> Path | None:
    """Resolve weight path from common locations, handling missing suffixes."""

    candidate = Path(model_arg)
    if candidate.exists():
        return candidate.resolve()

    potential_names: list[str] = []
    if candidate.suffix:
        potential_names.append(candidate.name)
    else:
        potential_names.extend([f"{candidate.name}.pt", f"{candidate.name}.pth"])

    for name in list(potential_names):
        if "v2-" in name:
            potential_names.append(name.replace("v2-", ""))
        else:
            potential_names.append(name.replace("rtdetr", "rtdetrv2"))

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    search_dirs = [
        Path.cwd(),
        script_dir,
        script_dir / "weights",
        project_root,
        project_root / "RT_DETR",
        project_root / "RT_DETR" / "weights",
    ]

    for name in potential_names:
        for directory in search_dirs:
            resolved = (directory / name).resolve()
            if resolved.exists():
                return resolved

    return None


def default_worker_count() -> int:
    """Suggest a dataloader worker count based on CPU availability."""

    cpu_count = os.cpu_count() or 4
    return min(8, max(1, cpu_count // 2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RT-DETR for VirtualFence")
    parser.add_argument("--config", type=Path, help="Training config YAML")
    parser.add_argument("--model", default="rtdetr-l.pt", help="Base model (rtdetrv2-l, rtdetrv2-x)")
    parser.add_argument("--data", type=Path, default=Path("RT_DETR/virtual_fence.yaml"), help="Dataset YAML")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", default="0", help="Device (cpu, 0, 0,1)")
    parser.add_argument("--workers", type=int, default=1, help="Number of dataloader worker processes (-1 auto)")
    parser.add_argument("--project", type=Path, default=Path("RT_DETR/runs"), help="Project folder")
    parser.add_argument("--name", default="virtfence_rtdetrl", help="Experiment name")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.0001, help="Final learning rate")
    parser.add_argument("--optimizer", default="AdamW", choices=["SGD", "Adam", "AdamW"], help="Optimizer")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience")
    return parser.parse_args()


def load_config(config_path: Path) -> dict:
    if not config_path or not config_path.exists():
        return {}
    with config_path.open() as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    
    # Load config if provided, CLI args override
    config = load_config(args.config) if args.config else {}
    
    resolved_model = resolve_model_path(args.model)
    model_path = resolved_model if resolved_model else Path(args.model)
    model: RTDETR | None = None

    if model_path.exists():
        if resolved_model:
            print(f"ℹ️  Using local weights: {model_path}")
        if model_path.suffix == ".pth":
            converted_path = model_path.with_suffix(".pt")
            if not converted_path.exists():
                import shutil

                shutil.copyfile(model_path, converted_path)
                print(
                    f"ℹ️  Copied {model_path.name} to {converted_path.name} so Ultralytics can load the weights."
                )
            model_path = converted_path
        model = RTDETR(str(model_path))
    else:
        if model_path.suffix == ".pth":
            raise FileNotFoundError(f"Model weights not found: {model_path}")
        print(f"ℹ️  '{args.model}' not found locally. Attempting download via Ultralytics registry...")
        model = RTDETR(args.model)
        cached_path = getattr(model.model, "pt_path", None)
        if cached_path:
            print(f"✅ Downloaded model cached at: {cached_path}")
        else:
            print("⚠️  Proceeding with in-memory model; no local .pt path reported.")
    
    print(
        f"ℹ️  Final training setup: imgsz={args.imgsz}, batch={args.batch}, workers={args.workers}"
    )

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
