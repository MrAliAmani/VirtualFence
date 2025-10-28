"""Comprehensive YOLO evaluation with metrics and visualizations for VirtualFence.

Generates:
- Detection metrics (mAP, precision, recall)
- Precision-Recall curves
- Confusion matrix
- Sample predictions with bounding boxes
- Performance metrics JSON

Usage:
    python YOLO/evaluate_and_visualize.py \
        --model YOLO/runs/detect/virtfence_yolov8n/weights/best.pt \
        --data YOLO/virtual_fence.yaml \
        --output-dir YOLO/reports/yolov8n
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO and generate visualizations")
    parser.add_argument("--model", type=Path, required=True, help="YOLO weights")
    parser.add_argument("--data", type=Path, required=True, help="Dataset YAML")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="Split to evaluate")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for results")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--conf", type=float, default=0.001, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.6, help="IoU threshold")
    parser.add_argument("--device", default="0", help="Device")
    parser.add_argument("--n-samples", type=int, default=20, help="Number of sample predictions to visualize")
    return parser.parse_args()


def plot_pr_curve(precision: np.ndarray, recall: np.ndarray, output_path: Path) -> None:
    """Plot Precision-Recall curve."""
    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, linewidth=2, label="YOLO")
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Precision-Recall Curve (Person Detection)", fontsize=14, fontweight="bold")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ PR curve saved: {output_path}")


def plot_confusion_matrix(cm_path: Path, output_path: Path) -> None:
    """Plot confusion matrix from YOLO results."""
    if not cm_path.exists():
        print(f"⚠️  Confusion matrix not found at {cm_path}")
        return
    
    # YOLO saves normalized confusion matrix as PNG; we'll copy/reference it
    import shutil
    shutil.copy(cm_path, output_path)
    print(f"✅ Confusion matrix saved: {output_path}")


def visualize_predictions(model: YOLO, data_yaml: Path, split: str, output_dir: Path, n_samples: int) -> None:
    """Generate sample prediction visualizations."""
    import yaml
    with data_yaml.open() as f:
        data_cfg = yaml.safe_load(f)
    
    split_path = Path(data_cfg[split])
    if not split_path.exists():
        split_path = data_yaml.parent / split_path
    
    image_files = sorted(split_path.glob("*.jpg"))[:n_samples]
    
    samples_dir = output_dir / "sample_predictions"
    samples_dir.mkdir(parents=True, exist_ok=True)
    
    for idx, img_path in enumerate(image_files):
        results = model.predict(str(img_path), conf=0.25, verbose=False)
        if not results:
            continue
        
        # Get annotated image
        annotated = results[0].plot()
        
        # Save
        out_path = samples_dir / f"sample_{idx:03d}.jpg"
        cv2.imwrite(str(out_path), annotated)
    
    print(f"✅ {len(image_files)} sample predictions saved to {samples_dir}")


def extract_metrics(result: Any) -> Dict[str, Any]:
    """Extract key metrics from YOLO validation result."""
    metrics = {
        "map50_95": float(result.box.map),
        "map50": float(result.box.map50),
        "map75": float(result.box.map75),
        "precision": float(result.box.p[0]) if len(result.box.p) > 0 else 0.0,
        "recall": float(result.box.r[0]) if len(result.box.r) > 0 else 0.0,
        "f1": float(result.box.f1[0]) if len(result.box.f1) > 0 else 0.0,
    }
    speed = {
        "preprocess_ms": result.speed.get("preprocess", 0.0),
        "inference_ms": result.speed.get("inference", 0.0),
        "postprocess_ms": result.speed.get("postprocess", 0.0),
    }
    metrics["speed_ms"] = speed
    metrics["fps"] = 1000.0 / sum(speed.values()) if sum(speed.values()) > 0 else 0.0
    return metrics


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading model: {args.model}")
    model = YOLO(args.model)
    
    print(f"Running validation on {args.split} split...")
    result = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save_json=True,
        save_hybrid=True,
        plots=True,
    )
    
    # Extract metrics
    metrics = extract_metrics(result)
    
    # Save metrics JSON
    metrics_json = args.output_dir / "metrics.json"
    with metrics_json.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"✅ Metrics saved: {metrics_json}")
    
    # Plot PR curve (from validation results)
    if hasattr(result.box, "p") and hasattr(result.box, "r"):
        pr_curve_path = args.output_dir / "precision_recall_curve.png"
        plot_pr_curve(result.box.p, result.box.r, pr_curve_path)
    
    # Copy confusion matrix from validation run
    runs_dir = Path("YOLO/runs/detect")
    latest_val = max((d for d in runs_dir.glob("val*") if d.is_dir()), key=lambda p: p.stat().st_mtime, default=None)
    if latest_val:
        cm_source = latest_val / "confusion_matrix_normalized.png"
        if cm_source.exists():
            plot_confusion_matrix(cm_source, args.output_dir / "confusion_matrix.png")
    
    # Generate sample predictions
    print(f"Generating {args.n_samples} sample predictions...")
    visualize_predictions(model, args.data, args.split, args.output_dir, args.n_samples)
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"mAP@0.5:0.95: {metrics['map50_95']:.4f}")
    print(f"mAP@0.5:     {metrics['map50']:.4f}")
    print(f"Precision:   {metrics['precision']:.4f}")
    print(f"Recall:      {metrics['recall']:.4f}")
    print(f"F1-Score:    {metrics['f1']:.4f}")
    print(f"FPS:         {metrics['fps']:.2f}")
    print("="*60)
    print(f"\n📊 All results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
