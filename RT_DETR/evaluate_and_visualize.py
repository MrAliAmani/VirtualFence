"""Comprehensive RT-DETR evaluation with metrics and visualizations for VirtualFence.

Generates:
- Detection metrics (mAP, precision, recall)
- Precision-Recall curves
- Confusion matrix
- Sample predictions with bounding boxes
- Performance metrics JSON

Usage:
    python RT_DETR/evaluate_and_visualize.py \
        --model RT_DETR/runs/virtfence_rtdetrl5/weights/best.pt \
        --data RT_DETR/virtual_fence.yaml \
        --output-dir RT_DETR/reports/rtdetrl
"""

from __future__ import annotations

import argparse
import json
import numbers
from pathlib import Path
from typing import Any, Dict

import cv2
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
import torch
import yaml
from ultralytics import RTDETR
from ultralytics.utils import ops as ul_ops


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RT-DETR and generate visualizations")
    parser.add_argument("--model", type=Path, required=True, help="RT-DETR weights")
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


def plot_pr_curve(precision: ArrayLike, recall: ArrayLike, output_path: Path) -> None:
    """Plot Precision-Recall curve."""

    precision = np.asarray(precision)
    recall = np.asarray(recall)

    if precision.size == 0 or recall.size == 0:
        print("⚠️  Precision/Recall arrays are empty; skipping PR curve.")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, linewidth=2, label="RT-DETR")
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
    """Copy Ultralytics confusion matrix PNG into the report directory."""

    if not cm_path.exists():
        print(f"⚠️  Confusion matrix not found at {cm_path}")
        return

    import shutil

    shutil.copy(cm_path, output_path)
    print(f"✅ Confusion matrix saved: {output_path}")


def load_data_config(data_yaml: Path) -> tuple[dict, Path]:
    """Load the dataset YAML, returning its config dictionary and resolved root path."""

    with data_yaml.open() as f:
        data_cfg = yaml.safe_load(f)

    dataset_root = Path(data_cfg.get("path", data_yaml.parent)).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()

    return data_cfg, dataset_root


def resolve_split_dir(data_cfg: dict, dataset_root: Path, split: str) -> Path:
    """Resolve the directory containing images for the requested split."""

    split_value = data_cfg.get(split)
    if not split_value:
        raise ValueError(f"Split '{split}' is not defined in the dataset YAML.")

    split_path = Path(split_value)
    if not split_path.is_absolute():
        split_path = (dataset_root / split_path).resolve()

    images_dir = split_path / "images" if (split_path / "images").exists() else split_path

    if not images_dir.exists():
        raise FileNotFoundError(f"Image directory for split '{split}' not found: {images_dir}")

    return images_dir


_orig_scale_boxes = ul_ops.scale_boxes


def _as_float_pair(value: Any, default: tuple[float, float] | None = (0.0, 0.0)) -> tuple[float, float] | None:
    """Convert value into a (float, float) tuple if possible."""

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()

    if isinstance(value, np.ndarray):
        flat = value.reshape(-1).tolist()
    elif isinstance(value, numbers.Real):
        flat = [float(value)]
    elif isinstance(value, (list, tuple)):
        flat = list(value)
    elif default is not None:
        return default
    else:
        return None

    if not flat:
        if default is not None:
            return default
        return None

    if len(flat) == 1:
        flat = [flat[0], flat[0]]

    try:
        return (float(flat[0]), float(flat[1]))
    except (TypeError, ValueError):
        if default is not None:
            return default
        return None


def _normalise_ratio_pad(ratio_pad: Any) -> Any:
    """Convert scalar or Ultralytics-style (gain, pad) ratio_pad into nested tuple format."""

    if ratio_pad is None:
        return None

    # Handle tensors/arrays/scalars uniformly via helper
    if isinstance(ratio_pad, torch.Tensor):
        if ratio_pad.numel() == 1:
            ratio = float(ratio_pad.item())
            return ((ratio, ratio), (0.0, 0.0))
        ratio_pad = ratio_pad.detach().cpu().numpy()

    if isinstance(ratio_pad, np.ndarray):
        if ratio_pad.ndim == 0:
            ratio = float(ratio_pad.item())
            return ((ratio, ratio), (0.0, 0.0))
        ratio_pad = ratio_pad.reshape(-1).tolist()

    if isinstance(ratio_pad, numbers.Real) or np.isscalar(ratio_pad):
        ratio = float(ratio_pad)
        return ((ratio, ratio), (0.0, 0.0))

    if isinstance(ratio_pad, (list, tuple)) and len(ratio_pad) == 2:
        first, second = ratio_pad

        first_pair = _as_float_pair(first, default=None)
        second_pair = _as_float_pair(second, default=(0.0, 0.0))

        if first_pair is None and isinstance(first, numbers.Real):
            first_pair = (float(first), float(first))

        if first_pair is not None:
            return (first_pair, second_pair)

    return ratio_pad


def _scale_boxes_safe(img1_shape: Any, boxes: Any, img0_shape: Any, ratio_pad: Any = None, padding: bool = True, xywh: bool = False):
    """Wrap Ultralytics scale_boxes with ratio_pad normalization."""

    ratio_pad = _normalise_ratio_pad(ratio_pad)

    def _is_valid_pair(pair: Any) -> bool:
        return isinstance(pair, (tuple, list)) and len(pair) == 2 and all(isinstance(v, (int, float)) for v in pair)

    if not (
        isinstance(ratio_pad, (tuple, list))
        and len(ratio_pad) == 2
        and _is_valid_pair(ratio_pad[0])
        and _is_valid_pair(ratio_pad[1])
    ):
        try:
            ratio = float(ratio_pad)
        except (TypeError, ValueError):
            ratio_pad = ((1.0, 1.0), (0.0, 0.0))
        else:
            ratio_pad = ((ratio, ratio), (0.0, 0.0))
    else:
        gain_pair = tuple(float(v) for v in ratio_pad[0])
        pad_pair = tuple(float(v) for v in ratio_pad[1])
        ratio_pad = (gain_pair, pad_pair)

    return _orig_scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=ratio_pad, padding=padding, xywh=xywh)


ul_ops.scale_boxes = _scale_boxes_safe


def visualize_predictions(
    model: RTDETR,
    images_dir: Path,
    output_dir: Path,
    n_samples: int,
    conf: float,
) -> None:
    """Generate sample prediction visualizations."""

    supported_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    image_files: list[Path] = []
    for pattern in supported_exts:
        image_files.extend(sorted(images_dir.glob(pattern)))

    if not image_files:
        print(f"⚠️  No images found in {images_dir} for visualization.")
        return

    samples_dir = output_dir / "sample_predictions"
    samples_dir.mkdir(parents=True, exist_ok=True)

    for idx, img_path in enumerate(image_files[:n_samples]):
        results = model.predict(str(img_path), conf=conf, verbose=False)
        if not results:
            continue

        annotated = results[0].plot()
        out_path = samples_dir / f"sample_{idx:03d}.jpg"
        cv2.imwrite(str(out_path), annotated)

    print(f"✅ {min(len(image_files), n_samples)} sample predictions saved to {samples_dir}")


def extract_metrics(result: Any) -> Dict[str, Any]:
    """Extract key metrics from RT-DETR validation result."""

    metrics = {
        "map50_95": float(getattr(result.box, "map", 0.0)),
        "map50": float(getattr(result.box, "map50", 0.0)),
        "map75": float(getattr(result.box, "map75", 0.0)),
        "precision": float(result.box.p[0]) if getattr(result.box, "p", None) is not None and len(result.box.p) > 0 else 0.0,
        "recall": float(result.box.r[0]) if getattr(result.box, "r", None) is not None and len(result.box.r) > 0 else 0.0,
        "f1": float(result.box.f1[0]) if getattr(result.box, "f1", None) is not None and len(result.box.f1) > 0 else 0.0,
    }

    speed = {
        "preprocess_ms": float(result.speed.get("preprocess", 0.0)),
        "inference_ms": float(result.speed.get("inference", 0.0)),
        "postprocess_ms": float(result.speed.get("postprocess", 0.0)),
    }
    metrics["speed_ms"] = speed

    total_speed = sum(speed.values())
    metrics["fps"] = 1000.0 / total_speed if total_speed > 0 else 0.0

    return metrics


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data_cfg, dataset_root = load_data_config(args.data)
    images_dir = resolve_split_dir(data_cfg, dataset_root, args.split)

    print(f"Loading model: {args.model}")
    model = RTDETR(args.model)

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
        save_hybrid=False,
        plots=True,
    )

    metrics = extract_metrics(result)

    metrics_json = args.output_dir / "metrics.json"
    with metrics_json.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"✅ Metrics saved: {metrics_json}")

    if hasattr(result, "box") and getattr(result.box, "p", None) is not None and getattr(result.box, "r", None) is not None:
        pr_curve_path = args.output_dir / "precision_recall_curve.png"
        plot_pr_curve(result.box.p, result.box.r, pr_curve_path)

    if hasattr(result, "save_dir"):
        cm_source = Path(result.save_dir) / "confusion_matrix_normalized.png"
        if cm_source.exists():
            plot_confusion_matrix(cm_source, args.output_dir / "confusion_matrix.png")

    print(f"Generating {args.n_samples} sample predictions...")
    visualize_predictions(model, images_dir, args.output_dir, args.n_samples, conf=max(args.conf, 0.25))

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"mAP@0.5:0.95: {metrics['map50_95']:.4f}")
    print(f"mAP@0.5:     {metrics['map50']:.4f}")
    print(f"Precision:   {metrics['precision']:.4f}")
    print(f"Recall:      {metrics['recall']:.4f}")
    print(f"F1-Score:    {metrics['f1']:.4f}")
    print(f"FPS:         {metrics['fps']:.2f}")
    print("=" * 60)
    print(f"\n📊 All results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
