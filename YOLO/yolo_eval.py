"""YOLO evaluation helper for VirtualFence experiments.

This script runs Ultralytics YOLO on a dataset and records metrics and
inference timing for later comparison.

Example:
    python yolo_eval.py \
        --model yolov8n.pt \
        --data d:/datasets/virtual_fence/virtual_fence.yaml \
        --split val \
        --output d:/Projects/VirtualFence/results/yolo/yolov8n_metrics.json

Prerequisites:
    pip install ultralytics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO model on dataset")
    parser.add_argument("--model", required=True, help="YOLO weight checkpoint or model name")
    parser.add_argument("--data", type=Path, required=True, help="Path to dataset YAML")
    parser.add_argument("--split", default="val", choices={"train", "val", "test"}, help="Dataset split")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for evaluation")
    parser.add_argument("--batch", type=int, default=16, help="Evaluation batch size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.6, help="IoU threshold for NMS")
    parser.add_argument("--device", default="cpu", help="Device identifier (cpu, 0, 0,1, etc.)")
    parser.add_argument("--output", type=Path, required=True, help="Path to save metrics JSON")
    parser.add_argument("--save-json", action="store_true", help="Save COCO-style predictions to file")
    return parser.parse_args()


def summarize_metrics(result: Any) -> Dict[str, Any]:
    metrics = {
        "map50_95": result.box.map,
        "map50": result.box.map50,
        "map75": result.box.map75,
        "maps": result.box.maps,
    }
    speed = {
        "preprocess_ms": result.speed.get("preprocess", None),
        "inference_ms": result.speed.get("inference", None),
        "postprocess_ms": result.speed.get("postprocess", None),
    }
    return {"metrics": metrics, "speed_ms": speed}


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)

    result = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save_json=args.save_json,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "data": str(args.data),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "conf": args.conf,
        "iou": args.iou,
    }
    payload.update(summarize_metrics(result))

    with args.output.open("w") as f_out:
        json.dump(payload, f_out, indent=2)

    print(f"Saved YOLO metrics to {args.output}")


if __name__ == "__main__":
    main()
