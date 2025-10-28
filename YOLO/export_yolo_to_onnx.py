"""Export a YOLOv8 model to ONNX using Ultralytics.

Usage:
    python scripts/export_yolo_to_onnx.py \
        --weights models/yolov8n.pt \
        --output models/yolov8n.onnx \
        --imgsz 640

Requirements:
    pip install ultralytics
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLOv8 weights to ONNX.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to YOLOv8 .pt weights.")
    parser.add_argument("--output", type=Path, required=True, help="Destination path for ONNX model.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (square).")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic input shapes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model = YOLO(str(args.weights))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_path = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            dynamic=args.dynamic,
            opset=12,
            half=False,
            optimize=True,
            simplify=True,
        )
    )

    if export_path != args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        export_path.replace(args.output)
        export_path = args.output

    print(f"Exported ONNX model to {export_path}")


if __name__ == "__main__":
    main()
