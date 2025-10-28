"""Export RT-DETR model to ONNX format for Raspberry Pi deployment.

Usage:
    python RT_DETR/export_rtdetr_to_onnx.py \
        --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/best.pt \
        --output RT_DETR/exports/virtfence_rtdetrv2s.onnx \
        --simplify
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import RTDETR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export RT-DETR to ONNX")
    parser.add_argument("--model", type=Path, required=True, help="RT-DETR weights (.pt)")
    parser.add_argument("--output", type=Path, help="Output ONNX path (optional, auto-generated if not provided)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for export")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version")
    parser.add_argument("--simplify", action="store_true", help="Simplify ONNX model")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic axes")
    parser.add_argument("--half", action="store_true", help="Export FP16 model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    print(f"Loading model: {args.model}")
    model = RTDETR(args.model)
    
    # Prepare export kwargs
    export_kwargs = {
        "format": "onnx",
        "imgsz": args.imgsz,
        "opset": args.opset,
        "simplify": args.simplify,
        "dynamic": args.dynamic,
        "half": args.half,
    }
    
    print(f"Exporting to ONNX...")
    print(f"  Image size: {args.imgsz}")
    print(f"  Opset: {args.opset}")
    print(f"  Simplify: {args.simplify}")
    print(f"  Dynamic: {args.dynamic}")
    print(f"  Half precision: {args.half}")
    
    # Export
    exported_path = model.export(**export_kwargs)
    
    # Move to desired output location if specified
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        exported_path_obj = Path(exported_path)
        exported_path_obj.rename(args.output)
        print(f"\n✅ Model exported to: {args.output}")
    else:
        print(f"\n✅ Model exported to: {exported_path}")
    
    print("\n📝 To test the ONNX model:")
    print(f"   python RT_DETR/test_onnx.py --model {args.output or exported_path} --source data/test/images/sample.jpg")


if __name__ == "__main__":
    main()
