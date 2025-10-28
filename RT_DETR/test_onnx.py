"""Test ONNX RT-DETR model inference.

Usage:
    python RT_DETR/test_onnx.py \
        --model RT_DETR/exports/virtfence_rtdetrv2s.onnx \
        --source data/test/images/sample.jpg \
        --output results/rtdetr/test_onnx_output.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test ONNX RT-DETR model")
    parser.add_argument("--model", type=Path, required=True, help="ONNX model path")
    parser.add_argument("--source", type=Path, required=True, help="Input image")
    parser.add_argument("--output", type=Path, help="Output annotated image")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    return parser.parse_args()


def preprocess(image: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, float, float]:
    """Preprocess image for ONNX inference (letterbox with centered padding)."""

    h, w = image.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (imgsz - new_w) / 2
    pad_y = (imgsz - new_h) / 2
    top, bottom = int(np.floor(pad_y)), int(np.ceil(pad_y))
    left, right = int(np.floor(pad_x)), int(np.ceil(pad_x))

    canvas = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )

    # In case rounding produced size mismatch, trim/pad
    canvas = canvas[:imgsz, :imgsz]

    canvas = canvas.astype(np.float32) / 255.0
    canvas = canvas.transpose(2, 0, 1)
    canvas = np.expand_dims(canvas, axis=0)

    return canvas, scale, pad_x, pad_y


def postprocess(
    outputs: np.ndarray,
    conf_threshold: float,
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_shape: tuple[int, int],
    model_size: int,
) -> list[tuple[float, float, float, float, float, int]]:
    """Postprocess ONNX outputs to bounding boxes."""

    detections: list[tuple[float, float, float, float, float, int]] = []

    tensor_outputs = outputs
    boxes: np.ndarray | None = None
    scores: np.ndarray | None = None

    if isinstance(outputs, (list, tuple)):
        arr0 = np.array(outputs[0])
        if len(outputs) >= 2 and arr0.shape[-1] == 4:
            boxes = arr0
            scores = np.array(outputs[1])
            tensor_outputs = None
        else:
            tensor_outputs = arr0
    else:
        tensor_outputs = np.array(outputs)

    if boxes is None:
        tensor = tensor_outputs
        if tensor is None:
            return detections
        if tensor.ndim == 3:
            tensor = tensor[0]
        for det in tensor:
            if det.size < 5:
                continue
            box = det[:4].astype(float)
            obj_conf = float(det[4])
            class_scores = det[5:] if det.size > 5 else np.array([])
            cls_idx = int(np.argmax(class_scores)) if class_scores.size > 0 else 0
            cls_conf = float(class_scores[cls_idx]) if class_scores.size > 0 else 1.0
            conf = obj_conf * cls_conf
            if conf < conf_threshold:
                continue
            detections.append((*_convert_box(box, pad_x, pad_y, scale, orig_shape, model_size), conf, cls_idx))
        return detections

    boxes = boxes.squeeze()
    scores = scores.squeeze()

    if boxes.ndim == 1:
        boxes = boxes.reshape(1, 4)
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)

    for box, score_vec in zip(boxes, scores):
        if box.size != 4 or score_vec.size == 0:
            continue

        cls_idx = int(np.argmax(score_vec))
        conf = float(score_vec[cls_idx])
        if conf < conf_threshold:
            continue

        detections.append((*_convert_box(box.astype(float), pad_x, pad_y, scale, orig_shape, model_size), conf, cls_idx))

    return detections


def _convert_box(
    box: np.ndarray,
    pad_x: float,
    pad_y: float,
    scale: float,
    orig_shape: tuple[int, int],
    model_size: int,
) -> tuple[float, float, float, float]:
    """Convert network box (cxcywh normalized or xyxy) to original image coordinates."""

    if box[2] <= box[0] or box[3] <= box[1]:
        cx, cy, bw, bh = box
        if max(cx, cy, bw, bh) <= 1.0:
            cx *= model_size
            cy *= model_size
            bw *= model_size
            bh *= model_size
        x1 = cx - bw / 2
        y1 = cy - bh / 2
        x2 = cx + bw / 2
        y2 = cy + bh / 2
    else:
        if box.max() <= 1.0:
            x1, y1, x2, y2 = box * model_size
        else:
            x1, y1, x2, y2 = box

    x1 = (x1 - pad_x) / scale
    y1 = (y1 - pad_y) / scale
    x2 = (x2 - pad_x) / scale
    y2 = (y2 - pad_y) / scale

    h, w = orig_shape
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(w - 1), x2), min(float(h - 1), y2)

    return x1, y1, x2, y2


def draw_detections(image: np.ndarray, detections: list) -> np.ndarray:
    """Draw bounding boxes on image."""
    for x1, y1, x2, y2, conf, cls in detections:
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        label = f"person {conf:.2f}"
        cv2.putText(image, label, (int(x1), int(y1) - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return image


def main() -> None:
    args = parse_args()
    
    print(f"Loading ONNX model: {args.model}")
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    
    print(f"Reading image: {args.source}")
    image = cv2.imread(str(args.source))
    if image is None:
        raise ValueError(f"Failed to read image: {args.source}")
    
    # Preprocess
    input_tensor, scale, pad_x, pad_y = preprocess(image, args.imgsz)
    model_dim = input_tensor.shape[-1] if input_tensor.ndim >= 4 else args.imgsz
    
    # Inference
    print("Running inference...")
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})
    
    # Postprocess
    detections = postprocess(outputs, args.conf, scale, pad_x, pad_y, image.shape[:2], model_dim)
    print(f"Detected {len(detections)} objects")
    
    # Draw and save
    annotated = draw_detections(image.copy(), detections)
    
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output), annotated)
        print(f"✅ Saved annotated image to: {args.output}")
    else:
        cv2.imshow("RT-DETR ONNX Detection", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
