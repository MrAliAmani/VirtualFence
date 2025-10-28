# RT-DETR Implementation for VirtualFence

This directory contains the complete RT-DETR v2 implementation for person detection, tracking, and counting in crowded scenes.

## Overview

RT-DETR (Real-Time Detection Transformer) is an end-to-end transformer-based object detector that excels at crowded scene detection with global context understanding. This implementation uses Ultralytics' RT-DETR v2 for consistency with the YOLO pipeline.

## Project Structure

```text
RT_DETR/
├── train_rtdetr.py              # Training script
├── evaluate_and_visualize.py    # Evaluation and metrics
├── zone_counter.py              # Zone-based person counter
├── export_rtdetr_to_onnx.py     # ONNX export for edge deployment
├── test_onnx.py                 # ONNX inference testing
├── virtual_fence.yaml           # Dataset configuration
├── runs/                        # Training runs (auto-generated)
├── reports/                     # Evaluation reports (auto-generated)
└── exports/                     # Exported models (auto-generated)
```

## Quick Start

Convert the pth file to pt model

python RT_DETR/convert_pth_to_pt.py `  --input RT_DETR/weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth`
  --variant rtdetrv2-l `
  --output RT_DETR/weights/rtdetrv2_r18vd_120e_coco_rerun_48.1_ultra.pt

### 1. Training

Train RT-DETR v2 on the VirtualFence dataset (Ultralytics currently publishes the `rtdetrv2-l.pt` and `rtdetrv2-x.pt` checkpoints):

```bash

```

```powershell
python RT_DETR/train_rtdetr.py `
  --model rtdetr-l.pt `
  --data RT_DETR/virtual_fence.yaml `
  --epochs 100 `
  --batch 8 `
  --workers 1 `
  --device 0 `
  --name virtfence_rtdetrl
```

> 💡 **6GB GPU tip:** the training script auto-adjusts for low VRAM; if it detects ≤6.5 GB it dials image size to 512, batch to 2, and workers to 1. After arguments are resolved, the script prints the final `imgsz`, `batch`, and `workers` values so you can see what will be used. You can also set these explicitly:

```powershell
python RT_DETR/train_rtdetr.py `
  --model rtdetr-l.pt `
  --data RT_DETR/virtual_fence.yaml `
  --epochs 100 `
  --imgsz 512 `
  --batch 2 `
  --workers 1 `
  --device 0 `
  --name virtfence_rtdetrl
```

**Available Models:**

- `rtdetr-l.pt` - Large (45M params, ~53 mAP)
- `rtdetr-x.pt` - Extra Large (86M params, ~55 mAP)

**Training Options:**

- `--epochs`: Number of training epochs (default: 100)
- `--batch`: Batch size (default: 8, auto-reduced for <7GB GPU)
- `--imgsz`: Input image size (default: 640)
- `--lr0`: Initial learning rate (default: 0.001)
- `--optimizer`: Optimizer choice (SGD, Adam, AdamW)
- `--patience`: Early stopping patience (default: 50)

### 2. Evaluation

Evaluate the trained model and generate visualizations:

```bash

```

```powershell
python RT_DETR/evaluate_and_visualize.py `
  --model RT_DETR/runs/virtfence_rtdetrl/weights/best.pt `
  --data RT_DETR/virtual_fence.yaml `
  --output-dir RT_DETR/reports/rtdetrl `
  --device 0
```

**Outputs:**

- `metrics.json` - Detection metrics (mAP, precision, recall, FPS)
- `precision_recall_curve.png` - PR curve visualization
- `confusion_matrix.png` - Confusion matrix
- `sample_predictions/` - Annotated sample images

### 3. Zone Counting

Process a video with zone-based person counting:

```bash

```

```powershell
python RT_DETR/zone_counter.py `
  --model RT_DETR/runs/virtfence_rtdetrl/weights/best.pt `
  --source data/input.mp4 `
  --zone-config config/fence_zone.yaml `
  --output results/rtdetr/output_annotated.mp4 `
  --device 0
```

**Options:**

- `--zone`: Manual zone coordinates (e.g., `300,200,900,600`)
- `--zone-config`: YAML config with normalized coordinates (recommended)
- `--conf`: Confidence threshold (default: 0.25)
- `--tracker`: Tracker config (default: bytetrack.yaml)
- `--min-track-frames`: Minimum frames before counting (default: 5)

### 4. ONNX Export

Export the model for Raspberry Pi deployment:

```bash

```

```powershell
python RT_DETR/export_rtdetr_to_onnx.py `
  --model RT_DETR/runs/virtfence_rtdetrl/weights/best.pt `
  --output RT_DETR/exports/virtfence_rtdetrl.onnx `
  --simplify `
  --opset 16
```

**Export Options:**

- `--simplify`: Simplify ONNX graph (recommended)
- `--dynamic`: Enable dynamic batch size
- `--half`: Export as FP16 (faster on supported hardware)
- `--opset`: ONNX opset version (default: 12)

### 5. Test ONNX Model

Verify the exported ONNX model:

```bash
python RT_DETR/test_onnx.py `
  --model RT_DETR/exports/virtfence_rtdetrl.onnx `
  --source data/test.jpg `
  --output results/rtdetr/test_onnx_output.jpg `
  --conf 0.5
```

```powershell

```

## Dataset Configuration

The `virtual_fence.yaml` file defines the dataset structure:

```yaml
path: d:/Projects/VirtualFence/data
train: train/images
val: val/images
test: test/images

names:
  0: person
```

**Dataset Preparation:**

1. Place images in `data/train/images/`, `data/val/images/`, `data/test/images/`
2. Place labels in `data/train/labels/`, `data/val/labels/`, `data/test/labels/`
3. Labels should be in YOLO format: `class x_center y_center width height` (normalized)

## Zone Configuration

The fence zone can be configured in `config/fence_zone.yaml`:

```yaml
# Normalized coordinates (0.0 to 1.0)
normalized:
  x1: 0.35
  y1: 0.25
  x2: 0.65
  y2: 0.75
```

Or use absolute pixel coordinates:

```yaml
absolute:
  x1: 300
  y1: 200
  x2: 900
  y2: 600
```

## Raspberry Pi Deployment

### Requirements

- Raspberry Pi 4/5 (4GB+ RAM recommended)
- Python 3.9+
- ONNX Runtime: `pip install onnxruntime`

## Comparison with YOLO

| Aspect          | RT-DETR                         | YOLO                       |
| --------------- | ------------------------------- | -------------------------- |
| Architecture    | Transformer (attention-based)   | CNN (anchor/anchor-free)   |
| Crowded Scenes  | Excellent (global context)      | Good (local features)      |
| Speed           | Moderate (~60 FPS on GPU)       | Fast (~120 FPS on GPU)     |
| False Positives | Lower (attention filtering)     | Higher (localized)         |
| Training Time   | Longer (transformer complexity) | Faster (CNN efficiency)    |
| Edge Deployment | Moderate (needs optimization)   | Excellent (native support) |

## Advanced Usage

### Custom Augmentation

Edit the training script to add custom augmentations:

```python
model.train(
    data=str(args.data),
    augment=True,
    mosaic=1.0,        # Mosaic augmentation
    hsv_h=0.015,       # HSV-Hue augmentation
    hsv_s=0.7,         # HSV-Saturation
    hsv_v=0.4,         # HSV-Value
    translate=0.1,     # Translation
    scale=0.5,         # Scaling
    fliplr=0.5,        # Horizontal flip
)
```

### Multi-GPU Training

```bash
python RT_DETR/train_rtdetr.py \
  --model rtdetrv2-s.pt \
  --data RT_DETR/virtual_fence.yaml \
  --device 0,1 \
  --batch 16
```

```powershell
python RT_DETR/train_rtdetr.py `
  --model rtdetrv2-s.pt `
  --data RT_DETR/virtual_fence.yaml `
  --device 0,1 `
  --batch 16
```

### Resume Training

```bash
python RT_DETR/train_rtdetr.py \
  --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/last.pt \
  --data RT_DETR/virtual_fence.yaml
```

```powershell
python RT_DETR/train_rtdetr.py `
  --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/last.pt `
  --data RT_DETR/virtual_fence.yaml
```

## Troubleshooting

### Out of Memory (OOM)

- Reduce batch size: `--batch 4`
- Use smaller model: `--model rtdetrv2-s.pt`
- Reduce image size: `--imgsz 512`

### Low mAP

- Train longer: `--epochs 150`
- Increase learning rate: `--lr0 0.002`
- Add more data augmentation
- Check dataset quality and annotations

### Slow Inference

- Export to ONNX and use optimized runtime
- Reduce image size: `--imgsz 512`
- Use FP16: `--half` during export
- Apply INT8 quantization for edge devices

## References

- [RT-DETR Paper](https://arxiv.org/abs/2304.08069)
- [Ultralytics RT-DETR Docs](https://docs.ultralytics.com/models/rtdetr/)
- [RT-DETR v2 Release](https://github.com/lyuwenyu/RT-DETR)
- [ONNX Runtime](https://onnxruntime.ai/)

## License

This implementation follows the licenses of:

- Ultralytics (AGPL-3.0)
- RT-DETR (Apache-2.0)
- VirtualFence project (see root LICENSE)
