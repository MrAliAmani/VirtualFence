# RT-DETR Quick Start Guide

Complete workflow from training to deployment for the VirtualFence project.

## Prerequisites

```bash
# Install dependencies
pip install ultralytics opencv-python pyyaml tqdm matplotlib seaborn

# For ONNX export and inference
pip install onnx onnxruntime onnxsim
```

## Complete Workflow

### Step 1: Prepare Dataset (Optional)

If you have multiple datasets (CrowdHuman, MOT17, custom), merge them:

```bash
python RT_DETR/prepare_rtdetr_dataset.py \
  --crowdhuman data/crowdhuman \
  --mot17 data/mot17 \
  --custom data/custom \
  --output data \
  --split 0.7 0.15 0.15
```

Otherwise, ensure your dataset follows this structure:
```
data/
  train/
    images/
    labels/
  val/
    images/
    labels/
  test/
    images/
    labels/
```

### Step 2: Train RT-DETR

Train the RT-DETR v2 model:

```bash
python RT_DETR/train_rtdetr.py \
  --model rtdetrv2-s.pt \
  --data RT_DETR/virtual_fence.yaml \
  --epochs 100 \
  --batch 8 \
  --device 0 \
  --name virtfence_rtdetrv2s
```

**Training progress** will be saved to `RT_DETR/runs/detect/virtfence_rtdetrv2s/`

Monitor with TensorBoard:
```bash
tensorboard --logdir RT_DETR/runs
```

### Step 3: Evaluate Model

Generate metrics and visualizations:

```bash
python RT_DETR/evaluate_and_visualize.py \
  --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/best.pt \
  --data RT_DETR/virtual_fence.yaml \
  --output-dir RT_DETR/reports/rtdetrv2s \
  --device 0
```

**Outputs:**
- `RT_DETR/reports/rtdetrv2s/metrics.json`
- `RT_DETR/reports/rtdetrv2s/precision_recall_curve.png`
- `RT_DETR/reports/rtdetrv2s/confusion_matrix.png`
- `RT_DETR/reports/rtdetrv2s/sample_predictions/`

### Step 4: Process Test Video with Zone Counting

Run inference on the test video with zone-based counting:

```bash
python RT_DETR/zone_counter.py \
  --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/best.pt \
  --source data/input.mp4 \
  --zone-config config/fence_zone.yaml \
  --output results/rtdetr/output_annotated.mp4 \
  --device 0
```

**Output:** Annotated video at `results/rtdetr/output_annotated.mp4`

### Step 5: Export to ONNX for Raspberry Pi

Export the model for edge deployment:

```bash
python RT_DETR/export_rtdetr_to_onnx.py \
  --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/best.pt \
  --output RT_DETR/exports/virtfence_rtdetrv2s.onnx \
  --simplify \
  --opset 12
```

**Output:** `RT_DETR/exports/virtfence_rtdetrv2s.onnx`

### Step 6: Test ONNX Model

Verify the ONNX export works correctly:

```bash
python RT_DETR/test_onnx.py \
  --model RT_DETR/exports/virtfence_rtdetrv2s.onnx \
  --source data/test/images/sample.jpg \
  --output results/rtdetr/test_onnx_output.jpg
```

### Step 7: Compare with YOLO

Generate comparison visualizations and report:

```bash
python compare_models.py \
  --yolo-metrics YOLO/reports/yolov8n/metrics.json \
  --rtdetr-metrics RT_DETR/reports/rtdetrv2s/metrics.json \
  --output results/comparison
```

**Outputs:**
- `results/comparison/metrics_comparison.png`
- `results/comparison/speed_comparison.png`
- `results/comparison/latency_breakdown.png`
- `results/comparison/comparison_report.md`

## Quick Commands Reference

### Training Variations

**Small model (fastest):**
```bash
python RT_DETR/train_rtdetr.py --model rtdetrv2-s.pt --epochs 100
```

**Medium model (balanced):**
```bash
python RT_DETR/train_rtdetr.py --model rtdetrv2-m.pt --epochs 100 --batch 4
```

**Large model (most accurate):**
```bash
python RT_DETR/train_rtdetr.py --model rtdetrv2-l.pt --epochs 100 --batch 2
```

### Zone Configuration

**Using normalized coordinates (recommended):**
```bash
python RT_DETR/zone_counter.py \
  --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/best.pt \
  --source data/input.mp4 \
  --zone-config config/fence_zone.yaml \
  --output results/rtdetr/output.mp4
```

**Using absolute pixel coordinates:**
```bash
python RT_DETR/zone_counter.py \
  --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/best.pt \
  --source data/input.mp4 \
  --zone 300,200,900,600 \
  --output results/rtdetr/output.mp4
```

### ONNX Export Variations

**Standard export:**
```bash
python RT_DETR/export_rtdetr_to_onnx.py \
  --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/best.pt \
  --output RT_DETR/exports/model.onnx \
  --simplify
```

**Half precision (FP16):**
```bash
python RT_DETR/export_rtdetr_to_onnx.py \
  --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/best.pt \
  --output RT_DETR/exports/model_fp16.onnx \
  --simplify \
  --half
```

**Dynamic batch size:**
```bash
python RT_DETR/export_rtdetr_to_onnx.py \
  --model RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/best.pt \
  --output RT_DETR/exports/model_dynamic.onnx \
  --simplify \
  --dynamic
```

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size
python RT_DETR/train_rtdetr.py --batch 4 --model rtdetrv2-s.pt

# Or use CPU
python RT_DETR/train_rtdetr.py --device cpu --batch 2
```

### Slow Training
```bash
# Use smaller image size
python RT_DETR/train_rtdetr.py --imgsz 512

# Reduce workers
python RT_DETR/train_rtdetr.py --workers 1
```

### Zone Not Appearing
```bash
# Check zone config file exists
cat config/fence_zone.yaml

# Or use manual coordinates
python RT_DETR/zone_counter.py --zone 300,200,900,600 ...
```

## Expected Results

After completing all steps, you should have:

1. **Trained Model:** `RT_DETR/runs/detect/virtfence_rtdetrv2s/weights/best.pt`
2. **Evaluation Metrics:** `RT_DETR/reports/rtdetrv2s/metrics.json`
3. **Annotated Video:** `results/rtdetr/output_annotated.mp4`
4. **ONNX Model:** `RT_DETR/exports/virtfence_rtdetrv2s.onnx`
5. **Comparison Report:** `results/comparison/comparison_report.md`

## Next Steps

- Fine-tune hyperparameters for better accuracy
- Test on Raspberry Pi with ONNX Runtime
- Implement INT8 quantization for faster inference
- Deploy to production environment

## Support

For issues or questions:
- Check `RT_DETR/README.md` for detailed documentation
- Review training logs in `RT_DETR/runs/detect/`
- Compare with YOLO implementation in `YOLO/` directory
