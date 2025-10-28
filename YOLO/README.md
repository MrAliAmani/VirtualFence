# Virtual Fence Benchmark Suite

Unified pipeline for the **Virtual Fence** project—detect, track, and count people entering a protected zone using YOLO, OmniVLM, and RT-DETR. This README consolidates the specifications under [`specs/`](specs/) and the task briefs in [`task/`](task/) into a single reference.

## Table of Contents

1. [Project Specs &amp; Task Overview](#project-specs--task-overview)
2. [Environment &amp; Tooling](#environment--tooling)
3. [Dataset Preparation](#dataset-preparation)
4. [Model Workflows](#model-workflows)
   - [YOLO Pipeline](#yolo-pipeline)
   - [OmniVLM (Nexa SDK)](#omnivlm-nexa-sdk)
   - [RT-DETR (PaddleDetection)](#rt-detr-paddledetection)
5. [Commands Cheat Sheet](#commands-cheat-sheet)
6. [Raspberry Pi / Edge Notes](#raspberry-pi--edge-notes)
7. [Troubleshooting](#troubleshooting)
8. [References](#references)

---

## Project Specs & Task Overview

- 📄 **Specifications**: [`specs/virtual_fence_task_spec.md`](specs/virtual_fence_task_spec.md) defines objectives, datasets, metrics, and success criteria.
- 📥 **Task briefs**: [`task/VirtualFence.md`](task/VirtualFence.md) and `task/Person_Counting_Task.pdf` describe the zone-counting deliverable.
- ✅ **Key requirements**:
  - Combine CrowdHuman, MOT17, and custom annotated clips.
  - Implement YOLO, OmniVLM, and a custom detector (RT-DETR).
  - Produce annotated output video with zone overlay and entry counter.
  - Benchmark all methods on the same clips: mAP, IDF1/MOTA, counting MAE, FPS.

---

## Environment & Tooling

Prerequisites:

- Python 3.13 (conda recommended).
- NVIDIA GPU + CUDA toolkit for accelerated training (optional but preferred).
- Nexa SDK for OmniVLM workflows.
- Docker (for CVAT) and FFmpeg for video processing.

Set up the base environment:

```powershell
conda create -n fence python=3.13 -y
conda activate fence
pip install -r requirements.txt

# Install CUDA-enabled torch if you have an RTX GPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Windows FFmpeg install
choco install ffmpeg
ffmpeg -version
```

Additional tooling:

- Nexa SDK installer: [https://github.com/NexaAI/nexa-sdk?tab=readme-ov-file#install-option-1-executable-installer](https://github.com/NexaAI/nexa-sdk?tab=readme-ov-file#install-option-1-executable-installer). Add the install folder to `PATH`.
- CVAT setup:

  ```powershell
  git clone https://github.com/cvat-ai/cvat.git
  cd cvat
  docker compose up -d
  ```
- Colab workflow is available in `notebooks/virtual_fence.py` (downloads datasets, prepares YOLO splits, trains, and exports models back to Drive).

---

## Dataset Preparation

1. **Custom video ingestion** (optional but recommended):

   ```powershell
   python scripts/download_custom_videos.py `
     --csv data/custom/custom_data.csv `
     --output-dir data/custom/videos `
     --zip-path data/custom/custom_clips.zip

   python scripts/prep_custom_clips.py `
     --input-dir data/custom/videos `
     --frames-dir data/custom/frames `
     --zip-dir data/custom/zips `
     --fps 2 --max-dim 1280

   python scripts/rename_custom_zips.py --zip-dir data/custom/zips
   ```
2. **Mirror public datasets** (CrowdHuman, MOT17) using the automated setup:

   ```powershell
   python scripts/data_setup.py `
     --crowdhuman-dir d:\datasets\crowdhuman `
     --mot17-dir d:\datasets\mot17 `
     --custom-zip-root d:\Projects\VirtualFence\data\annotations `
     --custom-output d:\datasets\custom_data
   ```
3. **Unify into YOLO layout**:

   ```powershell
   python YOLO/prepare_yolo_dataset.py `
     --output-dir data/yolo_data `
     --custom-dir data/custom/custom_data `
     --custom-ratio 0.8 0.1 0.1 `
     --crowdhuman-root data/crowdhuman `
     --crowdhuman-ratio 0.8 0.1 0.1 `
     --mot-root data/MOT17 `
     --mot-ratio 0.9 0.1 0.0 `
     --seed 42
   ```

Colab note: run the same commands in `/content/VirtualFence`, train on GPU (`--device 0`), then zip `YOLO/runs/detect/...` back to Drive for local evaluation.

---

## Model Workflows

### YOLO Pipeline

Training (GPU recommended):

```powershell
python YOLO/train_yolo.py `
  --model yolov8n.pt `
  --data YOLO/virtual_fence.yaml `
  --epochs 100 `
  --imgsz 640 `
  --device 0 `
  --name virtfence_yolov8n
```

Evaluation, metrics, and visualizations:

```powershell
python YOLO/evaluate_and_visualize.py `
  --model YOLO/runs/virtfence_yolov8n/weights/best.pt `
  --data YOLO/virtual_fence.yaml `
  --split val `
  --output-dir YOLO/reports/yolov8n `
  --device 0 `
  --n-samples 20
```

Zone-count inference (outputs annotated MP4 with live counter):

```powershell
python YOLO/zone_counter.py `
  --model YOLO/runs/virtfence_yolov8n/weights/best.pt `
  --source data/input.mp4 `
  --zone-config config/fence_zone.yaml `
  --output results/yolo/output_annotated.mp4 `
  --device 0
```

Export ONNX for edge deployment:

```powershell
python YOLO/export_yolo_to_onnx.py `
  --weights YOLO/runs/virtfence_yolov8n/weights/best.pt `
  --output YOLO/exports/virtfence_yolov8n.onnx `
  --imgsz 640 `
  --dynamic
```

Test ONNX model:

```powershell
python YOLO/test_onnx.py `
  --model YOLO/exports/virtfence_yolov8n.onnx `
  --source data/test.jpg `
  --output results/yolo/test_onnx_output.jpg `
  --conf 0.5
```
