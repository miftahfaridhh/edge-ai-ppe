# Edge AI PPE - Personal Protective Equipment Detection

Real-time PPE detection dan compliance checking untuk workplace safety. Sistem ini mendeteksi apakah pekerja menggunakan safety equipment yang diperlukan.

## Current Status (Updated: 2025-12-30)

| Component | Status | Details |
|-----------|--------|---------|
| Training | **COMPLETED** | yolov8n_ppe_trained.pt |
| ONNX Export | **PENDING** | Need to export to ONNX |
| INT8 Compression | **COMPLETED** | yolov8n_ppe_int8.onnx (3.4 MB) |
| FP16 Compression | **COMPLETED** | yolov8n_ppe_fp16.onnx (6.2 MB) |
| TensorRT Conversion | **PENDING** | To be done on Jetson Nano |
| Jetson Deployment | **READY** | Scripts available |

### Model Files
```
models/
└── weights/
    ├── yolov8n_ppe_base.pt (6.3 MB) - Base model
    └── yolov8n_ppe_trained.pt (6.3 MB) - Fine-tuned

# Compressed versions in edge-ai-deployment/models/compressed/
├── fp16/yolov8n_ppe_fp16.onnx (6.2 MB)
└── int8/yolov8n_ppe_int8.onnx (3.4 MB)
```

## Features

- **Multi-PPE Detection**: Hardhat, Safety Vest, Glasses, Gloves, Mask
- **Zone-based Requirements**: Different PPE requirements per zone
- **Compliance Checking**: Real-time violation alerts
- **TensorRT Optimized**: Fast inference on Jetson

## Detected PPE Types

| PPE Type | Description |
|----------|-------------|
| Hardhat | Safety helmet |
| Safety Vest | High-visibility vest |
| Safety Glasses | Eye protection |
| Gloves | Hand protection |
| Mask | Face mask |
| No_* | Violation indicators |

## Quick Start

```bash
# 1. Setup environment
./scripts/setup.sh

# 2. Download/create dataset
./scripts/download_dataset.sh

# 3. Train model
./scripts/train.sh

# 4. Run inference
./scripts/run_inference.sh --zone construction
```

## Project Structure

```
edge-ai-ppe/
├── src/
│   ├── models/
│   │   └── ppe_detection/
│   │       ├── detector.py          # PPE detector
│   │       └── compliance_checker.py # Compliance logic
│   └── inference/
│       └── ppe_pipeline.py          # Detection pipeline
├── scripts/
│   ├── setup.sh                     # Environment setup
│   ├── download_dataset.sh          # Download/create dataset
│   ├── train.sh                     # Train model
│   ├── export_onnx.sh               # Export to ONNX
│   ├── convert_tensorrt.sh          # Convert to TensorRT
│   └── run_inference.sh             # Run detection
├── models/
│   ├── onnx/                        # ONNX models
│   └── tensorrt/                    # TensorRT engines
├── data/
│   └── datasets/                    # Training data
└── README.md
```

## Zone Types

### Construction Zone
Required: Hardhat, Safety Vest

### Manufacturing Zone
Required: Safety Glasses, Gloves, Ear Protection

### Chemical Zone
Required: Mask, Gloves, Safety Glasses, Safety Vest

## Scripts Usage

### Setup
```bash
./scripts/setup.sh
```

### Download Dataset
```bash
# From Roboflow (recommended)
./scripts/download_dataset.sh --source roboflow

# Create synthetic for testing
./scripts/download_dataset.sh --source synthetic
```

### Training
```bash
./scripts/train.sh --data data/datasets/ppe_detection/dataset.yaml --epochs 100
```

### Export & Deploy
```bash
# Export to ONNX
./scripts/export_onnx.sh --weights runs/training/ppe_exp/weights/best.pt

# Convert to TensorRT (on Jetson)
./scripts/convert_tensorrt.sh --precision fp16
```

### Run Inference
```bash
# Webcam
./scripts/run_inference.sh --zone construction

# Video file
./scripts/run_inference.sh --source video.mp4 --zone manufacturing

# Save output
./scripts/run_inference.sh --save
```

## Controls

| Key | Action |
|-----|--------|
| `q` | Quit |
| `s` | Screenshot |
| `1` | Construction zone |
| `2` | Manufacturing zone |
| `3` | Chemical zone |

## Dataset

### Recommended Sources
- [Roboflow Construction Safety](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety)
- [Hard Hat Detection (Kaggle)](https://www.kaggle.com/andrewmvd/hard-hat-detection)

### Custom Dataset
Label format (YOLO):
```
class_id center_x center_y width height
```

Classes:
- 0: person
- 1: hardhat
- 2: no_hardhat
- 3: safety_vest
- 4: no_safety_vest
- 5: safety_glasses
- 6: gloves
- 7: mask
- 8: no_mask

## Workflow

```
┌─────────────────────────────────────────────────────┐
│                    TRAINING                          │
├─────────────────────────────────────────────────────┤
│  1. Download Dataset: ./scripts/download_dataset.sh │
│  2. Train Model: ./scripts/train.sh                 │
│  3. Export ONNX: ./scripts/export_onnx.sh           │
└─────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────┐
│                  DEPLOYMENT                          │
├─────────────────────────────────────────────────────┤
│  4. Convert TensorRT: ./scripts/convert_tensorrt.sh │
│  5. Run Detection: ./scripts/run_inference.sh       │
└─────────────────────────────────────────────────────┘
```

## Configuration

Edit `configs/default.yaml`:

```yaml
model:
  conf_threshold: 0.5

zones:
  construction:
    - hardhat
    - safety_vest
  manufacturing:
    - safety_glasses
    - gloves
```

## Requirements

- Python 3.8+
- CUDA (optional)
- Webcam or video file

### For Jetson
- JetPack 4.6+
- TensorRT 8.x

## License

MIT License
