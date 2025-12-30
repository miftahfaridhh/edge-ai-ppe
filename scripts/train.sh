#!/bin/bash
# =============================================================================
# Train PPE Detection Model
# =============================================================================
# Deskripsi: Train YOLOv8 untuk PPE detection
# Penggunaan: ./scripts/train.sh --data dataset.yaml
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Default values
MODEL="yolov8n.pt"
DATA="data/datasets/ppe_detection/dataset.yaml"
EPOCHS=100
BATCH_SIZE=16
IMG_SIZE=640
PROJECT="runs/training"
NAME="ppe_exp"

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --data)
            DATA="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --imgsz)
            IMG_SIZE="$2"
            shift 2
            ;;
        --project)
            PROJECT="$2"
            shift 2
            ;;
        --name)
            NAME="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --model PATH    Base model (default: yolov8n.pt)"
            echo "  --data PATH     Dataset YAML"
            echo "  --epochs N      Number of epochs (default: 100)"
            echo "  --batch N       Batch size (default: 16)"
            echo "  --imgsz N       Image size (default: 640)"
            echo "  --project DIR   Output directory"
            echo "  --name NAME     Experiment name"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

echo -e "${GREEN}=== Training PPE Detection Model ===${NC}"
echo ""

if [ ! -f "$DATA" ]; then
    echo -e "${RED}Dataset not found: $DATA${NC}"
    echo "Run ./scripts/download_dataset.sh first"
    exit 1
fi

echo "Configuration:"
echo "  Model:      $MODEL"
echo "  Data:       $DATA"
echo "  Epochs:     $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Image Size: $IMG_SIZE"
echo ""

read -p "Start training? (y/n) " -n 1 -r
echo
[[ ! $REPLY =~ ^[Yy]$ ]] && exit 0

echo -e "${YELLOW}Starting training...${NC}"

python << PYTHON_SCRIPT
from ultralytics import YOLO

model = YOLO("$MODEL")

results = model.train(
    data="$DATA",
    epochs=$EPOCHS,
    batch=$BATCH_SIZE,
    imgsz=$IMG_SIZE,
    project="$PROJECT",
    name="$NAME",
    patience=20,
    save=True,
    plots=True
)

print()
print("Training complete!")
print(f"Best model: $PROJECT/$NAME/weights/best.pt")
PYTHON_SCRIPT

echo ""
echo -e "${GREEN}=== Training Complete! ===${NC}"
echo ""
echo "Best model: $PROJECT/$NAME/weights/best.pt"
echo ""
echo "Next: ./scripts/export_onnx.sh --weights $PROJECT/$NAME/weights/best.pt"
