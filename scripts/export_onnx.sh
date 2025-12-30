#!/bin/bash
# =============================================================================
# Export PPE Model to ONNX
# =============================================================================
# Deskripsi: Export YOLOv8 PPE model ke ONNX format
# Penggunaan: ./scripts/export_onnx.sh --weights best.pt
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

WEIGHTS="runs/training/ppe_exp/weights/best.pt"
OUTPUT_DIR="models/onnx"
OPSET=12
IMG_SIZE=640

while [[ $# -gt 0 ]]; do
    case $1 in
        --weights)
            WEIGHTS="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --imgsz)
            IMG_SIZE="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --weights PATH   Path to weights file"
            echo "  --output DIR     Output directory"
            echo "  --imgsz N        Image size"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

mkdir -p "$OUTPUT_DIR"

echo -e "${GREEN}=== Exporting PPE Model to ONNX ===${NC}"
echo ""

if [ ! -f "$WEIGHTS" ]; then
    echo -e "${RED}Weights not found: $WEIGHTS${NC}"
    exit 1
fi

echo -e "${YELLOW}Exporting...${NC}"

python << PYTHON_SCRIPT
from ultralytics import YOLO

model = YOLO("$WEIGHTS")
model.export(format="onnx", opset=$OPSET, simplify=True, imgsz=$IMG_SIZE)
print("Export complete!")
PYTHON_SCRIPT

# Move to output directory
ONNX_FILE="${WEIGHTS%.*}.onnx"
if [ -f "$ONNX_FILE" ]; then
    mv "$ONNX_FILE" "$OUTPUT_DIR/ppe_detector.onnx"
    echo -e "${GREEN}Saved: $OUTPUT_DIR/ppe_detector.onnx${NC}"
fi

echo ""
echo -e "${GREEN}=== Export Complete! ===${NC}"
echo ""
ls -lh "$OUTPUT_DIR"/*.onnx 2>/dev/null
echo ""
echo "Next: ./scripts/convert_tensorrt.sh"
