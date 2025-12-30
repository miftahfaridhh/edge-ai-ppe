#!/bin/bash
# =============================================================================
# Convert PPE Model to TensorRT
# =============================================================================
# Deskripsi: Convert ONNX ke TensorRT untuk Jetson
# Penggunaan: ./scripts/convert_tensorrt.sh
# PENTING: Jalankan di Jetson Nano!
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

ONNX_PATH="models/onnx/ppe_detector.onnx"
OUTPUT_DIR="models/tensorrt"
PRECISION="fp16"
WORKSPACE=1024

while [[ $# -gt 0 ]]; do
    case $1 in
        --onnx)
            ONNX_PATH="$2"
            shift 2
            ;;
        --precision)
            PRECISION="$2"
            shift 2
            ;;
        --workspace)
            WORKSPACE="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --onnx PATH        ONNX model path"
            echo "  --precision MODE   fp32, fp16, int8"
            echo "  --workspace N      Workspace MB"
            echo ""
            echo "NOTE: Run on Jetson Nano!"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

mkdir -p "$OUTPUT_DIR"

# Check Jetson
if [ ! -f "/etc/nv_tegra_release" ]; then
    echo -e "${YELLOW}Warning: Not on Jetson${NC}"
    read -p "Continue? (y/n) " -n 1 -r
    echo
    [[ ! $REPLY =~ ^[Yy]$ ]] && exit 0
fi

echo -e "${GREEN}=== Convert to TensorRT ===${NC}"
echo ""

if [ ! -f "$ONNX_PATH" ]; then
    echo -e "${RED}ONNX not found: $ONNX_PATH${NC}"
    exit 1
fi

OUTPUT_PATH="$OUTPUT_DIR/ppe_detector_${PRECISION}.engine"

python << PYTHON_SCRIPT
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine(onnx_path, engine_path, precision='fp16', workspace_mb=1024):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)

    print(f"Parsing: {onnx_path}")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"Error: {parser.get_error(i)}")
            return None

    config = builder.create_builder_config()
    config.max_workspace_size = workspace_mb * 1024 * 1024

    if precision == 'fp16' and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("Using FP16")

    print("Building engine...")
    engine = builder.build_engine(network, config)

    if engine:
        with open(engine_path, 'wb') as f:
            f.write(engine.serialize())
        print(f"Saved: {engine_path}")
        return True
    return False

build_engine("$ONNX_PATH", "$OUTPUT_PATH", "$PRECISION", $WORKSPACE)
PYTHON_SCRIPT

echo ""
echo -e "${GREEN}=== Conversion Complete! ===${NC}"
echo ""
ls -lh "$OUTPUT_DIR"/*.engine 2>/dev/null
echo ""
echo "Next: ./scripts/run_inference.sh --backend tensorrt"
