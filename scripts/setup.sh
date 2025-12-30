#!/bin/bash
# =============================================================================
# Setup Edge AI PPE Detection Environment
# =============================================================================
# Deskripsi: Setup environment untuk PPE detection
# Penggunaan: ./scripts/setup.sh
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}=== Setting up Edge AI PPE Detection ===${NC}"
echo ""

# Check Python
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $PYTHON_VERSION"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}Creating virtual environment...${NC}"
    python3 -m venv venv
fi

source venv/bin/activate

# Install dependencies
echo -e "${YELLOW}Installing dependencies...${NC}"

pip install --upgrade pip

# ML dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu 2>/dev/null || \
    pip install torch torchvision

pip install ultralytics
pip install opencv-python-headless
pip install numpy
pip install onnxruntime
pip install tqdm
pip install pyyaml

# Create directories
echo -e "${YELLOW}Creating directories...${NC}"

mkdir -p models/{onnx,tensorrt}
mkdir -p data/{images,videos,datasets/ppe_detection}
mkdir -p runs/{training,exports}
mkdir -p outputs
mkdir -p configs

# Create config file
cat > configs/default.yaml << 'EOF'
# PPE Detection Configuration

model:
  type: "yolov8n"
  conf_threshold: 0.5
  iou_threshold: 0.5

# PPE classes
classes:
  0: person
  1: hardhat
  2: no_hardhat
  3: safety_vest
  4: no_safety_vest
  5: safety_glasses
  6: gloves
  7: mask
  8: no_mask

# Zone requirements
zones:
  construction:
    - hardhat
    - safety_vest
  manufacturing:
    - safety_glasses
    - gloves
  chemical:
    - mask
    - gloves
    - safety_glasses

camera:
  source: 0
  width: 640
  height: 480
EOF

# Create requirements.txt
cat > requirements.txt << 'EOF'
torch>=2.0.0
torchvision>=0.15.0
ultralytics>=8.0.0
opencv-python-headless>=4.8.0
numpy>=1.24.0
onnxruntime>=1.15.0
tqdm>=4.65.0
pyyaml>=6.0
EOF

echo ""
echo -e "${GREEN}=== Setup Complete! ===${NC}"
echo ""
echo "Next steps:"
echo "  1. Download dataset: ./scripts/download_dataset.sh"
echo "  2. Train model:      ./scripts/train.sh"
echo "  3. Run inference:    ./scripts/run_inference.sh"
