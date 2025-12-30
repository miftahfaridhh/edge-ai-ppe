#!/bin/bash
# =============================================================================
# Download PPE Detection Dataset
# =============================================================================
# Deskripsi: Download dataset untuk PPE detection training
# Penggunaan: ./scripts/download_dataset.sh [--source SOURCE]
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

SOURCE="roboflow"
OUTPUT_DIR="data/datasets/ppe_detection"

while [[ $# -gt 0 ]]; do
    case $1 in
        --source)
            SOURCE="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --source SOURCE   Dataset source: roboflow, kaggle, custom"
            echo "  --output DIR      Output directory"
            echo ""
            echo "Available datasets:"
            echo "  - Roboflow PPE Detection Dataset"
            echo "  - Safety Helmet Dataset (Kaggle)"
            echo "  - Construction Safety Dataset"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

mkdir -p "$OUTPUT_DIR"

echo -e "${GREEN}=== Downloading PPE Dataset ===${NC}"
echo ""

# -----------------------------------------------------------------------------
# Roboflow Dataset
# -----------------------------------------------------------------------------
download_roboflow() {
    echo -e "${YELLOW}Downloading from Roboflow...${NC}"
    echo ""
    echo "Popular PPE datasets on Roboflow:"
    echo "  1. Construction Safety Detection"
    echo "  2. Hard Hat Detection"
    echo "  3. PPE Object Detection"
    echo ""

    # Check for Roboflow API key
    if [ -z "$ROBOFLOW_API_KEY" ]; then
        echo "To download from Roboflow:"
        echo "  1. Create account at https://roboflow.com"
        echo "  2. Get your API key"
        echo "  3. Export: export ROBOFLOW_API_KEY=your_key"
        echo ""
        echo "Or manually download and extract to: $OUTPUT_DIR"
        echo ""

        # Create placeholder dataset structure
        mkdir -p "$OUTPUT_DIR"/{train,val,test}/{images,labels}

        cat > "$OUTPUT_DIR/dataset.yaml" << 'EOF'
# PPE Detection Dataset
# Download from Roboflow or add your own images

path: data/datasets/ppe_detection
train: train/images
val: val/images
test: test/images

nc: 9  # Number of classes
names:
  0: person
  1: hardhat
  2: no_hardhat
  3: safety_vest
  4: no_safety_vest
  5: safety_glasses
  6: gloves
  7: mask
  8: no_mask

# Recommended Roboflow datasets:
# - https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety
# - https://universe.roboflow.com/hardhat/hard-hat-detection
EOF

        echo -e "${GREEN}Created dataset.yaml template${NC}"
        return
    fi

    # Download with Roboflow API
    python << PYTHON_SCRIPT
from roboflow import Roboflow

rf = Roboflow(api_key="$ROBOFLOW_API_KEY")

# Construction Safety Dataset
project = rf.workspace("roboflow-universe-projects").project("construction-site-safety")
dataset = project.version(1).download("yolov8", location="$OUTPUT_DIR")

print(f"Downloaded to: $OUTPUT_DIR")
PYTHON_SCRIPT
}

# -----------------------------------------------------------------------------
# Kaggle Dataset
# -----------------------------------------------------------------------------
download_kaggle() {
    echo -e "${YELLOW}Downloading from Kaggle...${NC}"

    # Check for Kaggle credentials
    if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
        echo "To download from Kaggle:"
        echo "  1. Create account at https://kaggle.com"
        echo "  2. Go to Account -> Create New API Token"
        echo "  3. Place kaggle.json in ~/.kaggle/"
        echo ""
        return
    fi

    pip install kaggle --quiet

    # Safety Helmet Dataset
    kaggle datasets download -d andrewmvd/hard-hat-detection -p "$OUTPUT_DIR" --unzip

    echo -e "${GREEN}Downloaded Safety Helmet dataset${NC}"
}

# -----------------------------------------------------------------------------
# Create Synthetic Dataset
# -----------------------------------------------------------------------------
create_synthetic() {
    echo -e "${YELLOW}Creating synthetic PPE dataset...${NC}"

    python << 'PYTHON_SCRIPT'
import os
import cv2
import numpy as np
from pathlib import Path
import random

output_dir = Path("data/datasets/ppe_detection")
output_dir.mkdir(parents=True, exist_ok=True)

# Create directories
for split in ['train', 'val']:
    (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
    (output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)

# Class colors for visualization
CLASSES = {
    'person': (200, 200, 200),
    'hardhat': (255, 255, 0),  # Yellow hardhat
    'safety_vest': (0, 255, 255),  # Yellow/Orange vest
    'safety_glasses': (255, 0, 0),  # Blue glasses
}

def draw_simple_person(img, x, y, scale=1.0, with_ppe=None):
    """Draw a simple stick figure person with optional PPE"""
    h, w = img.shape[:2]

    # Body parts dimensions
    head_radius = int(20 * scale)
    body_height = int(60 * scale)

    # Head position
    head_x, head_y = int(x * w), int(y * h)

    # Draw body (stick figure)
    cv2.circle(img, (head_x, head_y), head_radius, (150, 150, 150), -1)  # Head
    cv2.line(img, (head_x, head_y + head_radius),
             (head_x, head_y + head_radius + body_height), (150, 150, 150), 3)  # Body

    # Arms
    arm_y = head_y + head_radius + int(20 * scale)
    cv2.line(img, (head_x - int(30 * scale), arm_y + int(20 * scale)),
             (head_x + int(30 * scale), arm_y + int(20 * scale)), (150, 150, 150), 3)

    # Legs
    leg_y = head_y + head_radius + body_height
    cv2.line(img, (head_x, leg_y),
             (head_x - int(20 * scale), leg_y + int(40 * scale)), (150, 150, 150), 3)
    cv2.line(img, (head_x, leg_y),
             (head_x + int(20 * scale), leg_y + int(40 * scale)), (150, 150, 150), 3)

    labels = []

    # Person bbox
    px1 = head_x - int(35 * scale)
    py1 = head_y - head_radius - int(5 * scale)
    px2 = head_x + int(35 * scale)
    py2 = leg_y + int(45 * scale)

    # Normalize
    cx = ((px1 + px2) / 2) / w
    cy = ((py1 + py2) / 2) / h
    bw = (px2 - px1) / w
    bh = (py2 - py1) / h
    labels.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    # Draw PPE
    if with_ppe:
        if 'hardhat' in with_ppe:
            # Draw hardhat
            cv2.ellipse(img, (head_x, head_y - head_radius + 5),
                       (head_radius + 5, int(head_radius * 0.6)), 0, 180, 360, (0, 200, 255), -1)

            hx1 = head_x - head_radius - 5
            hy1 = head_y - head_radius - int(head_radius * 0.5)
            hx2 = head_x + head_radius + 5
            hy2 = head_y - head_radius + 10

            cx = ((hx1 + hx2) / 2) / w
            cy = ((hy1 + hy2) / 2) / h
            bw = (hx2 - hx1) / w
            bh = (hy2 - hy1) / h
            labels.append(f"1 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        else:
            # No hardhat - mark violation
            labels.append(f"2 {head_x/w:.6f} {(head_y - head_radius)/h:.6f} {head_radius*2/w:.6f} {head_radius*1.5/h:.6f}")

        if 'safety_vest' in with_ppe:
            # Draw safety vest
            vest_y1 = head_y + head_radius + 5
            vest_y2 = vest_y1 + int(40 * scale)
            vest_x1 = head_x - int(25 * scale)
            vest_x2 = head_x + int(25 * scale)

            pts = np.array([
                [vest_x1, vest_y1],
                [vest_x2, vest_y1],
                [vest_x2, vest_y2],
                [vest_x1, vest_y2]
            ], np.int32)
            cv2.fillPoly(img, [pts], (0, 200, 255))

            cx = ((vest_x1 + vest_x2) / 2) / w
            cy = ((vest_y1 + vest_y2) / 2) / h
            bw = (vest_x2 - vest_x1) / w
            bh = (vest_y2 - vest_y1) / h
            labels.append(f"3 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        else:
            # No vest - mark violation
            vest_y = head_y + head_radius + int(25 * scale)
            labels.append(f"4 {head_x/w:.6f} {vest_y/h:.6f} {50*scale/w:.6f} {40*scale/h:.6f}")

    return img, labels

# Generate images
print("Generating synthetic PPE dataset...")
num_train = 200
num_val = 50

for split, count in [('train', num_train), ('val', num_val)]:
    for i in range(count):
        # Create background
        img = np.ones((480, 640, 3), dtype=np.uint8) * random.randint(200, 255)

        # Add some texture
        noise = np.random.randint(0, 30, img.shape, dtype=np.uint8)
        img = cv2.add(img, noise)

        all_labels = []

        # Add 1-3 people
        num_people = random.randint(1, 3)
        for _ in range(num_people):
            x = random.uniform(0.2, 0.8)
            y = random.uniform(0.3, 0.6)
            scale = random.uniform(0.8, 1.2)

            # Random PPE
            ppe = []
            if random.random() > 0.3:
                ppe.append('hardhat')
            if random.random() > 0.3:
                ppe.append('safety_vest')

            img, labels = draw_simple_person(img, x, y, scale, ppe)
            all_labels.extend(labels)

        # Save
        img_path = output_dir / split / 'images' / f'synthetic_{i:04d}.jpg'
        label_path = output_dir / split / 'labels' / f'synthetic_{i:04d}.txt'

        cv2.imwrite(str(img_path), img)
        with open(label_path, 'w') as f:
            f.write('\n'.join(all_labels))

    print(f"  Created {count} {split} images")

# Create dataset.yaml
yaml_content = """# PPE Detection Dataset (Synthetic)
path: data/datasets/ppe_detection
train: train/images
val: val/images

nc: 9
names:
  0: person
  1: hardhat
  2: no_hardhat
  3: safety_vest
  4: no_safety_vest
  5: safety_glasses
  6: gloves
  7: mask
  8: no_mask
"""

with open(output_dir / 'dataset.yaml', 'w') as f:
    f.write(yaml_content)

print(f"\nDataset created at: {output_dir}")
print("Note: This is a synthetic dataset for testing.")
print("For production, use real images from Roboflow or Kaggle.")
PYTHON_SCRIPT
}

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
case $SOURCE in
    roboflow)
        download_roboflow
        ;;
    kaggle)
        download_kaggle
        ;;
    synthetic)
        create_synthetic
        ;;
    *)
        echo "Creating dataset structure..."
        mkdir -p "$OUTPUT_DIR"/{train,val}/{images,labels}
        download_roboflow
        ;;
esac

echo ""
echo -e "${GREEN}=== Dataset Ready ===${NC}"
echo ""
echo "Dataset location: $OUTPUT_DIR"
ls -la "$OUTPUT_DIR" 2>/dev/null || true
echo ""
echo "Next step: ./scripts/train.sh --data $OUTPUT_DIR/dataset.yaml"
