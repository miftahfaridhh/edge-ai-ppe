#!/bin/bash
# =============================================================================
# Run PPE Detection Inference
# =============================================================================
# Deskripsi: Jalankan PPE detection dan compliance checking
# Penggunaan: ./scripts/run_inference.sh --source 0
# =============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

SOURCE="0"
MODEL="yolov8n.pt"
ZONE="construction"
CONF=0.5
SHOW=true
SAVE=false
OUTPUT_DIR="outputs"

while [[ $# -gt 0 ]]; do
    case $1 in
        --source|-s)
            SOURCE="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --zone)
            ZONE="$2"
            shift 2
            ;;
        --conf)
            CONF="$2"
            shift 2
            ;;
        --no-show)
            SHOW=false
            shift
            ;;
        --save)
            SAVE=true
            shift
            ;;
        --output|-o)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --source, -s PATH   Input source: 0 (webcam), video file"
            echo "  --model PATH        Model path"
            echo "  --zone TYPE         Zone: construction, manufacturing, chemical"
            echo "  --conf FLOAT        Confidence threshold"
            echo "  --no-show           Don't show window"
            echo "  --save              Save output"
            echo ""
            echo "Controls:"
            echo "  q - Quit"
            echo "  s - Screenshot"
            echo "  1 - Construction zone"
            echo "  2 - Manufacturing zone"
            echo "  3 - Chemical zone"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

echo -e "${GREEN}=== PPE Detection ===${NC}"
echo ""
echo "Configuration:"
echo "  Source: $SOURCE"
echo "  Model:  $MODEL"
echo "  Zone:   $ZONE"
echo ""

mkdir -p "$OUTPUT_DIR"

echo -e "${YELLOW}Starting detection...${NC}"
echo "Press 'q' to quit"
echo ""

python << 'PYTHON_SCRIPT'
import cv2
import numpy as np
import sys
import time
from pathlib import Path

sys.path.insert(0, 'src')

# Config from shell
source = "$SOURCE"
model_path = "$MODEL"
zone_type = "$ZONE"
conf_threshold = $CONF
show_window = $( [ "$SHOW" = true ] && echo "True" || echo "False" )
save_output = $( [ "$SAVE" = true ] && echo "True" || echo "False" )
output_dir = Path("$OUTPUT_DIR")

# Zone requirements
ZONE_REQUIREMENTS = {
    'construction': ['hardhat', 'safety_vest'],
    'manufacturing': ['safety_glasses', 'gloves'],
    'chemical': ['mask', 'gloves', 'safety_glasses'],
}

# Class names (adjust based on your model)
CLASS_NAMES = {
    0: 'person',
    1: 'hardhat',
    2: 'no_hardhat',
    3: 'safety_vest',
    4: 'no_safety_vest',
    5: 'safety_glasses',
    6: 'gloves',
    7: 'mask',
    8: 'no_mask',
}


def main():
    # Open video
    if source == "0" or source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open {source}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    print(f"Video: {w}x{h} @ {fps:.1f}fps")

    # Video writer
    writer = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(
            str(output_dir / 'ppe_output.mp4'),
            fourcc, fps, (w, h)
        )

    # Load model
    detector = None
    try:
        from ultralytics import YOLO
        detector = YOLO(model_path)
        print(f"Loaded model: {model_path}")
    except Exception as e:
        print(f"Could not load model: {e}")
        print("Running in demo mode")

    current_zone = zone_type
    requirements = ZONE_REQUIREMENTS.get(current_zone, [])

    # Stats
    total_persons = 0
    total_violations = 0
    fps_counter = []

    while True:
        ret, frame = cap.read()
        if not ret:
            if not source.isdigit():
                break
            continue

        start_time = time.time()

        # Detect
        persons = []
        ppe_items = []
        violations = []

        if detector:
            results = detector(frame, conf=conf_threshold, verbose=False)[0]

            if results.boxes is not None:
                for box in results.boxes:
                    cls_id = int(box.cls.item())
                    conf = float(box.conf.item())
                    bbox = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = map(int, bbox)

                    class_name = CLASS_NAMES.get(cls_id, 'unknown')

                    if class_name == 'person':
                        persons.append((x1, y1, x2, y2))
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 2)
                    elif class_name.startswith('no_'):
                        # Violation
                        color = (0, 0, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"MISSING {class_name[3:]}", (x1, y1-5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        violations.append(class_name)
                    else:
                        # PPE detected
                        color = (0, 255, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"{class_name} {conf:.2f}", (x1, y1-5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                        ppe_items.append(class_name)

        total_persons += len(persons)
        total_violations += len(violations)

        # Calculate compliance
        compliant = len(persons) - len([v for v in violations if v])
        compliance_rate = compliant / max(1, len(persons)) * 100

        # Draw overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (280, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Zone and requirements
        cv2.putText(frame, f"ZONE: {current_zone.upper()}", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        req_text = "Required: " + ", ".join(requirements)
        cv2.putText(frame, req_text[:35], (20, 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Stats
        cv2.putText(frame, f"Persons: {len(persons)}", (20, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Compliance
        rate_color = (0, 255, 0) if compliance_rate >= 80 else (0, 255, 255) if compliance_rate >= 50 else (0, 0, 255)
        cv2.putText(frame, f"Compliance: {compliance_rate:.0f}%", (20, 105),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, rate_color, 2)

        # Violations
        cv2.putText(frame, f"Violations: {len(violations)}", (20, 130),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255) if violations else (0, 255, 0), 1)

        # FPS
        elapsed = time.time() - start_time
        fps_counter.append(1.0 / (elapsed + 1e-6))
        if len(fps_counter) > 30:
            fps_counter = fps_counter[-30:]
        current_fps = sum(fps_counter) / len(fps_counter)
        cv2.putText(frame, f"FPS: {current_fps:.1f}", (w - 80, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # Controls
        cv2.putText(frame, "q:quit s:save 1:construction 2:manufacturing 3:chemical",
                   (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

        # Save
        if writer:
            writer.write(frame)

        # Display
        if show_window:
            cv2.imshow('PPE Detection', frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('s'):
                path = output_dir / f"ppe_{int(time.time())}.jpg"
                cv2.imwrite(str(path), frame)
                print(f"Saved: {path}")
            elif key == ord('1'):
                current_zone = 'construction'
                requirements = ZONE_REQUIREMENTS['construction']
                print(f"Switched to {current_zone}")
            elif key == ord('2'):
                current_zone = 'manufacturing'
                requirements = ZONE_REQUIREMENTS['manufacturing']
                print(f"Switched to {current_zone}")
            elif key == ord('3'):
                current_zone = 'chemical'
                requirements = ZONE_REQUIREMENTS['chemical']
                print(f"Switched to {current_zone}")

    # Cleanup
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Summary
    print(f"\nSession Summary:")
    print(f"  Total persons detected: {total_persons}")
    print(f"  Total violations: {total_violations}")
    if total_persons > 0:
        print(f"  Overall compliance: {100 - (total_violations/total_persons*100):.1f}%")


if __name__ == '__main__':
    main()
PYTHON_SCRIPT

echo ""
echo -e "${GREEN}=== Detection Complete! ===${NC}"
