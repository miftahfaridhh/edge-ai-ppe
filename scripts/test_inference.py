#!/usr/bin/env python3
"""
Edge AI PPE Detection - PC Inference Test
Detects Personal Protective Equipment (helmets, vests, etc.)
"""

import cv2
import numpy as np
import time
import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

try:
    import onnxruntime as ort
except ImportError:
    print("Error: onnxruntime not installed. Run: pip install onnxruntime-gpu")
    sys.exit(1)


class PPEDetector:
    def __init__(self, model_path, conf_threshold=0.5, iou_threshold=0.45):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = (640, 640)

        # PPE classes (customize based on your training)
        self.class_names = [
            'person', 'hardhat', 'safety_vest', 'no_hardhat', 'no_safety_vest'
        ]

        # Colors for each class
        self.colors = {
            'person': (255, 255, 0),
            'hardhat': (0, 255, 0),
            'safety_vest': (0, 255, 0),
            'no_hardhat': (0, 0, 255),
            'no_safety_vest': (0, 0, 255)
        }

        self._load_model(model_path)

    def _load_model(self, model_path):
        """Load ONNX model"""
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        print(f"Model loaded: {model_path}")
        print(f"Using providers: {self.session.get_providers()}")

    def preprocess(self, image):
        """Preprocess image"""
        h, w = image.shape[:2]
        scale = min(self.input_size[0] / h, self.input_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized = cv2.resize(image, (new_w, new_h))
        pad_h = (self.input_size[0] - new_h) // 2
        pad_w = (self.input_size[1] - new_w) // 2

        padded = np.full((self.input_size[0], self.input_size[1], 3), 114, dtype=np.uint8)
        padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized

        blob = padded.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]

        return blob, scale, pad_h, pad_w

    def postprocess(self, outputs, scale, pad_h, pad_w, orig_shape):
        """Post-process outputs"""
        predictions = outputs[0][0].T

        boxes = predictions[:, :4]
        scores = predictions[:, 4:]

        # Get max scores and class ids
        max_scores = np.max(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)

        mask = max_scores > self.conf_threshold
        boxes = boxes[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        x_center, y_center, width, height = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = (x_center - width / 2 - pad_w) / scale
        y1 = (y_center - height / 2 - pad_h) / scale
        x2 = (x_center + width / 2 - pad_w) / scale
        y2 = (y_center + height / 2 - pad_h) / scale

        x1 = np.clip(x1, 0, orig_shape[1])
        y1 = np.clip(y1, 0, orig_shape[0])
        x2 = np.clip(x2, 0, orig_shape[1])
        y2 = np.clip(y2, 0, orig_shape[0])

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        indices = cv2.dnn.NMSBoxes(
            boxes_xyxy.tolist(), max_scores.tolist(),
            self.conf_threshold, self.iou_threshold
        )

        results = []
        for i in indices:
            idx = i[0] if isinstance(i, (list, np.ndarray)) else i
            class_id = int(class_ids[idx])
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else 'person'

            results.append({
                'bbox': [int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])],
                'score': float(max_scores[idx]),
                'class_id': class_id,
                'class_name': class_name
            })

        return results

    def detect(self, image):
        """Run detection"""
        blob, scale, pad_h, pad_w = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: blob})
        return self.postprocess(outputs, scale, pad_h, pad_w, image.shape)

    def check_compliance(self, results):
        """Check PPE compliance"""
        persons = [r for r in results if r['class_name'] == 'person']
        violations = [r for r in results if r['class_name'].startswith('no_')]

        compliant = len(violations) == 0
        return {
            'compliant': compliant,
            'person_count': len(persons),
            'violations': violations
        }

    def draw_results(self, image, results, compliance):
        """Draw results with compliance status"""
        for det in results:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class_name']
            color = self.colors.get(class_name, (255, 255, 255))

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

            label = f"{class_name} {det['score']:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (x1, y1 - 20), (x1 + w, y1), color, -1)
            cv2.putText(image, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Draw compliance status
        h_img = image.shape[0]
        status_color = (0, 255, 0) if compliance['compliant'] else (0, 0, 255)
        status_text = "COMPLIANT" if compliance['compliant'] else "VIOLATION"

        cv2.rectangle(image, (10, h_img - 80), (200, h_img - 10), status_color, -1)
        cv2.putText(image, status_text, (20, h_img - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(image, f"Persons: {compliance['person_count']}", (20, h_img - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return image


def main():
    parser = argparse.ArgumentParser(description='PPE Detection Inference Test')
    parser.add_argument('--model', type=str,
                        default=os.path.join(PROJECT_ROOT, 'models/onnx/yolov8n_ppe.onnx'),
                        help='Path to ONNX model')
    parser.add_argument('--source', type=str, default='0',
                        help='Video source (0 for webcam, or video file path)')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--save', action='store_true', help='Save output video')
    parser.add_argument('--no-display', action='store_true', help='Disable display')
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        return

    detector = PPEDetector(args.model, conf_threshold=args.conf)

    # Open video source
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source {args.source}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30

    print(f"Video source: {args.source} ({w}x{h} @ {fps_video:.1f} FPS)")

    writer = None
    if args.save:
        output_path = 'output_ppe.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps_video, (w, h))
        print(f"Saving output to: {output_path}")

    print("\nStarting inference... Press 'q' to quit")
    print("-" * 50)

    fps_counter = []
    violation_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        results = detector.detect(frame)
        compliance = detector.check_compliance(results)

        if not compliance['compliant']:
            violation_count += 1

        frame = detector.draw_results(frame, results, compliance)

        fps = 1.0 / (time.time() - start_time)
        fps_counter.append(fps)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        avg_fps = sum(fps_counter) / len(fps_counter)

        cv2.putText(frame, f'FPS: {avg_fps:.1f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'Violations: {violation_count}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if writer:
            writer.write(frame)

        if not args.no_display:
            cv2.imshow('PPE Detection Test', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\nTotal violations detected: {violation_count}")


if __name__ == '__main__':
    main()
