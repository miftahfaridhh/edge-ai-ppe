"""
PPE Detection Model
===================
Detect Personal Protective Equipment using YOLOv8
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class PPEType(Enum):
    """Types of PPE that can be detected"""
    HARDHAT = "hardhat"
    SAFETY_VEST = "safety_vest"
    SAFETY_GLASSES = "safety_glasses"
    GLOVES = "gloves"
    SAFETY_BOOTS = "safety_boots"
    MASK = "mask"
    EAR_PROTECTION = "ear_protection"
    FACE_SHIELD = "face_shield"


@dataclass
class PPEDetection:
    """Single PPE detection result"""
    ppe_type: PPEType
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    is_worn: bool = True  # Whether PPE is being worn (vs lying around)


@dataclass
class PersonPPE:
    """PPE detection for a single person"""
    person_bbox: Tuple[float, float, float, float]
    person_confidence: float
    ppe_items: List[PPEDetection]
    missing_ppe: List[PPEType]
    is_compliant: bool


class PPEDetector:
    """
    PPE Detection using YOLOv8

    Can detect multiple types of PPE and check compliance
    """

    # Default class mapping (adjust based on your trained model)
    DEFAULT_CLASSES = {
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

    # Map class names to PPEType
    PPE_CLASS_MAP = {
        'hardhat': PPEType.HARDHAT,
        'safety_vest': PPEType.SAFETY_VEST,
        'safety_glasses': PPEType.SAFETY_GLASSES,
        'gloves': PPEType.GLOVES,
        'safety_boots': PPEType.SAFETY_BOOTS,
        'mask': PPEType.MASK,
        'ear_protection': PPEType.EAR_PROTECTION,
        'face_shield': PPEType.FACE_SHIELD,
    }

    def __init__(
        self,
        model_path: Optional[str] = None,
        backend: str = 'ultralytics',
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        classes: Optional[Dict[int, str]] = None
    ):
        """
        Initialize PPE detector

        Args:
            model_path: Path to model weights
            backend: 'ultralytics', 'onnx', or 'tensorrt'
            conf_threshold: Detection confidence threshold
            iou_threshold: NMS IoU threshold
            classes: Custom class mapping
        """
        self.model_path = model_path
        self.backend = backend
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes or self.DEFAULT_CLASSES
        self.model = None

        if model_path:
            self._load_model()

    def _load_model(self):
        """Load detection model"""
        if self.backend == 'ultralytics':
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)

        elif self.backend == 'onnx':
            import onnxruntime as ort
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.model = ort.InferenceSession(self.model_path, providers=providers)

        elif self.backend == 'tensorrt':
            # TensorRT loading - implement on Jetson
            raise NotImplementedError("TensorRT - implement on Jetson")

    def detect(self, image: np.ndarray) -> List[PPEDetection]:
        """
        Detect all PPE items in image

        Args:
            image: BGR image from OpenCV

        Returns:
            List of PPE detections
        """
        if self.model is None:
            return []

        if self.backend == 'ultralytics':
            return self._detect_ultralytics(image)
        elif self.backend == 'onnx':
            return self._detect_onnx(image)
        else:
            return []

    def _detect_ultralytics(self, image: np.ndarray) -> List[PPEDetection]:
        """Run detection using Ultralytics"""
        results = self.model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )[0]

        detections = []
        boxes = results.boxes

        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                bbox = tuple(box.xyxy[0].cpu().numpy())

                class_name = self.classes.get(cls_id, 'unknown')

                # Skip person detections
                if class_name == 'person':
                    continue

                # Handle "no_*" classes (violation indicators)
                is_worn = not class_name.startswith('no_')
                if class_name.startswith('no_'):
                    class_name = class_name[3:]  # Remove "no_" prefix

                # Map to PPEType
                ppe_type = self.PPE_CLASS_MAP.get(class_name)
                if ppe_type:
                    detections.append(PPEDetection(
                        ppe_type=ppe_type,
                        bbox=bbox,
                        confidence=conf,
                        is_worn=is_worn
                    ))

        return detections

    def _detect_onnx(self, image: np.ndarray) -> List[PPEDetection]:
        """Run detection using ONNX Runtime"""
        import cv2

        # Preprocess
        input_size = 640
        h, w = image.shape[:2]
        scale = min(input_size / w, input_size / h)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(image, (new_w, new_h))

        # Pad
        padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized

        # Convert to tensor
        tensor = padded.astype(np.float32) / 255.0
        tensor = tensor.transpose(2, 0, 1)  # HWC -> CHW
        tensor = np.expand_dims(tensor, 0)

        # Inference
        input_name = self.model.get_inputs()[0].name
        outputs = self.model.run(None, {input_name: tensor})[0]

        # Postprocess
        detections = self._postprocess_onnx(outputs, scale, w, h)
        return detections

    def _postprocess_onnx(
        self,
        outputs: np.ndarray,
        scale: float,
        orig_w: int,
        orig_h: int
    ) -> List[PPEDetection]:
        """Postprocess ONNX outputs"""
        # Output shape: [1, num_classes + 4, 8400]
        outputs = outputs[0].T  # [8400, num_classes + 4]

        detections = []

        for det in outputs:
            # Get class scores (skip first 4 elements: x, y, w, h)
            scores = det[4:]
            cls_id = np.argmax(scores)
            conf = scores[cls_id]

            if conf < self.conf_threshold:
                continue

            # Box coordinates
            cx, cy, w, h = det[:4]
            x1 = (cx - w/2) / scale
            y1 = (cy - h/2) / scale
            x2 = (cx + w/2) / scale
            y2 = (cy + h/2) / scale

            # Clip to image
            x1 = np.clip(x1, 0, orig_w)
            y1 = np.clip(y1, 0, orig_h)
            x2 = np.clip(x2, 0, orig_w)
            y2 = np.clip(y2, 0, orig_h)

            class_name = self.classes.get(int(cls_id), 'unknown')

            if class_name == 'person':
                continue

            is_worn = not class_name.startswith('no_')
            if class_name.startswith('no_'):
                class_name = class_name[3:]

            ppe_type = self.PPE_CLASS_MAP.get(class_name)
            if ppe_type:
                detections.append(PPEDetection(
                    ppe_type=ppe_type,
                    bbox=(x1, y1, x2, y2),
                    confidence=float(conf),
                    is_worn=is_worn
                ))

        return detections

    def detect_persons(self, image: np.ndarray) -> List[Tuple[float, float, float, float]]:
        """Detect persons in image"""
        if self.model is None:
            return []

        if self.backend == 'ultralytics':
            results = self.model(
                image,
                conf=self.conf_threshold,
                classes=[0],  # Person class
                verbose=False
            )[0]

            persons = []
            if results.boxes is not None:
                for box in results.boxes:
                    if int(box.cls.item()) == 0:  # Person
                        bbox = tuple(box.xyxy[0].cpu().numpy())
                        persons.append(bbox)

            return persons

        return []

    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[PPEDetection],
        persons: Optional[List] = None
    ) -> np.ndarray:
        """
        Draw detections on image

        Args:
            image: BGR image
            detections: List of PPE detections
            persons: Optional list of person bboxes

        Returns:
            Image with detections drawn
        """
        import cv2

        result = image.copy()

        # Color mapping for PPE types
        colors = {
            PPEType.HARDHAT: (0, 255, 0),       # Green
            PPEType.SAFETY_VEST: (0, 255, 255),  # Yellow
            PPEType.SAFETY_GLASSES: (255, 0, 0), # Blue
            PPEType.GLOVES: (255, 165, 0),       # Orange
            PPEType.MASK: (128, 0, 128),         # Purple
        }

        # Draw person boxes
        if persons:
            for bbox in persons:
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(result, (x1, y1), (x2, y2), (200, 200, 200), 2)

        # Draw PPE detections
        for det in detections:
            x1, y1, x2, y2 = map(int, det.bbox)
            color = colors.get(det.ppe_type, (255, 255, 255))

            # Red border if not worn properly
            if not det.is_worn:
                color = (0, 0, 255)

            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)

            label = f"{det.ppe_type.value}"
            if not det.is_worn:
                label = f"NO {label}"

            cv2.putText(
                result, f"{label} {det.confidence:.2f}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 2
            )

        return result
