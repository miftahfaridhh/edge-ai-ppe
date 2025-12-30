"""
PPE Detection Pipeline
======================
Complete pipeline for PPE detection and compliance checking
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import time

from ..models.ppe_detection.detector import PPEDetector, PPEDetection, PPEType
from ..models.ppe_detection.compliance_checker import (
    ComplianceChecker, ComplianceResult, ZoneType, draw_compliance_overlay
)


@dataclass
class PipelineResult:
    """Result from PPE pipeline"""
    frame: np.ndarray
    persons: List[Tuple[float, float, float, float]]
    ppe_detections: List[PPEDetection]
    compliance_results: List[ComplianceResult]
    compliance_rate: float
    processing_time: float


class PPEPipeline:
    """
    Complete PPE detection and compliance pipeline

    Combines person detection, PPE detection, and compliance checking
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        backend: str = 'ultralytics',
        zone_type: ZoneType = ZoneType.CONSTRUCTION,
        conf_threshold: float = 0.5
    ):
        """
        Initialize PPE pipeline

        Args:
            model_path: Path to PPE detection model
            backend: Model backend
            zone_type: Type of work zone
            conf_threshold: Detection confidence threshold
        """
        self.detector = PPEDetector(
            model_path=model_path,
            backend=backend,
            conf_threshold=conf_threshold
        )

        self.compliance_checker = ComplianceChecker(zone_type=zone_type)

        # Statistics
        self.frame_count = 0
        self.total_persons = 0
        self.total_violations = 0

    def process(
        self,
        frame: np.ndarray,
        draw_results: bool = True
    ) -> PipelineResult:
        """
        Process a frame through the pipeline

        Args:
            frame: BGR image from OpenCV
            draw_results: Whether to draw on frame

        Returns:
            PipelineResult with all detections and compliance info
        """
        start_time = time.time()

        # Detect persons
        persons = self.detector.detect_persons(frame)

        # Detect PPE
        ppe_detections = self.detector.detect(frame)

        # Check compliance
        compliance_results = self.compliance_checker.check_compliance(
            persons, ppe_detections
        )

        # Calculate compliance rate
        compliant = sum(1 for r in compliance_results if r.is_compliant)
        total = len(compliance_results)
        compliance_rate = compliant / total if total > 0 else 1.0

        # Update statistics
        self.frame_count += 1
        self.total_persons += len(persons)
        self.total_violations += (total - compliant)

        # Draw results
        result_frame = frame.copy()
        if draw_results:
            result_frame = self.detector.draw_detections(
                result_frame, ppe_detections, persons
            )
            result_frame = draw_compliance_overlay(
                result_frame, compliance_results
            )

        processing_time = time.time() - start_time

        return PipelineResult(
            frame=result_frame,
            persons=persons,
            ppe_detections=ppe_detections,
            compliance_results=compliance_results,
            compliance_rate=compliance_rate,
            processing_time=processing_time
        )

    def set_zone_type(self, zone_type: ZoneType):
        """Change zone type and requirements"""
        self.compliance_checker = ComplianceChecker(zone_type=zone_type)

    def get_required_ppe(self) -> List[str]:
        """Get required PPE for current zone"""
        return self.compliance_checker.get_required_ppe()

    def get_statistics(self) -> Dict:
        """Get pipeline statistics"""
        return {
            'frames_processed': self.frame_count,
            'total_persons_detected': self.total_persons,
            'total_violations': self.total_violations,
            'avg_persons_per_frame': self.total_persons / max(1, self.frame_count),
            'overall_compliance_rate': 1 - (self.total_violations / max(1, self.total_persons))
        }

    def reset_statistics(self):
        """Reset statistics"""
        self.frame_count = 0
        self.total_persons = 0
        self.total_violations = 0


def draw_stats_overlay(frame: np.ndarray, result: PipelineResult) -> np.ndarray:
    """Draw statistics overlay on frame"""
    overlay = frame.copy()
    h, w = frame.shape[:2]

    # Background panel
    cv2.rectangle(overlay, (10, 10), (300, 130), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Title
    cv2.putText(frame, "PPE MONITORING", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Person count
    cv2.putText(frame, f"Persons: {len(result.persons)}", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Compliance rate
    rate = result.compliance_rate * 100
    rate_color = (0, 255, 0) if rate >= 80 else (0, 255, 255) if rate >= 50 else (0, 0, 255)
    cv2.putText(frame, f"Compliance: {rate:.0f}%", (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, rate_color, 2)

    # Violations
    violations = len([r for r in result.compliance_results if not r.is_compliant])
    cv2.putText(frame, f"Violations: {violations}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255) if violations > 0 else (0, 255, 0), 1)

    # FPS
    fps = 1.0 / result.processing_time if result.processing_time > 0 else 0
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 80, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    return frame
