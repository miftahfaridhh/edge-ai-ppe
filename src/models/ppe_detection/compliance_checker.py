"""
PPE Compliance Checker
======================
Check if workers are wearing required PPE
"""

from typing import Dict, List, Set, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import time

from .detector import PPEType, PPEDetection


class ZoneType(Enum):
    """Types of work zones with different PPE requirements"""
    CONSTRUCTION = "construction"
    MANUFACTURING = "manufacturing"
    CHEMICAL = "chemical"
    FOOD_PROCESSING = "food_processing"
    GENERAL = "general"


@dataclass
class ComplianceResult:
    """Result of compliance check for a person"""
    person_id: int
    person_bbox: Tuple[float, float, float, float]
    is_compliant: bool
    worn_ppe: List[PPEType]
    missing_ppe: List[PPEType]
    violations: List[str]
    timestamp: float


@dataclass
class ZoneStats:
    """Statistics for a monitored zone"""
    zone_name: str
    total_persons: int
    compliant_persons: int
    violation_count: int
    compliance_rate: float
    common_violations: Dict[str, int]


class ComplianceChecker:
    """
    Check PPE compliance against zone requirements

    Different zones can have different PPE requirements
    """

    # Default PPE requirements by zone type
    ZONE_REQUIREMENTS = {
        ZoneType.CONSTRUCTION: {
            PPEType.HARDHAT,
            PPEType.SAFETY_VEST,
            PPEType.SAFETY_BOOTS,
        },
        ZoneType.MANUFACTURING: {
            PPEType.SAFETY_GLASSES,
            PPEType.GLOVES,
            PPEType.EAR_PROTECTION,
        },
        ZoneType.CHEMICAL: {
            PPEType.SAFETY_GLASSES,
            PPEType.GLOVES,
            PPEType.MASK,
            PPEType.SAFETY_VEST,
        },
        ZoneType.FOOD_PROCESSING: {
            PPEType.MASK,
            PPEType.GLOVES,
        },
        ZoneType.GENERAL: {
            PPEType.HARDHAT,
            PPEType.SAFETY_VEST,
        },
    }

    def __init__(
        self,
        zone_type: ZoneType = ZoneType.GENERAL,
        custom_requirements: Optional[Set[PPEType]] = None,
        iou_threshold: float = 0.3
    ):
        """
        Initialize compliance checker

        Args:
            zone_type: Type of work zone
            custom_requirements: Custom PPE requirements (overrides zone type)
            iou_threshold: IoU threshold for matching PPE to persons
        """
        self.zone_type = zone_type
        self.iou_threshold = iou_threshold

        if custom_requirements:
            self.requirements = custom_requirements
        else:
            self.requirements = self.ZONE_REQUIREMENTS.get(
                zone_type,
                self.ZONE_REQUIREMENTS[ZoneType.GENERAL]
            )

        # Tracking
        self.violation_history: List[ComplianceResult] = []
        self.stats = {ppe.value: 0 for ppe in PPEType}

    def check_compliance(
        self,
        person_boxes: List[Tuple[float, float, float, float]],
        ppe_detections: List[PPEDetection]
    ) -> List[ComplianceResult]:
        """
        Check compliance for all detected persons

        Args:
            person_boxes: List of person bounding boxes
            ppe_detections: List of PPE detections

        Returns:
            List of ComplianceResult for each person
        """
        results = []
        timestamp = time.time()

        for i, person_bbox in enumerate(person_boxes):
            # Find PPE associated with this person
            worn_ppe = self._match_ppe_to_person(person_bbox, ppe_detections)

            # Check which required PPE is missing
            worn_types = {det.ppe_type for det in worn_ppe if det.is_worn}
            missing = self.requirements - worn_types

            # Generate violations
            violations = []
            for ppe_type in missing:
                violations.append(f"Missing {ppe_type.value}")
                self.stats[ppe_type.value] += 1

            # Check for improperly worn PPE
            for det in worn_ppe:
                if not det.is_worn:
                    violations.append(f"{det.ppe_type.value} not worn properly")

            is_compliant = len(violations) == 0

            result = ComplianceResult(
                person_id=i,
                person_bbox=person_bbox,
                is_compliant=is_compliant,
                worn_ppe=[det.ppe_type for det in worn_ppe if det.is_worn],
                missing_ppe=list(missing),
                violations=violations,
                timestamp=timestamp
            )

            results.append(result)

            if not is_compliant:
                self.violation_history.append(result)

        return results

    def _match_ppe_to_person(
        self,
        person_bbox: Tuple[float, float, float, float],
        ppe_detections: List[PPEDetection]
    ) -> List[PPEDetection]:
        """Match PPE detections to a person based on overlap"""
        matched = []

        for det in ppe_detections:
            iou = self._calculate_iou(person_bbox, det.bbox)

            # Also check if PPE is inside/near person box
            if iou > self.iou_threshold or self._is_inside(det.bbox, person_bbox):
                matched.append(det)

        return matched

    def _calculate_iou(
        self,
        box1: Tuple[float, float, float, float],
        box2: Tuple[float, float, float, float]
    ) -> float:
        """Calculate IoU between two boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)

        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

        union = area1 + area2 - inter

        return inter / union if union > 0 else 0

    def _is_inside(
        self,
        inner: Tuple[float, float, float, float],
        outer: Tuple[float, float, float, float],
        threshold: float = 0.7
    ) -> bool:
        """Check if inner box is mostly inside outer box"""
        # Calculate intersection
        x1 = max(inner[0], outer[0])
        y1 = max(inner[1], outer[1])
        x2 = min(inner[2], outer[2])
        y2 = min(inner[3], outer[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        inner_area = (inner[2] - inner[0]) * (inner[3] - inner[1])

        return (inter / inner_area) > threshold if inner_area > 0 else False

    def get_zone_stats(self, results: List[ComplianceResult]) -> ZoneStats:
        """
        Get statistics for current check

        Args:
            results: List of compliance results

        Returns:
            ZoneStats with summary
        """
        total = len(results)
        compliant = sum(1 for r in results if r.is_compliant)

        # Count violations by type
        violation_counts: Dict[str, int] = {}
        for result in results:
            for violation in result.violations:
                violation_counts[violation] = violation_counts.get(violation, 0) + 1

        return ZoneStats(
            zone_name=self.zone_type.value,
            total_persons=total,
            compliant_persons=compliant,
            violation_count=total - compliant,
            compliance_rate=compliant / total if total > 0 else 1.0,
            common_violations=violation_counts
        )

    def get_required_ppe(self) -> List[str]:
        """Get list of required PPE for current zone"""
        return [ppe.value for ppe in self.requirements]

    def set_requirements(self, requirements: Set[PPEType]):
        """Update PPE requirements"""
        self.requirements = requirements

    def add_requirement(self, ppe_type: PPEType):
        """Add a PPE requirement"""
        self.requirements.add(ppe_type)

    def remove_requirement(self, ppe_type: PPEType):
        """Remove a PPE requirement"""
        self.requirements.discard(ppe_type)

    def clear_history(self):
        """Clear violation history"""
        self.violation_history = []
        self.stats = {ppe.value: 0 for ppe in PPEType}


def draw_compliance_overlay(
    image,
    results: List[ComplianceResult],
    show_violations: bool = True
):
    """
    Draw compliance status on image

    Args:
        image: BGR image
        results: List of compliance results
        show_violations: Whether to show violation text

    Returns:
        Image with overlay
    """
    import cv2
    import numpy as np

    result_img = image.copy()

    for cr in results:
        x1, y1, x2, y2 = map(int, cr.person_bbox)

        # Color based on compliance
        if cr.is_compliant:
            color = (0, 255, 0)  # Green
            status = "COMPLIANT"
        else:
            color = (0, 0, 255)  # Red
            status = "VIOLATION"

        # Draw box
        cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 3)

        # Draw status label
        cv2.putText(
            result_img, status,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, color, 2
        )

        # Draw violations
        if show_violations and not cr.is_compliant:
            y_offset = y2 + 20
            for violation in cr.violations[:3]:  # Max 3 violations
                cv2.putText(
                    result_img, f"- {violation}",
                    (x1, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 255), 1
                )
                y_offset += 18

    return result_img
