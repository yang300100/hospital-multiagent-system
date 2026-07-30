#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Enhanced Posture Monitor — Posture anomaly detection + Fall detection +
Exoskeleton monitoring + Trend-based alerting + Severity scoring.

Detects 14 anomaly types:
  - SHOULDER_ASYMMETRY, HIP_ASYMMETRY, TRUNK_LEAN, SPINE_CURVATURE,
    JOINT_HYPEREXTENSION (original)
  - PELVIC_TILT (anterior/posterior)
  - FORWARD_HEAD_POSTURE
  - ROUNDED_SHOULDER
  - GENU_VALGUM_VARUM (knock-knee / bow-leg)
  - FOOT_PRONATION_SUPINATION
  - PRE_FALL_WARNING (instability before fall)
  - FALL_DETECTED (with direction, impact severity, post-fall assessment)
  - EXOSKELETON_MISALIGNMENT
  - JOINT_LOADING_ASYMMETRY
  - COMPENSATORY_MOVEMENT
"""

from __future__ import annotations

import logging
import math
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from utils.memory_system import MemorySystem
except ImportError:
    MemorySystem = None  # type: ignore

logger = logging.getLogger("Hospital-MultiAgent-System")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

ANOMALY_TYPES = [
    # Original
    "SHOULDER_ASYMMETRY",
    "HIP_ASYMMETRY",
    "TRUNK_LEAN",
    "SPINE_CURVATURE",
    "JOINT_HYPEREXTENSION",
    "FALL_DETECTED",
    # Enhanced posture
    "PELVIC_TILT",
    "FORWARD_HEAD_POSTURE",
    "ROUNDED_SHOULDER",
    "GENU_VALGUM_VARUM",
    "FOOT_PRONATION_SUPINATION",
    # Enhanced fall
    "PRE_FALL_WARNING",
    # Exoskeleton
    "EXOSKELETON_MISALIGNMENT",
    "JOINT_LOADING_ASYMMETRY",
    "COMPENSATORY_MOVEMENT",
    # Trend
    "POSTURE_DETERIORATION_TREND",
]

SEVERITY_LEVELS = {"critical": 3, "warning": 2, "info": 1}

# Weights for composite severity score (0-100 scale).
# Each anomaly contributes weight * severity_factor to the total.
ANOMALY_SEVERITY_WEIGHTS: Dict[str, float] = {
    "SHOULDER_ASYMMETRY": 12.0,
    "HIP_ASYMMETRY": 12.0,
    "TRUNK_LEAN": 18.0,
    "SPINE_CURVATURE": 20.0,
    "JOINT_HYPEREXTENSION": 8.0,
    "PELVIC_TILT": 14.0,
    "FORWARD_HEAD_POSTURE": 14.0,
    "ROUNDED_SHOULDER": 12.0,
    "GENU_VALGUM_VARUM": 16.0,
    "FOOT_PRONATION_SUPINATION": 12.0,
    "PRE_FALL_WARNING": 45.0,
    "FALL_DETECTED": 100.0,
    "EXOSKELETON_MISALIGNMENT": 18.0,
    "JOINT_LOADING_ASYMMETRY": 14.0,
    "COMPENSATORY_MOVEMENT": 14.0,
    "POSTURE_DETERIORATION_TREND": 25.0,
}

# Severity multiplier factors applied to weights.
SEVERITY_FACTORS: Dict[str, float] = {
    "critical": 1.0,
    "warning": 0.7,
    "info": 0.4,
}

# MediaPipe Pose keypoint indices
KP: Dict[str, int] = {
    "nose": 0,
    "left_eye_inner": 1, "left_eye": 2, "left_eye_outer": 3,
    "right_eye_inner": 4, "right_eye": 5, "right_eye_outer": 6,
    "left_ear": 7, "right_ear": 8,
    "mouth_left": 9, "mouth_right": 10,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_pinky": 17, "right_pinky": 18,
    "left_index": 19, "right_index": 20,
    "left_thumb": 21, "right_thumb": 22,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}

# Fall direction classification thresholds
FALL_DIRECTION_FORWARD_RANGE = (-45.0, 45.0)   # deg from vertical-down vector
FALL_DIRECTION_BACKWARD_RANGE = (135.0, 225.0)  # (or equivalently -135 to -45)
FALL_DIRECTION_LEFT_RANGE = (45.0, 135.0)
FALL_DIRECTION_RIGHT_RANGE = (-135.0, -45.0)

# Post-fall body angle (from horizontal) indicating lying down
POST_FALL_HORIZONTAL_THRESHOLD = 30.0  # degrees


# --------------------------------------------------------------------------- #
# Helper: Trend Tracker
# --------------------------------------------------------------------------- #

class TrendTracker:
    """Tracks anomaly scores over time and detects deterioration trends.

    Maintains two sliding windows:
      - short_term (default ~1 s at 30 fps): catches rapid-onset issues
      - long_term  (default ~10 s at 30 fps): catches gradual deterioration

    When the linear-regression slope exceeds configurable thresholds, an early
    warning alert is emitted.
    """

    def __init__(
        self,
        short_window: int = 30,
        long_window: int = 300,
        short_slope_threshold: float = 0.5,
        long_slope_threshold: float = 0.1,
    ) -> None:
        self.short_window = short_window
        self.long_window = long_window
        self.short_slope_threshold = short_slope_threshold
        self.long_slope_threshold = long_slope_threshold

        self._scores: deque = deque(maxlen=long_window)  # (idx, score) pairs

    def feed(self, score: float) -> Optional[Dict[str, Any]]:
        """Feed a composite score and return a trend alert if deterioration detected."""
        idx = len(self._scores)
        self._scores.append((idx, score))

        if len(self._scores) < max(10, self.short_window // 3):
            return None  # not enough data

        # Short-term trend (most recent short_window frames)
        short_data = list(self._scores)[-self.short_window:]
        short_slope = self._linear_slope(short_data) if len(short_data) >= 5 else 0.0

        # Long-term trend (all available up to long_window)
        long_data = list(self._scores)[-self.long_window:]
        long_slope = self._linear_slope(long_data) if len(long_data) >= 10 else 0.0

        # Determine if any trend triggers
        triggered = False
        trend_type = ""
        slope_value = 0.0

        # Short (rapid) deterioration takes priority
        if short_slope > self.short_slope_threshold:
            triggered = True
            trend_type = "rapid_deterioration"
            slope_value = short_slope
        elif long_slope > self.long_slope_threshold and len(long_data) >= 30:
            triggered = True
            trend_type = "gradual_deterioration"
            slope_value = long_slope

        if not triggered:
            return None

        return {
            "anomaly_type": "POSTURE_DETERIORATION_TREND",
            "severity": "critical" if trend_type == "rapid_deterioration" else "warning",
            "message": (
                f"姿态恶化趋势 ({'快速' if trend_type == 'rapid_deterioration' else '渐进'}): "
                f"斜率={slope_value:.4f}/帧, 当前评分={score:.1f}"
            ),
            "details": {
                "trend_type": trend_type,
                "short_slope": round(short_slope, 6),
                "long_slope": round(long_slope, 6),
                "current_score": round(score, 1),
                "window_size": len(long_data),
            },
            "affected_joints": [],
        }

    def reset(self) -> None:
        """Reset trend history (e.g. on patient disconnect)."""
        self._scores.clear()

    @staticmethod
    def _linear_slope(data: List[Tuple[int, float]]) -> float:
        """Compute linear regression slope of (index, value) pairs."""
        n = len(data)
        if n < 2:
            return 0.0
        xs = [d[0] for d in data]
        ys = [d[1] for d in data]
        x_mean = sum(xs) / n
        y_mean = sum(ys) / n
        num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
        den = sum((x - x_mean) ** 2 for x in xs)
        if abs(den) < 1e-9:
            return 0.0
        return num / den


# --------------------------------------------------------------------------- #
# PostureAnomalyDetector — single-frame analysis
# --------------------------------------------------------------------------- #

class PostureAnomalyDetector:
    """Static posture anomaly detector — single-frame analysis, no history.

    Detects 10 anomaly types from a single frame of MediaPipe Pose keypoints.
    """

    def __init__(self, thresholds: Optional[Dict[str, float]] = None) -> None:
        self.thresholds = thresholds or {}

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #

    def detect_all(self, keypoints: List[Optional[Dict[str, float]]]) -> List[Dict[str, Any]]:
        """Run all single-frame anomaly checks and return a list of findings."""
        if not keypoints or len(keypoints) < 33:
            return []

        anomalies: List[Dict[str, Any]] = []

        # Bail early if core keypoints are missing
        core_indices = [
            KP["nose"],
            KP["left_shoulder"], KP["right_shoulder"],
            KP["left_hip"], KP["right_hip"],
            KP["left_knee"], KP["right_knee"],
        ]
        if any(i >= len(keypoints) or keypoints[i] is None for i in core_indices):
            return anomalies

        # --- Original checks ---
        result = self._check_shoulder_asymmetry(keypoints)
        if result:
            anomalies.append(result)

        result = self._check_hip_asymmetry(keypoints)
        if result:
            anomalies.append(result)

        result = self._check_trunk_lean(keypoints)
        if result:
            anomalies.append(result)

        result = self._check_spine_curvature(keypoints)
        if result:
            anomalies.append(result)

        anomalies.extend(self._check_hyperextension(keypoints))

        # --- Enhanced posture checks ---
        result = self._check_pelvic_tilt(keypoints)
        if result:
            anomalies.append(result)

        result = self._check_forward_head_posture(keypoints)
        if result:
            anomalies.append(result)

        result = self._check_rounded_shoulder(keypoints)
        if result:
            anomalies.append(result)

        anomalies.extend(self._check_genu_valgum_varum(keypoints))

        result = self._check_foot_pronation_supination(keypoints)
        if result:
            anomalies.append(result)

        return anomalies

    # ------------------------------------------------------------------ #
    # Original detection methods
    # ------------------------------------------------------------------ #

    def _check_shoulder_asymmetry(
        self, kp: List[Optional[Dict[str, float]]],
    ) -> Optional[Dict[str, Any]]:
        ls = kp[KP["left_shoulder"]]
        rs = kp[KP["right_shoulder"]]
        if not ls or not rs:
            return None
        diff_y = abs(ls.get("y", 0.0) - rs.get("y", 0.0))
        threshold = self.thresholds.get("shoulder_asymmetry", 0.05)
        if diff_y > threshold:
            sev = (
                "critical" if diff_y > threshold * 2.5
                else "warning" if diff_y > threshold * 1.5
                else "info"
            )
            return {
                "anomaly_type": "SHOULDER_ASYMMETRY",
                "severity": sev,
                "message": f"肩部不对称: 左右肩高度差 {diff_y:.3f} > {threshold:.3f}",
                "details": {"diff_y": round(diff_y, 4), "threshold": threshold},
                "affected_joints": ["shoulder_left", "shoulder_right"],
            }
        return None

    def _check_hip_asymmetry(
        self, kp: List[Optional[Dict[str, float]]],
    ) -> Optional[Dict[str, Any]]:
        lh = kp[KP["left_hip"]]
        rh = kp[KP["right_hip"]]
        if not lh or not rh:
            return None
        diff_y = abs(lh.get("y", 0.0) - rh.get("y", 0.0))
        threshold = self.thresholds.get("hip_asymmetry", 0.05)
        if diff_y > threshold:
            sev = (
                "critical" if diff_y > threshold * 2.5
                else "warning" if diff_y > threshold * 1.5
                else "info"
            )
            return {
                "anomaly_type": "HIP_ASYMMETRY",
                "severity": sev,
                "message": f"髋部不对称: 左右髋高度差 {diff_y:.3f} > {threshold:.3f}",
                "details": {"diff_y": round(diff_y, 4), "threshold": threshold},
                "affected_joints": ["hip_left", "hip_right"],
            }
        return None

    def _check_trunk_lean(
        self, kp: List[Optional[Dict[str, float]]],
    ) -> Optional[Dict[str, Any]]:
        nose = kp[KP["nose"]]
        lh = kp[KP["left_hip"]]
        rh = kp[KP["right_hip"]]
        if not nose or not lh or not rh:
            return None
        hip_mid_y = (lh.get("y", 0.0) + rh.get("y", 0.0)) / 2
        hip_mid_x = (lh.get("x", 0.0) + rh.get("x", 0.0)) / 2
        dx = nose.get("x", 0.0) - hip_mid_x
        dy = nose.get("y", 0.0) - hip_mid_y
        vertical_angle = abs(math.degrees(math.atan2(dx, -dy))) if abs(dy) > 1e-6 else 90.0
        threshold = self.thresholds.get("trunk_lean", 15.0)
        if vertical_angle > threshold:
            sev = (
                "critical" if vertical_angle > threshold * 2
                else "warning" if vertical_angle > threshold * 1.5
                else "info"
            )
            direction = "右倾" if dx > 0 else "左倾"
            return {
                "anomaly_type": "TRUNK_LEAN",
                "severity": sev,
                "message": f"躯干倾斜({direction}): 偏离垂直线 {vertical_angle:.1f}° > {threshold:.1f}°",
                "details": {
                    "angle_deg": round(vertical_angle, 1),
                    "threshold": threshold,
                    "direction": direction,
                },
                "affected_joints": ["shoulder_left", "shoulder_right", "hip_left", "hip_right"],
            }
        return None

    def _check_spine_curvature(
        self, kp: List[Optional[Dict[str, float]]],
    ) -> Optional[Dict[str, Any]]:
        """Spine curvature — checks lateral deviation of shoulder midpoint from
        the nose-hip_mid line (approximate spinal alignment)."""
        nose = kp[KP["nose"]]
        ls = kp[KP["left_shoulder"]]
        rs = kp[KP["right_shoulder"]]
        lh = kp[KP["left_hip"]]
        rh = kp[KP["right_hip"]]
        if not nose or not ls or not rs or not lh or not rh:
            return None

        shoulder_mid_x = (ls.get("x", 0.0) + rs.get("x", 0.0)) / 2
        shoulder_mid_y = (ls.get("y", 0.0) + rs.get("y", 0.0)) / 2
        hip_mid_x = (lh.get("x", 0.0) + rh.get("x", 0.0)) / 2
        hip_mid_y = (lh.get("y", 0.0) + rh.get("y", 0.0)) / 2
        nose_x = nose.get("x", 0.0)
        nose_y = nose.get("y", 0.0)

        # Compute perpendicular distance of shoulder_mid from nose→hip_mid line
        deviation = self._point_line_distance(
            (shoulder_mid_x, shoulder_mid_y),
            (nose_x, nose_y),
            (hip_mid_x, hip_mid_y),
        )
        # Normalize by body height (nose-to-hip distance)
        body_height = math.hypot(nose_x - hip_mid_x, nose_y - hip_mid_y)
        if body_height < 0.05:
            return None
        normalized_dev = deviation / body_height

        threshold = self.thresholds.get("spine_curvature", 0.04)
        if normalized_dev > threshold:
            sev = (
                "critical" if normalized_dev > threshold * 3
                else "warning" if normalized_dev > threshold * 2
                else "info"
            )
            return {
                "anomaly_type": "SPINE_CURVATURE",
                "severity": sev,
                "message": f"脊柱侧弯: 偏移 {normalized_dev:.3f} > {threshold:.3f}",
                "details": {
                    "deviation": round(normalized_dev, 4),
                    "threshold": threshold,
                },
                "affected_joints": [
                    "shoulder_left", "shoulder_right",
                    "hip_left", "hip_right",
                ],
            }
        return None

    def _check_hyperextension(
        self, kp: List[Optional[Dict[str, float]]],
    ) -> List[Dict[str, Any]]:
        anomalies: List[Dict[str, Any]] = []
        joints_to_check = [
            ("knee_right", KP["right_hip"], KP["right_knee"], KP["right_ankle"]),
            ("knee_left", KP["left_hip"], KP["left_knee"], KP["left_ankle"]),
            ("elbow_right", KP["right_shoulder"], KP["right_elbow"], KP["right_wrist"]),
            ("elbow_left", KP["left_shoulder"], KP["left_elbow"], KP["left_wrist"]),
        ]
        for name, p_idx, c_idx, d_idx in joints_to_check:
            if p_idx >= len(kp) or c_idx >= len(kp) or d_idx >= len(kp):
                continue
            a_pt = kp[p_idx]
            b_pt = kp[c_idx]
            c_pt = kp[d_idx]
            if not a_pt or not b_pt or not c_pt:
                continue
            angle = self._calc_angle_2d(
                (a_pt.get("x", 0.0), a_pt.get("y", 0.0)),
                (b_pt.get("x", 0.0), b_pt.get("y", 0.0)),
                (c_pt.get("x", 0.0), c_pt.get("y", 0.0)),
            )
            max_normal = 180.0
            threshold = self.thresholds.get("hyperextension", 10.0)
            if angle > max_normal + threshold:
                anomalies.append({
                    "anomaly_type": "JOINT_HYPEREXTENSION",
                    "severity": "warning",
                    "message": f"关节过伸: {name} 角度 {angle:.1f}° > {max_normal + threshold:.0f}°",
                    "details": {
                        "joint": name,
                        "angle": round(angle, 1),
                        "max_normal": max_normal,
                    },
                    "affected_joints": [name],
                })
        return anomalies

    # ------------------------------------------------------------------ #
    # Enhanced detection: Pelvic Tilt
    # ------------------------------------------------------------------ #

    def _check_pelvic_tilt(
        self, kp: List[Optional[Dict[str, float]]],
    ) -> Optional[Dict[str, Any]]:
        """Detect anterior/posterior pelvic tilt using hip-shoulder-knee geometry.

        In the sagittal plane, anterior tilt means the ASIS rotates forward and
        down, which manifests as increased hip flexion angle (more acute angle
        between trunk and thigh vectors).  Posterior tilt results in a more
        obtuse hip angle.

        Approach: compute the angle at the hip joint formed by
          shoulder_mid → hip_mid → knee_mid  (averaged left+right).
        Normal standing: approx 160–180°.  < 150° → anterior tilt.
        > 190° → posterior tilt.
        """
        ls = kp[KP["left_shoulder"]]
        rs = kp[KP["right_shoulder"]]
        lh = kp[KP["left_hip"]]
        rh = kp[KP["right_hip"]]
        lk = kp[KP["left_knee"]]
        rk = kp[KP["right_knee"]]
        if not all([ls, rs, lh, rh, lk, rk]):
            return None

        shoulder_mid = (
            (ls.get("x", 0.0) + rs.get("x", 0.0)) / 2,
            (ls.get("y", 0.0) + rs.get("y", 0.0)) / 2,
        )
        hip_mid = (
            (lh.get("x", 0.0) + rh.get("x", 0.0)) / 2,
            (lh.get("y", 0.0) + rh.get("y", 0.0)) / 2,
        )
        knee_mid = (
            (lk.get("x", 0.0) + rk.get("x", 0.0)) / 2,
            (lk.get("y", 0.0) + rk.get("y", 0.0)) / 2,
        )

        hip_angle = self._calc_angle_2d(shoulder_mid, hip_mid, knee_mid)

        # Normal hip angle range (frontal + sagittal projection)
        normal_low = self.thresholds.get("pelvic_tilt_angle_low", 150.0)
        normal_high = self.thresholds.get("pelvic_tilt_angle_high", 190.0)

        if hip_angle < normal_low:
            tilt_type = "anterior"
            severity_factor = (normal_low - hip_angle) / max(normal_low - 120.0, 1.0)
            sev = (
                "critical" if severity_factor > 0.6
                else "warning" if severity_factor > 0.3
                else "info"
            )
            return {
                "anomaly_type": "PELVIC_TILT",
                "severity": sev,
                "message": f"骨盆前倾: 髋角 {hip_angle:.1f}° < {normal_low:.0f}°",
                "details": {
                    "hip_angle_deg": round(hip_angle, 1),
                    "tilt_type": tilt_type,
                    "normal_range": f"{normal_low:.0f}-{normal_high:.0f}",
                },
                "affected_joints": ["hip_left", "hip_right"],
            }
        elif hip_angle > normal_high:
            tilt_type = "posterior"
            severity_factor = (hip_angle - normal_high) / max(210.0 - normal_high, 1.0)
            sev = (
                "critical" if severity_factor > 0.6
                else "warning" if severity_factor > 0.3
                else "info"
            )
            return {
                "anomaly_type": "PELVIC_TILT",
                "severity": sev,
                "message": f"骨盆后倾: 髋角 {hip_angle:.1f}° > {normal_high:.0f}°",
                "details": {
                    "hip_angle_deg": round(hip_angle, 1),
                    "tilt_type": tilt_type,
                    "normal_range": f"{normal_low:.0f}-{normal_high:.0f}",
                },
                "affected_joints": ["hip_left", "hip_right"],
            }
        return None

    # ------------------------------------------------------------------ #
    # Enhanced detection: Forward Head Posture
    # ------------------------------------------------------------------ #

    def _check_forward_head_posture(
        self, kp: List[Optional[Dict[str, float]]],
    ) -> Optional[Dict[str, Any]]:
        """Detect forward head posture.

        The head (nose) should be approximately vertically aligned above the
        shoulder midpoint.  Forward head posture pushes the nose anteriorly,
        which shows as a horizontal offset.

        We measure the horizontal distance from nose to shoulder midpoint,
        normalized by shoulder width to be scale-invariant.
        """
        nose = kp[KP["nose"]]
        ls = kp[KP["left_shoulder"]]
        rs = kp[KP["right_shoulder"]]
        if not nose or not ls or not rs:
            return None

        shoulder_mid_x = (ls.get("x", 0.0) + rs.get("x", 0.0)) / 2
        shoulder_width = abs(ls.get("x", 0.0) - rs.get("x", 0.0))
        if shoulder_width < 0.02:
            return None

        horizontal_offset = abs(nose.get("x", 0.0) - shoulder_mid_x)
        normalized_offset = horizontal_offset / shoulder_width

        threshold = self.thresholds.get("forward_head", 0.3)
        if normalized_offset > threshold:
            sev = (
                "critical" if normalized_offset > threshold * 2.0
                else "warning" if normalized_offset > threshold * 1.5
                else "info"
            )
            return {
                "anomaly_type": "FORWARD_HEAD_POSTURE",
                "severity": sev,
                "message": f"头部前倾: 偏移比 {normalized_offset:.3f} > {threshold:.3f}",
                "details": {
                    "normalized_offset": round(normalized_offset, 3),
                    "threshold": threshold,
                },
                "affected_joints": ["nose", "shoulder_left", "shoulder_right"],
            }
        return None

    # ------------------------------------------------------------------ #
    # Enhanced detection: Rounded Shoulder
    # ------------------------------------------------------------------ #

    def _check_rounded_shoulder(
        self, kp: List[Optional[Dict[str, float]]],
    ) -> Optional[Dict[str, Any]]:
        """Detect rounded (protracted) shoulders.

        In a neutral posture with arms at sides, the upper arms hang
        vertically — the elbow x-coordinate is close to the shoulder
        x-coordinate.  Rounded shoulders rotate the humerus forward, causing
        the elbow to move medially (closer to body midline in frontal view).

        We measure the medial displacement of the elbow relative to the
        shoulder, normalized by upper-arm length.
        """
        ls = kp[KP["left_shoulder"]]
        rs = kp[KP["right_shoulder"]]
        le = kp[KP["left_elbow"]]
        re = kp[KP["right_elbow"]]
        if not all([ls, rs, le, re]):
            return None

        # Body midline x
        mid_x = (ls.get("x", 0.0) + rs.get("x", 0.0)) / 2

        def _arm_medial_offset(s: Dict, e: Dict, is_left: bool) -> float:
            """Normalized medial offset: 0 = neutral, positive = rounded."""
            sx, sy = s.get("x", 0.0), s.get("y", 0.0)
            ex, ey = e.get("x", 0.0), e.get("y", 0.0)
            arm_len = math.hypot(ex - sx, ey - sy)
            if arm_len < 0.02:
                return 0.0
            # Expected lateral position given vertical-only arm hang
            expected_x = sx
            # Actual medial deviation (positive = more medial)
            if is_left:
                # left elbow should be left of midpoint; more right = more medial
                deviation = (ex - expected_x)
            else:
                # right elbow should be right of midpoint; more left = more medial
                deviation = (expected_x - ex)
            return max(0.0, deviation) / arm_len

        left_offset = _arm_medial_offset(ls, le, is_left=True)
        right_offset = _arm_medial_offset(rs, re, is_left=False)
        max_offset = max(left_offset, right_offset)

        threshold = self.thresholds.get("rounded_shoulder", 0.15)
        if max_offset > threshold:
            sev = (
                "critical" if max_offset > threshold * 2.5
                else "warning" if max_offset > threshold * 1.5
                else "info"
            )
            side = "双侧" if left_offset > threshold and right_offset > threshold else (
                "左肩" if left_offset > right_offset else "右肩"
            )
            return {
                "anomaly_type": "ROUNDED_SHOULDER",
                "severity": sev,
                "message": f"圆肩({side}): 偏移 {max_offset:.3f} > {threshold:.3f}",
                "details": {
                    "left_offset": round(left_offset, 3),
                    "right_offset": round(right_offset, 3),
                    "threshold": threshold,
                },
                "affected_joints": ["shoulder_left", "shoulder_right",
                                    "elbow_left", "elbow_right"],
            }
        return None

    # ------------------------------------------------------------------ #
    # Enhanced detection: Genu Valgum / Varum
    # ------------------------------------------------------------------ #

    def _check_genu_valgum_varum(
        self, kp: List[Optional[Dict[str, float]]],
    ) -> List[Dict[str, Any]]:
        """Detect knock-knee (genu valgum) or bow-leg (genu varum).

        Measures the perpendicular distance from the knee to the hip→ankle line.
        Positive deviation (knee medial) = valgum.
        Negative deviation (knee lateral) = varum.
        """
        anomalies: List[Dict[str, Any]] = []

        for side, hip_i, knee_i, ankle_i in [
            ("left", KP["left_hip"], KP["left_knee"], KP["left_ankle"]),
            ("right", KP["right_hip"], KP["right_knee"], KP["right_ankle"]),
        ]:
            if hip_i >= len(kp) or knee_i >= len(kp) or ankle_i >= len(kp):
                continue
            hip = kp[hip_i]
            knee = kp[knee_i]
            ankle = kp[ankle_i]
            if not all([hip, knee, ankle]):
                continue

            hx, hy = hip.get("x", 0.0), hip.get("y", 0.0)
            kx, ky = knee.get("x", 0.0), knee.get("y", 0.0)
            ax, ay = ankle.get("x", 0.0), ankle.get("y", 0.0)

            # Signed perpendicular distance from knee to hip→ankle line
            # Positive → knee is to the right of the line (medial for left leg,
            # lateral for right leg; we sign-adjust below)
            signed_dist = self._signed_point_line_distance(
                (kx, ky), (hx, hy), (ax, ay)
            )

            # Normalize by leg segment length
            leg_length = math.hypot(ax - hx, ay - hy)
            if leg_length < 0.03:
                continue
            normalized_dev = signed_dist / leg_length

            # For left leg: positive signed_dist → knee right of line = medial = valgus
            # For right leg: negative signed_dist → knee left of line = medial = valgus
            if side == "right":
                normalized_dev = -normalized_dev  # Now positive = valgus for both

            threshold_valgus = self.thresholds.get("genu_valgum_varum", 0.08)

            if abs(normalized_dev) > threshold_valgus:
                deformity = "膝外翻(X型腿)" if normalized_dev > 0 else "膝内翻(O型腿)"
                sev = (
                    "critical" if abs(normalized_dev) > threshold_valgus * 2.5
                    else "warning" if abs(normalized_dev) > threshold_valgus * 1.5
                    else "info"
                )
                anomalies.append({
                    "anomaly_type": "GENU_VALGUM_VARUM",
                    "severity": sev,
                    "message": f"{deformity}({side}侧): 偏差 {abs(normalized_dev):.3f} > {threshold_valgus:.3f}",
                    "details": {
                        "side": side,
                        "deformity": "valgus" if normalized_dev > 0 else "varus",
                        "normalized_deviation": round(normalized_dev, 4),
                        "threshold": threshold_valgus,
                    },
                    "affected_joints": [f"knee_{side}"],
                })

        return anomalies

    # ------------------------------------------------------------------ #
    # Enhanced detection: Foot Pronation / Supination
    # ------------------------------------------------------------------ #

    def _check_foot_pronation_supination(
        self, kp: List[Optional[Dict[str, float]]],
    ) -> Optional[Dict[str, Any]]:
        """Detect foot pronation or supination.

        Uses the ankle→heel vector and ankle→foot_index vector.
        In neutral stance these form approximately a 90° angle.
        Pronation (foot rolls inward) → angle > 90°.
        Supination (foot rolls outward) → angle < 90°.
        """
        findings: List[Dict[str, Any]] = []

        for side, ankle_i, heel_i, foot_i in [
            ("left", KP["left_ankle"], KP["left_heel"], KP["left_foot_index"]),
            ("right", KP["right_ankle"], KP["right_heel"], KP["right_foot_index"]),
        ]:
            if ankle_i >= len(kp) or heel_i >= len(kp) or foot_i >= len(kp):
                continue
            ankle = kp[ankle_i]
            heel = kp[heel_i]
            foot = kp[foot_i]
            if not all([ankle, heel, foot]):
                continue

            angle = self._calc_angle_2d(
                (heel.get("x", 0.0), heel.get("y", 0.0)),
                (ankle.get("x", 0.0), ankle.get("y", 0.0)),
                (foot.get("x", 0.0), foot.get("y", 0.0)),
            )

            neutral = 90.0
            threshold = self.thresholds.get("foot_pronation", 15.0)
            deviation = angle - neutral

            if abs(deviation) > threshold:
                condition = "足内翻(pronation)" if deviation > 0 else "足外翻(supination)"
                sev = (
                    "critical" if abs(deviation) > threshold * 2.5
                    else "warning" if abs(deviation) > threshold * 1.5
                    else "info"
                )
                findings.append({
                    "anomaly_type": "FOOT_PRONATION_SUPINATION",
                    "severity": sev,
                    "message": f"{condition}({side}侧): 偏差 {abs(deviation):.1f}° > {threshold:.0f}°",
                    "details": {
                        "side": side,
                        "ankle_foot_angle_deg": round(angle, 1),
                        "deviation_deg": round(deviation, 1),
                        "condition": "pronation" if deviation > 0 else "supination",
                        "threshold": threshold,
                    },
                    "affected_joints": [f"ankle_{side}"],
                })

        # Return the most severe finding
        if not findings:
            return None
        findings.sort(key=lambda f: SEVERITY_LEVELS.get(f["severity"], 0), reverse=True)
        return findings[0]

    # ------------------------------------------------------------------ #
    # Geometry helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _calc_angle_2d(
        a: Tuple[float, float],
        b: Tuple[float, float],
        c: Tuple[float, float],
    ) -> float:
        """Three-point 2D angle ∠ABC in degrees."""
        ba = (a[0] - b[0], a[1] - b[1])
        bc = (c[0] - b[0], c[1] - b[1])
        dot = ba[0] * bc[0] + ba[1] * bc[1]
        mag_ba = math.sqrt(ba[0] ** 2 + ba[1] ** 2)
        mag_bc = math.sqrt(bc[0] ** 2 + bc[1] ** 2)
        if mag_ba < 1e-6 or mag_bc < 1e-6:
            return 0.0
        cos_angle = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
        return math.degrees(math.acos(cos_angle))

    @staticmethod
    def _point_line_distance(
        pt: Tuple[float, float],
        line_a: Tuple[float, float],
        line_b: Tuple[float, float],
    ) -> float:
        """Perpendicular distance from pt to the infinite line through a,b."""
        dx = line_b[0] - line_a[0]
        dy = line_b[1] - line_a[1]
        den = math.hypot(dx, dy)
        if den < 1e-9:
            return math.hypot(pt[0] - line_a[0], pt[1] - line_a[1])
        return abs(dy * pt[0] - dx * pt[1] + line_b[0] * line_a[1] - line_b[1] * line_a[0]) / den

    @staticmethod
    def _signed_point_line_distance(
        pt: Tuple[float, float],
        line_a: Tuple[float, float],
        line_b: Tuple[float, float],
    ) -> float:
        """Signed perpendicular distance (positive = pt is to the right of a→b)."""
        dx = line_b[0] - line_a[0]
        dy = line_b[1] - line_a[1]
        return (dy * pt[0] - dx * pt[1] + line_b[0] * line_a[1] - line_b[1] * line_a[0])


# --------------------------------------------------------------------------- #
# FallDetector — multi-frame analysis (enhanced)
# --------------------------------------------------------------------------- #

class FallDetector:
    """Fall detection with pre-fall warning, direction classification,
    impact severity estimation, and post-fall posture assessment."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}
        self.head_velocity_threshold = cfg.get("head_velocity", 0.15)
        self.hip_velocity_threshold = cfg.get("hip_velocity", 0.10)
        self.body_angle_threshold = cfg.get("body_angle", 30.0)
        self.confirmation_frames = cfg.get("confirmation_frames", 5)
        self.history_frames = cfg.get("history_frames", 15)
        self.reset_frames = cfg.get("reset_frames", 10)

        # Pre-fall thresholds
        self.com_sway_threshold = cfg.get("com_sway_threshold", 0.04)     # lateral sway
        self.pre_fall_speed_ratio = cfg.get("pre_fall_speed_ratio", 0.6)  # fraction of fall velocity
        self.instability_frames = cfg.get("instability_frames", 10)

        # Per-patient state
        self._patient_states: Dict[str, Dict[str, Any]] = {}

    def _get_state(self, patient_id: str) -> Dict[str, Any]:
        if patient_id not in self._patient_states:
            self._patient_states[patient_id] = {
                "head_y_history": deque(maxlen=self.history_frames),
                "hip_y_history": deque(maxlen=self.history_frames),
                "head_xy_history": deque(maxlen=self.history_frames),
                "com_x_history": deque(maxlen=self.history_frames),
                "fall_confidence": 0,
                "instability_confidence": 0,
                "normal_frames_since_fall": 0,
                "normal_frames_since_instability": 0,
                "last_fall_alert_utc": None,
                "last_pre_fall_alert_utc": None,
                "post_fall_frames": 0,
                "post_fall_triggered": False,
            }
        return self._patient_states[patient_id]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def check_frame(
        self,
        patient_id: str,
        keypoints: List[Optional[Dict[str, float]]],
        now_utc: Optional[datetime] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Check one frame.  Returns (fall_alert, pre_fall_alert).

        A fall alert includes direction, impact severity, and post-fall
        posture assessment.  A pre-fall alert warns of instability before
        a fall event is confirmed.
        """
        fall_alert: Optional[Dict[str, Any]] = None
        pre_fall_alert: Optional[Dict[str, Any]] = None

        if len(keypoints) < 33:
            return fall_alert, pre_fall_alert

        nose = keypoints[KP["nose"]]
        lh = keypoints[KP["left_hip"]]
        rh = keypoints[KP["right_hip"]]
        ls = keypoints[KP["left_shoulder"]]
        rs = keypoints[KP["right_shoulder"]]

        if not all([nose, lh, rh, ls, rs]):
            return fall_alert, pre_fall_alert

        now_str = (now_utc or datetime.now(timezone.utc)).isoformat()
        head_y = nose.get("y", 0.0)
        head_x = nose.get("x", 0.0)
        hip_mid_y = (lh.get("y", 0.0) + rh.get("y", 0.0)) / 2
        hip_mid_x = (lh.get("x", 0.0) + rh.get("x", 0.0)) / 2

        pstate = self._get_state(patient_id)

        # Feed histories
        pstate["head_y_history"].append((now_str, head_y))
        pstate["hip_y_history"].append((now_str, hip_mid_y))
        pstate["head_xy_history"].append((now_str, head_x, head_y))
        pstate["com_x_history"].append((now_str, hip_mid_x))

        # --- Post-fall monitoring ---
        if pstate["post_fall_triggered"]:
            pstate["post_fall_frames"] += 1
            # After 30 frames (~1 s) post-fall, assess posture
            if pstate["post_fall_frames"] == 30:
                post_fall_assessment = self._assess_post_fall_posture(keypoints)
                pstate["post_fall_triggered"] = False
                pstate["post_fall_frames"] = 0
                # Attach to the most recent fall alert state (handled externally)
                # We return it as a standalone anomaly for this frame
                if post_fall_assessment:
                    post_fall_assessment["anomaly_type"] = "FALL_DETECTED"
                    post_fall_assessment["severity"] = post_fall_assessment.get("severity", "warning")
                    post_fall_assessment["message"] = (
                        f"跌倒后评估: {post_fall_assessment.get('posture', 'unknown')}, "
                        f"意识迹象={'有' if post_fall_assessment.get('movement_detected') else '无'}"
                    )
                    # This is a follow-up; don't replace the main alert, emit separately
                    pre_fall_alert = post_fall_assessment

        # --- Pre-fall / instability detection ---
        if len(pstate["com_x_history"]) >= 5:
            pre_fall_alert = self._check_instability(pstate, head_x=head_x, head_y=head_y,
                                                     hip_mid_x=hip_mid_x, hip_mid_y=hip_mid_y,
                                                     now_str=now_str)

        # --- Fall detection ---
        # Need at least 5 frames to compute velocity
        if len(pstate["head_y_history"]) < 5:
            return fall_alert, pre_fall_alert

        head_vy = self._compute_vertical_velocity(pstate["head_y_history"])
        hip_vy = self._compute_vertical_velocity(pstate["hip_y_history"])

        # Body angle from horizontal
        shoulder_mid_y = (ls.get("y", 0.0) + rs.get("y", 0.0)) / 2
        shoulder_mid_x = (ls.get("x", 0.0) + rs.get("x", 0.0)) / 2
        dx = hip_mid_x - shoulder_mid_x
        dy = hip_mid_y - shoulder_mid_y
        body_angle_from_horizontal = abs(math.degrees(math.atan2(dy, abs(dx) + 1e-6)))

        is_fall_condition = (
            head_vy > self.head_velocity_threshold
            and hip_vy > self.hip_velocity_threshold
            and body_angle_from_horizontal < self.body_angle_threshold
        )

        if is_fall_condition:
            pstate["fall_confidence"] += 1
            pstate["normal_frames_since_fall"] = 0
            pstate["instability_confidence"] = 0
        else:
            pstate["normal_frames_since_fall"] += 1
            if pstate["normal_frames_since_fall"] > self.reset_frames:
                pstate["fall_confidence"] = 0

        # Fall confirmed
        if pstate["fall_confidence"] >= self.confirmation_frames:
            direction = self._classify_fall_direction(pstate["head_xy_history"])
            impact_severity = self._estimate_impact_severity(
                pstate["head_y_history"], body_angle_from_horizontal
            )
            pstate["fall_confidence"] = 0
            pstate["normal_frames_since_fall"] = 0
            pstate["last_fall_alert_utc"] = now_str
            pstate["post_fall_triggered"] = True
            pstate["post_fall_frames"] = 0

            sev_str = "critical" if impact_severity > 0.7 else "warning"
            fall_alert = {
                "anomaly_type": "FALL_DETECTED",
                "severity": sev_str,
                "message": (
                    f"检测到跌倒事件! 方向={direction}, 冲击严重度={impact_severity:.2f}, "
                    f"头部速度={head_vy:.3f}, 身体角度={body_angle_from_horizontal:.1f}°"
                ),
                "details": {
                    "head_velocity": round(head_vy, 4),
                    "hip_velocity": round(hip_vy, 4),
                    "body_angle_deg": round(body_angle_from_horizontal, 1),
                    "fall_direction": direction,
                    "impact_severity": round(impact_severity, 2),
                },
                "affected_joints": ["head", "hip_left", "hip_right"],
            }

        return fall_alert, pre_fall_alert

    # ------------------------------------------------------------------ #
    # Pre-fall / Instability detection
    # ------------------------------------------------------------------ #

    def _check_instability(
        self,
        pstate: Dict[str, Any],
        head_x: float,
        head_y: float,
        hip_mid_x: float,
        hip_mid_y: float,
        now_str: str,
    ) -> Optional[Dict[str, Any]]:
        """Check for pre-fall instability: lateral COM sway, sudden acceleration."""
        # Lateral sway of COM (hip_mid x)
        com_x_vals = [x for _, x in list(pstate["com_x_history"])[-10:]]
        if len(com_x_vals) >= 5:
            sway_range = max(com_x_vals) - min(com_x_vals)
            sway_std = self._std_dev(com_x_vals)

            # Head vertical speed (sub-threshold for fall)
            head_vy = self._compute_vertical_velocity(pstate["head_y_history"])

            # Instability: large sway OR moderate downward speed
            is_swaying = sway_std > self.com_sway_threshold
            is_descending = (
                head_vy > self.head_velocity_threshold * self.pre_fall_speed_ratio
                and head_vy <= self.head_velocity_threshold
            )

            if is_swaying or is_descending:
                pstate["instability_confidence"] += 1
                pstate["normal_frames_since_instability"] = 0
            else:
                pstate["normal_frames_since_instability"] += 1
                if pstate["normal_frames_since_instability"] > self.reset_frames:
                    pstate["instability_confidence"] = 0

            if pstate["instability_confidence"] >= self.instability_frames:
                pstate["instability_confidence"] = 0
                pstate["normal_frames_since_instability"] = 0
                pstate["last_pre_fall_alert_utc"] = now_str
                return {
                    "anomaly_type": "PRE_FALL_WARNING",
                    "severity": "warning",
                    "message": (
                        f"跌倒前兆预警: 身体不稳 (摇摆幅度={sway_std:.4f}, "
                        f"头部下降速度={head_vy:.3f})"
                    ),
                    "details": {
                        "sway_std": round(sway_std, 4),
                        "head_velocity": round(head_vy, 4),
                        "instability_frames": pstate["instability_confidence"],
                    },
                    "affected_joints": ["head", "hip_left", "hip_right"],
                }

        return None

    # ------------------------------------------------------------------ #
    # Fall direction classification
    # ------------------------------------------------------------------ #

    def _classify_fall_direction(
        self, head_xy_history: deque,
    ) -> str:
        """Classify fall direction from head trajectory.

        Returns 'forward', 'backward', 'left', 'right', or 'unknown'.
        """
        if len(head_xy_history) < 5:
            return "unknown"

        recent = list(head_xy_history)[-5:]
        xs = [x for _, x, _ in recent]
        ys = [y for _, _, y in recent]

        if len(xs) < 2:
            return "unknown"

        # Compute net displacement vector
        dx = xs[-1] - xs[0]
        dy = ys[-1] - ys[0]  # positive = downward in image coords

        # Direction of fall: angle of velocity from vertical-down vector (0, 1)
        # atan2(dx, dy) gives the angle of the trajectory
        angle_deg = math.degrees(math.atan2(dx, dy + 1e-9))
        # Normalize to [-180, 180]
        # angle_deg = 0 → straight down (forward fall in frontal view)
        # angle_deg = 180 or -180 → straight up (backward away from camera)

        abs_angle = abs(angle_deg)
        if abs_angle < 45:
            return "forward"
        elif abs_angle > 135:
            return "backward"
        elif angle_deg > 0:
            return "right"
        else:
            return "left"

    # ------------------------------------------------------------------ #
    # Impact severity estimation
    # ------------------------------------------------------------------ #

    @staticmethod
    def _estimate_impact_severity(
        head_y_history: deque,
        body_angle_deg: float,
    ) -> float:
        """Estimate impact severity (0-1).

        Factors:
          - Peak downward velocity of head (higher = worse)
          - Body angle at impact (more horizontal = direct impact)
          - Whether head is among lowest points (head-first impact = worse)
        """
        if len(head_y_history) < 4:
            return 0.0

        recent_y = [y for _, y in list(head_y_history)[-5:]]
        if len(recent_y) < 2:
            return 0.0

        # Peak velocity proxy: max frame-to-frame y delta
        deltas = [recent_y[i + 1] - recent_y[i] for i in range(len(recent_y) - 1)]
        peak_velocity = max(deltas) if deltas else 0.0  # positive = downward

        # Velocity score (normalize: 0.15 → score 1.0)
        velocity_score = min(1.0, peak_velocity / 0.15)

        # Body angle score (closer to horizontal → more severe)
        # 0° = fully horizontal (worst), 90° = vertical (less severe)
        angle_score = max(0.0, 1.0 - body_angle_deg / 90.0)

        # Head position: is head very low? (y > 0.7 in normalized coords)
        head_y = recent_y[-1]
        head_low_score = min(1.0, max(0.0, (head_y - 0.5) / 0.4))

        # Composite: weighted average
        severity = 0.35 * velocity_score + 0.30 * angle_score + 0.35 * head_low_score
        return min(1.0, severity)

    # ------------------------------------------------------------------ #
    # Post-fall posture assessment
    # ------------------------------------------------------------------ #

    @staticmethod
    def _assess_post_fall_posture(
        keypoints: List[Optional[Dict[str, float]]],
    ) -> Optional[Dict[str, Any]]:
        """Assess posture after a fall: lying position, movement, consciousness.

        Returns a dict or None if insufficient data.
        """
        ls = keypoints[KP["left_shoulder"]] if KP["left_shoulder"] < len(keypoints) else None
        rs = keypoints[KP["right_shoulder"]] if KP["right_shoulder"] < len(keypoints) else None
        lh = keypoints[KP["left_hip"]] if KP["left_hip"] < len(keypoints) else None
        rh = keypoints[KP["right_hip"]] if KP["right_hip"] < len(keypoints) else None
        nose = keypoints[KP["nose"]] if KP["nose"] < len(keypoints) else None

        if not all([ls, rs, lh, rh, nose]):
            return None

        shoulder_mid_y = (ls.get("y", 0.0) + rs.get("y", 0.0)) / 2
        hip_mid_y = (lh.get("y", 0.0) + rh.get("y", 0.0)) / 2
        shoulder_mid_x = (ls.get("x", 0.0) + rs.get("x", 0.0)) / 2
        hip_mid_x = (lh.get("x", 0.0) + rh.get("x", 0.0)) / 2

        dx = hip_mid_x - shoulder_mid_x
        dy = hip_mid_y - shoulder_mid_y
        body_angle_horizontal = abs(math.degrees(math.atan2(dy, abs(dx) + 1e-6)))

        # Determine lying position
        if body_angle_horizontal < POST_FALL_HORIZONTAL_THRESHOLD:
            # Body is roughly horizontal — person is lying down
            if shoulder_mid_y < hip_mid_y:
                position = "仰卧(supine)"  # shoulders above hips
            elif shoulder_mid_y > hip_mid_y + 0.05:
                position = "俯卧(prone)"
            else:
                # Check shoulder-hip x relation for side-lying
                if abs(shoulder_mid_x - hip_mid_x) > 0.08:
                    position = f"侧卧(side-lying, {'右' if hip_mid_x > shoulder_mid_x else '左'}侧)"
                else:
                    position = "平躺(lying flat)"
        else:
            position = "半直立(semi-upright)"

        # Movement detection proxy: nose y position (if very low, head is down)
        nose_y = nose.get("y", 0.0)
        head_down = nose_y > 0.7

        # Severity: head-down + lying flat = more severe
        if head_down and body_angle_horizontal < POST_FALL_HORIZONTAL_THRESHOLD:
            post_fall_severity = "critical"
        elif body_angle_horizontal < POST_FALL_HORIZONTAL_THRESHOLD:
            post_fall_severity = "warning"
        else:
            post_fall_severity = "info"

        return {
            "severity": post_fall_severity,
            "posture": position,
            "body_angle_deg": round(body_angle_horizontal, 1),
            "head_down": head_down,
            "movement_detected": not head_down,  # proxy: head up = potential consciousness
        }

    # ------------------------------------------------------------------ #
    # Velocity computation
    # ------------------------------------------------------------------ #

    @staticmethod
    def _compute_vertical_velocity(history: deque) -> float:
        """Compute vertical velocity (dy/dt) from history deques.

        Returns absolute downward speed (y increases = downward).
        """
        if len(history) < 2:
            return 0.0
        recent = list(history)[-5:]
        y_values = [y for _, y in recent]
        if len(y_values) < 2:
            return 0.0
        n = len(y_values)
        x_mean = (n - 1) / 2
        y_mean = sum(y_values) / n
        num = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(y_values))
        den = sum((i - x_mean) ** 2 for i in range(n))
        if abs(den) < 1e-9:
            return 0.0
        slope_per_frame = num / den
        return abs(slope_per_frame) * 30.0  # normalize to 30 fps

    @staticmethod
    def _std_dev(values: List[float]) -> float:
        """Population standard deviation."""
        n = len(values)
        if n < 2:
            return 0.0
        mean = sum(values) / n
        variance = sum((v - mean) ** 2 for v in values) / n
        return math.sqrt(variance)


# --------------------------------------------------------------------------- #
# PostureMonitor — main integration class
# --------------------------------------------------------------------------- #

class PostureMonitor:
    """Main posture monitoring class.

    Integrates:
      - Single-frame anomaly detection (PostureAnomalyDetector)
      - Multi-frame fall detection with pre-fall, direction, severity (FallDetector)
      - Exoskeleton-specific monitoring (misalignment, loading asymmetry,
        compensatory movement)
      - Trend-based alerting (TrendTracker)
      - Composite severity scoring (0-100)
      - Alert cooldowns, persistence, Socket.IO emission
    """

    def __init__(
        self,
        memory_system: Optional[MemorySystem] = None,
    ) -> None:
        self.memory_system = memory_system

        # Load settings
        try:
            from config.settings import SETTINGS
            settings = SETTINGS
        except ImportError:
            settings = None

        # --- Thresholds for anomaly detector ---
        thresholds = {
            "shoulder_asymmetry": getattr(settings, "posture_shoulder_asymmetry_threshold", 0.05),
            "hip_asymmetry": getattr(settings, "posture_hip_asymmetry_threshold", 0.05),
            "trunk_lean": getattr(settings, "posture_trunk_lean_threshold", 15.0),
            "spine_curvature": getattr(settings, "posture_spine_curvature_threshold", 0.04),
            "hyperextension": getattr(settings, "posture_hyperextension_threshold", 10.0),
            # New thresholds
            "pelvic_tilt_angle_low": getattr(settings, "posture_pelvic_tilt_angle_low", 150.0),
            "pelvic_tilt_angle_high": getattr(settings, "posture_pelvic_tilt_angle_high", 190.0),
            "forward_head": getattr(settings, "posture_forward_head_threshold", 0.3),
            "rounded_shoulder": getattr(settings, "posture_rounded_shoulder_threshold", 0.15),
            "genu_valgum_varum": getattr(settings, "posture_genu_valgum_varum_threshold", 0.08),
            "foot_pronation": getattr(settings, "posture_foot_pronation_threshold", 15.0),
        }

        # --- Fall detector config ---
        fall_config = {
            "head_velocity": getattr(settings, "fall_head_velocity_threshold", 0.15),
            "hip_velocity": getattr(settings, "fall_hip_velocity_threshold", 0.10),
            "body_angle": getattr(settings, "fall_body_angle_threshold", 30.0),
            "confirmation_frames": getattr(settings, "fall_confirmation_frames", 5),
            "history_frames": getattr(settings, "fall_history_frames", 15),
            "com_sway_threshold": getattr(settings, "fall_com_sway_threshold", 0.04),
            "pre_fall_speed_ratio": getattr(settings, "fall_pre_fall_speed_ratio", 0.6),
            "instability_frames": getattr(settings, "fall_instability_frames", 10),
        }

        # --- Exoskeleton thresholds ---
        self.exo_asymmetry_threshold = getattr(settings, "exo_asymmetry_threshold", 15.0)  # deg
        self.exo_loading_asymmetry_threshold = getattr(settings, "exo_loading_asymmetry_threshold", 0.3)
        self.exo_compensation_corr_threshold = getattr(settings, "exo_compensation_corr_threshold", 0.6)

        # --- Trend config ---
        self.trend_short_window = getattr(settings, "posture_trend_short_window", 30)
        self.trend_long_window = getattr(settings, "posture_trend_long_window", 300)
        self.trend_short_slope = getattr(settings, "posture_trend_short_slope", 0.5)
        self.trend_long_slope = getattr(settings, "posture_trend_long_slope", 0.1)

        # --- Cooldowns ---
        self.alert_cooldown_seconds = getattr(settings, "posture_alert_cooldown", 15)
        self.fall_alert_cooldown_seconds = getattr(settings, "fall_alert_cooldown", 60)
        self.pre_fall_cooldown_seconds = getattr(settings, "pre_fall_alert_cooldown", 30)
        self.trend_cooldown_seconds = getattr(settings, "posture_trend_cooldown", 30)

        # --- Init subsystems ---
        self.anomaly_detector = PostureAnomalyDetector(thresholds=thresholds)
        self.fall_detector = FallDetector(config=fall_config)

        # Per-patient state: trend tracking, exoskeleton history
        self._patient_states: Dict[str, Dict[str, Any]] = {}
        self._alert_cooldowns: Dict[str, Dict[str, datetime]] = {}
        self._fall_cooldowns: Dict[str, Optional[datetime]] = {}
        self._pre_fall_cooldowns: Dict[str, Optional[datetime]] = {}
        self._trend_cooldowns: Dict[str, Optional[datetime]] = {}

        # Socket.IO emitter
        self._socketio_emit: Optional[Callable[..., None]] = None

        logger.info(
            "PostureMonitor 增强版初始化完成 "
            "(异常类型=%d, 姿态冷却=%ds, 跌倒冷却=%ds, 预警冷却=%ds)",
            len(ANOMALY_TYPES),
            self.alert_cooldown_seconds,
            self.fall_alert_cooldown_seconds,
            self.pre_fall_cooldown_seconds,
        )

    # ------------------------------------------------------------------ #
    # Socket.IO integration
    # ------------------------------------------------------------------ #

    def set_socketio_emitter(self, callback: Callable[..., None]) -> None:
        self._socketio_emit = callback
        logger.info("PostureMonitor Socket.IO 发射器已注册")

    def _emit(self, event: str, data: Dict[str, Any], room: Optional[str] = None) -> None:
        if self._socketio_emit:
            try:
                if room:
                    self._socketio_emit(event, data, room=room)
                else:
                    self._socketio_emit(event, data)
            except Exception as e:
                logger.warning("PostureMonitor Socket.IO 发射失败 (%s): %s", event, e)

    # ------------------------------------------------------------------ #
    # Per-patient state management
    # ------------------------------------------------------------------ #

    def _get_patient_state(self, patient_id: str) -> Dict[str, Any]:
        if patient_id not in self._patient_states:
            self._patient_states[patient_id] = {
                "trend_tracker": TrendTracker(
                    short_window=self.trend_short_window,
                    long_window=self.trend_long_window,
                    short_slope_threshold=self.trend_short_slope,
                    long_slope_threshold=self.trend_long_slope,
                ),
                "keypoint_history": deque(maxlen=30),
                # Exoskeleton: per-joint velocity history for loading asymmetry
                "joint_velocity": {
                    "left_knee": deque(maxlen=15),
                    "right_knee": deque(maxlen=15),
                    "left_hip": deque(maxlen=15),
                    "right_hip": deque(maxlen=15),
                    "left_ankle": deque(maxlen=15),
                    "right_ankle": deque(maxlen=15),
                },
                "trunk_lean_history": deque(maxlen=60),
                "leg_asymmetry_history": deque(maxlen=60),
                "last_composite_score": 0.0,
                "session_anomaly_count": 0,
                "session_max_severity": 0,
            }
        return self._patient_states[patient_id]

    # ------------------------------------------------------------------ #
    # Data ingestion — main pipeline
    # ------------------------------------------------------------------ #

    def ingest_keypoints(
        self,
        patient_id: str,
        keypoints: List[Optional[Dict[str, float]]],
        person_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Ingest one frame, run all monitoring, return triggered alerts."""
        if not patient_id or not keypoints:
            return []

        now_utc = datetime.now(timezone.utc)
        pstate = self._get_patient_state(patient_id)

        # Store keypoints for exoskeleton / trend analysis
        pstate["keypoint_history"].append(keypoints)

        all_alerts: List[Dict[str, Any]] = []

        # ---- 1. Single-frame anomaly detection ----
        anomalies = self.anomaly_detector.detect_all(keypoints)
        for anomaly in anomalies:
            alert = self._build_alert(patient_id, anomaly, person_id=person_id)
            all_alerts.append(alert)

        # ---- 2. Fall detection (multi-frame) ----
        fall_event, pre_fall_event = self.fall_detector.check_frame(
            patient_id, keypoints, now_utc=now_utc,
        )
        if fall_event:
            all_alerts.append(self._build_alert(patient_id, fall_event, person_id=person_id))
        if pre_fall_event:
            # Pre-fall follow-up after fall uses FALL_DETECTED type; normal pre-fall
            # uses PRE_FALL_WARNING type.  Handle both cases in cooldown.
            all_alerts.append(self._build_alert(patient_id, pre_fall_event, person_id=person_id))

        # ---- 3. Exoskeleton monitoring ----
        exo_alerts = self._check_exoskeleton(keypoints, pstate, patient_id)
        for exo in exo_alerts:
            all_alerts.append(self._build_alert(patient_id, exo, person_id=person_id))

        # ---- 4. Composite severity scoring ----
        composite_score = self._compute_composite_severity(all_alerts, pstate)
        pstate["last_composite_score"] = composite_score
        pstate["session_anomaly_count"] += len(all_alerts)
        for a in all_alerts:
            sev_val = SEVERITY_LEVELS.get(a.get("severity", "info"), 1)
            if sev_val > pstate["session_max_severity"]:
                pstate["session_max_severity"] = sev_val

        # ---- 5. Trend detection ----
        trend_result = pstate["trend_tracker"].feed(composite_score)
        if trend_result:
            all_alerts.append(self._build_alert(patient_id, trend_result, person_id=person_id))

        # ---- 6. Cooldown filtering + push ----
        triggered: List[Dict[str, Any]] = []
        cooldowns = self._alert_cooldowns.setdefault(patient_id, {})

        for alert in all_alerts:
            alert_type = alert["alert_type"]
            if alert_type == "FALL_DETECTED":
                last = self._fall_cooldowns.get(patient_id)
                if last and (now_utc - last).total_seconds() < self.fall_alert_cooldown_seconds:
                    continue
                self._fall_cooldowns[patient_id] = now_utc
            elif alert_type == "PRE_FALL_WARNING":
                last = self._pre_fall_cooldowns.get(patient_id)
                if last and (now_utc - last).total_seconds() < self.pre_fall_cooldown_seconds:
                    continue
                self._pre_fall_cooldowns[patient_id] = now_utc
            elif alert_type == "POSTURE_DETERIORATION_TREND":
                last = self._trend_cooldowns.get(patient_id)
                if last and (now_utc - last).total_seconds() < self.trend_cooldown_seconds:
                    continue
                self._trend_cooldowns[patient_id] = now_utc
            else:
                last_time = cooldowns.get(alert_type)
                if last_time and (now_utc - last_time).total_seconds() < self.alert_cooldown_seconds:
                    continue
                cooldowns[alert_type] = now_utc

            # Attach composite score
            alert["composite_score"] = round(composite_score, 1)
            triggered.append(alert)

        # ---- 7. Save and emit ----
        for alert in triggered:
            self._save_alert(patient_id, alert)
            alert_type = alert["alert_type"]
            if alert_type == "FALL_DETECTED":
                event_name = "fall_detected"
            elif alert_type == "PRE_FALL_WARNING":
                event_name = "pre_fall_warning"
            elif alert_type == "POSTURE_DETERIORATION_TREND":
                event_name = "posture_deterioration_alert"
            elif alert_type in ("EXOSKELETON_MISALIGNMENT", "JOINT_LOADING_ASYMMETRY",
                                "COMPENSATORY_MOVEMENT"):
                event_name = "exoskeleton_alert"
            else:
                event_name = "posture_anomaly_alert"
            self._emit(event_name, alert, room=patient_id)

        return triggered

    # ------------------------------------------------------------------ #
    # Alert building
    # ------------------------------------------------------------------ #

    def _build_alert(
        self,
        patient_id: str,
        anomaly: Dict[str, Any],
        person_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "alert_id": str(uuid.uuid4()),
            "patient_id": patient_id,
            "person_id": person_id,
            "alert_type": anomaly.get("anomaly_type", "UNKNOWN"),
            "severity": anomaly.get("severity", "info"),
            "message": anomaly.get("message", ""),
            "details": anomaly.get("details", {}),
            "affected_joints": anomaly.get("affected_joints", []),
            "acknowledged": False,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------ #
    # Composite severity scoring
    # ------------------------------------------------------------------ #

    def _compute_composite_severity(
        self,
        alerts: List[Dict[str, Any]],
        pstate: Dict[str, Any],
    ) -> float:
        """Compute a 0-100 composite severity score.

        Each anomaly contributes weight * severity_factor.  The sum is capped at 100.
        Trend deterioration adds a bonus.
        """
        score = 0.0
        seen_types: set = set()

        for alert in alerts:
            atype = alert.get("alert_type", alert.get("anomaly_type", "UNKNOWN"))
            severity = alert.get("severity", "info")

            # Prevent double-counting the same anomaly type
            if atype in seen_types:
                continue
            seen_types.add(atype)

            weight = ANOMALY_SEVERITY_WEIGHTS.get(atype, 10.0)
            factor = SEVERITY_FACTORS.get(severity, 0.4)
            contribution = weight * factor

            # FALL_DETECTED dominates — immediate max score
            if atype == "FALL_DETECTED":
                score = max(score, 90.0 + contribution * 0.1)
            else:
                score += contribution

        # Bonus for multi-anomaly concurrency
        if len(seen_types) >= 3:
            score += min(10.0, len(seen_types) * 3.0)
        if len(seen_types) >= 5:
            score += 5.0

        return min(100.0, round(score, 1))

    # ------------------------------------------------------------------ #
    # Exoskeleton monitoring
    # ------------------------------------------------------------------ #

    def _check_exoskeleton(
        self,
        keypoints: List[Optional[Dict[str, float]]],
        pstate: Dict[str, Any],
        patient_id: str,
    ) -> List[Dict[str, Any]]:
        """Run all exoskeleton-specific checks.

        Returns a list of exoskeleton-related anomaly dicts.
        """
        alerts: List[Dict[str, Any]] = []

        if len(keypoints) < 33:
            return alerts

        # 1. Joint alignment symmetry (misalignment detection)
        misalign = self._check_exo_misalignment(keypoints)
        if misalign:
            alerts.append(misalign)

        # 2. Joint loading asymmetry
        loading = self._check_joint_loading_asymmetry(keypoints, pstate)
        if loading:
            alerts.append(loading)

        # 3. Compensatory movement patterns
        comp = self._check_compensatory_movement(keypoints, pstate)
        if comp:
            alerts.append(comp)

        return alerts

    def _check_exo_misalignment(
        self,
        keypoints: List[Optional[Dict[str, float]]],
    ) -> Optional[Dict[str, Any]]:
        """Detect potential exoskeleton misalignment via joint angle asymmetry.

        Compares left-right joint angles at hip, knee, and ankle levels.
        Large asymmetry beyond normal anatomical variation suggests the
        exoskeleton may be misaligned on one side.
        """
        checks = [
            ("hip", KP["left_shoulder"], KP["left_hip"], KP["left_knee"],
             KP["right_shoulder"], KP["right_hip"], KP["right_knee"]),
            ("knee", KP["left_hip"], KP["left_knee"], KP["left_ankle"],
             KP["right_hip"], KP["right_knee"], KP["right_ankle"]),
        ]

        max_asymmetry = 0.0
        worst_joint = ""

        for name, la, lb, lc, ra, rb, rc in checks:
            if any(i >= len(keypoints) for i in (la, lb, lc, ra, rb, rc)):
                continue
            left_pts = [keypoints[la], keypoints[lb], keypoints[lc]]
            right_pts = [keypoints[ra], keypoints[rb], keypoints[rc]]
            if any(p is None for p in left_pts + right_pts):
                continue

            # Assert type for mypy
            left_pts_c: List[Dict[str, float]] = [p for p in left_pts if p is not None]  # type: ignore[assignment]
            right_pts_c: List[Dict[str, float]] = [p for p in right_pts if p is not None]  # type: ignore[assignment]
            if len(left_pts_c) < 3 or len(right_pts_c) < 3:
                continue

            left_angle = PostureAnomalyDetector._calc_angle_2d(
                (left_pts_c[0].get("x", 0.0), left_pts_c[0].get("y", 0.0)),
                (left_pts_c[1].get("x", 0.0), left_pts_c[1].get("y", 0.0)),
                (left_pts_c[2].get("x", 0.0), left_pts_c[2].get("y", 0.0)),
            )
            right_angle = PostureAnomalyDetector._calc_angle_2d(
                (right_pts_c[0].get("x", 0.0), right_pts_c[0].get("y", 0.0)),
                (right_pts_c[1].get("x", 0.0), right_pts_c[1].get("y", 0.0)),
                (right_pts_c[2].get("x", 0.0), right_pts_c[2].get("y", 0.0)),
            )

            asymmetry = abs(left_angle - right_angle)
            if asymmetry > max_asymmetry:
                max_asymmetry = asymmetry
                worst_joint = name

        if max_asymmetry > self.exo_asymmetry_threshold:
            sev = (
                "critical" if max_asymmetry > self.exo_asymmetry_threshold * 2
                else "warning"
            )
            return {
                "anomaly_type": "EXOSKELETON_MISALIGNMENT",
                "severity": sev,
                "message": (
                    f"外骨骼关节不对称({worst_joint}): "
                    f"左右角度差 {max_asymmetry:.1f}° > {self.exo_asymmetry_threshold:.0f}°"
                ),
                "details": {
                    "joint": worst_joint,
                    "asymmetry_deg": round(max_asymmetry, 1),
                    "threshold": self.exo_asymmetry_threshold,
                },
                "affected_joints": [f"{worst_joint}_left", f"{worst_joint}_right"],
            }
        return None

    def _check_joint_loading_asymmetry(
        self,
        keypoints: List[Optional[Dict[str, float]]],
        pstate: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Detect joint loading asymmetry.

        Tracks per-joint velocity over recent frames.  If left and right
        corresponding joints have persistently different velocities, that
        may indicate uneven loading due to exoskeleton malfunction.
        """
        # Update velocity history
        joint_pairs = [
            ("left_hip", KP["left_hip"]),
            ("right_hip", KP["right_hip"]),
            ("left_knee", KP["left_knee"]),
            ("right_knee", KP["right_knee"]),
            ("left_ankle", KP["left_ankle"]),
            ("right_ankle", KP["right_ankle"]),
        ]
        for jname, jidx in joint_pairs:
            if jidx < len(keypoints) and keypoints[jidx] is not None:
                kp = keypoints[jidx]
                # Use _xpath_ignore: type narrowing
                pstate["joint_velocity"][jname].append(
                    (kp.get("x", 0.0), kp.get("y", 0.0)) if kp else (0.0, 0.0)
                )

        # Compare left-right speeds
        pairs = [("hip", "left_hip", "right_hip"),
                 ("knee", "left_knee", "right_knee"),
                 ("ankle", "left_ankle", "right_ankle")]

        max_ratio = 0.0
        worst_pair = ""

        for name, left_key, right_key in pairs:
            l_hist = pstate["joint_velocity"].get(left_key, deque())
            r_hist = pstate["joint_velocity"].get(right_key, deque())
            if len(l_hist) < 5 or len(r_hist) < 5:
                continue

            l_speed = self._compute_joint_speed(l_hist)
            r_speed = self._compute_joint_speed(r_hist)

            if max(l_speed, r_speed) < 0.005:  # negligible movement
                continue

            # Ratio: how much faster one side is
            if min(l_speed, r_speed) < 1e-9:
                ratio = 1.0
            else:
                ratio = max(l_speed, r_speed) / min(l_speed, r_speed) - 1.0

            if ratio > max_ratio:
                max_ratio = ratio
                worst_pair = name

        if max_ratio > self.exo_loading_asymmetry_threshold:
            faster_side = "左侧" if max_ratio > 0 else "右侧"
            sev = "warning" if max_ratio < self.exo_loading_asymmetry_threshold * 2 else "critical"
            return {
                "anomaly_type": "JOINT_LOADING_ASYMMETRY",
                "severity": sev,
                "message": (
                    f"关节载荷不对称({worst_pair}): "
                    f"左右速度比 {max_ratio:.2f} > {self.exo_loading_asymmetry_threshold:.2f}"
                ),
                "details": {
                    "joint_pair": worst_pair,
                    "speed_ratio": round(max_ratio, 3),
                    "threshold": self.exo_loading_asymmetry_threshold,
                },
                "affected_joints": [f"{worst_pair}_left", f"{worst_pair}_right"],
            }
        return None

    def _check_compensatory_movement(
        self,
        keypoints: List[Optional[Dict[str, float]]],
        pstate: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Detect compensatory movement patterns.

        Tracks correlation between trunk lean and leg asymmetry over time.
        A strong positive correlation suggests the patient is leaning the
        trunk to compensate for a leg issue (potential exoskeleton malfunction).
        """
        # Compute trunk lean
        nose = keypoints[KP["nose"]] if KP["nose"] < len(keypoints) else None
        lh = keypoints[KP["left_hip"]] if KP["left_hip"] < len(keypoints) else None
        rh = keypoints[KP["right_hip"]] if KP["right_hip"] < len(keypoints) else None
        lk = keypoints[KP["left_knee"]] if KP["left_knee"] < len(keypoints) else None
        rk = keypoints[KP["right_knee"]] if KP["right_knee"] < len(keypoints) else None

        if not all([nose, lh, rh, lk, rk]):
            return None

        # Trunk lean angle from vertical
        hip_mid_x = (lh.get("x", 0.0) + rh.get("x", 0.0)) / 2  # type: ignore[union-attr]
        hip_mid_y = (lh.get("y", 0.0) + rh.get("y", 0.0)) / 2  # type: ignore[union-attr]
        dx_t = nose.get("x", 0.0) - hip_mid_x  # type: ignore[union-attr]
        dy_t = nose.get("y", 0.0) - hip_mid_y  # type: ignore[union-attr]
        trunk_lean = abs(math.degrees(math.atan2(dx_t, -dy_t))) if abs(dy_t) > 1e-6 else 90.0

        # Leg asymmetry: difference in knee angles
        la = keypoints[KP["left_ankle"]] if KP["left_ankle"] < len(keypoints) else None
        ra = keypoints[KP["right_ankle"]] if KP["right_ankle"] < len(keypoints) else None
        leg_asymmetry = 0.0
        if la and ra:
            l_angle = PostureAnomalyDetector._calc_angle_2d(
                (lh.get("x", 0.0), lh.get("y", 0.0)),  # type: ignore[union-attr]
                (lk.get("x", 0.0), lk.get("y", 0.0)),  # type: ignore[union-attr]
                (la.get("x", 0.0), la.get("y", 0.0)),
            )
            r_angle = PostureAnomalyDetector._calc_angle_2d(
                (rh.get("x", 0.0), rh.get("y", 0.0)),  # type: ignore[union-attr]
                (rk.get("x", 0.0), rk.get("y", 0.0)),  # type: ignore[union-attr]
                (ra.get("x", 0.0), ra.get("y", 0.0)),
            )
            leg_asymmetry = abs(l_angle - r_angle)

        # Feed histories
        pstate["trunk_lean_history"].append(trunk_lean)
        pstate["leg_asymmetry_history"].append(leg_asymmetry)

        # Compute Pearson correlation over recent window
        trunk_vals = list(pstate["trunk_lean_history"])
        leg_vals = list(pstate["leg_asymmetry_history"])
        if len(trunk_vals) < 15 or len(leg_vals) < 15:
            return None

        corr = self._pearson_correlation(trunk_vals, leg_vals)

        if corr is not None and corr > self.exo_compensation_corr_threshold:
            sev = "warning" if corr < 0.8 else "critical"
            return {
                "anomaly_type": "COMPENSATORY_MOVEMENT",
                "severity": sev,
                "message": (
                    f"代偿性运动模式: 躯干倾斜与腿部不对称"
                    f"相关系数 r={corr:.2f} > {self.exo_compensation_corr_threshold:.2f}"
                ),
                "details": {
                    "correlation": round(corr, 3),
                    "window_frames": len(trunk_vals),
                    "threshold": self.exo_compensation_corr_threshold,
                },
                "affected_joints": ["trunk", "knee_left", "knee_right"],
            }
        return None

    # ------------------------------------------------------------------ #
    # Exoskeleton helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _compute_joint_speed(history: deque) -> float:
        """Compute mean speed of a joint from recent position history."""
        if len(history) < 3:
            return 0.0
        recent = list(history)[-5:]
        total_dist = 0.0
        for i in range(1, len(recent)):
            dx = recent[i][0] - recent[i - 1][0]
            dy = recent[i][1] - recent[i - 1][1]
            total_dist += math.hypot(dx, dy)
        return total_dist / max(1, len(recent) - 1)

    @staticmethod
    def _pearson_correlation(x: List[float], y: List[float]) -> Optional[float]:
        """Compute Pearson correlation coefficient."""
        n = len(x)
        if n < 3 or len(y) != n:
            return None
        mx = sum(x) / n
        my = sum(y) / n
        num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
        den_x = math.sqrt(sum((xi - mx) ** 2 for xi in x))
        den_y = math.sqrt(sum((yi - my) ** 2 for yi in y))
        if den_x < 1e-9 or den_y < 1e-9:
            return None
        return num / (den_x * den_y)

    # ------------------------------------------------------------------ #
    # Data query
    # ------------------------------------------------------------------ #

    def get_posture_alerts(self, patient_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Get posture anomaly alert history."""
        if self.memory_system:
            return self.memory_system.get_posture_alerts(patient_id, limit=limit)
        return []

    def get_fall_events(self, patient_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Get fall event history."""
        if self.memory_system:
            return self.memory_system.get_fall_events(patient_id, limit=limit)
        return []

    def get_composite_score(self, patient_id: str) -> float:
        """Get the latest composite severity score for a patient."""
        pstate = self._get_patient_state(patient_id)
        return pstate.get("last_composite_score", 0.0)

    def get_session_stats(self, patient_id: str) -> Dict[str, Any]:
        """Get session statistics for a patient."""
        pstate = self._get_patient_state(patient_id)
        return {
            "session_anomaly_count": pstate.get("session_anomaly_count", 0),
            "session_max_severity": pstate.get("session_max_severity", 0),
            "last_composite_score": pstate.get("last_composite_score", 0.0),
        }

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def _save_alert(self, patient_id: str, alert: Dict[str, Any]) -> None:
        if self.memory_system:
            try:
                alert_type = alert.get("alert_type", "")
                if alert_type == "FALL_DETECTED":
                    self.memory_system.save_fall_event(patient_id, alert)
                elif alert_type in ("EXOSKELETON_MISALIGNMENT", "JOINT_LOADING_ASYMMETRY",
                                    "COMPENSATORY_MOVEMENT"):
                    self.memory_system.save_posture_alert(patient_id, alert)
                else:
                    self.memory_system.save_posture_alert(patient_id, alert)
            except Exception as e:
                logger.error("保存姿态告警失败: %s", e)

    # ------------------------------------------------------------------ #
    # Cleanup
    # ------------------------------------------------------------------ #

    def reset_patient(self, patient_id: str) -> None:
        """Reset all state for a patient (disconnect / new session)."""
        self._patient_states.pop(patient_id, None)
        self._alert_cooldowns.pop(patient_id, None)
        self._fall_cooldowns.pop(patient_id, None)
        self._pre_fall_cooldowns.pop(patient_id, None)
        self._trend_cooldowns.pop(patient_id, None)
        # Reset fall detector state too
        self.fall_detector._patient_states.pop(patient_id, None)
        logger.info("PostureMonitor: 患者 %s 状态已重置", patient_id)
