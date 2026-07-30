#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
姿态分析器 — 关节角度计算、ROM 提取、步态参数分析、基线对比

提供统一的关节角度计算（支持矢状面/冠状面/横断面 + 自动检测 + 置信度加权）、
增强的步态分析（相位检测、对称指数、质量评分）、全面的关节角度覆盖、
以及统计分析工具（趋势计算、进展预测）。
"""

from __future__ import annotations

import logging
import math
import statistics
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

try:
    from utils.memory_system import MemorySystem
except ImportError:
    MemorySystem = None  # type: ignore

logger = logging.getLogger("Hospital-MultiAgent-System")

# ============================================================================ #
# 正常关节参考值 — 扩展至所有平面
# ============================================================================ #
JOINT_NORMALS: Dict[str, Dict[str, float]] = {
    # 肩关节
    "shoulder": {
        "flexion": 180.0,
        "extension": 45.0,
        "abduction": 180.0,
        "adduction": 30.0,
        "internal_rotation": 70.0,
        "external_rotation": 90.0,
    },
    # 肘关节
    "elbow": {
        "flexion": 145.0,
        "extension": 0.0,
    },
    # 髋关节
    "hip": {
        "flexion": 120.0,
        "extension": 20.0,
        "abduction": 45.0,
        "adduction": 20.0,
        "internal_rotation": 40.0,
        "external_rotation": 45.0,
    },
    # 膝关节
    "knee": {
        "flexion": 135.0,
        "extension": 0.0,
    },
    # 踝关节
    "ankle": {
        "dorsiflexion": 20.0,
        "plantarflexion": 50.0,
        "inversion": 30.0,
        "eversion": 15.0,
    },
    # 躯干
    "trunk": {
        "flexion": 60.0,
        "extension": 25.0,
        "lateral_flexion": 35.0,
    },
    # 颈部
    "neck": {
        "flexion": 45.0,
        "extension": 45.0,
        "rotation": 70.0,
        "lateral_flexion": 40.0,
    },
}

# ============================================================================ #
# 正常步态参数参考值
# ============================================================================ #
GAIT_NORMALS: Dict[str, float] = {
    "step_length_cm": 60.0,
    "stride_length_cm": 120.0,
    "cadence_steps_per_min": 100.0,
    "stance_swing_ratio": 0.6,  # stance phase / gait cycle
    "walking_speed_m_s": 1.3,
    "step_time_s": 0.6,
    "stride_time_s": 1.2,
    "single_support_time_s": 0.4,
    "double_support_time_s": 0.2,
    "cadence_variability_cv": 3.0,  # coefficient of variation %
    "symmetry_index_ideal": 0.0,
}

# ============================================================================ #
# MediaPipe Pose 关键点索引 (扩展)
# ============================================================================ #
KP: Dict[str, int] = {
    "nose": 0,
    "left_eye_inner": 1,
    "left_eye": 2,
    "left_eye_outer": 3,
    "right_eye_inner": 4,
    "right_eye": 5,
    "right_eye_outer": 6,
    "left_ear": 7,
    "right_ear": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_thumb": 21,
    "right_thumb": 22,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

# 可用于角度计算的关节配置: (joint, side) -> (proximal_idx, center_idx, distal_idx, optional_ref_idx)
# ref_idx 用于旋转计算（例如用对侧髋作参考）
JOINT_TRIPLETS: Dict[str, Dict[str, Tuple[int, int, int, Optional[int]]]] = {
    "shoulder": {
        "right": (KP["right_elbow"], KP["right_shoulder"], KP["right_hip"], KP["left_shoulder"]),
        "left": (KP["left_elbow"], KP["left_shoulder"], KP["left_hip"], KP["right_shoulder"]),
    },
    "elbow": {
        "right": (KP["right_shoulder"], KP["right_elbow"], KP["right_wrist"], None),
        "left": (KP["left_shoulder"], KP["left_elbow"], KP["left_wrist"], None),
    },
    "hip": {
        "right": (KP["right_shoulder"], KP["right_hip"], KP["right_knee"], KP["left_hip"]),
        "left": (KP["left_shoulder"], KP["left_hip"], KP["left_knee"], KP["right_hip"]),
    },
    "knee": {
        "right": (KP["right_hip"], KP["right_knee"], KP["right_ankle"], None),
        "left": (KP["left_hip"], KP["left_knee"], KP["left_ankle"], None),
    },
    "ankle": {
        "right": (KP["right_knee"], KP["right_ankle"], KP["right_foot_index"], None),
        "left": (KP["left_knee"], KP["left_ankle"], KP["left_foot_index"], None),
    },
}


# ============================================================================ #
# PoseAnalyzer
# ============================================================================ #
class PoseAnalyzer:
    """姿态数据分析器 — 后端关节计算与康复评定数据处理。"""

    def __init__(self, memory_system: Optional[MemorySystem] = None) -> None:
        self.memory_system = memory_system
        # 存储每患者最近的关键点帧历史，用于平滑计算
        self._keypoints_history: Dict[str, Deque[List[Dict[str, float]]]] = {}
        self._max_history = 60  # 保留最近 60 帧
        self._timestamp_history: Dict[str, Deque[float]] = {}
        logger.info("PoseAnalyzer 初始化完成")

    # ================================================================== #
    # 统一关节角度计算 (替换原有分散的 2D/3D 函数)
    # ================================================================== #

    @staticmethod
    def calculate_joint_angle(
        a: Tuple[float, float, float],
        b: Tuple[float, float, float],
        c: Tuple[float, float, float],
        plane: str = "sagittal",
        confidence_a: float = 1.0,
        confidence_b: float = 1.0,
        confidence_c: float = 1.0,
    ) -> float:
        """
        使用三点法计算关节角度 — 统一支持矢状面、冠状面、横断面及自动检测。

        Args:
            a: 近端关键点 (x, y, z)
            b: 关节中心点 (x, y, z)
            c: 远端关键点 (x, y, z)
            plane:
                "sagittal"   — 矢状面 (y, z)，测量屈伸
                "coronal"    — 冠状面 (x, z)，测量内收外展
                "transverse" — 横断面 (x, y)，测量旋转
                "3d"         — 全三维角度
                "auto"       — 根据关键点空间分布自动选择主平面
            confidence_a/b/c: 各关键点的置信度 (0.0-1.0)，用于加权

        Returns:
            角度 (度), 0-180
        """
        # 自动检测平面
        actual_plane = PoseAnalyzer._resolve_plane(a, b, c, plane)

        # 提取对应平面的二维向量
        if actual_plane == "sagittal":
            ba = (a[1] - b[1], a[2] - b[2])
            bc = (c[1] - b[1], c[2] - b[2])
        elif actual_plane == "coronal":
            ba = (a[0] - b[0], a[2] - b[2])
            bc = (c[0] - b[0], c[2] - b[2])
        elif actual_plane == "transverse":
            ba = (a[0] - b[0], a[1] - b[1])
            bc = (c[0] - b[0], c[1] - b[1])
        else:  # 3d (默认)
            ba = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
            bc = (c[0] - b[0], c[1] - b[1], c[2] - b[2])

        # 计算点积与模长
        dot = ba[0] * bc[0] + ba[1] * bc[1]
        is_3d = len(ba) == 3 and len(bc) == 3
        if is_3d:
            dot += ba[2] * bc[2]
            mag_ba = math.sqrt(ba[0] ** 2 + ba[1] ** 2 + ba[2] ** 2)
            mag_bc = math.sqrt(bc[0] ** 2 + bc[1] ** 2 + bc[2] ** 2)
        else:
            mag_ba = math.sqrt(ba[0] ** 2 + ba[1] ** 2)
            mag_bc = math.sqrt(bc[0] ** 2 + bc[1] ** 2)

        if mag_ba < 1e-6 or mag_bc < 1e-6:
            return 0.0

        base_angle = math.degrees(math.acos(max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))))

        # 置信度加权 — 低置信度关键点使角度向中立位（0 或 180）收缩
        avg_confidence = (confidence_a + confidence_b + confidence_c) / 3.0
        if avg_confidence < 1.0:
            # 将角度向 180°（伸直）方向收缩，反映不确定性
            base_angle = base_angle * avg_confidence + 180.0 * (1.0 - avg_confidence)

        return round(base_angle, 1)

    @staticmethod
    def _resolve_plane(
        a: Tuple[float, float, float],
        b: Tuple[float, float, float],
        c: Tuple[float, float, float],
        plane: str,
    ) -> str:
        """解析实际使用的平面，当 plane='auto' 时自动检测主运动平面。"""
        if plane != "auto":
            return plane

        # 计算两个向量在各轴上的分量大小
        dx_a = abs(a[0] - b[0])
        dy_a = abs(a[1] - b[1])
        dz_a = abs(a[2] - b[2])
        dx_c = abs(c[0] - b[0])
        dy_c = abs(c[1] - b[1])
        dz_c = abs(c[2] - b[2])

        # 合并两个向量的分量幅值
        total_x = dx_a + dx_c
        total_y = dy_a + dy_c
        total_z = dz_a + dz_c

        # 横断面: x-y 平面分量占主导，z 分量小
        if total_z < 0.1 and max(total_x, total_y) > 0.05:
            if total_y > total_x * 1.5:
                return "sagittal"
            elif total_x > total_y * 1.5:
                return "coronal"
            else:
                return "transverse"

        # 检查是否有显著的垂直分量 (y) — 矢状面
        if total_y > 0.05 and total_y >= total_x * 0.5 and total_z > 0.01:
            return "sagittal"

        # 检查是否有显著的侧向分量 (x) — 冠状面
        if total_x > 0.05 and total_x >= total_y * 0.5 and total_z > 0.01:
            return "coronal"

        # 默认 3D
        return "3d"

    # ================================================================== #
    # 关键点置信度与过滤
    # ================================================================== #

    @staticmethod
    def filter_keypoints_by_confidence(
        keypoints: List[Dict[str, float]],
        min_confidence: float = 0.5,
    ) -> List[Optional[Dict[str, float]]]:
        """
        根据置信度/可见度过滤关键点。

        MediaPipe 的每个 landmark 都有 visibility 字段 (0.0-1.0)。
        低于阈值的标记为 None，便于后续处理跳过不可靠关键点。

        Args:
            keypoints: 原始关键点列表
            min_confidence: 最小置信度阈值 (0.0-1.0)

        Returns:
            过滤后的列表，低置信度位置为 None
        """
        filtered: List[Optional[Dict[str, float]]] = []
        for kp in keypoints:
            if kp is None:
                filtered.append(None)
                continue
            vis = kp.get("visibility", kp.get("confidence", kp.get("vis", 1.0)))
            if vis >= min_confidence:
                filtered.append(kp)
            else:
                filtered.append(None)
        return filtered

    @staticmethod
    def _get_kp_confidence(kp: Optional[Dict[str, float]]) -> float:
        """安全地提取关键点置信度，缺失时返回 0.0。"""
        if kp is None:
            return 0.0
        return float(kp.get("visibility", kp.get("confidence", kp.get("vis", 1.0))))

    # ================================================================== #
    # 关键点工具
    # ================================================================== #

    @staticmethod
    def get_keypoint_tuple(
        keypoints: List[Optional[Dict[str, float]]], idx: int
    ) -> Tuple[float, float, float]:
        """从关键点列表中取出指定索引的 (x, y, z)，缺失则为原点。"""
        if 0 <= idx < len(keypoints) and keypoints[idx]:
            kp = keypoints[idx]
            return (float(kp.get("x", 0.0)), float(kp.get("y", 0.0)), float(kp.get("z", 0.0)))
        return (0.0, 0.0, 0.0)

    @staticmethod
    def get_keypoint_confidence(
        keypoints: List[Optional[Dict[str, float]]], idx: int
    ) -> float:
        """安全提取关键点的置信度。"""
        if 0 <= idx < len(keypoints) and keypoints[idx]:
            return PoseAnalyzer._get_kp_confidence(keypoints[idx])
        return 0.0

    @staticmethod
    def _midpoint(
        kp1: Tuple[float, float, float],
        kp2: Tuple[float, float, float],
    ) -> Tuple[float, float, float]:
        """两点的中点。"""
        return ((kp1[0] + kp2[0]) / 2, (kp1[1] + kp2[1]) / 2, (kp1[2] + kp2[2]) / 2)

    def _get_joint_points(
        self,
        keypoints: List[Optional[Dict[str, float]]],
        joint: str,
        side: str,
    ) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Optional[Tuple[float, float, float]]]]:
        """
        根据关节名称和侧别获取近端/中心/远端/参考关键点的坐标元组。

        Returns:
            (proximal, center, distal, ref) 或 None
        """
        mapping = JOINT_TRIPLETS.get(joint, {}).get(side)
        if not mapping:
            return None
        p_idx, c_idx, d_idx, r_idx = mapping
        if any(i >= len(keypoints) for i in (p_idx, c_idx, d_idx)):
            return None
        a = self.get_keypoint_tuple(keypoints, p_idx)
        b = self.get_keypoint_tuple(keypoints, c_idx)
        c = self.get_keypoint_tuple(keypoints, d_idx)
        ref = self.get_keypoint_tuple(keypoints, r_idx) if r_idx is not None else None
        if a == (0, 0, 0) and b == (0, 0, 0) and c == (0, 0, 0):
            return None
        return (a, b, c, ref)

    # ================================================================== #
    # 全面的全关节角度计算
    # ================================================================== #

    def compute_all_joint_angles(
        self,
        keypoints: List[Optional[Dict[str, float]]],
        plane: str = "sagittal",
    ) -> Dict[str, Any]:
        """
        从一组完整关键点计算所有主要关节角度。

        覆盖:
        - 肩/肘/髋/膝/踝 屈伸 (矢状面)
        - 肩/髋 内收外展 (冠状面)
        - 肩/髋 内旋外旋 (横断面)
        - 踝 背屈/跖屈
        - 躯干 屈/伸及侧屈
        - 颈部 屈/伸及旋转

        Args:
            keypoints: MediaPipe 33 关键点列表
            plane: 主平面 (用于传统屈伸计算)

        Returns:
            角度字典，键名格式: "{joint}_{side}_{movement}"
        """
        result: Dict[str, Any] = {}
        if not keypoints or len(keypoints) < 33:
            return result

        # ---- 肩关节 ----
        for side, side_label in [("right", "right"), ("left", "left")]:
            sh_idx = KP[f"{side_label}_shoulder"]
            elb_idx = KP[f"{side_label}_elbow"]
            hip_idx = KP[f"{side_label}_hip"]
            opp_sh_idx = KP["left_shoulder" if side == "right" else "right_shoulder"]
            wrist_idx = KP[f"{side_label}_wrist"]

            # 屈伸 (矢状面)
            if all(i < len(keypoints) and keypoints[i] for i in (elb_idx, sh_idx, hip_idx)):
                a = self.get_keypoint_tuple(keypoints, elb_idx)
                b = self.get_keypoint_tuple(keypoints, sh_idx)
                c = self.get_keypoint_tuple(keypoints, hip_idx)
                result[f"shoulder_{side_label}_flexion"] = self.calculate_joint_angle(
                    a, b, c, "sagittal",
                    confidence_a=self.get_keypoint_confidence(keypoints, elb_idx),
                    confidence_b=self.get_keypoint_confidence(keypoints, sh_idx),
                    confidence_c=self.get_keypoint_confidence(keypoints, hip_idx),
                )

            # 内收/外展 (冠状面) — 肘相对于躯干侧向偏离
            if all(i < len(keypoints) and keypoints[i] for i in (elb_idx, sh_idx, opp_sh_idx)):
                a = self.get_keypoint_tuple(keypoints, elb_idx)
                b = self.get_keypoint_tuple(keypoints, sh_idx)
                c = self.get_keypoint_tuple(keypoints, opp_sh_idx)
                ab_angle = self.calculate_joint_angle(
                    a, b, c, "coronal",
                    confidence_a=self.get_keypoint_confidence(keypoints, elb_idx),
                    confidence_b=self.get_keypoint_confidence(keypoints, sh_idx),
                    confidence_c=self.get_keypoint_confidence(keypoints, opp_sh_idx),
                )
                result[f"shoulder_{side_label}_abduction"] = ab_angle
                # 补充内收 (朝向身体中线)
                result[f"shoulder_{side_label}_adduction"] = round(abs(180.0 - ab_angle), 1) if side == "right" else round(ab_angle, 1)

            # 内旋/外旋 (横断面) — 使用前臂(肘→腕)相对于矢状面的水平投影
            if all(i < len(keypoints) and keypoints[i] for i in (elb_idx, wrist_idx, hip_idx)):
                elb = self.get_keypoint_tuple(keypoints, elb_idx)
                wrist = self.get_keypoint_tuple(keypoints, wrist_idx)
                hip = self.get_keypoint_tuple(keypoints, hip_idx)
                # 前臂向量在横断面上的投影
                rot_angle = self.calculate_joint_angle(
                    wrist, elb, hip, "transverse",
                    confidence_a=self.get_keypoint_confidence(keypoints, wrist_idx),
                    confidence_b=self.get_keypoint_confidence(keypoints, elb_idx),
                    confidence_c=self.get_keypoint_confidence(keypoints, hip_idx),
                )
                result[f"shoulder_{side_label}_rotation"] = rot_angle

        # ---- 肘关节 ----
        for side, side_label in [("right", "right"), ("left", "left")]:
            sh_idx = KP[f"{side_label}_shoulder"]
            elb_idx = KP[f"{side_label}_elbow"]
            wrist_idx = KP[f"{side_label}_wrist"]
            if all(i < len(keypoints) and keypoints[i] for i in (sh_idx, elb_idx, wrist_idx)):
                a = self.get_keypoint_tuple(keypoints, sh_idx)
                b = self.get_keypoint_tuple(keypoints, elb_idx)
                c = self.get_keypoint_tuple(keypoints, wrist_idx)
                result[f"elbow_{side_label}_flexion"] = self.calculate_joint_angle(
                    a, b, c, "sagittal",
                    confidence_a=self.get_keypoint_confidence(keypoints, sh_idx),
                    confidence_b=self.get_keypoint_confidence(keypoints, elb_idx),
                    confidence_c=self.get_keypoint_confidence(keypoints, wrist_idx),
                )

        # ---- 髋关节 ----
        for side, side_label in [("right", "right"), ("left", "left")]:
            sh_idx = KP[f"{side_label}_shoulder"]
            hip_idx = KP[f"{side_label}_hip"]
            knee_idx = KP[f"{side_label}_knee"]
            opp_hip_idx = KP["left_hip" if side == "right" else "right_hip"]
            ankle_idx = KP[f"{side_label}_ankle"]

            # 屈伸 (矢状面)
            if all(i < len(keypoints) and keypoints[i] for i in (sh_idx, hip_idx, knee_idx)):
                a = self.get_keypoint_tuple(keypoints, sh_idx)
                b = self.get_keypoint_tuple(keypoints, hip_idx)
                c = self.get_keypoint_tuple(keypoints, knee_idx)
                result[f"hip_{side_label}_flexion"] = self.calculate_joint_angle(
                    a, b, c, "sagittal",
                    confidence_a=self.get_keypoint_confidence(keypoints, sh_idx),
                    confidence_b=self.get_keypoint_confidence(keypoints, hip_idx),
                    confidence_c=self.get_keypoint_confidence(keypoints, knee_idx),
                )

            # 内收/外展 (冠状面)
            if all(i < len(keypoints) and keypoints[i] for i in (knee_idx, hip_idx, opp_hip_idx)):
                a = self.get_keypoint_tuple(keypoints, knee_idx)
                b = self.get_keypoint_tuple(keypoints, hip_idx)
                c = self.get_keypoint_tuple(keypoints, opp_hip_idx)
                ab_angle = self.calculate_joint_angle(
                    a, b, c, "coronal",
                    confidence_a=self.get_keypoint_confidence(keypoints, knee_idx),
                    confidence_b=self.get_keypoint_confidence(keypoints, hip_idx),
                    confidence_c=self.get_keypoint_confidence(keypoints, opp_hip_idx),
                )
                result[f"hip_{side_label}_abduction"] = ab_angle
                result[f"hip_{side_label}_adduction"] = round(abs(180.0 - ab_angle), 1) if side == "right" else round(ab_angle, 1)

            # 内旋/外旋 (横断面)
            if all(i < len(keypoints) and keypoints[i] for i in (knee_idx, ankle_idx, hip_idx)):
                knee = self.get_keypoint_tuple(keypoints, knee_idx)
                ankle = self.get_keypoint_tuple(keypoints, ankle_idx)
                hip = self.get_keypoint_tuple(keypoints, hip_idx)
                rot_angle = self.calculate_joint_angle(
                    ankle, knee, hip, "transverse",
                    confidence_a=self.get_keypoint_confidence(keypoints, ankle_idx),
                    confidence_b=self.get_keypoint_confidence(keypoints, knee_idx),
                    confidence_c=self.get_keypoint_confidence(keypoints, hip_idx),
                )
                result[f"hip_{side_label}_rotation"] = rot_angle

        # ---- 膝关节 ----
        for side, side_label in [("right", "right"), ("left", "left")]:
            hip_idx = KP[f"{side_label}_hip"]
            knee_idx = KP[f"{side_label}_knee"]
            ankle_idx = KP[f"{side_label}_ankle"]
            if all(i < len(keypoints) and keypoints[i] for i in (hip_idx, knee_idx, ankle_idx)):
                a = self.get_keypoint_tuple(keypoints, hip_idx)
                b = self.get_keypoint_tuple(keypoints, knee_idx)
                c = self.get_keypoint_tuple(keypoints, ankle_idx)
                result[f"knee_{side_label}_flexion"] = self.calculate_joint_angle(
                    a, b, c, "sagittal",
                    confidence_a=self.get_keypoint_confidence(keypoints, hip_idx),
                    confidence_b=self.get_keypoint_confidence(keypoints, knee_idx),
                    confidence_c=self.get_keypoint_confidence(keypoints, ankle_idx),
                )

        # ---- 踝关节 背屈/跖屈 ----
        for side, side_label in [("right", "right"), ("left", "left")]:
            knee_idx = KP[f"{side_label}_knee"]
            ankle_idx = KP[f"{side_label}_ankle"]
            foot_idx = KP[f"{side_label}_foot_index"]
            if all(i < len(keypoints) and keypoints[i] for i in (knee_idx, ankle_idx, foot_idx)):
                a = self.get_keypoint_tuple(keypoints, knee_idx)
                b = self.get_keypoint_tuple(keypoints, ankle_idx)
                c = self.get_keypoint_tuple(keypoints, foot_idx)
                ankle_angle = self.calculate_joint_angle(
                    a, b, c, "sagittal",
                    confidence_a=self.get_keypoint_confidence(keypoints, knee_idx),
                    confidence_b=self.get_keypoint_confidence(keypoints, ankle_idx),
                    confidence_c=self.get_keypoint_confidence(keypoints, foot_idx),
                )
                # 中立位踝关节 ≈ 90°; <90° 为跖屈, >90° 为背屈
                result[f"ankle_{side_label}_angle"] = ankle_angle
                if ankle_angle >= 90:
                    result[f"ankle_{side_label}_dorsiflexion"] = round(ankle_angle - 90, 1)
                    result[f"ankle_{side_label}_plantarflexion"] = 0.0
                else:
                    result[f"ankle_{side_label}_dorsiflexion"] = 0.0
                    result[f"ankle_{side_label}_plantarflexion"] = round(90 - ankle_angle, 1)

        # ---- 躯干 屈/伸 与 侧屈 ----
        lsh = self.get_keypoint_tuple(keypoints, KP["left_shoulder"])
        rsh = self.get_keypoint_tuple(keypoints, KP["right_shoulder"])
        lhip = self.get_keypoint_tuple(keypoints, KP["left_hip"])
        rhip = self.get_keypoint_tuple(keypoints, KP["right_hip"])

        sh_mid = self._midpoint(lsh, rsh)
        hip_mid = self._midpoint(lhip, rhip)

        # 竖直线参考 (x = sh_mid[0], y 向上)
        vertical_ref = (sh_mid[0], sh_mid[1] + 1.0, sh_mid[2])

        # 躯干屈伸 — 矢状面: 躯干向量 (hip_mid → sh_mid) 相对于竖直参考
        trunk_flexion = self.calculate_joint_angle(
            hip_mid, sh_mid, vertical_ref, "sagittal",
            confidence_a=0.8, confidence_b=0.9, confidence_c=1.0,
        )
        result["trunk_flexion"] = trunk_flexion

        # 躯干侧屈 — 冠状面: 左右肩连线相对于水平
        # 水平线上一点 (保持 z 相同)
        horizontal_ref = (rsh[0], lsh[1], lsh[2])
        if abs(rsh[0] - lsh[0]) > 1e-6:
            lateral_flexion = self.calculate_joint_angle(
                lsh, sh_mid, horizontal_ref, "coronal",
                confidence_a=0.9, confidence_b=0.9, confidence_c=0.9,
            )
            result["trunk_lateral_flexion"] = lateral_flexion

        # ---- 颈部 屈/伸 与 旋转 ----
        nose = self.get_keypoint_tuple(keypoints, KP["nose"])
        l_ear = self.get_keypoint_tuple(keypoints, KP["left_ear"])
        r_ear = self.get_keypoint_tuple(keypoints, KP["right_ear"])
        ear_mid = self._midpoint(l_ear, r_ear) if l_ear != (0, 0, 0) or r_ear != (0, 0, 0) else None

        if nose != (0, 0, 0) and sh_mid != (0, 0, 0):
            # 颈部屈伸 — 矢状面
            neck_flexion = self.calculate_joint_angle(
                nose, sh_mid, hip_mid, "sagittal",
                confidence_a=self.get_keypoint_confidence(keypoints, KP["nose"]),
                confidence_b=0.85,
                confidence_c=0.8,
            )
            result["neck_flexion"] = neck_flexion

            # 颈部旋转 — 横断面: 鼻子相对于肩中线的水平投影
            nose_h = (nose[0], nose[1], 0.0)
            sh_mid_h = (sh_mid[0], sh_mid[1], 0.0)
            lsh_h = (lsh[0], lsh[1], 0.0)
            rsh_h = (rsh[0], rsh[1], 0.0)
            # 肩中点 (横断面投影)
            sh_mid_2d = ((lsh_h[0] + rsh_h[0]) / 2, (lsh_h[1] + rsh_h[1]) / 2, 0.0)
            # 前方参考点
            forward_ref = (sh_mid_2d[0], sh_mid_2d[1] - 0.5, 0.0)
            neck_rot = self.calculate_joint_angle(
                forward_ref, sh_mid_2d, nose_h, "transverse",
                confidence_a=1.0, confidence_b=0.85,
                confidence_c=self.get_keypoint_confidence(keypoints, KP["nose"]),
            )
            result["neck_rotation"] = neck_rot

        return result

    # ================================================================== #
    # 平滑测量 API
    # ================================================================== #

    def compute_smoothed_angle(
        self,
        keypoints_history: List[List[Optional[Dict[str, float]]]],
        joint: str,
        side: str,
        plane: str = "sagittal",
        window: int = 5,
    ) -> Optional[float]:
        """
        使用滑动窗口对多帧角度进行平滑 (移动平均)。

        Args:
            keypoints_history: 连续帧的关键点列表 (最近的在末尾)
            joint: 关节名称 ("shoulder", "elbow", "hip", "knee", "ankle")
            side: 侧别 ("left", "right")
            plane: 平面 ("sagittal", "coronal", "transverse")
            window: 平滑窗口大小 (帧数)

        Returns:
            平滑后的角度 (最近 window 帧的均值)，或 None
        """
        if not keypoints_history:
            return None

        angles: List[float] = []
        for frame in keypoints_history:
            angle = self._compute_single_joint_angle(frame, joint, side, plane)
            if angle is not None:
                angles.append(angle)

        if not angles:
            return None

        # 取最近 window 帧的移动平均
        recent = angles[-window:] if len(angles) >= window else angles
        return round(statistics.mean(recent), 1)

    def _compute_single_joint_angle(
        self,
        keypoints: List[Optional[Dict[str, float]]],
        joint: str,
        side: str,
        plane: str = "sagittal",
    ) -> Optional[float]:
        """计算单帧单个关节的角度。"""
        pts = self._get_joint_points(keypoints, joint, side)
        if pts is None:
            return None
        a, b, c, _ref = pts
        if a == (0, 0, 0) or b == (0, 0, 0) or c == (0, 0, 0):
            return None
        return self.calculate_joint_angle(a, b, c, plane)

    def store_keypoints_frame(
        self, patient_id: str, keypoints: List[Optional[Dict[str, float]]]
    ) -> None:
        """存储一帧关键点数据到患者历史中 (用于后续平滑计算)。"""
        if patient_id not in self._keypoints_history:
            self._keypoints_history[patient_id] = deque(maxlen=self._max_history)
        self._keypoints_history[patient_id].append(keypoints)  # type: ignore[arg-type]

    def get_smoothed_angle_for_patient(
        self,
        patient_id: str,
        joint: str,
        side: str,
        plane: str = "sagittal",
        window: int = 5,
    ) -> Optional[float]:
        """从已存储的当前患者历史帧中计算平滑角度。"""
        if patient_id not in self._keypoints_history:
            return None
        history = list(self._keypoints_history[patient_id])
        return self.compute_smoothed_angle(history, joint, side, plane, window)

    # ================================================================== #
    # ROM 测量
    # ================================================================== #

    @staticmethod
    def measure_rom(angles: List[float]) -> Dict[str, float]:
        """从角度序列计算活动范围 (ROM)。"""
        if not angles:
            return {"min": 0.0, "max": 0.0, "rom": 0.0, "count": 0}
        return {
            "min": round(min(angles), 1),
            "max": round(max(angles), 1),
            "rom": round(max(angles) - min(angles), 1),
            "count": len(angles),
        }

    # ================================================================== #
    # FPS 估计
    # ================================================================== #

    @staticmethod
    def estimate_fps_from_timestamps(timestamps: List[float]) -> float:
        """
        根据时间戳序列估计帧率。

        Args:
            timestamps: 递增的 Unix 时间戳 (秒)

        Returns:
            估计的帧率 (fps)，无法估计时返回 30.0
        """
        if len(timestamps) < 2:
            return 30.0
        # 计算相邻时间差
        deltas: List[float] = []
        for i in range(1, len(timestamps)):
            dt = timestamps[i] - timestamps[i - 1]
            if dt > 0.0001:  # 过滤零或负值
                deltas.append(dt)
        if not deltas:
            return 30.0
        # 使用中位数去除异常抖动
        median_dt = statistics.median(deltas)
        if median_dt <= 0:
            return 30.0
        fps = 1.0 / median_dt
        # 合理范围 clamp
        return round(max(1.0, min(120.0, fps)), 1)

    # ================================================================== #
    # 增强步态分析
    # ================================================================== #

    def extract_gait_parameters(
        self,
        pose_sequence: List[List[Optional[Dict[str, float]]]],
        timestamps: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """
        从连续姿态帧序列中提取增强步态参数。

        包括: 步态相位检测、步长/步时/跨步长/跨步时、支撑相/摆动相估算、
        步频变异度、对称指数、步行速度估计、步态质量综合评分。

        Args:
            pose_sequence: 多帧关键点列表，每帧 33 个关键点
            timestamps: 每帧的时间戳 (秒)，用于精确时间计算

        Returns:
            步态参数字典
        """
        if len(pose_sequence) < 10:
            return {"error": "帧数不足，需要至少 10 帧"}

        # 帧率估计
        if timestamps and len(timestamps) >= 2:
            estimated_fps = self.estimate_fps_from_timestamps(timestamps)
        else:
            estimated_fps = 30.0

        frame_count = len(pose_sequence)
        total_time = frame_count / estimated_fps

        # ---- 提取踝关节位置与速度 ----
        right_ankle_xy: List[Tuple[float, float]] = []
        left_ankle_xy: List[Tuple[float, float]] = []
        right_ankle_x: List[float] = []
        left_ankle_x: List[float] = []
        right_ankle_y: List[float] = []
        left_ankle_y: List[float] = []
        right_heel_y: List[float] = []
        left_heel_y: List[float] = []
        hip_x: List[float] = []
        hip_y: List[float] = []

        for frame in pose_sequence:
            r_ankle = self.get_keypoint_tuple(frame, KP["right_ankle"])
            l_ankle = self.get_keypoint_tuple(frame, KP["left_ankle"])
            r_heel = self.get_keypoint_tuple(frame, KP["right_heel"])
            l_heel = self.get_keypoint_tuple(frame, KP["left_heel"])
            l_hip = self.get_keypoint_tuple(frame, KP["left_hip"])
            r_hip = self.get_keypoint_tuple(frame, KP["right_hip"])

            right_ankle_xy.append((r_ankle[0], r_ankle[1]))
            left_ankle_xy.append((l_ankle[0], l_ankle[1]))
            right_ankle_x.append(r_ankle[0])
            left_ankle_x.append(l_ankle[0])
            right_ankle_y.append(r_ankle[1])
            left_ankle_y.append(l_ankle[1])
            right_heel_y.append(r_heel[1])
            left_heel_y.append(l_heel[1])
            hip_x.append((l_hip[0] + r_hip[0]) / 2)
            hip_y.append((l_hip[1] + r_hip[1]) / 2)

        # ---- 步态相位检测 (基于足部垂直速度) ----
        # stance: 脚接近地面 (y 速度 ≈ 0)
        # swing: 脚抬起移动 (y 速度 < 0, 向上运动)
        right_phases = self._detect_gait_phases(right_heel_y, right_ankle_y, estimated_fps)
        left_phases = self._detect_gait_phases(left_heel_y, left_ankle_y, estimated_fps)

        # ---- 步长估算 (基于踝关节 x 位置) ----
        def _detect_steps(ankle_x: List[float]) -> List[int]:
            """检测步态帧索引 (踝 x 位置局部极值处)。"""
            steps: List[int] = []
            if len(ankle_x) < 3:
                return steps
            for i in range(1, len(ankle_x) - 1):
                # 局部极大/极小值 — 步伐转折点
                if (ankle_x[i] >= ankle_x[i - 1] and ankle_x[i] >= ankle_x[i + 1]) or \
                   (ankle_x[i] <= ankle_x[i - 1] and ankle_x[i] <= ankle_x[i + 1]):
                    if not steps or (i - steps[-1]) > 3:  # 最小间距
                        steps.append(i)
            return steps

        r_steps = _detect_steps(right_ankle_x)
        l_steps = _detect_steps(left_ankle_x)

        # 步长 (cm, 归一化坐标换算)
        step_lengths: List[float] = []
        for i in range(1, len(r_steps)):
            dx = abs(right_ankle_x[r_steps[i]] - right_ankle_x[r_steps[i - 1]])
            if dx > 0.001:
                step_lengths.append(dx * 100.0)
        for i in range(1, len(l_steps)):
            dx = abs(left_ankle_x[l_steps[i]] - left_ankle_x[l_steps[i - 1]])
            if dx > 0.001:
                step_lengths.append(dx * 100.0)

        avg_step_length = round(statistics.mean(step_lengths), 2) if step_lengths else 0.0
        step_length_symmetry = self._compute_gait_symmetry(
            right_ankle_x, left_ankle_x, r_steps, l_steps
        )

        # ---- 步时与跨步时 ----
        step_times: List[float] = []
        stride_times: List[float] = []
        if r_steps and len(r_steps) >= 2:
            for i in range(1, len(r_steps)):
                frame_diff = r_steps[i] - r_steps[i - 1]
                step_times.append(frame_diff / estimated_fps)
            for i in range(2, len(r_steps)):
                frame_diff = r_steps[i] - r_steps[i - 2]
                stride_times.append(frame_diff / estimated_fps)
        if l_steps and len(l_steps) >= 2:
            for i in range(1, len(l_steps)):
                frame_diff = l_steps[i] - l_steps[i - 1]
                step_times.append(frame_diff / estimated_fps)

        avg_step_time = round(statistics.mean(step_times), 3) if step_times else 0.0
        avg_stride_time = round(statistics.mean(stride_times), 3) if stride_times else 0.0

        # 步幅长度
        stride_length_cm = round(avg_step_length * 2, 2) if avg_step_length > 0 else 0.0

        # ---- 步频 (cadence) ----
        total_steps = len(r_steps) + len(l_steps)
        cadence = round(total_steps / total_time * 60, 1) if total_time > 0 else 0.0

        # 步频变异度 CV
        cadence_variability = 0.0
        if step_times and len(step_times) >= 2:
            mean_st = statistics.mean(step_times)
            if mean_st > 0:
                std_st = statistics.stdev(step_times) if len(step_times) >= 2 else 0.0
                cadence_variability = round(std_st / mean_st * 100, 1)

        # ---- 支撑相/摆动相比率 ----
        right_stance_ratio = right_phases.get("stance_ratio", 0.6)
        left_stance_ratio = left_phases.get("stance_ratio", 0.6)
        avg_stance_ratio = round((right_stance_ratio + left_stance_ratio) / 2, 3)

        single_support_time = round(avg_step_time * (1 - avg_stance_ratio), 3)
        swing_time = round(avg_step_time * (1 - avg_stance_ratio), 3)
        stance_time = round(avg_step_time * avg_stance_ratio, 3)

        # 双支撑时间估算 (两脚同时在地面的时间)
        right_stance = right_phases.get("stance_frame_indices", [])
        left_stance = left_phases.get("stance_frame_indices", [])
        double_support_frames = len(set(right_stance) & set(left_stance))
        double_support_time = round(double_support_frames / estimated_fps, 3) if estimated_fps > 0 else 0.0

        # ---- 步行速度估计 (髋部水平位移 / 时间) ----
        walking_speed = 0.0
        if hip_x and len(hip_x) >= 2:
            hip_displacement = abs(hip_x[-1] - hip_x[0])
            walking_speed = round(hip_displacement * 100.0 / total_time / 100.0, 2) if total_time > 0 else 0.0

        # ---- 对称指数 ----
        stance_time_symmetry = round(
            (right_stance_ratio - left_stance_ratio) / max(right_stance_ratio + left_stance_ratio, 1e-6) * 100, 1
        )
        step_time_symmetry = self._compute_step_time_symmetry(r_steps, l_steps, estimated_fps)

        # ---- 步态质量综合评分 (0-100) ----
        gait_quality_score = self._compute_gait_quality_score(
            avg_step_length=avg_step_length,
            cadence=cadence,
            walking_speed=walking_speed,
            stance_ratio=avg_stance_ratio,
            cadence_variability=cadence_variability,
            step_length_symmetry=step_length_symmetry,
            stance_time_symmetry=stance_time_symmetry,
        )

        return {
            "avg_step_length_cm": avg_step_length,
            "stride_length_cm": stride_length_cm,
            "step_length_symmetry_index": step_length_symmetry,
            "avg_step_time_s": avg_step_time,
            "avg_stride_time_s": avg_stride_time,
            "estimated_cadence_steps_per_min": cadence,
            "cadence_variability_cv_pct": cadence_variability,
            "stance_swing_ratio": avg_stance_ratio,
            "single_support_time_s": single_support_time,
            "swing_time_s": swing_time,
            "stance_time_s": stance_time,
            "double_support_time_s": double_support_time,
            "stance_time_symmetry_index": stance_time_symmetry,
            "step_time_symmetry_index": step_time_symmetry,
            "walking_speed_m_s": walking_speed,
            "gait_quality_score": gait_quality_score,
            "frame_count": frame_count,
            "estimated_fps": estimated_fps,
            "normal_reference": GAIT_NORMALS,
        }

    def _detect_gait_phases(
        self,
        heel_y: List[float],
        ankle_y: List[float],
        fps: float,
    ) -> Dict[str, Any]:
        """
        基于足跟垂直速度检测步态相位。

        Returns:
            dict with 'stance_ratio', 'stance_frame_indices', 'phase_labels'
        """
        if len(heel_y) < 3:
            return {"stance_ratio": 0.6, "stance_frame_indices": [], "phase_labels": []}

        stance_frames: List[int] = []
        phase_labels: List[str] = []

        # 计算帧间速度 (向上为负, 向下为正)
        for i in range(1, len(heel_y)):
            # 使用踝关节 y 速度做主要判断
            if i < len(ankle_y):
                vel_y = (ankle_y[i] - ankle_y[i - 1]) * fps
            else:
                vel_y = (heel_y[i] - heel_y[i - 1]) * fps

            # 速度阈值: < 阈值 → 支撑相 (脚在地面附近), > 阈值 → 摆动相
            # 归一化坐标下，0.02-0.05/s 为合理阈值
            if abs(vel_y) < 0.03:
                stance_frames.append(i)
                phase_labels.append("stance")
            else:
                phase_labels.append("swing")

        stance_ratio = len(stance_frames) / max(len(heel_y) - 1, 1) if len(heel_y) > 1 else 0.0

        return {
            "stance_ratio": round(stance_ratio, 3),
            "stance_frame_indices": stance_frames,
            "phase_labels": phase_labels,
        }

    @staticmethod
    def _compute_gait_symmetry(
        right_x: List[float],
        left_x: List[float],
        r_steps: List[int],
        l_steps: List[int],
    ) -> float:
        """计算步长对称指数。"""
        r_lengths = []
        l_lengths = []
        for i in range(1, len(r_steps)):
            dx = abs(right_x[r_steps[i]] - right_x[r_steps[i - 1]])
            if dx > 0.001:
                r_lengths.append(dx)
        for i in range(1, len(l_steps)):
            dx = abs(left_x[l_steps[i]] - left_x[l_steps[i - 1]])
            if dx > 0.001:
                l_lengths.append(dx)
        if r_lengths and l_lengths:
            avg_r = statistics.mean(r_lengths)
            avg_l = statistics.mean(l_lengths)
            return PoseAnalyzer.calculate_symmetry_index(avg_r, avg_l)
        return 0.0

    @staticmethod
    def _compute_step_time_symmetry(
        r_steps: List[int],
        l_steps: List[int],
        fps: float,
    ) -> float:
        """计算步时对称指数。"""
        r_times = []
        l_times = []
        for i in range(1, len(r_steps)):
            r_times.append((r_steps[i] - r_steps[i - 1]) / fps)
        for i in range(1, len(l_steps)):
            l_times.append((l_steps[i] - l_steps[i - 1]) / fps)
        if r_times and l_times:
            return PoseAnalyzer.calculate_symmetry_index(
                statistics.mean(r_times), statistics.mean(l_times)
            )
        return 0.0

    def _compute_gait_quality_score(
        self,
        avg_step_length: float,
        cadence: float,
        walking_speed: float,
        stance_ratio: float,
        cadence_variability: float,
        step_length_symmetry: float,
        stance_time_symmetry: float,
    ) -> float:
        """
        综合步态质量评分 (0-100)。

        评分维度:
        - 步长 (与正常值 60cm 比较)
        - 步频 (与正常值 100 steps/min 比较)
        - 步行速度 (与正常值 1.3 m/s 比较)
        - 支撑相比率 (与正常值 0.6 比较)
        - 步频变异度 (越低越好)
        - 对称性 (0 为理想)
        """
        scores: List[float] = []

        # 步长评分 (25分)
        if avg_step_length > 0:
            sl_score = min(25.0, (avg_step_length / GAIT_NORMALS["step_length_cm"]) * 25.0)
        else:
            sl_score = 0.0
        scores.append(sl_score)

        # 步频评分 (15分)
        if cadence > 0:
            ideal_cadence = GAIT_NORMALS["cadence_steps_per_min"]
            cd_score = 15.0 - min(15.0, abs(cadence - ideal_cadence) / ideal_cadence * 30.0)
        else:
            cd_score = 0.0
        scores.append(max(0.0, cd_score))

        # 步行速度评分 (20分)
        if walking_speed > 0:
            ideal_speed = GAIT_NORMALS["walking_speed_m_s"]
            ws_score = min(20.0, (walking_speed / ideal_speed) * 20.0)
        else:
            ws_score = 0.0
        scores.append(ws_score)

        # 支撑相比率评分 (15分)
        ideal_sr = GAIT_NORMALS["stance_swing_ratio"]
        sr_score = 15.0 - min(15.0, abs(stance_ratio - ideal_sr) / ideal_sr * 30.0)
        scores.append(max(0.0, sr_score))

        # 步频变异度评分 (10分)
        ideal_cv = GAIT_NORMALS.get("cadence_variability_cv", 3.0)
        cv_score = 10.0 - min(10.0, cadence_variability / ideal_cv * 10.0)
        scores.append(max(0.0, cv_score))

        # 对称性评分 (15分) — 综合步长和支撑时对称性
        abs_sl_sym = abs(step_length_symmetry)
        abs_st_sym = abs(stance_time_symmetry)
        avg_sym = (abs_sl_sym + abs_st_sym) / 2
        sym_score = 15.0 - min(15.0, avg_sym / 10.0 * 15.0)
        scores.append(max(0.0, sym_score))

        return round(sum(scores), 1)

    # ================================================================== #
    # 对称指数
    # ================================================================== #

    @staticmethod
    def calculate_symmetry_index(left_value: float, right_value: float) -> float:
        """计算双侧对称指数 SI = (L-R)/(L+R) * 100。0 = 完美对称。"""
        denom = left_value + right_value
        if abs(denom) < 1e-6:
            return 0.0
        return round((left_value - right_value) / denom * 100, 1)

    # ================================================================== #
    # 统计方法
    # ================================================================== #

    @staticmethod
    def compute_trend(measurements: List[float]) -> Dict[str, Any]:
        """
        对测量序列进行线性回归趋势分析。

        Args:
            measurements: 按时间顺序排列的测量值

        Returns:
            trend_info: slope (每单位时间的变率),
                        r_squared (拟合优度 R²),
                        p_value_estimate (近似 p 值),
                        direction ("improving" / "declining" / "stable"),
                        regression_line: 回归线 y 值列表
        """
        n = len(measurements)
        if n < 2:
            return {
                "slope": 0.0,
                "r_squared": 0.0,
                "p_value_estimate": 1.0,
                "direction": "stable",
                "regression_line": measurements,
                "confidence": "insufficient_data",
            }

        x_vals = list(range(n))
        y_vals = list(measurements)

        # 线性回归: y = slope * x + intercept
        mean_x = statistics.mean(x_vals)
        mean_y = statistics.mean(y_vals)

        numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_vals, y_vals))
        denominator = sum((x - mean_x) ** 2 for x in x_vals)

        if abs(denominator) < 1e-10:
            slope = 0.0
            intercept = mean_y
        else:
            slope = numerator / denominator
            intercept = mean_y - slope * mean_x

        # R²
        ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(x_vals, y_vals))
        ss_tot = sum((y - mean_y) ** 2 for y in y_vals)

        if abs(ss_tot) < 1e-10:
            r_squared = 1.0
        else:
            r_squared = 1.0 - (ss_res / ss_tot)
        r_squared = max(0.0, min(1.0, r_squared))

        # 近似 p 值 (基于 t 统计量的简化估计)
        if n > 2 and abs(denominator) > 1e-10:
            # 标准误差
            se = math.sqrt(ss_res / (n - 2) / denominator) if ss_res > 0 else 0.0
            if se > 0:
                t_stat = slope / se
                # 简化 p 值估计 (基于正态近似，df=n-2)
                # 使用 t 分布的渐近近似
                abs_t = abs(t_stat)
                # 正态近似 p 值
                p_value = 2.0 * (1.0 - _normal_cdf_approx(abs_t))
            else:
                p_value = 1.0
        else:
            p_value = 1.0

        # 方向
        threshold = 0.01 * abs(mean_y) if abs(mean_y) > 1e-6 else 0.1
        if abs(slope) < max(threshold, 0.001):
            direction = "stable"
        elif slope > 0:
            direction = "improving"
        else:
            direction = "declining"

        # 回归线
        regression_line = [slope * x + intercept for x in x_vals]

        return {
            "slope": round(slope, 4),
            "intercept": round(intercept, 4),
            "r_squared": round(r_squared, 4),
            "p_value_estimate": round(p_value, 4),
            "direction": direction,
            "regression_line": [round(v, 2) for v in regression_line],
            "sample_size": n,
            "mean": round(mean_y, 2),
            "significance": "significant" if p_value < 0.05 else "not_significant",
        }

    @staticmethod
    def predict_progress(
        measurements: List[float],
        days_ahead: int = 30,
    ) -> Dict[str, Any]:
        """
        基于历史测量值的简单线性外推预测康复进展。

        Args:
            measurements: 按时间顺序排列的测量值 (假设等间隔采集)
            days_ahead: 预测未来天数

        Returns:
            预测结果: predicted_value, confidence_interval, trend_direction
        """
        n = len(measurements)
        if n < 2:
            return {
                "predicted_value": measurements[-1] if measurements else 0.0,
                "confidence_interval": [0.0, 0.0],
                "trend_direction": "insufficient_data",
                "days_ahead": days_ahead,
                "method": "linear_regression",
            }

        trend = PoseAnalyzer.compute_trend(measurements)
        slope = trend["slope"]
        intercept = trend["intercept"]
        r_squared = trend["r_squared"]

        # 预测: 当前最后一个点为 n-1，预测点为 n-1 + days_ahead
        # 假设每天 1 个数据点; 若按其他频率需调整
        future_x = n - 1 + days_ahead
        predicted = slope * future_x + intercept

        # 置信区间 (简化: 基于残差标准差)
        residuals = [measurements[i] - (slope * i + intercept) for i in range(n)]
        if n > 2:
            residual_std = math.sqrt(sum(r * r for r in residuals) / (n - 2)) if n > 2 else 0.0
        else:
            residual_std = 0.0

        # 95% 置信区间 (±1.96 * SE)
        margin = 1.96 * residual_std * math.sqrt(1 + 1 / n) if residual_std > 0 else 0.0
        ci_lower = round(predicted - margin, 2)
        ci_upper = round(predicted + margin, 2)

        # 根据趋势和 R² 确定置信度
        if r_squared > 0.7 and n >= 5:
            confidence_level = "high"
        elif r_squared > 0.4 or n >= 3:
            confidence_level = "moderate"
        else:
            confidence_level = "low"

        return {
            "predicted_value": round(predicted, 2),
            "confidence_interval": [ci_lower, ci_upper],
            "trend_direction": trend["direction"],
            "r_squared": r_squared,
            "confidence_level": confidence_level,
            "days_ahead": days_ahead,
            "method": "linear_regression",
        }

    # ================================================================== #
    # 参考值
    # ================================================================== #

    @staticmethod
    def get_normal_range(joint_name: str) -> Dict[str, float]:
        """获取指定关节的正常活动范围参考值。"""
        # 删除 _left/_right 后缀及运动类型后缀
        base = joint_name.replace("_right", "").replace("_left", "")
        # 移除运动类型 (如 _flexion, _abduction 等)
        for suffix in ["_flexion", "_extension", "_abduction", "_adduction",
                       "_rotation", "_dorsiflexion", "_plantarflexion",
                       "_lateral_flexion", "_angle"]:
            base = base.replace(suffix, "")
        return JOINT_NORMALS.get(base, {})

    # ================================================================== #
    # 存储接口
    # ================================================================== #

    def save_measurement(self, patient_id: str, measurement: Dict[str, Any]) -> None:
        """保存一次关节测量到 MemorySystem。"""
        if self.memory_system:
            measurement.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
            self.memory_system.save_rehab_measurement(patient_id, measurement)
        else:
            logger.warning("MemorySystem 不可用，测量未保存")

    def get_measurement_history(
        self, patient_id: str, joint_name: Optional[str] = None, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """获取患者的测量历史。"""
        if self.memory_system:
            return self.memory_system.get_rehab_measurements(
                patient_id, joint_name=joint_name, limit=limit
            )
        return []

    def save_baseline(self, patient_id: str, baseline: Dict[str, Any]) -> None:
        """保存患者康复基线。"""
        baseline.setdefault("created_utc", datetime.now(timezone.utc).isoformat())
        if self.memory_system:
            self.memory_system.save_rehab_baseline(patient_id, baseline)
        else:
            logger.warning("MemorySystem 不可用，基线未保存")

    def get_baseline(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """获取患者康复基线数据。"""
        if self.memory_system:
            return self.memory_system.get_rehab_baseline(patient_id)
        return None

    def compare_to_baseline(self, patient_id: str, joint_name: str) -> Dict[str, Any]:
        """将最近一次测量与基线对比。"""
        baseline = self.get_baseline(patient_id)
        latest_measurements = self.get_measurement_history(
            patient_id, joint_name=joint_name, limit=1
        )
        latest = latest_measurements[0] if latest_measurements else None

        result: Dict[str, Any] = {
            "patient_id": patient_id,
            "joint_name": joint_name,
            "has_baseline": baseline is not None,
            "has_latest": latest is not None,
        }

        if baseline and latest:
            baseline_angle = baseline.get("measurements", {}).get(joint_name)
            latest_angle = latest.get("angle")
            if baseline_angle is not None and latest_angle is not None:
                diff = round(latest_angle - baseline_angle, 1)
                result["baseline_angle"] = baseline_angle
                result["latest_angle"] = latest_angle
                result["difference"] = diff
                result["improvement"] = diff > 0  # 假设角度增大=改善
                result["deviation_percent"] = (
                    round(abs(diff) / baseline_angle * 100, 1) if baseline_angle > 0 else 0.0
                )

        return result

    def save_progress_report(self, patient_id: str, report: Dict[str, Any]) -> None:
        """保存一份康复进展评定报告。"""
        if self.memory_system:
            report.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
            self.memory_system.save_rehab_progress_report(patient_id, report)


# ============================================================================ #
# 辅助函数: 正态累积分布近似 (避免引入 scipy 依赖)
# ============================================================================ #
def _normal_cdf_approx(x: float) -> float:
    """
    标准正态累积分布函数的近似 (Abramowitz & Stegun 7.1.26, 误差 < 1.5e-7)。
    用于 p 值估计，避免引入 scipy.stats 依赖。
    """
    if x < 0:
        return 1.0 - _normal_cdf_approx(-x)
    # 常数
    b0 = 0.2316419
    b1 = 0.319381530
    b2 = -0.356563782
    b3 = 1.781477937
    b4 = -1.821255978
    b5 = 1.330274429
    t = 1.0 / (1.0 + b0 * x)
    # 标准正态 PDF
    pdf = (1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * x * x)
    poly = b1 * t + b2 * t ** 2 + b3 * t ** 3 + b4 * t ** 4 + b5 * t ** 5
    return 1.0 - pdf * poly
