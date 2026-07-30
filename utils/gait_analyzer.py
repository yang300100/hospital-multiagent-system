#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
高级步态分析器 — 全面的步态周期分析、时空参数计算、对称性评估、变异度分析

功能覆盖:
- 完整步态周期分析 (支撑相/摆动相/双支撑相)
- 步态事件检测 (足跟着地、足尖离地)
- 时空参数计算 (步长、跨步长、步宽、步频、各相时间)
- 综合对称指数计算 (步长、支撑时间、摆动时间、蹬地力代理)
- 变异度指标 (步长 CV、步时 CV、相位协调指数 PCI)
- 步态模式分类 (正常、减痛、Trendelenburg、足下垂、跨阈、蹒跚、臀大肌步态等)
- 步态质量综合评分 (Gait Profile Score, 0-100)
- 腿长归一化
- 标准化临床步态报告导出
"""

from __future__ import annotations

import logging
import math
import statistics
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("Hospital-MultiAgent-System")

# ============================================================================ #
# 正常步态参数参考值 (临床标准)
# ============================================================================ #
GAIT_NORMATIVE: Dict[str, Any] = {
    # 空间参数
    "step_length_cm": 60.0,          # 步长 (同侧足跟到对侧足跟)
    "stride_length_cm": 120.0,       # 跨步长 (同侧足跟到同侧足跟)
    "step_width_cm": 8.0,            # 步宽 (双足横向间距)
    "foot_clearance_cm": 1.5,        # 足部最小离地高度
    # 时间参数
    "step_time_s": 0.55,             # 步时
    "stride_time_s": 1.10,           # 跨步时
    "cadence_steps_per_min": 108.0,  # 步频
    # 相位参数
    "stance_phase_pct": 60.0,        # 支撑相占比
    "swing_phase_pct": 40.0,         # 摆动相占比
    "double_support_pct": 10.0,      # 双支撑相占比 (每侧)
    "single_limb_support_pct": 40.0, # 单侧支撑相占比
    # 速度
    "walking_speed_m_s": 1.35,       # 步行速度
    # 变异度 (CV%)
    "step_length_cv_pct": 3.0,
    "step_time_cv_pct": 3.0,
    "stride_length_cv_pct": 2.5,
    "stride_time_cv_pct": 2.5,
    "phase_coordination_index": 2.0,
    # 对称指数 (理想值 0)
    "symmetry_index_ideal": 0.0,
    "step_length_symmetry_max": 5.0,       # |SI| < 5% 正常
    "stance_time_symmetry_max": 5.0,
    "swing_time_symmetry_max": 5.0,
}

# ============================================================================ #
# 步态模式分类特征向量
# ============================================================================ #
GAIT_PATTERNS: Dict[str, Dict[str, Any]] = {
    "normal": {
        "description": "正常步态",
        "cadence_range": (90, 130),
        "stance_phase_range": (58, 62),
        "step_length_symmetry_max": 5.0,
        "walking_speed_min": 1.0,
        "cadence_cv_max": 5.0,
        "trunk_sway_max": 3.0,
    },
    "antalgic": {
        "description": "减痛步态 (疼痛回避)",
        "stance_phase_range": (50, 58),
        "step_length_symmetry_min": 10.0,
        "walking_speed_max": 0.8,
        "cadence_range": (50, 90),
    },
    "trendelenburg": {
        "description": "Trendelenburg 步态 (臀中肌无力)",
        "trunk_sway_min": 5.0,
        "pelvic_drop_min": 3.0,
        "stance_phase_range": (55, 65),
        "step_width_min": 10.0,
    },
    "foot_drop": {
        "description": "足下垂步态 (踝背屈肌无力)",
        "foot_clearance_max": 0.8,
        "swing_phase_pct_min": 42,
        "knee_flexion_excess_min": 5.0,
    },
    "steppage": {
        "description": "跨阈步态 (代偿性高抬腿)",
        "foot_clearance_min": 3.0,
        "hip_flexion_excess_min": 10.0,
        "knee_flexion_excess_min": 8.0,
    },
    "waddling": {
        "description": "蹒跚步态 (双侧髋外展肌无力)",
        "trunk_sway_min": 5.0,
        "step_width_min": 12.0,
        "bilateral": True,
    },
    "gluteus_maximus": {
        "description": "臀大肌步态 (髋伸肌无力)",
        "trunk_extension_excess_min": 5.0,
        "stance_phase_range": (60, 70),
        "walking_speed_max": 0.7,
    },
    "parkinsonian": {
        "description": "帕金森步态 (小碎步、前冲)",
        "step_length_max": 30.0,
        "cadence_range": (90, 140),
        "cadence_cv_min": 8.0,
        "stride_length_max": 60.0,
    },
    "ataxic": {
        "description": "共济失调步态 (宽基、不稳)",
        "step_width_min": 12.0,
        "cadence_cv_min": 8.0,
        "step_length_cv_min": 8.0,
    },
    "hemiplegic": {
        "description": "偏瘫步态 (划圈步态)",
        "step_length_symmetry_min": 15.0,
        "stance_phase_asymmetry_min": 10.0,
        "circumduction_min": 3.0,
    },
}

# ============================================================================ #
# MediaPipe Pose 关键点索引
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


# ============================================================================ #
# 辅助工具函数
# ============================================================================ #

def _euclidean_distance_2d(
    p1: Tuple[float, float], p2: Tuple[float, float]
) -> float:
    """计算二维点之间的欧氏距离。"""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def _euclidean_distance_3d(
    p1: Tuple[float, float, float], p2: Tuple[float, float, float]
) -> float:
    """计算三维点之间的欧氏距离。"""
    return math.sqrt(
        (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2
    )


def _safe_mean(data: List[float], default: float = 0.0) -> float:
    """安全地计算列表均值，空列表返回默认值。"""
    return float(statistics.mean(data)) if data else default


def _safe_stdev(data: List[float], default: float = 0.0) -> float:
    """安全地计算标准差，少于 2 个数据时返回默认值。"""
    if len(data) < 2:
        return default
    return float(statistics.stdev(data))


def _cv_pct(data: List[float], default: float = 0.0) -> float:
    """计算变异系数 CV% = (std / mean) * 100。"""
    if len(data) < 2:
        return default
    mean_val = _safe_mean(data)
    if abs(mean_val) < 1e-9:
        return default
    return round((_safe_stdev(data) / mean_val) * 100.0, 2)


def _interpolate_none_values(values: List[Optional[float]]) -> List[float]:
    """线性插值填充 None 值。"""
    result: List[float] = []
    n = len(values)
    for i in range(n):
        if values[i] is not None:
            result.append(float(values[i]))
        else:
            # 向前查找最近有效值
            left_val: Optional[float] = None
            left_idx: int = -1
            for j in range(i - 1, -1, -1):
                if values[j] is not None:
                    left_val = float(values[j])
                    left_idx = j
                    break
            # 向后查找最近有效值
            right_val: Optional[float] = None
            right_idx: int = -1
            for j in range(i + 1, n):
                if values[j] is not None:
                    right_val = float(values[j])
                    right_idx = j
                    break
            if left_val is not None and right_val is not None:
                # 线性插值
                t = (i - left_idx) / (right_idx - left_idx)
                result.append(left_val + t * (right_val - left_val))
            elif left_val is not None:
                result.append(left_val)
            elif right_val is not None:
                result.append(right_val)
            else:
                result.append(0.0)
    return result


# ============================================================================ #
# GaitAnalyzer
# ============================================================================ #

class GaitAnalyzer:
    """高级步态分析器 — 全面的步态周期评估、时空参数计算与临床报告导出。

    Attributes:
        leg_length_left: 左侧腿长 (髋→膝→踝, cm), 用于归一化
        leg_length_right: 右侧腿长 (cm)
        use_leg_length_normalization: 是否启用腿长归一化
        reference_norms: 正常参考值字典
    """

    def __init__(
        self,
        memory_system: Optional[Any] = None,
        settings: Optional[Any] = None,
        leg_length_left_cm: Optional[float] = None,
        leg_length_right_cm: Optional[float] = None,
        use_leg_length_normalization: bool = True,
        reference_norms: Optional[Dict[str, Any]] = None,
    ) -> None:
        """初始化步态分析器。

        Args:
            memory_system: MemorySystem 实例（用于持久化步态数据）
            settings: Settings 配置实例
            leg_length_left_cm: 左侧腿长 (cm), 如果为 None 则从姿态数据自动估算
            leg_length_right_cm: 右侧腿长 (cm)
            use_leg_length_normalization: 是否对所有空间参数进行腿长归一化
            reference_norms: 正常参考值覆盖, 默认使用 GAIT_NORMATIVE
        """
        self.memory_system = memory_system
        self.settings = settings
        self.leg_length_left = leg_length_left_cm
        self.leg_length_right = leg_length_right_cm
        self.use_leg_length_normalization = use_leg_length_normalization
        self.reference_norms = reference_norms if reference_norms is not None else dict(GAIT_NORMATIVE)
        # 存储每个患者最近的步态分析结果（用于趋势查询）
        self._analysis_cache: Dict[str, Dict[str, Any]] = {}
        logger.info(
            "GaitAnalyzer 初始化完成 (腿长归一化=%s, 左腿=%.1f cm, 右腿=%.1f cm)",
            use_leg_length_normalization,
            leg_length_left_cm or 0.0,
            leg_length_right_cm or 0.0,
        )

    # ================================================================== #
    # 核心分析 API
    # ================================================================== #

    def analyze_gait_cycle(
        self,
        pose_sequence: List[List[Dict[str, float]]],
        timestamps: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """完整步态周期分析 — 一站式入口。

        从连续姿态帧序列中提取所有步态参数，包括:
        - 步态事件检测 (足跟着地、足尖离地)
        - 时空参数 (步长、步时、步宽、速度、各相时间)
        - 对称指数 (步长、支撑时间、摆动时间、蹬地力)
        - 变异度指标 (CV%、相位协调指数)
        - 步态模式分类
        - 步态质量评分

        Args:
            pose_sequence: 多帧关键点列表，每帧为 33 个关键点的字典列表
                (每个字典含 'x', 'y', 'z', 'visibility' 字段)
            timestamps: 每帧的时间戳 (秒)，用于精确时间计算;
                如果为 None, 则假设固定 30 fps

        Returns:
            完整的步态分析结果字典，键包括:
            - gait_events: 步态事件列表
            - spatiotemporal_params: 时空参数
            - symmetry_indices: 对称指数
            - variability_metrics: 变异度指标
            - gait_pattern: 步态模式分类
            - gait_profile_score: 步态质量评分 (0-100)
            - clinical_report: 标准化临床报告摘要
        """
        if not pose_sequence or len(pose_sequence) < 10:
            return {"error": "帧数不足，需要至少 10 帧进行步态分析"}

        frame_count = len(pose_sequence)

        # 帧率估计
        if timestamps and len(timestamps) >= 2:
            fps = self._estimate_fps(timestamps)
        else:
            fps = 30.0
            timestamps = [i / fps for i in range(frame_count)]

        # 估算腿长 (如果未预设)
        if self.use_leg_length_normalization:
            self._auto_estimate_leg_lengths(pose_sequence)

        # 提取足部位置和速度时序
        foot_data = self._extract_foot_kinematics(pose_sequence, timestamps, fps)

        # 步态事件检测
        gait_events = self.detect_gait_events(
            foot_data["left_heel_positions"],
            foot_data["right_heel_positions"],
            foot_data["left_ankle_positions"],
            foot_data["right_ankle_positions"],
            foot_data["left_ankle_velocities"],
            foot_data["right_ankle_velocities"],
            fps,
        )

        # 时空参数计算 (按侧别)
        left_params = self.compute_spatiotemporal_params(
            gait_events["left_events"],
            foot_data["left_ankle_positions"],
            foot_data["right_ankle_positions"],
            pose_sequence,
            fps,
            side="left",
        )
        right_params = self.compute_spatiotemporal_params(
            gait_events["right_events"],
            foot_data["right_ankle_positions"],
            foot_data["left_ankle_positions"],
            pose_sequence,
            fps,
            side="right",
        )

        # 合并双侧时空参数
        spatiotemporal = self._merge_spatiotemporal_params(left_params, right_params, foot_data, pose_sequence, fps)

        # 对称指数
        symmetry = self.compute_gait_symmetry(left_params, right_params, foot_data, fps)

        # 变异度
        variability = self.compute_gait_variability(
            spatiotemporal.get("step_lengths_all_cycles", []),
            spatiotemporal.get("step_times_all_cycles", []),
            foot_data,
        )

        # 步态模式分类
        gait_pattern = self.classify_gait_pattern(spatiotemporal)

        # 步态质量评分
        gait_score = self.compute_gait_profile_score(spatiotemporal, self.reference_norms)

        # 组装完整结果
        result: Dict[str, Any] = {
            "gait_events": gait_events,
            "spatiotemporal_params": spatiotemporal,
            "symmetry_indices": symmetry,
            "variability_metrics": variability,
            "gait_pattern": gait_pattern,
            "gait_profile_score": gait_score,
            "metadata": {
                "frame_count": frame_count,
                "fps": round(fps, 1),
                "duration_s": round(frame_count / fps, 3),
                "leg_length_left_cm": round(self.leg_length_left, 1) if self.leg_length_left else None,
                "leg_length_right_cm": round(self.leg_length_right, 1) if self.leg_length_right else None,
                "leg_length_normalization": self.use_leg_length_normalization,
            },
        }

        # 附加标准化临床报告
        result["clinical_report"] = self.export_clinical_report(result)

        return result

    # ================================================================== #
    # 步态事件检测
    # ================================================================== #

    def detect_gait_events(
        self,
        left_heel_positions: List[Tuple[float, float, float]],
        right_heel_positions: List[Tuple[float, float, float]],
        left_ankle_positions: List[Tuple[float, float, float]],
        right_ankle_positions: List[Tuple[float, float, float]],
        left_ankle_velocities: List[float],
        right_ankle_velocities: List[float],
        fps: float,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """检测步态事件 — 足跟着地 (heel strike) 和足尖离地 (toe-off)。

        基于足跟垂直位置和踝关节速度的时序分析:
        - 足跟着地 (HS): 足跟 y 坐标局部极小值 (最接近地面), 同时踝速度接近零
        - 足尖离地 (TO): 踝垂直速度从零变正 (开始向上), 且足跟 y 开始增大

        Args:
            left_heel_positions: 左足跟的 (x, y, z) 位置序列
            right_heel_positions: 右足跟的 (x, y, z) 位置序列
            left_ankle_positions: 左踝的 (x, y, z) 位置序列
            right_ankle_positions: 右踝的 (x, y, z) 位置序列
            left_ankle_velocities: 左踝的合成速度序列 (m/s, 归一化坐标需缩放)
            right_ankle_velocities: 右踝的合成速度序列
            fps: 帧率

        Returns:
            {'left_events': [...], 'right_events': [...]}
            每个事件包含: frame_index, timestamp_s, event_type ('heel_strike' | 'toe_off'),
            position, velocity, gait_cycle_index
        """
        left_events = self._detect_side_events(
            left_heel_positions, left_ankle_positions, left_ankle_velocities, fps, "left"
        )
        right_events = self._detect_side_events(
            right_heel_positions, right_ankle_positions, right_ankle_velocities, fps, "right"
        )
        return {"left_events": left_events, "right_events": right_events}

    def _detect_side_events(
        self,
        heel_positions: List[Tuple[float, float, float]],
        ankle_positions: List[Tuple[float, float, float]],
        ankle_velocities: List[float],
        fps: float,
        side: str,
    ) -> List[Dict[str, Any]]:
        """检测单侧步态事件。"""
        events: List[Dict[str, Any]] = []
        n = len(heel_positions)
        if n < 5:
            return events

        # 提取足跟 y 坐标 (图像坐标: y 越大越靠下, 越靠近地面)
        heel_y = [p[1] for p in heel_positions]
        # 提取踝 y 坐标用于速度辅助判断
        ankle_y = [p[1] for p in ankle_positions]

        # 计算足跟 y 的一阶差分 (帧间变化)
        heel_dy: List[float] = [0.0]
        for i in range(1, n):
            heel_dy.append(heel_y[i] - heel_y[i - 1])

        # 速度阈值 (归一化坐标, 根据 fps 调整)
        vel_threshold = 0.02 * (30.0 / fps)

        # 寻找足跟着地 (heel strike): 足跟 y 从上升到下降的拐点附近
        hs_candidates: List[int] = []
        for i in range(2, n - 2):
            # 足跟接近局部最高点 (即将向下落地)
            if heel_y[i] > heel_y[i - 1] and heel_y[i] >= heel_y[i + 1]:
                hs_candidates.append(i)
            # 或者: 足跟从快速向下变为慢速 (减速落地)
            elif i >= 2 and heel_dy[i] < 0 and abs(heel_dy[i]) < abs(heel_dy[i - 1]) * 0.5:
                if i not in hs_candidates:
                    hs_candidates.append(i)

        # 寻找足尖离地 (toe-off): 足跟 y 开始显著增大 + 踝速度增加
        to_candidates: List[int] = []
        for i in range(1, n - 2):
            # 足跟开始明显上移 且 踝速度开始增加
            heel_rising = heel_y[i] > heel_y[i - 1] and heel_y[i + 1] > heel_y[i]
            ankle_accelerating = (
                i < len(ankle_velocities) - 1
                and ankle_velocities[i] > vel_threshold
                and ankle_velocities[i] > ankle_velocities[i - 1]
            )
            if heel_rising and ankle_accelerating:
                to_candidates.append(i)

        # 交替整理: 从 HS 开始，交替添加 HS 和 TO
        hs_sorted = sorted(set(hs_candidates))
        to_sorted = sorted(set(to_candidates))

        # 合并并排序
        all_raw: List[Dict[str, Any]] = []
        for idx in hs_sorted:
            all_raw.append({
                "frame_index": int(idx),
                "timestamp_s": round(idx / fps, 4),
                "event_type": "heel_strike",
                "position": heel_positions[idx],
                "heel_y": round(heel_y[idx], 4),
                "velocity": round(ankle_velocities[idx], 4) if idx < len(ankle_velocities) else 0.0,
            })
        for idx in to_sorted:
            all_raw.append({
                "frame_index": int(idx),
                "timestamp_s": round(idx / fps, 4),
                "event_type": "toe_off",
                "position": ankle_positions[idx],
                "heel_y": round(heel_y[idx], 4),
                "velocity": round(ankle_velocities[idx], 4) if idx < len(ankle_velocities) else 0.0,
            })

        all_raw.sort(key=lambda e: e["frame_index"])

        # 去除过近的同类事件 (最小间隔 ~0.3s)
        filtered: List[Dict[str, Any]] = []
        min_frame_gap = int(fps * 0.3)  # ~0.3s
        last_hs_frame = -999
        last_to_frame = -999
        for event in all_raw:
            idx = event["frame_index"]
            if event["event_type"] == "heel_strike":
                if idx - last_hs_frame >= min_frame_gap:
                    filtered.append(event)
                    last_hs_frame = idx
            else:
                if idx - last_to_frame >= min_frame_gap:
                    filtered.append(event)
                    last_to_frame = idx

        # 确保以 HS 开始
        while filtered and filtered[0]["event_type"] != "heel_strike":
            filtered.pop(0)

        # 分配步态周期索引
        cycle_idx = 0
        for i, event in enumerate(filtered):
            if i > 0 and event["event_type"] == "heel_strike" and filtered[i - 1]["event_type"] == "toe_off":
                cycle_idx += 1
            event["gait_cycle_index"] = cycle_idx
            event["side"] = side

        return filtered

    # ================================================================== #
    # 时空参数计算
    # ================================================================== #

    def compute_spatiotemporal_params(
        self,
        events: List[Dict[str, Any]],
        ipsilateral_ankle_positions: List[Tuple[float, float, float]],
        contralateral_ankle_positions: List[Tuple[float, float, float]],
        pose_sequence: List[List[Dict[str, float]]],
        fps: float,
        side: str = "right",
    ) -> Dict[str, Any]:
        """计算单侧全部时空参数。

        Args:
            events: 该侧的步态事件列表 (来自 detect_gait_events)
            ipsilateral_ankle_positions: 同侧踝关节位置序列
            contralateral_ankle_positions: 对侧踝关节位置序列
            pose_sequence: 完整的姿态序列 (用于步宽和足离地高度计算)
            fps: 帧率
            side: 侧别标识

        Returns:
            时空参数字典
        """
        result: Dict[str, Any] = {"side": side}
        n = len(ipsilateral_ankle_positions)

        # 提取足跟着地事件
        hs_events = [e for e in events if e["event_type"] == "heel_strike"]
        to_events = [e for e in events if e["event_type"] == "toe_off"]

        # ---- 步长 (step length) ----
        step_lengths: List[float] = []
        for i in range(1, len(hs_events)):
            idx_prev = hs_events[i - 1]["frame_index"]
            idx_curr = hs_events[i]["frame_index"]
            if idx_prev < n and idx_curr < n:
                # 步长 = 对侧 HS 与同侧 HS 之间的踝 x 位移
                dx = abs(
                    ipsilateral_ankle_positions[idx_curr][0]
                    - ipsilateral_ankle_positions[idx_prev][0]
                )
                step_length_normalized = dx * 100.0  # 归一化坐标 → cm
                step_lengths.append(step_length_normalized)

        avg_step_length = round(_safe_mean(step_lengths), 2)

        # ---- 跨步长 (stride length) ----
        stride_lengths: List[float] = []
        for i in range(2, len(hs_events)):
            idx1 = hs_events[i - 2]["frame_index"]
            idx2 = hs_events[i]["frame_index"]
            if idx1 < n and idx2 < n:
                dx = abs(
                    ipsilateral_ankle_positions[idx2][0]
                    - ipsilateral_ankle_positions[idx1][0]
                )
                stride_lengths.append(dx * 100.0)

        avg_stride_length = round(_safe_mean(stride_lengths), 2)

        # ---- 步时 (step time) 和 跨步时 (stride time) ----
        step_times: List[float] = []
        stride_times: List[float] = []
        for i in range(1, len(hs_events)):
            dt = hs_events[i]["timestamp_s"] - hs_events[i - 1]["timestamp_s"]
            step_times.append(dt)
        for i in range(2, len(hs_events)):
            dt = hs_events[i]["timestamp_s"] - hs_events[i - 2]["timestamp_s"]
            stride_times.append(dt)

        avg_step_time = round(_safe_mean(step_times), 4)
        avg_stride_time = round(_safe_mean(stride_times), 4)

        # ---- 步宽 (step width) ----
        step_widths: List[float] = []
        for hs in hs_events:
            idx = hs["frame_index"]
            if idx < n and idx < len(contralateral_ankle_positions):
                ipsi_x = ipsilateral_ankle_positions[idx][0]
                contra_x = contralateral_ankle_positions[idx][0]
                step_widths.append(abs(ipsi_x - contra_x) * 100.0)

        avg_step_width = round(_safe_mean(step_widths), 2)

        # ---- 步频 (cadence) ----
        if avg_stride_time > 0:
            cadence = round(60.0 / avg_stride_time * 2, 1)  # steps/min: 每个跨步周期包含 2 步
        elif avg_step_time > 0:
            cadence = round(60.0 / avg_step_time, 1)
        else:
            cadence = 0.0

        # ---- 步态相位 ----
        stance_phases: List[float] = []   # 支撑相占比
        swing_phases: List[float] = []     # 摆动相占比
        double_support_phases: List[float] = []  # 双支撑相占比
        single_support_phases: List[float] = []  # 单侧支撑相占比

        for i in range(len(hs_events) - 1):
            hs_frame = hs_events[i]["frame_index"]
            hs_next_frame = hs_events[i + 1]["frame_index"]
            cycle_frames = hs_next_frame - hs_frame
            if cycle_frames <= 0:
                continue

            # 寻找该周期内的 toe-off 事件
            to_in_cycle = [
                e for e in to_events
                if hs_frame < e["frame_index"] < hs_next_frame
            ]
            if to_in_cycle:
                to_frame = to_in_cycle[0]["frame_index"]
                stance_frames = to_frame - hs_frame
                swing_frames = hs_next_frame - to_frame
                stance_pct = (stance_frames / cycle_frames) * 100.0
                swing_pct = (swing_frames / cycle_frames) * 100.0
                stance_phases.append(stance_pct)
                swing_phases.append(swing_pct)

                # 双支撑时间 (足跟着地前后两足同时着地)
                # 简化: 估算为步时 - 单支撑时间
                if i < len(step_times):
                    single_support_frames = swing_frames
                else:
                    single_support_frames = swing_frames
                single_support_pct = (single_support_frames / cycle_frames) * 100.0
                single_support_phases.append(single_support_pct)
                # 双支撑 = 100 - 2 * 单支撑 (每周期两次双支撑)
                double_support_pct = max(0.0, 100.0 - 2.0 * single_support_pct)
                double_support_phases.append(double_support_pct)

        avg_stance_pct = round(_safe_mean(stance_phases, default=60.0), 1)
        avg_swing_pct = round(_safe_mean(swing_phases, default=40.0), 1)
        avg_double_support_pct = round(_safe_mean(double_support_phases, default=10.0), 1)
        avg_single_support_pct = round(_safe_mean(single_support_phases, default=40.0), 1)

        # ---- 步行速度 (髋部水平位移) ----
        walking_speed = self._compute_walking_speed(pose_sequence, fps)

        # ---- 足离地高度 ----
        foot_clearance = self._compute_foot_clearance(
            ipsilateral_ankle_positions, events, fps, side
        )

        # ---- 腿长归一化 ----
        if self.use_leg_length_normalization:
            leg_len = self.leg_length_left if side == "left" else self.leg_length_right
            if leg_len and leg_len > 0:
                avg_step_length = round(avg_step_length / leg_len * 100.0, 2)
                avg_stride_length = round(avg_stride_length / leg_len * 100.0, 2)
                avg_step_width = round(avg_step_width / leg_len * 100.0, 2)
                foot_clearance_norm = foot_clearance
                if isinstance(foot_clearance, dict):
                    foot_clearance_norm = foot_clearance.get("avg_clearance_cm", foot_clearance)
                elif isinstance(foot_clearance, (int, float)):
                    foot_clearance_norm = foot_clearance
                # 腿长归一化百分比
                if leg_len > 0 and isinstance(foot_clearance_norm, (int, float)):
                    foot_clearance_norm = round(float(foot_clearance_norm) / leg_len * 100.0, 2)

        return {
            "side": side,
            "step_lengths": [round(v, 2) for v in step_lengths],
            "avg_step_length_cm": avg_step_length,
            "stride_lengths": [round(v, 2) for v in stride_lengths],
            "avg_stride_length_cm": avg_stride_length,
            "step_times": [round(v, 4) for v in step_times],
            "avg_step_time_s": avg_step_time,
            "stride_times": [round(v, 4) for v in stride_times],
            "avg_stride_time_s": avg_stride_time,
            "avg_step_width_cm": avg_step_width,
            "cadence_steps_per_min": cadence,
            "stance_phase_pct": avg_stance_pct,
            "swing_phase_pct": avg_swing_pct,
            "double_support_pct": avg_double_support_pct,
            "single_limb_support_pct": avg_single_support_pct,
            "stance_time_s": round(avg_stance_pct / 100.0 * avg_stride_time, 4) if avg_stride_time > 0 else 0.0,
            "swing_time_s": round(avg_swing_pct / 100.0 * avg_stride_time, 4) if avg_stride_time > 0 else 0.0,
            "walking_speed_m_s": walking_speed,
            "foot_clearance": foot_clearance,
            "num_cycles": len(hs_events) - 1,
        }

    def _merge_spatiotemporal_params(
        self,
        left_params: Dict[str, Any],
        right_params: Dict[str, Any],
        foot_data: Dict[str, Any],
        pose_sequence: List[List[Dict[str, float]]],
        fps: float,
    ) -> Dict[str, Any]:
        """合并双侧时空参数为综合结果。"""
        # 综合步长 (所有检测到的步)
        all_step_lengths = (
            left_params.get("step_lengths", []) + right_params.get("step_lengths", [])
        )
        all_step_times = (
            left_params.get("step_times", []) + right_params.get("step_times", [])
        )
        all_stride_lengths = (
            left_params.get("stride_lengths", []) + right_params.get("stride_lengths", [])
        )
        all_stride_times = (
            left_params.get("stride_times", []) + right_params.get("stride_times", [])
        )

        # 均值 (双侧合并)
        avg_step_len = round(
            (left_params.get("avg_step_length_cm", 0) + right_params.get("avg_step_length_cm", 0)) / 2, 2
        )
        avg_stride_len = round(
            (left_params.get("avg_stride_length_cm", 0) + right_params.get("avg_stride_length_cm", 0)) / 2, 2
        )
        avg_step_time = round(
            (left_params.get("avg_step_time_s", 0) + right_params.get("avg_step_time_s", 0)) / 2, 4
        )
        avg_stride_time = round(
            (left_params.get("avg_stride_time_s", 0) + right_params.get("avg_stride_time_s", 0)) / 2, 4
        )
        avg_step_width = round(
            (left_params.get("avg_step_width_cm", 0) + right_params.get("avg_step_width_cm", 0)) / 2, 2
        )
        avg_cadence = round(
            (left_params.get("cadence_steps_per_min", 0) + right_params.get("cadence_steps_per_min", 0)) / 2, 1
        )
        avg_stance_pct = round(
            (left_params.get("stance_phase_pct", 60) + right_params.get("stance_phase_pct", 60)) / 2, 1
        )
        avg_swing_pct = round(
            (left_params.get("swing_phase_pct", 40) + right_params.get("swing_phase_pct", 40)) / 2, 1
        )
        avg_double_support = round(
            (left_params.get("double_support_pct", 10) + right_params.get("double_support_pct", 10)) / 2, 1
        )
        avg_single_support = round(
            (left_params.get("single_limb_support_pct", 40) + right_params.get("single_limb_support_pct", 40)) / 2, 1
        )

        walking_speed = self._compute_walking_speed(pose_sequence, fps)

        foot_clearance_left = left_params.get("foot_clearance", {})
        foot_clearance_right = right_params.get("foot_clearance", {})
        foot_clearance = {
            "left": foot_clearance_left,
            "right": foot_clearance_right,
        }

        return {
            # 双侧汇总
            "avg_step_length_cm": avg_step_len,
            "avg_stride_length_cm": avg_stride_len,
            "avg_step_width_cm": avg_step_width,
            "avg_step_time_s": avg_step_time,
            "avg_stride_time_s": avg_stride_time,
            "avg_cadence_steps_per_min": avg_cadence,
            "stance_phase_pct": avg_stance_pct,
            "swing_phase_pct": avg_swing_pct,
            "double_support_pct": avg_double_support,
            "single_limb_support_pct": avg_single_support,
            "walking_speed_m_s": walking_speed,
            "foot_clearance": foot_clearance,
            # 按侧别
            "left": {
                "step_length_cm": left_params.get("avg_step_length_cm", 0),
                "stride_length_cm": left_params.get("avg_stride_length_cm", 0),
                "step_time_s": left_params.get("avg_step_time_s", 0),
                "stride_time_s": left_params.get("avg_stride_time_s", 0),
                "stance_phase_pct": left_params.get("stance_phase_pct", 60),
                "swing_phase_pct": left_params.get("swing_phase_pct", 40),
                "single_support_pct": left_params.get("single_limb_support_pct", 40),
                "cadence": left_params.get("cadence_steps_per_min", 0),
            },
            "right": {
                "step_length_cm": right_params.get("avg_step_length_cm", 0),
                "stride_length_cm": right_params.get("avg_stride_length_cm", 0),
                "step_time_s": right_params.get("avg_step_time_s", 0),
                "stride_time_s": right_params.get("avg_stride_time_s", 0),
                "stance_phase_pct": right_params.get("stance_phase_pct", 60),
                "swing_phase_pct": right_params.get("swing_phase_pct", 40),
                "single_support_pct": right_params.get("single_limb_support_pct", 40),
                "cadence": right_params.get("cadence_steps_per_min", 0),
            },
            # 用于变异度计算的原始数据
            "step_lengths_all_cycles": all_step_lengths,
            "step_times_all_cycles": all_step_times,
            "stride_lengths_all_cycles": all_stride_lengths,
            "stride_times_all_cycles": all_stride_times,
            # 周期数
            "num_cycles": left_params.get("num_cycles", 0) + right_params.get("num_cycles", 0),
        }

    # ================================================================== #
    # 对称指数计算
    # ================================================================== #

    def compute_gait_symmetry(
        self,
        left_params: Dict[str, Any],
        right_params: Dict[str, Any],
        foot_data: Optional[Dict[str, Any]] = None,
        fps: float = 30.0,
    ) -> Dict[str, Any]:
        """计算全面的对称指数。

        计算以下对称指标:
        - 步长对称指数: SI_step = (L-R)/(L+R) * 100
        - 步时对称指数: SI_time
        - 支撑相时间对称指数: SI_stance
        - 摆动相时间对称指数: SI_swing
        - 蹬地力对称指数 (代理): 基于踝关节速度
        - 总体对称评分 (加权综合)

        Args:
            left_params: 左侧步态参数
            right_params: 右侧步态参数
            foot_data: 足部运动学数据 (含踝速度, 用于蹬地力对称)
            fps: 帧率

        Returns:
            对称指数字典, 0 = 完美对称
        """
        l_step_len = left_params.get("avg_step_length_cm", 0)
        r_step_len = right_params.get("avg_step_length_cm", 0)
        l_step_time = left_params.get("avg_step_time_s", 0)
        r_step_time = right_params.get("avg_step_time_s", 0)
        l_stance_pct = left_params.get("stance_phase_pct", 60)
        r_stance_pct = right_params.get("stance_phase_pct", 60)
        l_swing_pct = left_params.get("swing_phase_pct", 40)
        r_swing_pct = right_params.get("swing_phase_pct", 40)
        l_single_support = left_params.get("single_limb_support_pct", 40)
        r_single_support = right_params.get("single_limb_support_pct", 40)

        # 步长对称指数
        si_step_length = self._symmetry_index(l_step_len, r_step_len)

        # 步时对称指数
        si_step_time = self._symmetry_index(l_step_time, r_step_time)

        # 支撑相时间对称指数
        si_stance_time = self._symmetry_index(l_stance_pct, r_stance_pct)

        # 摆动相时间对称指数
        si_swing_time = self._symmetry_index(l_swing_pct, r_swing_pct)

        # 单侧支撑对称指数
        si_single_support = self._symmetry_index(l_single_support, r_single_support)

        # 蹬地力对称指数代理 — 基于摆动期踝峰值速度
        si_push_off = 0.0
        push_off_left = 0.0
        push_off_right = 0.0
        if foot_data is not None:
            left_vels = foot_data.get("left_ankle_velocities", [])
            right_vels = foot_data.get("right_ankle_velocities", [])
            if left_vels and right_vels:
                push_off_left = max(left_vels) if left_vels else 0.0
                push_off_right = max(right_vels) if right_vels else 0.0
                si_push_off = self._symmetry_index(push_off_left, push_off_right)

        # 总体对称评分 (加权平均, 转换为 0-100 其中 100 = 完美对称)
        abs_indices = [
            abs(si_step_length),
            abs(si_step_time),
            abs(si_stance_time),
            abs(si_swing_time),
            abs(si_single_support),
            abs(si_push_off),
        ]
        weights = [0.25, 0.15, 0.15, 0.15, 0.15, 0.15]
        weighted_avg_abs = sum(w * a for w, a in zip(weights, abs_indices))
        overall_symmetry_score = round(max(0.0, 100.0 - weighted_avg_abs), 1)

        # 分类
        if overall_symmetry_score >= 90:
            symmetry_class = "excellent"
        elif overall_symmetry_score >= 75:
            symmetry_class = "good"
        elif overall_symmetry_score >= 50:
            symmetry_class = "fair"
        else:
            symmetry_class = "poor"

        return {
            "step_length_symmetry_index": si_step_length,
            "step_time_symmetry_index": si_step_time,
            "stance_time_symmetry_index": si_stance_time,
            "swing_time_symmetry_index": si_swing_time,
            "single_support_symmetry_index": si_single_support,
            "push_off_symmetry_index": si_push_off,
            "overall_symmetry_score": overall_symmetry_score,
            "symmetry_classification": symmetry_class,
            "reference_values": {
                "push_off_velocity_left": round(push_off_left, 4),
                "push_off_velocity_right": round(push_off_right, 4),
            },
        }

    # ================================================================== #
    # 变异度指标
    # ================================================================== #

    def compute_gait_variability(
        self,
        step_lengths: List[float],
        step_times: List[float],
        foot_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """计算步态变异度指标。

        包括:
        - 步长 CV%
        - 步时 CV%
        - 跨步长 CV%
        - 跨步时 CV%
        - 相位协调指数 (PCI): 左右步时一致性

        Args:
            step_lengths: 所有步长数据 (双侧)
            step_times: 所有步时数据 (双侧)
            foot_data: 足部运动学数据

        Returns:
            变异度指标字典
        """
        step_length_cv = _cv_pct(step_lengths)
        step_time_cv = _cv_pct(step_times)

        # 相位协调指数 (PCI): 评估左右侧步态的时间一致性
        pci = self._compute_phase_coordination_index(foot_data) if foot_data else 0.0

        # 分类
        if step_length_cv < 5.0 and step_time_cv < 5.0:
            variability_class = "low"
        elif step_length_cv < 10.0 and step_time_cv < 10.0:
            variability_class = "moderate"
        else:
            variability_class = "high"

        return {
            "step_length_cv_pct": step_length_cv,
            "step_time_cv_pct": step_time_cv,
            "phase_coordination_index": round(pci, 2),
            "variability_classification": variability_class,
            "num_samples": len(step_lengths),
        }

    def _compute_phase_coordination_index(
        self, foot_data: Dict[str, Any]
    ) -> float:
        """计算步态相位协调指数 (PCI)。

        PCI 衡量左右足步态时序的一致性。基于双侧足跟触地时间差
        在每个步态周期中的一致性。

        Returns:
            PCI 值 (越低越好, <3% 正常)
        """
        left_heel_positions = foot_data.get("left_heel_positions", [])
        right_heel_positions = foot_data.get("right_heel_positions", [])

        if not left_heel_positions or not right_heel_positions:
            return 0.0

        n = min(len(left_heel_positions), len(right_heel_positions))
        if n < 5:
            return 0.0

        # 每帧的双踝 x 位置差，找交替模式
        phase_diffs: List[float] = []
        for i in range(1, n):
            l_x = left_heel_positions[i][0]
            r_x = right_heel_positions[i][0]
            l_x_prev = left_heel_positions[i - 1][0]
            r_x_prev = right_heel_positions[i - 1][0]
            # 双足的相位角变化近似
            delta_l = l_x - l_x_prev
            delta_r = r_x - r_x_prev
            # 相位差: 垂直投影
            dot_product = delta_l * delta_r
            mag = math.sqrt(delta_l ** 2 + delta_r ** 2)
            if mag > 1e-9:
                phase_diff = abs(math.acos(max(-1.0, min(1.0, dot_product / mag))))
                phase_diffs.append(math.degrees(phase_diff))

        if not phase_diffs:
            return 0.0

        # PCI = 100 * CV(phase_diff)
        mean_phase = _safe_mean(phase_diffs)
        if abs(mean_phase) < 1e-9:
            return 0.0
        return round(_safe_stdev(phase_diffs) / mean_phase * 100.0, 2)

    # ================================================================== #
    # 步态模式分类
    # ================================================================== #

    def classify_gait_pattern(
        self, spatiotemporal_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """基于时空参数对步态模式进行分类。

        分类涵盖:
        - normal (正常)
        - antalgic (减痛步态)
        - trendelenburg (Trendelenburg 步态)
        - foot_drop (足下垂步态)
        - steppage (跨阈步态)
        - waddling (蹒跚步态)
        - gluteus_maximus (臀大肌步态)
        - parkinsonian (帕金森步态)
        - ataxic (共济失调步态)
        - hemiplegic (偏瘫步态)

        Args:
            spatiotemporal_params: 时空参数字典

        Returns:
            分类结果: primary_pattern, confidence, all_scores, pattern_details
        """
        # 提取关键参数
        cadence = spatiotemporal_params.get("avg_cadence_steps_per_min", 0)
        stance_pct = spatiotemporal_params.get("stance_phase_pct", 60)
        swing_pct = spatiotemporal_params.get("swing_phase_pct", 40)
        step_len = spatiotemporal_params.get("avg_step_length_cm", 60)
        step_width = spatiotemporal_params.get("avg_step_width_cm", 8)
        walking_speed = spatiotemporal_params.get("walking_speed_m_s", 1.35)
        double_support = spatiotemporal_params.get("double_support_pct", 10)

        # 对称性
        left = spatiotemporal_params.get("left", {})
        right = spatiotemporal_params.get("right", {})
        step_len_sym = self._symmetry_index(
            left.get("step_length_cm", 0), right.get("step_length_cm", 0)
        )
        stance_sym = self._symmetry_index(
            left.get("stance_phase_pct", 60), right.get("stance_phase_pct", 60)
        )

        # 变异度
        all_steps = spatiotemporal_params.get("step_lengths_all_cycles", [])
        all_times = spatiotemporal_params.get("step_times_all_cycles", [])
        step_len_cv = _cv_pct(all_steps)
        step_time_cv = _cv_pct(all_times)

        # 足离地高度
        foot_clearance = spatiotemporal_params.get("foot_clearance", {})
        fc_left = self._extract_clearance_value(foot_clearance, "left")
        fc_right = self._extract_clearance_value(foot_clearance, "right")
        avg_fc = (fc_left + fc_right) / 2.0 if fc_left > 0 or fc_right > 0 else 1.5

        # 得分计算: 对每种模式打分
        scores: Dict[str, float] = {}

        # ---- Normal ----
        normal_score = 100.0
        if cadence > 0:
            if cadence < 90 or cadence > 130:
                normal_score -= 20
        if stance_pct > 0:
            if stance_pct < 58 or stance_pct > 62:
                normal_score -= 15
        if abs(step_len_sym) > 5:
            normal_score -= 20
        if walking_speed > 0 and walking_speed < 1.0:
            normal_score -= 20
        if step_len_cv > 5:
            normal_score -= 15
        if step_width > 10:
            normal_score -= 10
        scores["normal"] = max(0.0, normal_score)

        # ---- Antalgic ----
        antalgic_score = 0.0
        if walking_speed > 0 and walking_speed < 0.8:
            antalgic_score += 30
        if stance_pct < 58:
            antalgic_score += 25
        if abs(step_len_sym) > 10:
            antalgic_score += 25
        if cadence > 0 and cadence < 90:
            antalgic_score += 10
        antalgic_score += min(10.0, max(0.0, (10.0 - step_width) * 2.0))
        scores["antalgic"] = round(antalgic_score, 1)

        # ---- Trendelenburg ----
        trendelenburg_score = 0.0
        if step_width > 10:
            trendelenburg_score += 30
        if stance_pct > 62:
            trendelenburg_score += 15
        if walking_speed > 0 and walking_speed < 1.0:
            trendelenburg_score += 15
        if abs(stance_sym) > 8:
            trendelenburg_score += 15
        scores["trendelenburg"] = round(trendelenburg_score, 1)

        # ---- Foot Drop ----
        foot_drop_score = 0.0
        if avg_fc < 0.8:
            foot_drop_score += 40
        if swing_pct > 42:
            foot_drop_score += 20
        if walking_speed > 0 and walking_speed < 1.0:
            foot_drop_score += 15
        scores["foot_drop"] = round(foot_drop_score, 1)

        # ---- Steppage ----
        steppage_score = 0.0
        if avg_fc > 3.0:
            steppage_score += 35
        if cadence > 0 and cadence < 90:
            steppage_score += 20
        if step_len_cv > 5:
            steppage_score += 15
        steppage_score += min(15.0, max(0.0, (step_width - 8.0)))
        scores["steppage"] = round(steppage_score, 1)

        # ---- Waddling ----
        waddling_score = 0.0
        if step_width > 12:
            waddling_score += 40
        if walking_speed > 0 and walking_speed < 0.8:
            waddling_score += 20
        if abs(stance_sym) < 5:  # 双侧对称性无力
            waddling_score += 15
        if double_support > 15:
            waddling_score += 10
        scores["waddling"] = round(waddling_score, 1)

        # ---- Gluteus Maximus ----
        gluteus_score = 0.0
        if stance_pct > 65:
            gluteus_score += 30
        if walking_speed > 0 and walking_speed < 0.7:
            gluteus_score += 25
        if step_width < 6:
            gluteus_score += 10
        scores["gluteus_maximus"] = round(gluteus_score, 1)

        # ---- Parkinsonian ----
        parkinsonian_score = 0.0
        if step_len < 35:
            parkinsonian_score += 30
        if cadence > 90 and cadence < 140 and step_len < 40:
            parkinsonian_score += 25
        if step_len_cv > 8:
            parkinsonian_score += 15
        if step_time_cv > 8:
            parkinsonian_score += 15
        scores["parkinsonian"] = round(parkinsonian_score, 1)

        # ---- Ataxic ----
        ataxic_score = 0.0
        if step_width > 12:
            ataxic_score += 30
        if step_len_cv > 8:
            ataxic_score += 25
        if step_time_cv > 8:
            ataxic_score += 25
        scores["ataxic"] = round(ataxic_score, 1)

        # ---- Hemiplegic ----
        hemiplegic_score = 0.0
        if abs(step_len_sym) > 15:
            hemiplegic_score += 35
        if abs(stance_sym) > 10:
            hemiplegic_score += 30
        if walking_speed > 0 and walking_speed < 0.8:
            hemiplegic_score += 15
        hemiplegic_score += min(15.0, max(0.0, (step_width - 7.0)))
        scores["hemiplegic"] = round(hemiplegic_score, 1)

        # 寻找最高分模式
        primary_pattern = max(scores, key=scores.get)  # type: ignore[arg-type]
        primary_score = scores[primary_pattern]
        confidence = "high" if primary_score > 60 else "moderate" if primary_score > 35 else "low"

        # 次优模式 (用于鉴别诊断)
        sorted_patterns = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        secondary = [p for p in sorted_patterns[1:3] if p[1] > 30]

        return {
            "primary_pattern": primary_pattern,
            "primary_pattern_description": GAIT_PATTERNS.get(primary_pattern, {}).get("description", ""),
            "confidence": confidence,
            "all_scores": {k: round(v, 1) for k, v in sorted_patterns},
            "differential_diagnosis": [
                {"pattern": p, "score": round(s, 1), "description": GAIT_PATTERNS.get(p, {}).get("description", "")}
                for p, s in secondary
            ],
            "key_findings": {
                "cadence": cadence,
                "step_length_cm": step_len,
                "walking_speed_m_s": walking_speed,
                "step_width_cm": step_width,
                "stance_phase_pct": stance_pct,
                "step_length_symmetry": round(step_len_sym, 1),
                "stance_symmetry": round(stance_sym, 1),
                "step_length_cv_pct": step_len_cv,
                "step_time_cv_pct": step_time_cv,
                "foot_clearance_cm": round(avg_fc, 2),
            },
        }

    # ================================================================== #
    # 步态质量综合评分 (Gait Profile Score)
    # ================================================================== #

    def compute_gait_profile_score(
        self,
        params: Dict[str, Any],
        norms: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """计算步态质量综合评分 (0-100)。

        基于多维度加权评分:
        1. 步行速度 (25%)
        2. 步长 (15%)
        3. 步频 (15%)
        4. 支撑相比率 (10%)
        5. 步态对称性 (15%)
        6. 步态变异度 (10%)
        7. 足离地高度 (5%)
        8. 双支撑相 (5%)

        Args:
            params: 时空参数字典
            norms: 正常参考值 (默认使用 GAIT_NORMATIVE)

        Returns:
            评分字典: total_score (0-100), subscores, classification
        """
        ref = norms if norms is not None else self.reference_norms

        subscores: Dict[str, float] = {}

        # 1. 步行速度 (25)
        walking_speed = params.get("walking_speed_m_s", 0)
        norm_speed = ref.get("walking_speed_m_s", 1.35)
        if walking_speed > 0 and norm_speed > 0:
            speed_ratio = walking_speed / norm_speed
            subscores["walking_speed"] = min(25.0, speed_ratio * 25.0)
        else:
            subscores["walking_speed"] = 0.0

        # 2. 步长 (15)
        step_len = params.get("avg_step_length_cm", 0)
        norm_step_len = ref.get("step_length_cm", 60.0)
        if step_len > 0 and norm_step_len > 0:
            sl_ratio = step_len / norm_step_len
            subscores["step_length"] = min(15.0, sl_ratio * 15.0)
        else:
            subscores["step_length"] = 0.0

        # 3. 步频 (15)
        cadence = params.get("avg_cadence_steps_per_min", 0)
        norm_cadence = ref.get("cadence_steps_per_min", 108.0)
        if cadence > 0 and norm_cadence > 0:
            cd_deviation = abs(cadence - norm_cadence) / norm_cadence
            subscores["cadence"] = max(0.0, 15.0 - cd_deviation * 30.0)
        else:
            subscores["cadence"] = 0.0

        # 4. 支撑相比率 (10)
        stance_pct = params.get("stance_phase_pct", 60)
        norm_stance = ref.get("stance_phase_pct", 60.0)
        if norm_stance > 0:
            stance_dev = abs(stance_pct - norm_stance) / norm_stance
            subscores["stance_phase"] = max(0.0, 10.0 - stance_dev * 25.0)
        else:
            subscores["stance_phase"] = 10.0

        # 5. 对称性 (15) — 综合步长和支撑时间对称
        left_data = params.get("left", {})
        right_data = params.get("right", {})
        l_sl = left_data.get("step_length_cm", 0) if left_data else 0
        r_sl = right_data.get("step_length_cm", 0) if right_data else 0
        l_st = left_data.get("stance_phase_pct", 60) if left_data else 60
        r_st = right_data.get("stance_phase_pct", 60) if right_data else 60

        si_step = abs(self._symmetry_index(l_sl, r_sl))
        si_stance = abs(self._symmetry_index(l_st, r_st))
        avg_asymmetry = (si_step + si_stance) / 2.0
        subscores["symmetry"] = max(0.0, 15.0 - avg_asymmetry * 1.0)

        # 6. 变异度 (10)
        step_len_cv = _cv_pct(params.get("step_lengths_all_cycles", []))
        norm_cv = ref.get("step_length_cv_pct", 3.0)
        if norm_cv > 0:
            subscores["variability"] = max(0.0, 10.0 - (step_len_cv / norm_cv) * 5.0)
        else:
            subscores["variability"] = 10.0

        # 7. 足离地高度 (5)
        fc_data = params.get("foot_clearance", {})
        fc_left = self._extract_clearance_value(fc_data, "left")
        fc_right = self._extract_clearance_value(fc_data, "right")
        avg_fc = (fc_left + fc_right) / 2.0
        norm_fc = ref.get("foot_clearance_cm", 1.5)
        if norm_fc > 0 and avg_fc > 0:
            fc_dev = abs(avg_fc - norm_fc) / norm_fc
            subscores["foot_clearance"] = max(0.0, 5.0 - fc_dev * 10.0)
        else:
            subscores["foot_clearance"] = 5.0

        # 8. 双支撑相 (5)
        ds_pct = params.get("double_support_pct", 10)
        norm_ds = ref.get("double_support_pct", 10.0)
        if norm_ds > 0:
            ds_dev = abs(ds_pct - norm_ds) / norm_ds
            subscores["double_support"] = max(0.0, 5.0 - ds_dev * 10.0)
        else:
            subscores["double_support"] = 5.0

        # 总分
        total = round(sum(subscores.values()), 1)

        # 分类
        if total >= 85:
            classification = "excellent"
            interpretation = "步态质量优异，各项参数接近正常范围"
        elif total >= 70:
            classification = "good"
            interpretation = "步态质量良好，存在轻微偏差"
        elif total >= 50:
            classification = "fair"
            interpretation = "步态质量一般，存在明显异常，建议干预"
        elif total >= 30:
            classification = "poor"
            interpretation = "步态质量差，步行功能显著受限"
        else:
            classification = "severe"
            interpretation = "步态质量严重受损，急需干预"

        return {
            "total_score": total,
            "classification": classification,
            "interpretation": interpretation,
            "subscores": {k: round(v, 1) for k, v in subscores.items()},
            "subscore_weights": {
                "walking_speed": 25,
                "step_length": 15,
                "cadence": 15,
                "stance_phase": 10,
                "symmetry": 15,
                "variability": 10,
                "foot_clearance": 5,
                "double_support": 5,
            },
        }

    # ================================================================== #
    # 标准化临床报告导出
    # ================================================================== #

    def export_clinical_report(
        self,
        analysis_result: Dict[str, Any],
        patient_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """导出标准化临床步态报告。

        Args:
            analysis_result: 来自 analyze_gait_cycle() 的完整分析结果
            patient_info: 患者基本信息 (可选), 包含 name, age, sex, diagnosis 等

        Returns:
            结构化临床步态报告字典
        """
        sp = analysis_result.get("spatiotemporal_params", {})
        sym = analysis_result.get("symmetry_indices", {})
        var = analysis_result.get("variability_metrics", {})
        pattern = analysis_result.get("gait_pattern", {})
        score = analysis_result.get("gait_profile_score", {})
        meta = analysis_result.get("metadata", {})

        report: Dict[str, Any] = {
            "report_type": "clinical_gait_analysis",
            "report_version": "2.0",
            "generated_at": "",
            "patient_info": patient_info or {},
            "summary": self._build_clinical_summary(sp, sym, var, pattern, score),
            "spatiotemporal_parameters": {
                "spatial": {
                    "step_length_cm": {
                        "average": sp.get("avg_step_length_cm"),
                        "left": self._safe_get(sp, "left", "step_length_cm"),
                        "right": self._safe_get(sp, "right", "step_length_cm"),
                        "reference": self.reference_norms.get("step_length_cm"),
                    },
                    "stride_length_cm": {
                        "average": sp.get("avg_stride_length_cm"),
                        "left": self._safe_get(sp, "left", "stride_length_cm"),
                        "right": self._safe_get(sp, "right", "stride_length_cm"),
                        "reference": self.reference_norms.get("stride_length_cm"),
                    },
                    "step_width_cm": {
                        "average": sp.get("avg_step_width_cm"),
                        "reference": self.reference_norms.get("step_width_cm"),
                    },
                },
                "temporal": {
                    "cadence_steps_per_min": {
                        "average": sp.get("avg_cadence_steps_per_min"),
                        "reference": self.reference_norms.get("cadence_steps_per_min"),
                    },
                    "step_time_s": {
                        "average": sp.get("avg_step_time_s"),
                        "reference": self.reference_norms.get("step_time_s"),
                    },
                    "stride_time_s": {
                        "average": sp.get("avg_stride_time_s"),
                        "reference": self.reference_norms.get("stride_time_s"),
                    },
                },
                "phase": {
                    "stance_phase_pct": {
                        "average": sp.get("stance_phase_pct"),
                        "reference": self.reference_norms.get("stance_phase_pct"),
                    },
                    "swing_phase_pct": {
                        "average": sp.get("swing_phase_pct"),
                        "reference": self.reference_norms.get("swing_phase_pct"),
                    },
                    "double_support_pct": {
                        "average": sp.get("double_support_pct"),
                        "reference": self.reference_norms.get("double_support_pct"),
                    },
                    "single_limb_support_pct": {
                        "average": sp.get("single_limb_support_pct"),
                        "reference": self.reference_norms.get("single_limb_support_pct"),
                    },
                },
                "velocity": {
                    "walking_speed_m_s": {
                        "average": sp.get("walking_speed_m_s"),
                        "reference": self.reference_norms.get("walking_speed_m_s"),
                    },
                },
            },
            "symmetry_indices": {
                "step_length_symmetry": {
                    "value": sym.get("step_length_symmetry_index"),
                    "ideal": 0.0,
                    "abnormal_threshold": 5.0,
                },
                "step_time_symmetry": {
                    "value": sym.get("step_time_symmetry_index"),
                    "ideal": 0.0,
                    "abnormal_threshold": 5.0,
                },
                "stance_time_symmetry": {
                    "value": sym.get("stance_time_symmetry_index"),
                    "ideal": 0.0,
                    "abnormal_threshold": 5.0,
                },
                "swing_time_symmetry": {
                    "value": sym.get("swing_time_symmetry_index"),
                    "ideal": 0.0,
                    "abnormal_threshold": 5.0,
                },
                "push_off_symmetry": {
                    "value": sym.get("push_off_symmetry_index"),
                    "ideal": 0.0,
                },
                "overall_symmetry_score": sym.get("overall_symmetry_score"),
            },
            "variability_metrics": {
                "step_length_cv_pct": var.get("step_length_cv_pct"),
                "step_time_cv_pct": var.get("step_time_cv_pct"),
                "phase_coordination_index": var.get("phase_coordination_index"),
                "variability_classification": var.get("variability_classification"),
            },
            "gait_pattern_classification": {
                "primary_pattern": pattern.get("primary_pattern"),
                "description": pattern.get("primary_pattern_description"),
                "confidence": pattern.get("confidence"),
                "differential_diagnosis": pattern.get("differential_diagnosis", []),
            },
            "gait_profile_score": {
                "total_score": score.get("total_score"),
                "classification": score.get("classification"),
                "interpretation": score.get("interpretation"),
                "subscores": score.get("subscores"),
            },
            "clinical_interpretation": self._generate_clinical_interpretation(
                sp, sym, var, pattern, score
            ),
            "metadata": meta,
        }

        return report

    # ================================================================== #
    # 内部辅助方法
    # ================================================================== #

    @staticmethod
    def _symmetry_index(left: float, right: float) -> float:
        """计算对称指数 SI = (L-R)/(L+R) * 100。完美对称 = 0.0。"""
        denom = abs(left + right)
        if denom < 1e-9:
            return 0.0
        return round((left - right) / denom * 100.0, 2)

    @staticmethod
    def _extract_clearance_value(
        foot_clearance: Any, side: str
    ) -> float:
        """安全提取足离地高度的数值。"""
        if isinstance(foot_clearance, dict):
            side_data = foot_clearance.get(side, {})
            if isinstance(side_data, dict):
                return float(side_data.get("avg_clearance_cm", 1.5))
            if isinstance(side_data, (int, float)):
                return float(side_data)
        if isinstance(foot_clearance, (int, float)):
            return float(foot_clearance)
        return 1.5

    def _compute_foot_clearance(
        self,
        ankle_positions: List[Tuple[float, float, float]],
        events: List[Dict[str, Any]],
        fps: float,
        side: str,
    ) -> Dict[str, Any]:
        """计算摆动相足离地高度。

        Returns:
            dict: min_clearance_cm, avg_clearance_cm, max_clearance_cm, swing_frames
        """
        to_events = [e for e in events if e["event_type"] == "toe_off"]
        hs_events = [e for e in events if e["event_type"] == "heel_strike"]

        clearances: List[float] = []
        swing_frames_count = 0

        for to_event, hs_event in zip(to_events, hs_events[1:]):
            to_idx = to_event["frame_index"]
            hs_idx = hs_event["frame_index"]
            if to_idx >= hs_idx:
                continue
            for idx in range(to_idx, min(hs_idx, len(ankle_positions))):
                # 足离地高度 = 摆动相中足踝 y 相对于站立相最低点的差值
                if idx < len(ankle_positions):
                    # 找站立相踝 y 的基线 (最大 y, 即最低位置)
                    baseline_y = ankle_positions[to_idx][1] if to_idx < len(ankle_positions) else 0
                    clearance = abs(ankle_positions[idx][1] - baseline_y) * 100.0
                    clearances.append(clearance)
                    swing_frames_count += 1

        return {
            "side": side,
            "min_clearance_cm": round(min(clearances), 2) if clearances else 0.0,
            "avg_clearance_cm": round(_safe_mean(clearances), 2),
            "max_clearance_cm": round(max(clearances), 2) if clearances else 0.0,
            "swing_frames": swing_frames_count,
            "clearance_values": [round(v, 2) for v in clearances],
        }

    def _compute_walking_speed(
        self,
        pose_sequence: List[List[Dict[str, float]]],
        fps: float,
    ) -> float:
        """从髋部中点水平位移估算步行速度 (m/s)。"""
        if not pose_sequence or len(pose_sequence) < 2:
            return 0.0

        hip_x_values: List[float] = []
        for frame in pose_sequence:
            lh = frame[KP["left_hip"]] if KP["left_hip"] < len(frame) else None
            rh = frame[KP["right_hip"]] if KP["right_hip"] < len(frame) else None
            if lh and rh:
                lx = lh.get("x", 0)
                rx = rh.get("x", 0)
                hip_x_values.append((lx + rx) / 2.0)

        if len(hip_x_values) < 2:
            return 0.0

        total_displacement = abs(hip_x_values[-1] - hip_x_values[0])
        duration_s = len(pose_sequence) / fps
        if duration_s <= 0:
            return 0.0

        # 归一化坐标 → 米 (假设中等距离, ~2m 全身可视范围)
        speed_m_s = total_displacement * 200.0 / duration_s / 100.0
        return round(speed_m_s, 2)

    def _estimate_fps(self, timestamps: List[float]) -> float:
        """根据时间戳序列估计帧率。"""
        if len(timestamps) < 2:
            return 30.0
        deltas = []
        for i in range(1, len(timestamps)):
            dt = timestamps[i] - timestamps[i - 1]
            if dt > 0.0001:
                deltas.append(dt)
        if not deltas:
            return 30.0
        median_dt = statistics.median(deltas)
        if median_dt <= 0:
            return 30.0
        fps = 1.0 / median_dt
        return round(max(1.0, min(120.0, fps)), 1)

    def _auto_estimate_leg_lengths(
        self,
        pose_sequence: List[List[Dict[str, float]]],
    ) -> None:
        """从姿态数据自动估算腿长 (髋→膝→踝)。"""
        if self.leg_length_left is not None and self.leg_length_right is not None:
            return

        # 取中间帧 (避免极端姿态)
        mid_frame = pose_sequence[len(pose_sequence) // 2]

        def _calc_leg_len(hip_key: str, knee_key: str, ankle_key: str) -> float:
            hip = mid_frame[KP[hip_key]] if KP[hip_key] < len(mid_frame) else None
            knee = mid_frame[KP[knee_key]] if KP[knee_key] < len(mid_frame) else None
            ankle = mid_frame[KP[ankle_key]] if KP[ankle_key] < len(mid_frame) else None
            if hip and knee and ankle:
                h = (hip.get("x", 0), hip.get("y", 0), hip.get("z", 0))
                k = (knee.get("x", 0), knee.get("y", 0), knee.get("z", 0))
                a = (ankle.get("x", 0), ankle.get("y", 0), ankle.get("z", 0))
                upper = _euclidean_distance_3d(h, k)
                lower = _euclidean_distance_3d(k, a)
                # 归一化坐标 → cm (假设 ~100px = 1m, 按比例)
                # 标准人体比例: 腿长 ≈ 身高 * 0.53
                return (upper + lower) * 100.0
            return 0.0

        if self.leg_length_left is None:
            self.leg_length_left = _calc_leg_len("left_hip", "left_knee", "left_ankle")
        if self.leg_length_right is None:
            self.leg_length_right = _calc_leg_len("right_hip", "right_knee", "right_ankle")

        if self.leg_length_left is not None and self.leg_length_left > 0:
            logger.info("自动估算腿长: 左=%.1f cm, 右=%.1f cm", self.leg_length_left, self.leg_length_right)

    def _extract_foot_kinematics(
        self,
        pose_sequence: List[List[Dict[str, float]]],
        timestamps: List[float],
        fps: float,
    ) -> Dict[str, Any]:
        """从姿态序列中提取双侧足部运动学数据。"""
        n = len(pose_sequence)

        left_heel: List[Tuple[float, float, float]] = []
        right_heel: List[Tuple[float, float, float]] = []
        left_ankle: List[Tuple[float, float, float]] = []
        right_ankle: List[Tuple[float, float, float]] = []
        left_ankle_vel: List[float] = []
        right_ankle_vel: List[float] = []

        for i, frame in enumerate(pose_sequence):
            lh = frame[KP["left_heel"]] if KP["left_heel"] < len(frame) else {"x": 0.0, "y": 0.0, "z": 0.0}
            rh = frame[KP["right_heel"]] if KP["right_heel"] < len(frame) else {"x": 0.0, "y": 0.0, "z": 0.0}
            la = frame[KP["left_ankle"]] if KP["left_ankle"] < len(frame) else {"x": 0.0, "y": 0.0, "z": 0.0}
            ra = frame[KP["right_ankle"]] if KP["right_ankle"] < len(frame) else {"x": 0.0, "y": 0.0, "z": 0.0}

            left_heel.append((lh.get("x", 0), lh.get("y", 0), lh.get("z", 0)))
            right_heel.append((rh.get("x", 0), rh.get("y", 0), rh.get("z", 0)))
            left_ankle.append((la.get("x", 0), la.get("y", 0), la.get("z", 0)))
            right_ankle.append((ra.get("x", 0), ra.get("y", 0), ra.get("z", 0)))

            # 踝速度: 合成速度 (归一化坐标/s)
            if i > 0:
                prev_la = left_ankle[-2] if len(left_ankle) >= 2 else (0.0, 0.0, 0.0)
                prev_ra = right_ankle[-2] if len(right_ankle) >= 2 else (0.0, 0.0, 0.0)
                dl = _euclidean_distance_3d(left_ankle[-1], prev_la) * fps
                dr = _euclidean_distance_3d(right_ankle[-1], prev_ra) * fps
                left_ankle_vel.append(dl)
                right_ankle_vel.append(dr)
            else:
                left_ankle_vel.append(0.0)
                right_ankle_vel.append(0.0)

        return {
            "left_heel_positions": left_heel,
            "right_heel_positions": right_heel,
            "left_ankle_positions": left_ankle,
            "right_ankle_positions": right_ankle,
            "left_ankle_velocities": left_ankle_vel,
            "right_ankle_velocities": right_ankle_vel,
            "timestamps": timestamps,
            "fps": fps,
        }

    def _build_clinical_summary(
        self,
        sp: Dict[str, Any],
        sym: Dict[str, Any],
        var: Dict[str, Any],
        pattern: Dict[str, Any],
        score: Dict[str, Any],
    ) -> str:
        """构建临床摘要。"""
        parts: List[str] = []

        speed = sp.get("walking_speed_m_s", 0)
        cadence = sp.get("avg_cadence_steps_per_min", 0)
        step_len = sp.get("avg_step_length_cm", 0)
        stance = sp.get("stance_phase_pct", 60)
        pattern_name = pattern.get("primary_pattern_description", pattern.get("primary_pattern", "unknown"))
        total_score = score.get("total_score", 0)
        classification = score.get("classification", "unknown")

        if speed < 0.4:
            parts.append(f"步行速度严重降低 ({speed} m/s), 提示功能受限")
        elif speed < 0.8:
            parts.append(f"步行速度降低 ({speed} m/s), 社区步行可能受限")
        elif speed >= 1.2:
            parts.append(f"步行速度良好 ({speed} m/s)")

        if cadence > 0 and (cadence < 90 or cadence > 130):
            parts.append(f"步频异常 ({cadence} 步/分)")
        if step_len > 0 and step_len < 40:
            parts.append(f"步长显著缩短 ({step_len} cm)")
        if stance > 65:
            parts.append("支撑相延长，平衡信心可能不足")
        elif stance < 55:
            parts.append("支撑相缩短，提示疼痛回避或肌力不足")

        parts.append(f"步态模式: {pattern_name}")
        parts.append(f"步态质量评分: {total_score}/100 ({classification})")

        return "。".join(parts) + "。"

    def _generate_clinical_interpretation(
        self,
        sp: Dict[str, Any],
        sym: Dict[str, Any],
        var: Dict[str, Any],
        pattern: Dict[str, Any],
        score: Dict[str, Any],
    ) -> Dict[str, Any]:
        """生成详细的临床解读。"""
        findings: List[str] = []
        recommendations: List[str] = []

        # 速度相关的发现和建议
        speed = sp.get("walking_speed_m_s", 0)
        if speed > 0 and speed < 0.4:
            findings.append("Functional ambulation: household walker (步行速度 < 0.4 m/s)")
            recommendations.append("考虑使用辅助器具 (助行架或手杖)")
            recommendations.append("建议进行下肢肌力训练和平衡训练")
        elif speed > 0 and speed < 0.8:
            findings.append("Functional ambulation: limited community walker (步行速度 0.4-0.8 m/s)")
            recommendations.append("推荐社区步行训练")
        elif speed >= 1.2:
            findings.append("Functional ambulation: unlimited community walker")

        # 对称性发现
        si_step = sym.get("step_length_symmetry_index", 0)
        if abs(si_step) > 10:
            findings.append(f"Significant step length asymmetry (SI={si_step}%)")
            recommendations.append("建议进行单侧下肢力量训练以改善对称性")

        # 变异度发现
        step_cv = var.get("step_length_cv_pct", 0)
        time_cv = var.get("step_time_cv_pct", 0)
        if step_cv > 8 or time_cv > 8:
            findings.append(f"Elevated gait variability (step length CV={step_cv}%, step time CV={time_cv}%)")
            recommendations.append("步态稳定性训练，包括节律性听觉刺激 (RAS)")

        # 相位发现
        stance_pct = sp.get("stance_phase_pct", 60)
        if stance_pct > 65:
            findings.append("Prolonged stance phase indicates balance confidence deficit")
            recommendations.append("推荐平衡训练和核心稳定性训练")

        # 模式相关的推荐
        primary_pattern = pattern.get("primary_pattern", "")
        if primary_pattern == "foot_drop":
            recommendations.append("推荐踝足矫形器 (AFO) 评估")
            recommendations.append("踝背屈肌群强化训练")
        elif primary_pattern == "antalgic":
            recommendations.append("疼痛管理评估 (药物/物理治疗)")
            recommendations.append("减负步态训练")
        elif primary_pattern == "trendelenburg":
            recommendations.append("臀中肌强化训练")
            recommendations.append("髋外展肌群功能电刺激考虑")
        elif primary_pattern == "parkinsonian":
            recommendations.append("节律性听觉刺激 (RAS) 和视觉提示训练")
            recommendations.append("推荐神经科评估")
        elif primary_pattern == "hemiplegic":
            recommendations.append("推荐上肢辅助和下肢支撑训练")
            recommendations.append("考虑功能性电刺激 (FES) 评估")

        # 一般建议
        gait_score = score.get("total_score", 0)
        if gait_score < 50:
            recommendations.append("建议进行综合康复评估并制定个体化治疗方案")
            recommendations.append("考虑外骨骼辅助设备评估")
        if gait_score >= 70:
            recommendations.append("维持当前康复方案，定期随访步态评估")

        return {
            "findings": findings,
            "recommendations": recommendations,
            "functional_classification": (
                "household_ambulator" if speed < 0.4
                else "limited_community_ambulator" if speed < 0.8
                else "community_ambulator"
            ),
        }

    @staticmethod
    def _safe_get(d: Dict[str, Any], key1: str, key2: str, default: Any = 0) -> Any:
        """安全地获取嵌套字典中的值。"""
        inner = d.get(key1, {})
        if isinstance(inner, dict):
            return inner.get(key2, default)
        return default

    # ================================================================== #
    # 适配方法 — 供 web_app 和 rehab_socketio 调用
    # ================================================================== #

    def detect_events(
        self,
        patient_id: str,
        keypoint_dict: Dict[str, Any],
    ) -> Dict[str, Any]:
        """适配方法：从关键点字典检测步态事件（包装 detect_gait_events）。"""
        keypoints = keypoint_dict.get("keypoints", [])
        timestamps = keypoint_dict.get("timestamps")
        if not keypoints or len(keypoints) < 10:
            return {"events": [], "error": "帧数不足，需要至少 10 帧"}
        fps = 30.0
        if timestamps and len(timestamps) >= 2:
            intervals = [timestamps[i] - timestamps[i-1] for i in range(1, len(timestamps))]
            avg_interval = sum(intervals) / len(intervals) if intervals else 1/30
            fps = 1.0 / avg_interval if avg_interval > 0 else 30.0
        try:
            result = self.analyze_gait_cycle(keypoints, timestamps)
            events = result.get("gait_events", [])
            self._analysis_cache[patient_id] = result
            return {"events": events, "cycle_count": result.get("spatiotemporal_params", {}).get("num_cycles", 0)}
        except Exception as e:
            logger.error("步态事件检测失败: %s", e)
            return {"events": [], "error": str(e)}

    def process_gait_frame(
        self,
        patient_id: str,
        gait_observations: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """处理单帧步态观测数据，返回实时步态相位信息。"""
        event = gait_observations.get("event", "data")
        frame_data = gait_observations.get("frame_data", {})
        if event == "data":
            return {
                "patient_id": patient_id,
                "gait_phase": frame_data.get("phase", "unknown"),
                "step_count": frame_data.get("step_count", 0),
                "cadence": frame_data.get("cadence", 0),
                "stance_swing_ratio": frame_data.get("stance_swing_ratio", 0.6),
                "timestamp": gait_observations.get("timestamp"),
            }
        elif event == "phase_transition":
            return {
                "patient_id": patient_id,
                "gait_phase": frame_data.get("new_phase", "unknown"),
                "previous_phase": frame_data.get("previous_phase", "unknown"),
                "trigger_reason": frame_data.get("trigger_reason", "automatic"),
            }
        return None

    def get_detailed_analysis(
        self,
        patient_id: str,
        include_events: bool = True,
    ) -> Dict[str, Any]:
        """获取患者的详细步态分析结果。"""
        result = self._analysis_cache.get(patient_id)
        if result:
            if not include_events:
                result = {k: v for k, v in result.items() if k != "gait_events"}
            return result
        if self.memory_system:
            try:
                cached = self.memory_system.get_data(f"gait_analysis:{patient_id}")
                if cached:
                    if not include_events:
                        cached = {k: v for k, v in cached.items() if k != "gait_events"}
                    return cached
            except Exception:
                pass
        return {"status": "no_data", "message": "未找到该患者的步态分析数据"}

    def get_gait_trends(self, patient_id: str) -> Dict[str, Any]:
        """获取患者步态参数的变化趋势。"""
        trends: Dict[str, Any] = {
            "patient_id": patient_id, "parameters": {},
            "overall_trend": "insufficient_data",
        }
        if self.memory_system:
            try:
                history = self.memory_system.get_rehab_measurements(patient_id, limit=100)
                gait_params = ["step_length", "cadence", "walking_speed", "stance_ratio"]
                for param in gait_params:
                    values = [m.get(param) for m in history if m.get(param) is not None]
                    if len(values) >= 3:
                        avg_first = sum(values[:3]) / 3
                        avg_last = sum(values[-3:]) / 3
                        change_pct = (avg_last - avg_first) / max(avg_first, 0.01) * 100
                        trends["parameters"][param] = {
                            "values": values, "avg_first": round(avg_first, 2),
                            "avg_last": round(avg_last, 2),
                            "change_pct": round(change_pct, 1),
                            "trend": "improving" if change_pct > 5 else "declining" if change_pct < -5 else "stable",
                        }
                if trends["parameters"]:
                    improving = sum(1 for p in trends["parameters"].values() if p["trend"] == "improving")
                    declining = sum(1 for p in trends["parameters"].values() if p["trend"] == "declining")
                    trends["overall_trend"] = "improving" if improving > declining else "declining" if declining > improving else "stable"
            except Exception as e:
                logger.error("获取步态趋势失败: %s", e)
        return trends


# ============================================================================ #
# 便捷函数
# ============================================================================ #

def quick_gait_analysis(
    pose_sequence: List[List[Dict[str, float]]],
    timestamps: Optional[List[float]] = None,
    leg_length_left_cm: Optional[float] = None,
    leg_length_right_cm: Optional[float] = None,
) -> Dict[str, Any]:
    """快捷步态分析 — 一行调用完成全部分析。

    Args:
        pose_sequence: 姿态帧序列
        timestamps: 时间戳 (可选)
        leg_length_left_cm: 左腿长 (可选)
        leg_length_right_cm: 右腿长 (可选)

    Returns:
        完整步态分析结果
    """
    analyzer = GaitAnalyzer(
        leg_length_left_cm=leg_length_left_cm,
        leg_length_right_cm=leg_length_right_cm,
    )
    return analyzer.analyze_gait_cycle(pose_sequence, timestamps)


def extract_gait_summary_for_rehab_agent(
    analysis_result: Dict[str, Any],
) -> Dict[str, Any]:
    """从完整分析结果中提取康复评估智能体所需的步态参数字典。

    此格式与 RehabAssessmentAgent._simple_gait_assessment 的输入兼容。

    Args:
        analysis_result: analyze_gait_cycle() 的返回

    Returns:
        简化但完整的步态参数字典
    """
    sp = analysis_result.get("spatiotemporal_params", {})
    sym = analysis_result.get("symmetry_indices", {})
    var = analysis_result.get("variability_metrics", {})
    score = analysis_result.get("gait_profile_score", {})

    return {
        "avg_step_length_cm": sp.get("avg_step_length_cm", 0),
        "stride_length_cm": sp.get("avg_stride_length_cm", 0),
        "step_length_symmetry_index": sym.get("step_length_symmetry_index", 0),
        "avg_step_time_s": sp.get("avg_step_time_s", 0),
        "avg_stride_time_s": sp.get("avg_stride_time_s", 0),
        "estimated_cadence_steps_per_min": sp.get("avg_cadence_steps_per_min", 0),
        "cadence_variability_cv_pct": var.get("step_time_cv_pct", 0),
        "stance_swing_ratio": round(sp.get("stance_phase_pct", 60) / 100.0, 3),
        "single_support_time_s": sp.get("single_limb_support_pct", 40) / 100.0 * sp.get("avg_stride_time_s", 0),
        "swing_time_s": sp.get("swing_phase_pct", 40) / 100.0 * sp.get("avg_stride_time_s", 0),
        "stance_time_s": sp.get("stance_phase_pct", 60) / 100.0 * sp.get("avg_stride_time_s", 0),
        "double_support_time_s": sp.get("double_support_pct", 10) / 100.0 * sp.get("avg_stride_time_s", 0),
        "stance_time_symmetry_index": sym.get("stance_time_symmetry_index", 0),
        "step_time_symmetry_index": sym.get("step_time_symmetry_index", 0),
        "walking_speed_m_s": sp.get("walking_speed_m_s", 0),
        "gait_quality_score": score.get("total_score", 50),
        "gait_pattern": analysis_result.get("gait_pattern", {}).get("primary_pattern", "normal"),
        "step_width_cm": sp.get("avg_step_width_cm", 8),
        "foot_clearance_cm": (
            analysis_result.get("gait_pattern", {})
            .get("key_findings", {})
            .get("foot_clearance_cm", 1.5)
        ),
        "swing_time_symmetry_index": sym.get("swing_time_symmetry_index", 0),
        "total_cycles": sp.get("num_cycles", 0),
        "frame_count": analysis_result.get("metadata", {}).get("frame_count", 0),
        "estimated_fps": analysis_result.get("metadata", {}).get("fps", 30.0),
        "normal_reference": dict(GAIT_NORMATIVE),
    }
