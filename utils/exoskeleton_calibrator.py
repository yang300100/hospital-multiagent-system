#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
外骨骼校准引擎 — 扭矩辅助计算、校准配置生成、安全验证、增量调整

集成 pose_analyzer 中的 JOINT_NORMALS / GAIT_NORMALS 标准参考值，
提供基于 ROM 缺损的辅助扭矩计算及完整的校准配置文件管理。

使用示例:
    from utils.exoskeleton_calibrator import (
        ExoskeletonCalibrator,
        CalibrationProfile,
        EXOSKELETON_PRESETS,
        PHYSIOLOGICAL_TORQUE_LIMITS,
    )

    calibrator = ExoskeletonCalibrator()
    torque_map = calibrator.calculate_torque_assist(
        joint_angles={"knee_right_flexion": 95.0, "hip_right_flexion": 85.0},
        patient_profile={"age": 65, "weight_kg": 72, "condition": "stroke", "severity": "moderate"},
    )
    profile = calibrator.generate_calibration_profile("P001", assessment_data)
    ok, warnings = calibrator.validate_calibration(profile)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# 从 pose_analyzer 导入正常参考值 (含降级方案)
# --------------------------------------------------------------------------- #
try:
    from utils.pose_analyzer import GAIT_NORMALS as _GAIT_NORMALS, JOINT_NORMALS as _JOINT_NORMALS
except ImportError:
    _JOINT_NORMALS: Dict[str, Dict[str, float]] = {
        "shoulder": {
            "flexion": 180.0, "extension": 45.0,
            "abduction": 180.0, "adduction": 30.0,
            "internal_rotation": 70.0, "external_rotation": 90.0,
        },
        "elbow": {
            "flexion": 145.0, "extension": 0.0,
        },
        "hip": {
            "flexion": 120.0, "extension": 20.0,
            "abduction": 45.0, "adduction": 20.0,
            "internal_rotation": 40.0, "external_rotation": 45.0,
        },
        "knee": {
            "flexion": 135.0, "extension": 0.0,
        },
        "ankle": {
            "dorsiflexion": 20.0, "plantarflexion": 50.0,
            "inversion": 30.0, "eversion": 15.0,
        },
        "trunk": {
            "flexion": 60.0, "extension": 25.0,
            "lateral_flexion": 35.0,
        },
        "neck": {
            "flexion": 45.0, "extension": 45.0,
            "rotation": 70.0, "lateral_flexion": 40.0,
        },
    }
    _GAIT_NORMALS: Dict[str, float] = {
        "step_length_cm": 60.0,
        "stride_length_cm": 120.0,
        "cadence_steps_per_min": 100.0,
        "stance_swing_ratio": 0.6,
        "walking_speed_m_s": 1.3,
        "step_time_s": 0.6,
        "stride_time_s": 1.2,
        "single_support_time_s": 0.4,
        "double_support_time_s": 0.2,
        "cadence_variability_cv": 3.0,
        "symmetry_index_ideal": 0.0,
    }

JOINT_NORMALS: Dict[str, Dict[str, float]] = _JOINT_NORMALS
GAIT_NORMALS: Dict[str, float] = _GAIT_NORMALS

logger = logging.getLogger("Hospital-MultiAgent-System")

# ============================================================================ #
# 生理安全限值 — 绝对不能超出的关节扭矩上限 (Nm)
#
# 数据来源: ISO 13482:2014 个人护理机器人安全标准、生物力学文献、
#          以及外骨骼临床研究报告中的安全边界。
#          单位为牛顿米 (Nm)，成人标准参考值。
# ============================================================================ #
PHYSIOLOGICAL_TORQUE_LIMITS: Dict[str, Dict[str, float]] = {
    "hip": {
        "flexion": 200.0,
        "extension": 150.0,
        "abduction": 120.0,
        "adduction": 90.0,
        "internal_rotation": 60.0,
        "external_rotation": 60.0,
    },
    "knee": {
        "flexion": 150.0,
        "extension": 120.0,
    },
    "ankle": {
        "dorsiflexion": 60.0,
        "plantarflexion": 120.0,
        "inversion": 40.0,
        "eversion": 30.0,
    },
    "shoulder": {
        "flexion": 80.0,
        "extension": 60.0,
        "abduction": 70.0,
        "adduction": 50.0,
        "internal_rotation": 40.0,
        "external_rotation": 40.0,
    },
    "elbow": {
        "flexion": 50.0,
        "extension": 40.0,
    },
    "trunk": {
        "flexion": 120.0,
        "extension": 100.0,
        "lateral_flexion": 80.0,
    },
}

# ============================================================================ #
# 安全解剖 ROM 范围 (度) — min/max，保守取值，在此范围外的运动被视为危险
# ============================================================================ #
SAFE_ROM_BOUNDS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "hip": {
        "flexion": (0.0, 130.0),
        "extension": (-5.0, 30.0),
        "abduction": (0.0, 55.0),
        "adduction": (0.0, 30.0),
        "internal_rotation": (0.0, 50.0),
        "external_rotation": (0.0, 55.0),
    },
    "knee": {
        "flexion": (0.0, 140.0),
        "extension": (-10.0, 5.0),
    },
    "ankle": {
        "dorsiflexion": (0.0, 30.0),
        "plantarflexion": (0.0, 60.0),
        "inversion": (0.0, 40.0),
        "eversion": (0.0, 25.0),
    },
    "shoulder": {
        "flexion": (0.0, 190.0),
        "extension": (0.0, 60.0),
        "abduction": (0.0, 190.0),
        "adduction": (0.0, 50.0),
        "internal_rotation": (0.0, 80.0),
        "external_rotation": (0.0, 100.0),
    },
    "elbow": {
        "flexion": (0.0, 150.0),
        "extension": (-10.0, 10.0),
    },
}

# ============================================================================ #
# 外骨骼模型预设 — 常见外骨骼构型及其默认参数
# ============================================================================ #
EXOSKELETON_PRESETS: Dict[str, Dict[str, Any]] = {
    "hip-knee": {
        "label": "髋-膝双关节外骨骼",
        "joints": ["hip", "knee"],
        "sides": ["left", "right"],
        "degrees_of_freedom_per_joint": 1,  # 矢状面屈伸
        "default_assist_gain": {
            "hip": 0.5,
            "knee": 0.6,
        },
        "default_gait_triggers": {
            "hip_flexion_stance_to_swing": 15.0,
            "knee_flexion_loading_response": 20.0,
            "knee_extension_mid_stance": 5.0,
        },
        "default_torque_limits": {
            "hip": 80.0,
            "knee": 60.0,
        },
        "typical_mass_kg": 6.5,
        "battery_life_hours": 4.0,
    },
    "knee-only": {
        "label": "膝关节外骨骼",
        "joints": ["knee"],
        "sides": ["left", "right"],
        "degrees_of_freedom_per_joint": 1,
        "default_assist_gain": {
            "knee": 0.7,
        },
        "default_gait_triggers": {
            "knee_flexion_loading_response": 15.0,
            "knee_extension_mid_stance": 5.0,
            "knee_flexion_swing": 60.0,
        },
        "default_torque_limits": {
            "knee": 50.0,
        },
        "typical_mass_kg": 3.2,
        "battery_life_hours": 6.0,
    },
    "full-leg": {
        "label": "全腿外骨骼 (髋-膝-踝)",
        "joints": ["hip", "knee", "ankle"],
        "sides": ["left", "right"],
        "degrees_of_freedom_per_joint": 1,
        "default_assist_gain": {
            "hip": 0.65,
            "knee": 0.55,
            "ankle": 0.5,
        },
        "default_gait_triggers": {
            "hip_flexion_stance_to_swing": 15.0,
            "knee_flexion_loading_response": 20.0,
            "knee_extension_mid_stance": 5.0,
            "ankle_dorsiflexion_stance": 10.0,
            "ankle_plantarflexion_pushoff": 20.0,
        },
        "default_torque_limits": {
            "hip": 100.0,
            "knee": 80.0,
            "ankle": 70.0,
        },
        "typical_mass_kg": 9.5,
        "battery_life_hours": 3.0,
    },
    "upper-limb": {
        "label": "上肢外骨骼 (肩-肘)",
        "joints": ["shoulder", "elbow"],
        "sides": ["left", "right"],
        "degrees_of_freedom_per_joint": 2,  # 矢状面屈伸 + 冠状面外展/内收
        "default_assist_gain": {
            "shoulder": 0.4,
            "elbow": 0.5,
        },
        "default_gait_triggers": {},  # 上肢无步态触发
        "default_torque_limits": {
            "shoulder": 40.0,
            "elbow": 25.0,
        },
        "typical_mass_kg": 3.8,
        "battery_life_hours": 5.0,
    },
}

# ============================================================================ #
# 严重度因子 — 基于临床严重度等级的扭矩放大系数
# ============================================================================ #
SEVERITY_FACTORS: Dict[str, float] = {
    "mild": 0.6,
    "moderate": 0.85,
    "severe": 1.0,
    "profound": 1.2,
    "acute": 0.5,      # 急性期, 低辅助以促进神经可塑性
    "subacute": 0.75,
    "chronic": 1.0,
}

# ============================================================================ #
# 年龄衰减系数 — 老年人扭矩辅助的安全衰减
# ============================================================================ #
def age_attenuation_factor(age: float) -> float:
    """
    基于年龄计算扭矩衰减系数。

    60岁以下: 1.0
    60-70岁: 线性衰减至 0.85
    70-80岁: 线性衰减至 0.70
    80岁以上: 封顶 0.60

    Args:
        age: 患者年龄

    Returns:
        衰减系数 (0.0-1.0)
    """
    if age < 60.0:
        return 1.0
    if age < 70.0:
        return 1.0 - (age - 60.0) / 10.0 * 0.15
    if age < 80.0:
        return 0.85 - (age - 70.0) / 10.0 * 0.15
    return max(0.4, 0.70 - (age - 80.0) / 20.0 * 0.10)

# ============================================================================ #
# 外骨骼型号枚举
# ============================================================================ #
VALID_EXOSKELETON_MODELS = frozenset(EXOSKELETON_PRESETS.keys())

# ============================================================================ #
# CalibrationProfile — 数据类
# ============================================================================ #
@dataclass
class CalibrationProfile:
    """
    外骨骼校准配置数据类。

    表示一次完整的患者特定外骨骼参数集，可用于加载到
    外骨骼控制器中进行安全操作。

    Attributes:
        patient_id: 患者唯一标识
        exoskeleton_model: 外骨骼型号 (键名，见 EXOSKELETON_PRESETS)
        joint_torque_limits: 各关节最大辅助扭矩 (Nm)
        rom_limits: 各关节安全运动范围 (min_deg, max_deg)
        gait_trigger_angles: 步态相位触发角度阈值
        assist_gain: 各关节辅助增益 (0.0-1.0)
        safety_stop_conditions: 紧急停止条件列表
        patient_specific_params: 患者特异性参数
        calibration_timestamp: 校准生成时间 ISO 格式
        version: 配置版本号
    """

    patient_id: str
    exoskeleton_model: str = ""
    joint_torque_limits: Dict[str, float] = field(default_factory=dict)
    rom_limits: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    gait_trigger_angles: Dict[str, float] = field(default_factory=dict)
    assist_gain: Dict[str, float] = field(default_factory=dict)
    safety_stop_conditions: List[Dict[str, Any]] = field(default_factory=list)
    patient_specific_params: Dict[str, Any] = field(default_factory=dict)
    calibration_timestamp: str = ""
    version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        """将校准配置序列化为字典 (用于 JSON 序列化/存储)。"""
        return {
            "patient_id": self.patient_id,
            "exoskeleton_model": self.exoskeleton_model,
            "joint_torque_limits": dict(self.joint_torque_limits),
            "rom_limits": {k: list(v) for k, v in self.rom_limits.items()},
            "gait_trigger_angles": dict(self.gait_trigger_angles),
            "assist_gain": dict(self.assist_gain),
            "safety_stop_conditions": list(self.safety_stop_conditions),
            "patient_specific_params": dict(self.patient_specific_params),
            "calibration_timestamp": self.calibration_timestamp,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CalibrationProfile":
        """从字典反序列化校准配置。"""
        rom_raw = data.get("rom_limits", {})
        rom_limits = {
            k: (float(v[0]), float(v[1])) for k, v in rom_raw.items()
        }
        return cls(
            patient_id=data.get("patient_id", ""),
            exoskeleton_model=data.get("exoskeleton_model", ""),
            joint_torque_limits={k: float(v) for k, v in data.get("joint_torque_limits", {}).items()},
            rom_limits=rom_limits,
            gait_trigger_angles={k: float(v) for k, v in data.get("gait_trigger_angles", {}).items()},
            assist_gain={k: float(v) for k, v in data.get("assist_gain", {}).items()},
            safety_stop_conditions=list(data.get("safety_stop_conditions", [])),
            patient_specific_params=dict(data.get("patient_specific_params", {})),
            calibration_timestamp=str(data.get("calibration_timestamp", "")),
            version=int(data.get("version", 1)),
        )

    def __repr__(self) -> str:
        return (
            f"CalibrationProfile(patient_id={self.patient_id!r}, "
            f"model={self.exoskeleton_model!r}, "
            f"joints={list(self.joint_torque_limits.keys())}, "
            f"version={self.version})"
        )

# ============================================================================ #
# ExoskeletonCalibrator
# ============================================================================ #
class ExoskeletonCalibrator:
    """
    外骨骼校准引擎。

    功能:
    - 基于 ROM 缺损计算推荐辅助扭矩
    - 生成患者特异性校准配置
    - 验证校准配置的安全边界
    - 根据新评估数据建议增量调整

    所有角度输入以度为单位, 扭矩以牛顿米 (Nm) 为单位。
    """

    # 常量引用 (外部可见)
    JOINT_NORMALS: Dict[str, Dict[str, float]] = JOINT_NORMALS
    GAIT_NORMALS: Dict[str, float] = GAIT_NORMALS
    PHYSIOLOGICAL_TORQUE_LIMITS: Dict[str, Dict[str, float]] = PHYSIOLOGICAL_TORQUE_LIMITS
    SAFE_ROM_BOUNDS: Dict[str, Dict[str, Tuple[float, float]]] = SAFE_ROM_BOUNDS
    EXOSKELETON_PRESETS: Dict[str, Dict[str, Any]] = EXOSKELETON_PRESETS
    SEVERITY_FACTORS: Dict[str, float] = SEVERITY_FACTORS

    def __init__(
        self,
        memory_system: Optional[Any] = None,
        settings: Optional[Any] = None,
    ) -> None:
        """初始化外骨骼校准器。

        Args:
            memory_system: MemorySystem 实例（用于持久化校准配置）
            settings: Settings 配置实例
        """
        self.memory_system = memory_system
        self.settings = settings
        # 深拷贝扭矩限值，避免修改模块级全局常量
        import copy as _copy
        self.torque_limits = _copy.deepcopy(PHYSIOLOGICAL_TORQUE_LIMITS)
        # 从 settings 加载扭矩限值覆盖（如果存在），仅修改实例副本
        if settings is not None:
            try:
                for joint_name in ("hip", "knee", "ankle", "shoulder", "elbow"):
                    key = f"exoskeleton_torque_{joint_name}_max"
                    override = getattr(settings, key, None)
                    if override is not None and joint_name in self.torque_limits:
                        self.torque_limits[joint_name]["max_assist"] = float(override)
            except Exception:
                pass
        logger.info("ExoskeletonCalibrator 初始化完成")

    # ================================================================== #
    # 扭矩辅助计算
    # ================================================================== #

    def calculate_torque_assist(
        self,
        joint_angles: Dict[str, float],
        patient_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        根据关节角度与 ROM 缺损计算各关节的推荐辅助扭矩水平。

        ROM 缺损 = (正常 ROM - 实测关节活动范围), 辅助扭矩与缺损成正比。

        Args:
            joint_angles: 关节角度字典, 键格式如 "hip_right_flexion",
                          "knee_left_flexion", "ankle_right_dorsiflexion" 等。
                          格式: "{joint}_{side}_{movement}", 值为角度 (度)。
            patient_profile: 患者信息字典，可包含:
                - age (float): 年龄
                - weight_kg (float): 体重 (kg)
                - height_cm (float): 身高 (cm)
                - condition (str): 诊断 ("stroke", "sci", "ms", "parkinsons", ...)
                - severity (str): 严重度 ("mild", "moderate", "severe", "profound")
                - phase (str): 康复阶段 ("acute", "subacute", "chronic")
                - affected_side (str): 患侧 ("left", "right", "bilateral")
                - spasticity (Optional[str]): 痉挛等级 ("none", "mild", "moderate", "severe")
                - exoskeleton_model (str): 外骨骼型号

        Returns:
            包含以下键的字典:
            - torque_recommendations: {joint_key: torque_nm} 每关节推荐扭矩
            - rom_deficit: {joint_key: deficit_deg} ROM 缺损值
            - assist_gains: {joint_key: gain} 辅助增益
            - normal_reference: 使用的正常参考值
            - applied_factors: 应用的缩放因子
        """
        patient_profile = patient_profile or {}
        result: Dict[str, Any] = {
            "torque_recommendations": {},
            "rom_deficit": {},
            "assist_gains": {},
            "normal_reference": {},
            "applied_factors": {},
        }

        # ---- 计算患者综合衰减因子 ----
        severity = patient_profile.get("severity", "moderate")
        phase = patient_profile.get("phase", "chronic")
        age = patient_profile.get("age", 50.0)
        weight_kg = patient_profile.get("weight_kg", 70.0)
        spasticity = patient_profile.get("spasticity", "none")

        # 严重度因子
        sev_factor = SEVERITY_FACTORS.get(severity, SEVERITY_FACTORS.get("moderate", 0.85))
        # 康复阶段因子
        phase_factor = SEVERITY_FACTORS.get(phase, 1.0)
        # 年龄衰减
        age_factor = age_attenuation_factor(float(age))
        # 体重缩放 (以 70kg 为基准: weight/70 线性缩放, clamp [0.5, 1.5])
        weight_factor = max(0.5, min(1.5, float(weight_kg) / 70.0))
        # 痉挛惩罚因子 (痉挛患者需降低辅助以避免诱发牵张反射)
        spasticity_map = {"none": 1.0, "mild": 0.85, "moderate": 0.65, "severe": 0.45}
        spasticity_factor = spasticity_map.get(str(spasticity).lower(), 1.0)

        # 综合衰减因子
        combined_decay = sev_factor * phase_factor * age_factor * weight_factor * spasticity_factor

        result["applied_factors"] = {
            "severity": sev_factor,
            "phase": phase_factor,
            "age": age_factor,
            "weight": weight_factor,
            "spasticity": spasticity_factor,
            "combined_decay": round(combined_decay, 4),
        }

        # ---- 解析每个关节角度 ----
        for angle_key, measured_angle in joint_angles.items():
            # 解析键: "{joint}_{side}_{movement}"
            parsed = self._parse_angle_key(angle_key)
            if parsed is None:
                logger.warning(f"无法解析关节角度键: {angle_key!r}")
                continue

            joint, side, movement = parsed

            # 查找正常 ROM 参考值
            normals = JOINT_NORMALS.get(joint)
            if normals is None:
                logger.warning(f"未知关节: {joint!r}")
                continue

            # 尝试精确匹配运动名称
            normal_max = normals.get(movement)
            if normal_max is None:
                # 尝试通过近似匹配 (如 flexion 匹配)
                normal_max = self._find_closest_movement(joint, movement)

            if normal_max is None or normal_max <= 0:
                logger.debug(f"无正常参考值: {joint}.{movement}")
                continue

            # 计算 ROM 缺损
            # 对于屈曲类运动: 缺损 = normal_max - measured
            # clamp 缺损到 [0, normal_max]
            rom_deficit = max(0.0, min(normal_max, normal_max - measured_angle))

            # 缺损比例 (0-1)
            deficit_ratio = rom_deficit / normal_max if normal_max > 0 else 0.0

            # ---- 计算基础扭矩 ----
            # 基础扭矩 = 正常最大扭矩 * 缺损比例
            torque_limits = self.torque_limits.get(joint, {})
            base_torque_max = torque_limits.get(movement)
            if base_torque_max is None:
                base_torque_max = torque_limits.get(
                    self._map_to_primary_movement(movement), 30.0
                )

            raw_torque = base_torque_max * deficit_ratio

            # w 应用综合衰减因子
            adjusted_torque = raw_torque * combined_decay

            # 应用最小阈值 (缺损太小则不提供辅助)
            if deficit_ratio < 0.05:
                adjusted_torque = 0.0

            # 为患侧增加额外增益 (如果指定了患侧)
            affected_side = patient_profile.get("affected_side", "")
            side_boost = 1.0
            if affected_side in ("bilateral", side):
                side_boost = 1.15
            adjusted_torque *= side_boost

            # 存储结果
            result["torque_recommendations"][angle_key] = round(adjusted_torque, 2)
            result["rom_deficit"][angle_key] = round(rom_deficit, 1)
            result["assist_gains"][angle_key] = round(deficit_ratio * combined_decay, 4)
            result["normal_reference"][angle_key] = normal_max

        return result

    # ================================================================== #
    # 生成校准配置
    # ================================================================== #

    def generate_calibration_profile(
        self,
        patient_id: str,
        assessment_data: Optional[Dict[str, Any]] = None,
        joint_filter: Optional[str] = None,
        exo_model: Optional[str] = None,
    ) -> CalibrationProfile:
        """
        根据患者评估数据生成完整的外骨骼校准参数集。

        Args:
            patient_id: 患者唯一标识
            assessment_data: 评估数据字典（可选），期望包含:
                - joint_measurements (Dict): 关节 ROM 测量值
                - gait_parameters (Dict, optional): 步态分析参数
                - patient_info (Dict): 患者人口学及诊断信息
                - exoskeleton_model (str, optional): 外骨骼型号
                   (\"hip-knee\", \"knee-only\", \"full-leg\", \"upper-limb\")
            joint_filter: 可选，只校准特定关节（如 "knee", "hip"）
            exo_model: 可选，外骨骼型号（覆盖 assessment_data 中的值）

        Returns:
            CalibrationProfile 实例
        """
        import datetime as dt

        # 处理 assessment_data 为 None 的情况
        if assessment_data is None:
            assessment_data = {}
            # 如果 MemorySystem 可用，尝试加载历史数据
            if self.memory_system:
                try:
                    cached = self.memory_system.get_data(f"exo_assessment:{patient_id}")
                    if cached and isinstance(cached, dict):
                        assessment_data = cached
                except Exception:
                    pass

        joint_measurements: Dict[str, float] = assessment_data.get("joint_measurements", {})
        gait_params: Dict[str, Any] = assessment_data.get("gait_parameters", {})
        patient_info: Dict[str, Any] = assessment_data.get("patient_info", {})
        # exo_model 参数优先于 assessment_data 中的值
        exoskeleton_model: str = exo_model or assessment_data.get(
            "exoskeleton_model",
            patient_info.get("exoskeleton_model", "full-leg"),
        )

        if exoskeleton_model not in VALID_EXOSKELETON_MODELS:
            logger.warning(
                f"未知外骨骼型号 {exoskeleton_model!r}, 回退至 'full-leg'"
            )
            exoskeleton_model = "full-leg"

        preset = EXOSKELETON_PRESETS[exoskeleton_model]

        # 如果指定了 joint_filter，只校准目标关节
        if joint_filter:
            filtered_joints = [j for j in preset["joints"]
                               if j.lower() == joint_filter.lower() or joint_filter.lower() in j.lower()]
            if filtered_joints:
                preset = {**preset, "joints": filtered_joints}

        # ---- 1. 计算扭矩辅助 ----
        torque_result = self.calculate_torque_assist(joint_measurements, patient_info)

        # ---- 2. 构建 ROM 限值 ----
        rom_limits: Dict[str, Tuple[float, float]] = {}
        for joint in preset["joints"]:
            safe_bounds = SAFE_ROM_BOUNDS.get(joint, {})
            # 从评估中提取实测 ROM 并适当放宽
            for side in preset["sides"]:
                for movement, bounds in safe_bounds.items():
                    key = f"{joint}_{side}_{movement}"
                    # 如果评估中有该测量值, 使用实际测量 + 20% 余量
                    measured = joint_measurements.get(key)
                    if measured is not None:
                        safe_min = max(bounds[0], float(measured) - 10.0)
                        safe_max = min(bounds[1], float(measured) * 1.2 + 10.0)
                        rom_limits[key] = (round(safe_min, 1), round(safe_max, 1))
                    else:
                        rom_limits[key] = bounds

        # ---- 3. 步态触发角度 ----
        gait_triggers: Dict[str, float] = {}
        default_triggers: Dict[str, float] = preset.get("default_gait_triggers", {})
        if gait_params:
            # 根据实测步态参数调整触发角度
            stance_ratio = gait_params.get("stance_swing_ratio", _GAIT_NORMALS["stance_swing_ratio"])
            cadence = gait_params.get("estimated_cadence_steps_per_min", _GAIT_NORMALS["cadence_steps_per_min"])

            # 步频调整: 步频越高 → 触发时间越早 (角度略小)
            cadence_factor = cadence / _GAIT_NORMALS["cadence_steps_per_min"] if cadence > 0 else 1.0
            cadence_factor = max(0.7, min(1.3, cadence_factor))

            for trigger_name, default_angle in default_triggers.items():
                gait_triggers[trigger_name] = round(default_angle / cadence_factor, 1)

            # 支撑相比率: 如果支撑相偏长, 降低站立中期触发角度以提供更多支持
            if stance_ratio > 0.65:
                for k in gait_triggers:
                    if "stance" in k.lower():
                        gait_triggers[k] = round(gait_triggers[k] * 0.9, 1)
        else:
            gait_triggers = dict(default_triggers)

        # ---- 4. 辅助增益 ----
        assist_gains: Dict[str, float] = {}
        default_gains: Dict[str, float] = preset.get("default_assist_gain", {})
        for joint in preset["joints"]:
            default_gain = default_gains.get(joint, 0.5)
            # 根据该关节的 ROM 缺损调整增益
            joint_deficits = [
                v for k, v in torque_result["rom_deficit"].items()
                if k.startswith(joint)
            ]
            if joint_deficits:
                avg_deficit = sum(joint_deficits) / len(joint_deficits)
                normals = JOINT_NORMALS.get(joint, {})
                # 取该关节某运动的正常值做归一化
                normal_ref = next(iter(normals.values()), 100.0) if normals else 100.0
                deficit_ratio = avg_deficit / normal_ref if normal_ref > 0 else 0.0
                adjusted_gain = default_gain * (1.0 + deficit_ratio * 0.5)
                assist_gains[joint] = round(min(1.0, max(0.05, adjusted_gain)), 3)
            else:
                assist_gains[joint] = default_gain

        # ---- 5. 扭矩限值 ----
        joint_torque_limits: Dict[str, float] = {}
        default_torque_limits: Dict[str, float] = preset.get("default_torque_limits", {})
        for joint in preset["joints"]:
            joint_torque_limits[joint] = default_torque_limits.get(joint, 60.0)

        # ---- 6. 安全停止条件 ----
        safety_stops = self._build_safety_stop_conditions(
            patient_id, exoskeleton_model, preset, rom_limits, joint_torque_limits
        )

        # ---- 7. 患者特异性参数 ----
        patient_params: Dict[str, Any] = {
            "age": patient_info.get("age"),
            "weight_kg": patient_info.get("weight_kg"),
            "height_cm": patient_info.get("height_cm"),
            "condition": patient_info.get("condition"),
            "severity": patient_info.get("severity"),
            "phase": patient_info.get("phase"),
            "affected_side": patient_info.get("affected_side"),
            "spasticity": patient_info.get("spasticity"),
            "exoskeleton_model_name": preset.get("label", exoskeleton_model),
            "exoskeleton_mass_kg": preset.get("typical_mass_kg"),
            "torque_assist_details": torque_result["torque_recommendations"],
            "applied_factors": torque_result["applied_factors"],
        }
        # 去除 None 值
        patient_params = {k: v for k, v in patient_params.items() if v is not None}

        # ---- 组装配置 ----
        profile = CalibrationProfile(
            patient_id=patient_id,
            exoskeleton_model=exoskeleton_model,
            joint_torque_limits=joint_torque_limits,
            rom_limits=rom_limits,
            gait_trigger_angles=gait_triggers,
            assist_gain=assist_gains,
            safety_stop_conditions=safety_stops,
            patient_specific_params=patient_params,
            calibration_timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
            version=1,
        )

        logger.info(f"为患者 {patient_id} 生成校准配置 (型号={exoskeleton_model})")
        return profile

    # ================================================================== #
    # 校准验证
    # ================================================================== #

    def validate_calibration(
        self,
        profile: CalibrationProfile,
        safety_limits: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, List[str]]:
        """
        验证校准配置是否在所有安全限制范围内。

        检查项:
        1. 关节扭矩不超过生理上限
        2. ROM 限值在安全解剖范围内
        3. 步态触发角度时序正确
        4. 辅助增益在 [0, 1] 区间内
        5. 安全停止条件已正确定义
        6. 外骨骼型号有效

        Args:
            profile: 待验证的 CalibrationProfile
            safety_limits: 可选的自定义安全限制, 覆盖默认值。
                           格式: {"max_torque_nm": float, "rom_margin_deg": float}

        Returns:
            (is_valid, warnings) — is_valid 为 True 表示无严重违规,
            warnings 列出所有提示/警告信息。
        """
        warnings: List[str] = []
        is_valid = True

        max_torque_override = (
            safety_limits.get("max_torque_nm") if safety_limits else None
        )
        rom_margin = (
            safety_limits.get("rom_margin_deg", 5.0) if safety_limits else 5.0
        )

        # ---- 1. 检查患者 ID ----
        if not profile.patient_id or not profile.patient_id.strip():
            warnings.append("缺少患者 ID: calibration_profile.patient_id 为空")
            is_valid = False

        # ---- 2. 检查外骨骼型号 ----
        if profile.exoskeleton_model not in VALID_EXOSKELETON_MODELS:
            warnings.append(
                f"未知外骨骼型号: {profile.exoskeleton_model!r}; "
                f"有效值: {sorted(VALID_EXOSKELETON_MODELS)}"
            )
            is_valid = False

        # ---- 3. 检查关节扭矩限值 ----
        for joint, torque_nm in profile.joint_torque_limits.items():
            physio = self.torque_limits.get(joint)
            if physio is None:
                warnings.append(f"关节 {joint!r} 无生理参考数据, 无法验证扭矩限值")
                continue

            # 选择该关节扭矩最大的运动作为参考上限
            max_physio_torque = max(physio.values()) if physio else 100.0

            if torque_nm > max_physio_torque:
                warnings.append(
                    f"关节 {joint} 扭矩限值 {torque_nm} Nm 超过生理上限 "
                    f"{max_physio_torque} Nm"
                )
                is_valid = False

            if max_torque_override is not None and torque_nm > max_torque_override:
                warnings.append(
                    f"关节 {joint} 扭矩限值 {torque_nm} Nm 超过自定义限制 "
                    f"{max_torque_override} Nm"
                )
                is_valid = False

        # ---- 4. 检查 ROM 限值 ----
        for rom_key, (rom_min, rom_max) in profile.rom_limits.items():
            parsed = self._parse_angle_key(rom_key)
            if parsed is None:
                warnings.append(f"无法解析 ROM 键格式: {rom_key!r}")
                is_valid = False
                continue

            joint, side, movement = parsed
            safe_bounds = SAFE_ROM_BOUNDS.get(joint, {}).get(movement)

            if safe_bounds is None:
                warnings.append(
                    f"关节 {joint}.{movement} 无安全 ROM 参考数据, "
                    f"跳过范围校验"
                )
                continue

            safe_min, safe_max = safe_bounds

            # 允许 rom_margin 度的扩展余量 (如康复需求可能导致短期超出)
            effective_safe_min = safe_min - rom_margin
            effective_safe_max = safe_max + rom_margin

            if rom_min < effective_safe_min:
                warnings.append(
                    f"ROM 下限违规: {rom_key} min={rom_min} deg, "
                    f"安全下限={safe_min} deg (含余量={effective_safe_min})"
                )
                is_valid = False

            if rom_max > effective_safe_max:
                warnings.append(
                    f"ROM 上限违规: {rom_key} max={rom_max} deg, "
                    f"安全上限={safe_max} deg (含余量={effective_safe_max})"
                )
                is_valid = False

            if rom_min >= rom_max:
                warnings.append(
                    f"ROM 范围无效: {rom_key} min={rom_min} >= max={rom_max}"
                )
                is_valid = False

        # ---- 5. 检查辅助增益 ----
        for joint, gain in profile.assist_gain.items():
            if not (0.0 <= gain <= 1.0):
                warnings.append(
                    f"辅助增益越界: {joint}={gain} (应在 [0.0, 1.0] 范围内)"
                )
                is_valid = False
            if gain > 0.95:
                warnings.append(
                    f"辅助增益偏高: {joint}={gain} (接近上限, 可能导致依赖)"
                )

        # ---- 6. 检查步态触发角度 ----
        for trigger_name, angle in profile.gait_trigger_angles.items():
            if angle < 0.0 or angle > 180.0:
                warnings.append(
                    f"步态触发角度异常: {trigger_name}={angle} deg"
                )
                is_valid = False

        # ---- 7. 检查安全停止条件 ----
        if not profile.safety_stop_conditions:
            warnings.append("安全停止条件列表为空 — 强烈建议定义至少一个停止条件")
            is_valid = False
        else:
            # 验证每个停止条件结构
            for idx, condition in enumerate(profile.safety_stop_conditions):
                if not isinstance(condition, dict):
                    warnings.append(f"安全停止条件 #{idx} 不是字典类型")
                    is_valid = False
                    continue
                if "condition" not in condition:
                    warnings.append(f"安全停止条件 #{idx} 缺少 'condition' 字段")
                    is_valid = False
                required_fields = {"condition", "action", "severity"}
                missing = required_fields - set(condition.keys())
                if missing:
                    warnings.append(
                        f"安全停止条件 #{idx} 缺少字段: {missing}"
                    )
                    is_valid = False

        # ---- 8. 检查患者特异性参数 ----
        required_patient_params = {"condition", "severity"}
        existing = set(profile.patient_specific_params.keys())
        missing_params = required_patient_params - existing
        if missing_params:
            warnings.append(
                f"患者特异性参数缺少推荐字段: {missing_params} (非致命)"
            )

        return is_valid, warnings

    # ================================================================== #
    # 增量调整建议
    # ================================================================== #

    def suggest_adjustment(
        self,
        current_profile: CalibrationProfile,
        new_assessment: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        将当前校准配置与新评估数据对比，生成增量调整建议。

        此方法不会修改 current_profile，仅返回推荐变更。

        Args:
            current_profile: 当前患者的校准配置
            new_assessment: 新的评估数据 (格式同 generate_calibration_profile)

        Returns:
            含调整建议的字典:
            - profile_changes: 建议的配置变更
            - rationale: 每项变更的理由
            - severity_flag: "info" / "warning" / "critical"
            - recommended_recalibration: 是否需要全量重新校准
        """
        joint_measurements: Dict[str, float] = new_assessment.get("joint_measurements", {})
        gait_params: Dict[str, Any] = new_assessment.get("gait_parameters", {})
        patient_info: Dict[str, Any] = new_assessment.get("patient_info", {})
        exoskeleton_model: str = new_assessment.get(
            "exoskeleton_model", current_profile.exoskeleton_model
        )

        result: Dict[str, Any] = {
            "profile_changes": {},
            "rationale": [],
            "severity_flag": "info",
            "recommended_recalibration": False,
        }

        # ---- 1. 重新计算扭矩辅助并对比 ----
        new_torque_result = self.calculate_torque_assist(joint_measurements, patient_info)
        new_torques: Dict[str, float] = new_torque_result["torque_recommendations"]
        old_torques: Dict[str, float] = current_profile.patient_specific_params.get(
            "torque_assist_details", {}
        )

        torque_changes: Dict[str, Dict[str, float]] = {}
        for key, new_val in new_torques.items():
            old_val = old_torques.get(key, 0.0)
            if abs(new_val - old_val) > 1.0:  # 1 Nm 阈值过滤微小波动
                direction = "increase" if new_val > old_val else "decrease"
                torque_changes[key] = {
                    "from": round(old_val, 2),
                    "to": round(new_val, 2),
                    "delta": round(new_val - old_val, 2),
                    "direction": direction,
                }
                rationale = (
                    f"关节 {key}: 扭矩 {direction} "
                    f"{abs(new_val - old_val):.1f} Nm "
                    f"(ROM 缺损: {new_torque_result['rom_deficit'].get(key, 0):.1f} deg)"
                )
                result["rationale"].append(rationale)

        if torque_changes:
            result["profile_changes"]["torque_recommendations"] = torque_changes

        # ---- 2. 辅助增益调整 ----
        preset = EXOSKELETON_PRESETS.get(exoskeleton_model, EXOSKELETON_PRESETS["full-leg"])
        gain_changes: Dict[str, Dict[str, float]] = {}
        default_gains: Dict[str, float] = preset.get("default_assist_gain", {})

        for joint, default_gain in default_gains.items():
            current_gain = current_profile.assist_gain.get(joint, default_gain)

            # 计算新建议增益
            joint_deficits = [
                v for k, v in new_torque_result["rom_deficit"].items()
                if k.startswith(joint)
            ]
            if joint_deficits:
                avg_deficit = sum(joint_deficits) / len(joint_deficits)
                normals = JOINT_NORMALS.get(joint, {})
                normal_ref = next(iter(normals.values()), 100.0) if normals else 100.0
                deficit_ratio = avg_deficit / normal_ref if normal_ref > 0 else 0.0
                suggested_gain = round(
                    min(1.0, max(0.05, default_gain * (1.0 + deficit_ratio * 0.5))), 3
                )
            else:
                suggested_gain = default_gain

            if abs(suggested_gain - current_gain) > 0.03:
                direction = "increase" if suggested_gain > current_gain else "decrease"
                gain_changes[joint] = {
                    "from": round(current_gain, 3),
                    "to": suggested_gain,
                    "delta": round(suggested_gain - current_gain, 3),
                    "direction": direction,
                }
                result["rationale"].append(
                    f"增益 {joint}: {direction} {abs(suggested_gain - current_gain):.3f}"
                )

        if gain_changes:
            result["profile_changes"]["assist_gain"] = gain_changes

        # ---- 3. ROM 限值调整 ----
        rom_changes: Dict[str, Dict[str, Any]] = {}
        for key, (old_min, old_max) in current_profile.rom_limits.items():
            parsed = self._parse_angle_key(key)
            if parsed is None:
                continue
            joint, side, movement = parsed
            safe_bounds = SAFE_ROM_BOUNDS.get(joint, {}).get(movement)
            if safe_bounds is None:
                continue

            measured = joint_measurements.get(key)
            if measured is None:
                continue

            new_min = max(safe_bounds[0], float(measured) - 10.0)
            new_max = min(safe_bounds[1], float(measured) * 1.2 + 10.0)

            if abs(new_min - old_min) > 5.0 or abs(new_max - old_max) > 5.0:
                rom_changes[key] = {
                    "from": [round(old_min, 1), round(old_max, 1)],
                    "to": [round(new_min, 1), round(new_max, 1)],
                    "delta_min": round(new_min - old_min, 1),
                    "delta_max": round(new_max - old_max, 1),
                    "reason": f"实测角度 {measured} deg, 安全边界调整",
                }

        if rom_changes:
            result["profile_changes"]["rom_limits"] = rom_changes

        # ---- 4. 步态触发角度调整 ----
        if gait_params:
            gait_trigger_changes: Dict[str, Dict[str, float]] = {}
            stance_ratio = gait_params.get("stance_swing_ratio", _GAIT_NORMALS["stance_swing_ratio"])
            cadence = gait_params.get("estimated_cadence_steps_per_min", _GAIT_NORMALS["cadence_steps_per_min"])
            cadence_factor = max(0.7, min(1.3, cadence / _GAIT_NORMALS["cadence_steps_per_min"]))

            for trigger_name, current_val in current_profile.gait_trigger_angles.items():
                default_val = preset.get("default_gait_triggers", {}).get(trigger_name, current_val)
                new_val = round(default_val / cadence_factor, 1)
                if abs(new_val - current_val) > 2.0:
                    gait_trigger_changes[trigger_name] = {
                        "from": round(current_val, 1),
                        "to": new_val,
                        "delta": round(new_val - current_val, 1),
                    }

            if gait_trigger_changes:
                result["profile_changes"]["gait_trigger_angles"] = gait_trigger_changes

        # ---- 5. 确定严重性 ----
        change_count = sum(
            len(changes) for changes in result["profile_changes"].values()
            if isinstance(changes, dict)
        )

        if change_count >= 5 or any(
            abs(c.get("delta", 0)) > 20.0
            for changes_dict in result["profile_changes"].values()
            if isinstance(changes_dict, dict)
            for c in changes_dict.values()
            if isinstance(c, dict) and "delta" in c
        ):
            result["severity_flag"] = "critical"
            result["recommended_recalibration"] = True
        elif change_count >= 3:
            result["severity_flag"] = "warning"
        else:
            result["severity_flag"] = "info"

        if change_count == 0:
            result["rationale"].append("无需调整 — 当前配置与新评估一致")

        return result

    # ================================================================== #
    # 便捷方法
    # ================================================================== #

    def apply_calibration(
        self,
        patient_id: str,
        calibration_id: Optional[str] = None,
        settings: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """应用（激活）一个校准配置。

        将校准配置标记为"已应用"状态，并将配置参数写入 MemorySystem。

        Args:
            patient_id: 患者 ID
            calibration_id: 校准配置 ID（如果为 None 则使用最近生成的）
            settings: 可选的覆盖设置字典

        Returns:
            {"status": "applied", "patient_id": ..., "calibration_id": ...,
             "applied_at": ..., "warnings": [...]}
        """
        import uuid as _uuid
        from datetime import datetime as _dt, timezone as _tz

        cal_id = calibration_id or str(_uuid.uuid4())
        applied_at = _dt.now(_tz.utc).isoformat()
        warnings_list: List[str] = []

        # 如果 MemorySystem 可用，保存已应用的校准
        if self.memory_system:
            try:
                self.memory_system.save_data(
                    f"exo_calibration:{patient_id}",
                    {
                        "calibration_id": cal_id,
                        "applied_at": applied_at,
                        "settings": settings or {},
                        "status": "applied",
                    },
                )
            except Exception as e:
                warnings_list.append(f"保存校准配置失败: {e}")

        logger.info(
            "校准已应用: patient=%s, calibration_id=%s", patient_id, cal_id
        )

        return {
            "status": "applied",
            "patient_id": patient_id,
            "calibration_id": cal_id,
            "applied_at": applied_at,
            "warnings": warnings_list,
        }

    def get_preset_info(self, model_name: str) -> Dict[str, Any]:
        """获取指定外骨骼型号的预设信息。"""
        if model_name not in VALID_EXOSKELETON_MODELS:
            return {"error": f"未知型号: {model_name!r}", "available": sorted(VALID_EXOSKELETON_MODELS)}
        return dict(EXOSKELETON_PRESETS[model_name])

    def list_presets(self) -> List[Dict[str, Any]]:
        """列出所有可用的外骨骼型号预设。"""
        return [
            {"id": name, "label": info["label"], "joints": info["joints"]}
            for name, info in EXOSKELETON_PRESETS.items()
        ]

    # ================================================================== #
    # 内部辅助方法
    # ================================================================== #

    @staticmethod
    def _parse_angle_key(angle_key: str) -> Optional[Tuple[str, str, str]]:
        """
        解析角度键名 "{joint}_{side}_{movement}".

        支持格式:
          "hip_right_flexion"      → ("hip", "right", "flexion")
          "knee_left_extension"    → ("knee", "left", "extension")
          "ankle_right_dorsiflexion" → ("ankle", "right", "dorsiflexion")
          "trunk_flexion"          → ("trunk", "center", "flexion")
          "neck_rotation"          → ("neck", "center", "rotation")

        Returns:
            (joint, side, movement) 或 None
        """
        parts = angle_key.split("_")
        if len(parts) < 2:
            return None

        # 已知关节名
        known_joints = set(JOINT_NORMALS.keys())

        # 尝试从前往后找已知关节
        for i in range(min(3, len(parts))):
            candidate_joint = "_".join(parts[: i + 1])
            if candidate_joint in known_joints:
                remaining = parts[i + 1 :]
                # 检查是否有侧别标识
                if remaining and remaining[0] in ("left", "right"):
                    side = remaining[0]
                    movement = "_".join(remaining[1:]) if len(remaining) > 1 else ""
                else:
                    side = "center"
                    movement = "_".join(remaining)
                return (candidate_joint, side, movement)

        # 回退: 假设两部分结构 "joint_movement"
        if len(parts) == 2 and parts[0] in known_joints:
            return (parts[0], "center", parts[1])

        # 回退: 假设三部分结构 "joint_side_movement"
        if len(parts) >= 3 and parts[0] in known_joints:
            if parts[1] in ("left", "right"):
                return (parts[0], parts[1], "_".join(parts[2:]))

        return None

    @staticmethod
    def _find_closest_movement(joint: str, movement: str) -> Optional[float]:
        """
        在 JOINT_NORMALS 中查找与指定运动最接近的参考值。

        处理简写/别名: "flex" → "flexion", "ext" → "extension",
        "abd" → "abduction", "add" → "adduction" 等。
        """
        normals = JOINT_NORMALS.get(joint)
        if normals is None:
            return None

        # 直接匹配
        if movement in normals:
            return normals[movement]

        # 别名映射
        alias_map: Dict[str, str] = {
            "flex": "flexion",
            "ext": "extension",
            "abd": "abduction",
            "add": "adduction",
            "ir": "internal_rotation",
            "er": "external_rotation",
            "df": "dorsiflexion",
            "pf": "plantarflexion",
            "inv": "inversion",
            "eve": "eversion",
            "lat_flex": "lateral_flexion",
            "rot": "rotation",
        }

        mapped = alias_map.get(movement.lower())
        if mapped and mapped in normals:
            return normals[mapped]

        # 子串匹配
        for normal_key in normals:
            if movement.lower() in normal_key.lower() or normal_key.lower() in movement.lower():
                return normals[normal_key]

        # 如果没有精确名称匹配但是存在 flexion, 返回 flexion 作为近似
        if "flexion" in normals:
            return normals["flexion"]

        return None

    @staticmethod
    def _map_to_primary_movement(movement: str) -> str:
        """
        将任意运动名称映射到主要运动类型, 用于回退扭矩查询。

        Returns:
            "flexion", "extension", "abduction", "adduction", "rotation",
            "dorsiflexion", "plantarflexion", "lateral_flexion" 等
        """
        lower = movement.lower()
        if "flex" in lower:
            # 区分 lateral_flexion
            if "lat" in lower:
                return "lateral_flexion"
            return "flexion"
        if "ext" in lower:
            return "extension"
        if "abd" in lower:
            return "abduction"
        if "add" in lower:
            return "adduction"
        if "rot" in lower:
            return "rotation"
        if "dorsi" in lower:
            return "dorsiflexion"
        if "plantar" in lower:
            return "plantarflexion"
        if "inver" in lower:
            return "inversion"
        if "ever" in lower:
            return "eversion"
        return "flexion"  # 默认

    @staticmethod
    def _build_safety_stop_conditions(
        patient_id: str,
        model: str,
        preset: Dict[str, Any],
        rom_limits: Dict[str, Tuple[float, float]],
        torque_limits: Dict[str, float],
    ) -> List[Dict[str, Any]]:
        """
        构建安全停止条件列表。

        基于外骨骼型号和患者参数生成全面的紧急停止规则。
        """
        conditions: List[Dict[str, Any]] = []

        # 通用停止条件
        conditions.append({
            "condition": "emergency_button_pressed",
            "action": "immediate_stop",
            "severity": "critical",
            "description": "手动紧急停止按钮被按下",
            "recovery": "manual_reset_required",
        })

        conditions.append({
            "condition": "power_loss",
            "action": "lock_current_position",
            "severity": "critical",
            "description": "主电源丢失, 锁定当前关节位置防止跌落",
            "recovery": "power_restore_then_home",
        })

        conditions.append({
            "condition": "communication_timeout",
            "action": "graceful_stop",
            "severity": "critical",
            "description": "控制通信超时 (>500ms), 渐进停止",
            "recovery": "auto_resume_on_reconnect",
        })

        # 关节特定的扭矩/角度安全停止
        for joint, max_torque in torque_limits.items():
            # 扭矩超出停止
            conditions.append({
                "condition": f"joint_torque_exceeded",
                "joint": joint,
                "threshold_nm": max_torque * 1.1,
                "action": "reduce_torque_to_zero_over_500ms",
                "severity": "critical",
                "description": f"关节 {joint} 扭矩超过限值 110%",
                "recovery": "assess_then_resume",
            })

        # ROM 边界停止
        for rom_key, (rom_min, rom_max) in rom_limits.items():
            parsed = ExoskeletonCalibrator._parse_angle_key(rom_key)
            if parsed is None:
                continue
            joint, side, movement = parsed
            conditions.append({
                "condition": "rom_limit_exceeded",
                "joint": joint,
                "side": side,
                "movement": movement,
                "min_deg": rom_min,
                "max_deg": rom_max,
                "action": "soft_stop_and_return_to_safe_position",
                "severity": "warning",
                "description": f"关节 {rom_key} 超出 ROM 限值 [{rom_min}, {rom_max}]",
                "recovery": "manual_override_or_auto_return",
            })

        # 患者特定停止条件
        conditions.append({
            "condition": "excessive_muscle_activation",
            "action": "reduce_assist_to_zero_immediately",
            "severity": "critical",
            "description": "肌电信号突然激增表明痉挛/不自主运动",
            "recovery": "therapist_review",
            "emg_threshold_uv": 500,
        })

        conditions.append({
            "condition": "heart_rate_anomaly",
            "action": "stop_and_alert_medical_staff",
            "severity": "critical",
            "description": "心率超出安全范围 (暂停运动)",
            "heart_rate_bpm_min": 40,
            "heart_rate_bpm_max": lambda age: 220 - age,
            "recovery": "medical_clearance_required",
        })

        return conditions

# ============================================================================ #
# 对外导出
# ============================================================================ #
__all__ = [
    "ExoskeletonCalibrator",
    "CalibrationProfile",
    "EXOSKELETON_PRESETS",
    "PHYSIOLOGICAL_TORQUE_LIMITS",
    "SAFE_ROM_BOUNDS",
    "JOINT_NORMALS",
    "GAIT_NORMALS",
    "SEVERITY_FACTORS",
    "VALID_EXOSKELETON_MODELS",
    "age_attenuation_factor",
]
