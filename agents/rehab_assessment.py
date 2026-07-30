#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
康复评定智能体 — 基于 LLM 的关节 ROM 评定、步态分析和康复进展报告

功能覆盖:
- 关节活动度 (ROM) 评定 (同侧/对侧对比、多平面 % 正常值、风险分层)
- 步态分析 (扭矩辅助等级、时序参数建议)
- 康复进展报告 (统计趋势分析、恢复时间线预测、外骨骼撤除建议)
- 日常生活活动能力 (ADL) 评定 (Barthel Index、FIM)
- 外骨骼标定参数生成 (关节扭矩、ROM 限制、步态触发时序、安全阈值)
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .base_agent import BaseAgent

try:
    from utils.llm_service import LLMService
    from utils.memory_system import MemorySystem
    from utils.pose_analyzer import PoseAnalyzer, JOINT_NORMALS, GAIT_NORMALS
    from utils.json_utils import extract_json_object
except ImportError:
    LLMService = None  # type: ignore
    MemorySystem = None  # type: ignore
    PoseAnalyzer = None  # type: ignore
    JOINT_NORMALS = {}
    GAIT_NORMALS = {}
    extract_json_object = None

logger = logging.getLogger("Hospital-MultiAgent-System")

# ============================================================================ #
# 风险分层参考常量
# ============================================================================ #

# 关节退变风险评分阈值
DEGENERATION_RISK_THRESHOLDS = {
    "mild": 30,      # 缺损百分比 >= 30 → elevated
    "moderate": 50,  # 缺损百分比 >= 50 → high
    "severe": 70,    # 缺损百分比 >= 70 → critical
}

# 跌倒风险因子 — 基于关键关节 ROM 缺损
FALL_RISK_JOINTS = {
    "knee": {"extension_deficit_threshold": 10.0, "weight": 1.5},
    "hip": {"flexion_deficit_threshold": 20.0, "weight": 1.3},
    "ankle": {"dorsiflexion_deficit_threshold": 5.0, "weight": 1.4},
}

# Barthel Index 项目及最高分
BARTHEL_ITEMS = {
    "feeding": 10,
    "bathing": 5,
    "grooming": 5,
    "dressing": 10,
    "bowels": 10,
    "bladder": 10,
    "toilet_use": 10,
    "transfers": 15,
    "mobility": 15,
    "stairs": 10,
}

# FIM 领域
FIM_DOMAINS = {
    "self_care": ["eating", "grooming", "bathing", "dressing_upper", "dressing_lower", "toileting"],
    "sphincter_control": ["bladder_management", "bowel_management"],
    "transfers": ["bed_chair_wheelchair", "toilet", "tub_shower"],
    "locomotion": ["walk_wheelchair", "stairs"],
    "communication": ["comprehension", "expression"],
    "social_cognition": ["social_interaction", "problem_solving", "memory"],
}

# 外骨骼预设 — 基于缺损模式的推荐
EXOSKELETON_PROFILES = {
    "knee_flexion_deficit": {
        "primary_joint": "knee",
        "assist_direction": "flexion",
        "default_torque_pct": 40,
        "rom_limit_pct": 80,
    },
    "knee_extension_deficit": {
        "primary_joint": "knee",
        "assist_direction": "extension",
        "default_torque_pct": 50,
        "rom_limit_pct": 85,
    },
    "hip_flexion_deficit": {
        "primary_joint": "hip",
        "assist_direction": "flexion",
        "default_torque_pct": 35,
        "rom_limit_pct": 75,
    },
    "ankle_dorsiflexion_deficit": {
        "primary_joint": "ankle",
        "assist_direction": "dorsiflexion",
        "default_torque_pct": 30,
        "rom_limit_pct": 70,
    },
}


class RehabAssessmentAgent(BaseAgent):
    """康复评定智能体 — 分析关节活动度、步态参数，生成康复进展报告。"""

    def __init__(
        self,
        name: str = "康复评定智能体",
        memory_system: Optional[MemorySystem] = None,
        llm_service: Optional[LLMService] = None,
        pose_analyzer: Optional[PoseAnalyzer] = None,
    ) -> None:
        super().__init__(name=name, role="rehab_assessor", memory_system=memory_system)
        self.llm_service = llm_service
        self.pose_analyzer = pose_analyzer
        logger.info("RehabAssessmentAgent 初始化完成: %s (ID: %s)", name, self.id)

    # ------------------------------------------------------------------ #
    # 消息分发
    # ------------------------------------------------------------------ #

    def _process_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        content = message.get("content", {})
        sender_id = message.get("sender_id", "unknown")

        if "assess_rom_request" in content:
            return self._handle_assess_rom(message)
        elif "assess_gait_request" in content:
            return self._handle_assess_gait(message)
        elif "generate_progress_report" in content:
            return self._handle_generate_progress_report(message)
        elif "compare_baseline_request" in content:
            return self._handle_compare_baseline(message)
        elif "assess_adl_request" in content:
            return self._handle_assess_adl(message)
        elif "calibrate_exoskeleton_request" in content:
            return self._handle_calibrate_exoskeleton(message)
        else:
            return self.send_message(sender_id, {
                "status": "unhandled",
                "message": "RehabAssessmentAgent 无法处理此请求类型。",
            })

    # ------------------------------------------------------------------ #
    # ROM 评定 (增强版)
    # ------------------------------------------------------------------ #

    def _handle_assess_rom(self, message: Dict[str, Any]) -> Dict[str, Any]:
        request = message.get("content", {}).get("assess_rom_request", {})
        sender_id = message.get("sender_id", "unknown")
        patient_id = request.get("patient_id", "")
        joint_name = request.get("joint_name", "")
        rom_data = request.get("rom_data", {})

        # 获取正常参考值 — 同时提取同侧和对侧
        base_joint = self._normalize_joint_name(joint_name)
        normal_range = JOINT_NORMALS.get(base_joint, {})

        # 解析侧别
        side = rom_data.get("side", "right")
        contralateral_side = "left" if side == "right" else "right"

        # 构建完整的 ROM 摘要
        rom_summary = {
            "joint": joint_name,
            "base_joint": base_joint,
            "plane": rom_data.get("plane", "sagittal"),
            "side": side,
            "measured_flexion_max": rom_data.get("flexion_max"),
            "measured_extension_max": rom_data.get("extension_max"),
            "measured_rom": rom_data.get("rom"),
            "measured_abduction": rom_data.get("abduction"),
            "measured_adduction": rom_data.get("adduction"),
            "measured_rotation": rom_data.get("rotation"),
            "normal_values": normal_range,
            "contralateral_values": rom_data.get("contralateral_values", {}),
            "pain_level": rom_data.get("pain_level"),
            "spasticity_level": rom_data.get("spasticity_level"),
        }

        # 获取对侧历史数据
        contralateral_data = self._get_contralateral_data(patient_id, base_joint, contralateral_side)

        if self.llm_service:
            assessment = self._assess_rom_with_llm(patient_id, rom_summary, contralateral_data)
        else:
            assessment = self._simple_rom_assessment(rom_summary, contralateral_data)

        return self.send_message(sender_id, {
            "status": "assessment_complete",
            "patient_id": patient_id,
            "rom_summary": rom_summary,
            "rom_assessment": assessment,
        })

    def _assess_rom_with_llm(
        self,
        patient_id: str,
        rom_summary: Dict[str, Any],
        contralateral_data: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """使用 LLM 进行增强 ROM 评定。"""
        history_text = ""
        if self.memory_system:
            history = self.memory_system.get_rehab_measurements(
                patient_id, joint_name=rom_summary["joint"], limit=10
            )
            if history:
                hist_entries = [
                    f"  - {h.get('timestamp_utc', '?')[:19]}: {h.get('angle', '?')}° ({h.get('plane', '?')})"
                    for h in history[-5:]
                ]
                history_text = "## 近期测量历史\n" + "\n".join(hist_entries)

        contralateral_text = ""
        if contralateral_data:
            contralateral_text = f"""## 对侧肢体参考数据
{json.dumps(contralateral_data, ensure_ascii=False, indent=2)}"""

        prompt = f"""你是一位资深康复医学专家，请根据以下关节活动度（ROM）测量数据进行综合分析评估。

## 患者ID
{patient_id}

## ROM 测量摘要
{json.dumps(rom_summary, ensure_ascii=False, indent=2)}

{contralateral_text}

{history_text}

## 正常参考值 (多平面)
{json.dumps(JOINT_NORMALS, ensure_ascii=False, indent=2)}

请以 JSON 格式返回评估结果：
{{
  "joint": "关节名称",
  "plane": "测量平面",
  "severity": "normal / mild / moderate / severe",
  "deficit_analysis": "活动缺陷综合分析（中文，包含与正常值及对侧的差异）",
  "ipsilateral_deficit": "同侧与正常值偏差百分比",
  "contralateral_comparison": "与对侧肢体对比结果",
  "deficit_by_plane": {{
    "flexion_pct": "屈曲达成率 (占正常值的百分比)",
    "extension_pct": "伸展达成率",
    "abduction_pct": "外展达成率 (如适用)",
    "rotation_pct": "旋转达成率 (如适用)"
  }},
  "functional_impact": "对日常生活功能的影响分析",
  "fall_risk": "low / medium / high — 基于ROM缺损的跌倒风险评估",
  "joint_degeneration_risk": "low / medium / high — 关节退变风险评估",
  "exoskeleton_recommendations": [
    "外骨骼调节建议1 (包含目标关节、辅助方向和推荐辅助力矩百分比)",
    "外骨骼调节建议2"
  ],
  "exoskeleton_adjustment_plan": {{
    "target_joint": "目标关节",
    "assist_direction": "屈曲/伸展/外展 辅助方向",
    "recommended_torque_assist_pct": "推荐辅助力矩百分比 (0-100)",
    "rom_limit_adjustment": "活动范围限制调整建议",
    "trigger_angle": "辅助触发角度"
  }},
  "rehabilitation_exercises": ["康复训练建议1", "建议2", ...],
  "follow_up_recommendation": "随访建议",
  "risk_stratification": {{
    "fall_risk_score": "0-100 跌倒风险评分",
    "degeneration_risk_score": "0-100 关节退变风险评分",
    "primary_risk_factors": ["主要风险因素1", "风险因素2"]
  }}
}}

请确保 JSON 格式正确。"""

        try:
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是资深康复医学专家，专精于关节活动度评定和外骨骼辅助康复。请以 JSON 格式返回评估结果。",
                temperature=0.3,
                max_tokens=1800,
            )
            result = extract_json_object(response) if extract_json_object else None
            if result:
                return result
        except Exception as e:
            logger.error("LLM ROM 评定失败: %s", e)

        return self._simple_rom_assessment(rom_summary, contralateral_data)

    @staticmethod
    def _simple_rom_assessment(
        rom_summary: Dict[str, Any],
        contralateral_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """无 LLM 时的增强规则 ROM 评估 (含风险分层)."""
        normal_range = rom_summary.get("normal_values", {})

        # ---- 计算各平面达成率 ----
        deficit_by_plane: Dict[str, Any] = {}

        measured_flex = rom_summary.get("measured_flexion_max") or rom_summary.get("measured_rom")
        normal_flex = normal_range.get("flexion")
        if normal_flex and measured_flex is not None:
            deficit_by_plane["flexion_pct"] = round(float(measured_flex) / normal_flex * 100, 1)
        else:
            deficit_by_plane["flexion_pct"] = 100.0

        measured_ext = rom_summary.get("measured_extension_max")
        normal_ext = normal_range.get("extension", 0.0)
        if normal_ext is not None and measured_ext is not None:
            # extension: 正常值通常为 0 或小角度, 需特殊处理
            if normal_ext > 0:
                deficit_by_plane["extension_pct"] = round(float(measured_ext) / normal_ext * 100, 1)
            else:
                # 正常 extension = 0, 测量值越大表示伸展受限
                deficit_by_plane["extension_pct"] = round(max(0, 100.0 - float(measured_ext) * 5), 1)
        else:
            deficit_by_plane["extension_pct"] = 100.0

        measured_abd = rom_summary.get("measured_abduction")
        normal_abd = normal_range.get("abduction")
        if normal_abd and measured_abd is not None:
            deficit_by_plane["abduction_pct"] = round(float(measured_abd) / normal_abd * 100, 1)
        else:
            deficit_by_plane["abduction_pct"] = None

        measured_rot = rom_summary.get("measured_rotation")
        normal_rot = normal_range.get("internal_rotation") or normal_range.get("external_rotation")
        if normal_rot and measured_rot is not None:
            deficit_by_plane["rotation_pct"] = round(float(measured_rot) / normal_rot * 100, 1)
        else:
            deficit_by_plane["rotation_pct"] = None

        # ---- 综合缺损百分比与严重程度 ----
        flexion_deficit = max(0, 100.0 - deficit_by_plane.get("flexion_pct", 100.0))
        if flexion_deficit < 10:
            severity = "normal"
        elif flexion_deficit < 30:
            severity = "mild"
        elif flexion_deficit < 50:
            severity = "moderate"
        else:
            severity = "severe"

        # ---- 对侧对比 ----
        contralateral_comparison = "无对侧数据"
        if contralateral_data and contralateral_data.get("measured_rom"):
            ctrl_rom = contralateral_data["measured_rom"]
            ipsi_rom = rom_summary.get("measured_rom")
            if ipsi_rom is not None and ctrl_rom > 0:
                diff_pct = round((float(ipsi_rom) - ctrl_rom) / ctrl_rom * 100, 1)
                contralateral_comparison = f"与对侧差异: {diff_pct}% (同侧={ipsi_rom}°, 对侧={ctrl_rom}°)"

        # ---- 跌倒风险评估 ----
        fall_risk, fall_risk_score = RehabAssessmentAgent._compute_fall_risk(
            rom_summary.get("base_joint", ""), deficit_by_plane
        )

        # ---- 关节退变风险评估 ----
        degeneration_risk, degeneration_score = RehabAssessmentAgent._compute_degeneration_risk(
            rom_summary.get("base_joint", ""), flexion_deficit, severity
        )

        # ---- 外骨骼建议 ----
        exo_recommendations = RehabAssessmentAgent._generate_exo_rom_recommendations(
            rom_summary.get("base_joint", ""), deficit_by_plane
        )

        # ---- 外骨骼调整计划 ----
        exo_adjustment_plan = RehabAssessmentAgent._build_exo_adjustment_plan(
            rom_summary.get("base_joint", ""),
            rom_summary.get("joint", ""),
            deficit_by_plane,
        )

        return {
            "joint": rom_summary.get("joint"),
            "base_joint": rom_summary.get("base_joint"),
            "plane": rom_summary.get("plane", "sagittal"),
            "severity": severity,
            "deficit_analysis": (
                f"与正常值相比屈曲达成率 {deficit_by_plane.get('flexion_pct', 'N/A')}%，"
                f"伸展达成率 {deficit_by_plane.get('extension_pct', 'N/A')}%，"
                f"综合缺损约 {flexion_deficit}%"
                if flexion_deficit > 0
                else "活动范围正常"
            ),
            "ipsilateral_deficit": flexion_deficit,
            "contralateral_comparison": contralateral_comparison,
            "deficit_by_plane": deficit_by_plane,
            "functional_impact": (
                "屈曲受限影响日常取物/穿衣/转移等功能" if flexion_deficit > 20
                else "轻度受限，对日常生活功能影响较小" if flexion_deficit > 10
                else "无明显功能影响"
            ),
            "fall_risk": fall_risk,
            "joint_degeneration_risk": degeneration_risk,
            "exoskeleton_recommendations": exo_recommendations,
            "exoskeleton_adjustment_plan": exo_adjustment_plan,
            "rehabilitation_exercises": RehabAssessmentAgent._generate_exercises(
                rom_summary.get("base_joint", ""), severity, deficit_by_plane
            ),
            "follow_up_recommendation": (
                "建议每周评估一次" if severity in ("moderate", "severe")
                else "建议每两周评估一次" if severity == "mild"
                else "建议每月评估一次"
            ),
            "risk_stratification": {
                "fall_risk_score": fall_risk_score,
                "degeneration_risk_score": degeneration_score,
                "primary_risk_factors": RehabAssessmentAgent._identify_risk_factors(
                    rom_summary.get("base_joint", ""), deficit_by_plane
                ),
            },
        }

    @staticmethod
    def _compute_fall_risk(joint: str, deficit_by_plane: Dict[str, Any]) -> Tuple[str, float]:
        """基于 ROM 缺损计算跌倒风险评分。"""
        risk_score = 0.0
        joint_risk = FALL_RISK_JOINTS.get(joint, {})
        if joint_risk:
            if joint == "knee":
                ext_pct = deficit_by_plane.get("extension_pct", 100.0)
                ext_deficit = max(0, 100.0 - ext_pct)
                threshold = joint_risk.get("extension_deficit_threshold", 10.0)
                if ext_deficit > threshold:
                    risk_score = min(100, ext_deficit * joint_risk.get("weight", 1.0))
            elif joint == "hip":
                flex_pct = deficit_by_plane.get("flexion_pct", 100.0)
                flex_deficit = max(0, 100.0 - flex_pct)
                threshold = joint_risk.get("flexion_deficit_threshold", 20.0)
                if flex_deficit > threshold:
                    risk_score = min(100, flex_deficit * joint_risk.get("weight", 1.0))
            elif joint == "ankle":
                flex_pct = deficit_by_plane.get("flexion_pct", 100.0)
                flex_deficit = max(0, 100.0 - flex_pct)
                threshold = joint_risk.get("dorsiflexion_deficit_threshold", 5.0)
                if flex_deficit > threshold:
                    risk_score = min(100, flex_deficit * joint_risk.get("weight", 1.0))
        else:
            # 通用评估
            flex_pct = deficit_by_plane.get("flexion_pct", 100.0)
            flex_deficit = max(0, 100.0 - flex_pct)
            risk_score = min(100, flex_deficit * 0.8)

        if risk_score < 20:
            level = "low"
        elif risk_score < 50:
            level = "medium"
        else:
            level = "high"

        return level, round(risk_score, 1)

    @staticmethod
    def _compute_degeneration_risk(joint: str, deficit_pct: float, severity: str) -> Tuple[str, float]:
        """基于缺损百分比计算关节退变风险。"""
        # 基础评分来自缺损
        base_score = deficit_pct * 1.2

        # 承重关节加权
        weight_bearing_joints = {"knee", "hip", "ankle"}
        if joint in weight_bearing_joints:
            base_score *= 1.3

        # ROM 严重程度加成
        severity_multiplier = {
            "normal": 0.5,
            "mild": 0.8,
            "moderate": 1.2,
            "severe": 1.6,
            "unknown": 1.0,
        }
        base_score *= severity_multiplier.get(severity, 1.0)

        risk_score = min(100, round(base_score, 1))

        if risk_score < 25:
            level = "low"
        elif risk_score < 55:
            level = "medium"
        else:
            level = "high"

        return level, risk_score

    @staticmethod
    def _identify_risk_factors(joint: str, deficit_by_plane: Dict[str, Any]) -> List[str]:
        """识别主要风险因素。"""
        factors: List[str] = []
        flex_pct = deficit_by_plane.get("flexion_pct")
        ext_pct = deficit_by_plane.get("extension_pct")
        abd_pct = deficit_by_plane.get("abduction_pct")

        if flex_pct is not None and flex_pct < 70:
            factors.append(f"{joint} 屈曲活动度严重受限 ({flex_pct}% 正常值)")
        if ext_pct is not None and ext_pct < 70:
            factors.append(f"{joint} 伸展活动度严重受限 ({ext_pct}% 正常值)")

        weight_bearing = {"knee", "hip", "ankle"}
        if joint in weight_bearing and flex_pct is not None and flex_pct < 80:
            factors.append("承重关节功能受限 — 代偿步态风险")
        if joint in weight_bearing and ext_pct is not None and ext_pct < 80:
            factors.append("支撑相稳定性不足 — 跌倒风险增加")

        if abd_pct is not None and abd_pct < 70:
            factors.append(f"{joint} 侧向稳定性受限 — 侧方跌倒风险")

        if not factors:
            factors.append("目前无明显风险因素")

        return factors

    @staticmethod
    def _generate_exo_rom_recommendations(
        joint: str, deficit_by_plane: Dict[str, Any]
    ) -> List[str]:
        """基于 ROM 缺损模式生成外骨骼推荐。"""
        recommendations: List[str] = []
        flex_pct = deficit_by_plane.get("flexion_pct", 100.0)
        ext_pct = deficit_by_plane.get("extension_pct", 100.0)

        if joint == "knee":
            if flex_pct < 80:
                torque = min(60, round((100 - flex_pct) * 0.7))
                recommendations.append(
                    f"膝关节屈曲辅助: 目标助力扭矩 {torque}% MVC，摆动相触发"
                )
            if ext_pct < 85:
                torque = min(70, round((100 - ext_pct) * 0.8))
                recommendations.append(
                    f"膝关节伸展锁定辅助: 目标助力扭矩 {torque}% MVC，支撑相全程"
                )
        elif joint == "hip":
            if flex_pct < 75:
                torque = min(50, round((100 - flex_pct) * 0.6))
                recommendations.append(
                    f"髋关节屈曲辅助: 目标助力扭矩 {torque}% MVC，预摆动相触发"
                )
            if ext_pct < 80:
                torque = min(50, round((100 - ext_pct) * 0.6))
                recommendations.append(
                    f"髋关节伸展辅助: 目标助力扭矩 {torque}% MVC，支撑相末期触发"
                )
        elif joint == "ankle":
            if flex_pct < 70:
                torque = min(50, round((100 - flex_pct) * 0.6))
                recommendations.append(
                    f"踝关节背屈辅助 (足下垂补偿): 目标助力扭矩 {torque}% MVC，摆动相全程"
                )
        elif joint == "shoulder":
            if flex_pct < 70:
                torque = min(45, round((100 - flex_pct) * 0.5))
                recommendations.append(
                    f"肩关节屈曲辅助: 目标助力扭矩 {torque}% MVC"
                )
            if deficit_by_plane.get("abduction_pct", 100) < 70:
                torque = min(45, round((100 - deficit_by_plane.get("abduction_pct", 100)) * 0.5))
                recommendations.append(
                    f"肩关节外展辅助: 目标助力扭矩 {torque}% MVC"
                )

        if not recommendations:
            recommendations.append("当前 ROM 在正常范围，外骨骼以被动跟随模式运行")

        # 通用安全建议
        recommendations.append("设置关节活动范围软限位：最大屈曲角 = 测量最大屈曲 × 1.1")
        recommendations.append("启用痉挛检测：当关节力矩突增 > 30% 时自动切换为被动模式")

        return recommendations

    @staticmethod
    def _build_exo_adjustment_plan(
        joint: str, full_joint_name: str, deficit_by_plane: Dict[str, Any]
    ) -> Dict[str, Any]:
        """构建外骨骼调整计划。"""
        flex_pct = deficit_by_plane.get("flexion_pct", 100.0)
        ext_pct = deficit_by_plane.get("extension_pct", 100.0)

        # 确定主要辅助方向
        if flex_pct < ext_pct:
            assist_direction = "flexion"
            torque_pct = min(60, round((100 - flex_pct) * 0.7))
        else:
            assist_direction = "extension"
            torque_pct = min(60, round((100 - ext_pct) * 0.7))

        plan = {
            "target_joint": joint,
            "full_joint_designation": full_joint_name,
            "assist_direction": assist_direction,
            "recommended_torque_assist_pct": torque_pct,
            "rom_limit_flexion_pct": min(100, round(flex_pct * 1.1)),
            "rom_limit_extension_pct": min(100, round(ext_pct * 1.1)),
            "trigger_mode": "angle_based",
            "safety_stop_torque_pct": min(100, torque_pct * 1.5),
            "spasticity_response": "auto_passive_mode",
        }

        if joint in ("knee", "hip"):
            # 添加步态相关参数
            plan["stance_phase_assist"] = "extension" if assist_direction == "extension" else "monitor"
            plan["swing_phase_assist"] = "flexion" if assist_direction == "flexion" else "monitor"
            plan["trigger_angle_flexion"] = 15.0  # 屈曲触发角
            plan["trigger_angle_extension"] = -5.0  # 伸展触发角

        return plan

    @staticmethod
    def _generate_exercises(
        joint: str, severity: str, deficit_by_plane: Dict[str, Any]
    ) -> List[str]:
        """基于缺损模式生成康复训练建议。"""
        exercises: List[str] = []

        if severity in ("moderate", "severe"):
            exercises.append("被动 ROM 训练 — 治疗师辅助下全范围活动，每日 2-3 次")
            exercises.append(f"{joint} 牵伸训练 — 持续静态牵伸 30 秒 × 3 组")
            exercises.append("等长收缩训练 — 无关节活动下激活肌群，维持肌力")

        if deficit_by_plane.get("flexion_pct", 100) < 80:
            exercises.append(f"{joint} 主动辅助屈曲训练 — 使用滑轮/弹力带辅助")
        if deficit_by_plane.get("extension_pct", 100) < 80:
            exercises.append(f"{joint} 伸展肌群强化 — 末端范围控制训练")

        if severity == "mild":
            exercises.append(f"{joint} 主动 ROM 训练 — 每日 3 组，每组 10-15 次")
            exercises.append("渐进性抗阻训练 — 从 30% 1RM 开始")

        if severity == "normal":
            exercises.append("维持性 ROM 训练 — 每周 3-4 次")
            exercises.append("功能性强化训练 — 结合日常活动")

        exercises.append("外骨骼辅助下的功能性任务训练")
        return exercises

    @staticmethod
    def _normalize_joint_name(joint_name: str) -> str:
        """标准化关节名称，去除侧别和运动后缀。"""
        base = joint_name.replace("_right", "").replace("_left", "")
        for suffix in [
            "_flexion", "_extension", "_abduction", "_adduction",
            "_rotation", "_internal_rotation", "_external_rotation",
            "_dorsiflexion", "_plantarflexion", "_lateral_flexion",
            "_angle", "_inversion", "_eversion",
        ]:
            base = base.replace(suffix, "")
        return base

    def _get_contralateral_data(
        self, patient_id: str, joint: str, contralateral_side: str
    ) -> Optional[Dict[str, Any]]:
        """获取对侧肢体历史测量数据。"""
        if not self.memory_system:
            return None
        try:
            contralateral_joint = f"{joint}_{contralateral_side}"
            measurements = self.memory_system.get_rehab_measurements(
                patient_id, joint_name=contralateral_joint, limit=3
            )
            if measurements:
                latest = measurements[-1]
                return {
                    "joint": contralateral_joint,
                    "measured_rom": latest.get("rom") or latest.get("angle"),
                    "measured_flexion_max": latest.get("flexion_max"),
                    "measured_extension_max": latest.get("extension_max"),
                    "timestamp": latest.get("timestamp_utc", "unknown"),
                }
        except Exception as e:
            logger.warning("获取对侧数据失败: %s", e)
        return None

    # ------------------------------------------------------------------ #
    # 步态评定 (增强版)
    # ------------------------------------------------------------------ #

    def _handle_assess_gait(self, message: Dict[str, Any]) -> Dict[str, Any]:
        request = message.get("content", {}).get("assess_gait_request", {})
        sender_id = message.get("sender_id", "unknown")
        patient_id = request.get("patient_id", "")
        gait_params = request.get("gait_parameters", {})

        if self.llm_service:
            assessment = self._assess_gait_with_llm(patient_id, gait_params)
        else:
            assessment = self._simple_gait_assessment(gait_params)

        return self.send_message(sender_id, {
            "status": "assessment_complete",
            "patient_id": patient_id,
            "gait_parameters": gait_params,
            "gait_assessment": assessment,
        })

    def _assess_gait_with_llm(self, patient_id: str, gait_params: Dict[str, Any]) -> Dict[str, Any]:
        """使用 LLM 进行增强步态评定 (含外骨骼参数建议)。"""
        prompt = f"""你是一位资深步态分析专家，请评估以下患者步态参数并给出精确的外骨骼参数建议：

## 患者ID
{patient_id}

## 步态参数
{json.dumps(gait_params, ensure_ascii=False, indent=2)}

## 正常参考值
{json.dumps(GAIT_NORMALS, ensure_ascii=False, indent=2)}

请以 JSON 格式返回：
{{
  "overall_assessment": "步态综合评估（中文，200字以内）",
  "gait_pattern": "步态模式描述（如: antalgic gait / Trendelenburg / foot drop / normal 等）",
  "gait_quality_score": "步态质量评分 0-100",
  "temporal_spatial_analysis": {{
    "step_length_status": "normal / shortened / asymmetric",
    "cadence_status": "normal / bradykinetic / tachykinetic",
    "walking_speed_status": "normal / slow / very_slow",
    "stance_swing_ratio_status": "normal / altered"
  }},
  "kinematic_chain_analysis": "动力链分析（中文）",
  "abnormalities": ["异常发现1", "异常发现2", ...],
  "symmetry_assessment": "对称性评估（中文）",
  "risk_of_falls": "low / medium / high / critical",
  "gait_phase_dysfunction": "步态阶段功能障碍描述",
  "exoskeleton_recommendations": ["扭矩辅助建议1", "时序建议2", ...],
  "exoskeleton_torque_parameters": {{
    "hip_flexion_assist_torque_pct": "髋屈曲辅助扭矩 (% MVC)",
    "hip_extension_assist_torque_pct": "髋伸展辅助扭矩 (% MVC)",
    "knee_flexion_assist_torque_pct": "膝屈曲辅助扭矩 (% MVC)",
    "knee_extension_assist_torque_pct": "膝伸展辅助扭矩 (% MVC)",
    "ankle_dorsiflexion_assist_torque_pct": "踝背屈辅助扭矩 (% MVC)",
    "ankle_plantarflexion_assist_torque_pct": "踝跖屈辅助扭矩 (% MVC)"
  }},
  "exoskeleton_timing_parameters": {{
    "stance_to_swing_trigger_pct": "支撑-摆动相触发阈值 (% 步态周期)",
    "swing_to_stance_trigger_pct": "摆动-支撑相触发阈值",
    "hip_flexion_onset_pct": "髋屈曲辅助开始 (% 步态周期)",
    "knee_flexion_onset_pct": "膝屈曲辅助开始",
    "push_off_assist_onset_pct": "蹬地辅助开始"
  }},
  "exoskeleton_adjustment_plan": {{
    "primary_assist_mode": "主要辅助模式",
    "torque_profile": "扭矩曲线描述",
    "adaptive_control_strategy": "自适应控制策略",
    "safety_limits": "安全限制参数"
  }},
  "rehabilitation_plan": ["康复计划1", "计划2", ...],
  "gait_training_recommendations": ["步态训练建议1", "建议2", ...]
}}"""

        try:
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是资深步态分析专家，专精于外骨骼辅助步态康复。请以 JSON 格式返回评估结果，包含精确的外骨骼扭矩和时序参数。",
                temperature=0.3,
                max_tokens=1800,
            )
            result = extract_json_object(response) if extract_json_object else None
            if result:
                return result
        except Exception as e:
            logger.error("LLM 步态评定失败: %s", e)

        return self._simple_gait_assessment(gait_params)

    @staticmethod
    def _simple_gait_assessment(gait_params: Dict[str, Any]) -> Dict[str, Any]:
        """无 LLM 时的增强规则步态评估 (含扭矩/时序建议)。"""
        cadence = gait_params.get("estimated_cadence_steps_per_min", 0)
        step_len = gait_params.get("avg_step_length_cm", 0)
        walking_speed = gait_params.get("walking_speed_m_s", 0)
        stance_ratio = gait_params.get("stance_swing_ratio", 0.6)
        step_length_sym = gait_params.get("step_length_symmetry_index", 0)
        cadence_cv = gait_params.get("cadence_variability_cv_pct", 3.0)
        gait_score = gait_params.get("gait_quality_score", 50)

        findings: List[str] = []
        torque_params: Dict[str, Any] = {}
        timing_params: Dict[str, Any] = {}

        # --- 步频分析 ---
        if cadence > 0:
            if cadence < 80:
                findings.append(f"步频偏低 ({cadence} 步/分 vs 正常 100 步/分)，提示步长延长或推进力不足")
            elif cadence > 120:
                findings.append(f"步频偏高 ({cadence} 步/分)，可能由步长缩短代偿所致")

        # --- 步长分析 ---
        if isinstance(step_len, (int, float)) and step_len > 0:
            if step_len < 40:
                findings.append(f"步长显著缩短 ({step_len} cm vs 正常 60 cm)，需关注下肢推进力")
            elif step_len < 55:
                findings.append(f"步长轻度缩短 ({step_len} cm)")

        # --- 步行速度分析 ---
        if walking_speed > 0:
            if walking_speed < 0.4:
                findings.append(f"步行速度严重降低 ({walking_speed} m/s)，功能性步行受限 (家庭性步行者)")
                # 高辅助需求
                torque_params = {
                    "hip_flexion_assist_torque_pct": 45,
                    "hip_extension_assist_torque_pct": 40,
                    "knee_flexion_assist_torque_pct": 55,
                    "knee_extension_assist_torque_pct": 60,
                    "ankle_dorsiflexion_assist_torque_pct": 45,
                    "ankle_plantarflexion_assist_torque_pct": 35,
                }
            elif walking_speed < 0.8:
                findings.append(f"步行速度降低 ({walking_speed} m/s)，社区步行受限")
                torque_params = {
                    "hip_flexion_assist_torque_pct": 30,
                    "hip_extension_assist_torque_pct": 25,
                    "knee_flexion_assist_torque_pct": 35,
                    "knee_extension_assist_torque_pct": 40,
                    "ankle_dorsiflexion_assist_torque_pct": 30,
                    "ankle_plantarflexion_assist_torque_pct": 20,
                }
            else:
                torque_params = {
                    "hip_flexion_assist_torque_pct": 15,
                    "hip_extension_assist_torque_pct": 10,
                    "knee_flexion_assist_torque_pct": 15,
                    "knee_extension_assist_torque_pct": 20,
                    "ankle_dorsiflexion_assist_torque_pct": 15,
                    "ankle_plantarflexion_assist_torque_pct": 10,
                }
        else:
            findings.append("步行速度未报告")
            torque_params = {
                "hip_flexion_assist_torque_pct": 25,
                "hip_extension_assist_torque_pct": 20,
                "knee_flexion_assist_torque_pct": 30,
                "knee_extension_assist_torque_pct": 35,
                "ankle_dorsiflexion_assist_torque_pct": 25,
                "ankle_plantarflexion_assist_torque_pct": 15,
            }

        # --- 支撑相比率分析 ---
        if stance_ratio:
            normal_sr = GAIT_NORMALS.get("stance_swing_ratio", 0.6)
            if abs(stance_ratio - normal_sr) > 0.1:
                if stance_ratio > normal_sr:
                    findings.append(f"支撑相延长 ({stance_ratio:.2f} vs 正常 {normal_sr})，提示平衡信心不足或关节不稳")
                else:
                    findings.append(f"摆动相延长，支撑相缩短 ({stance_ratio:.2f})，可能为疼痛回避步态")

        # --- 对称性分析 ---
        if step_length_sym and abs(step_length_sym) > 10:
            findings.append(f"步长不对称指数: {step_length_sym} (|SI| > 10 提示显著不对称)")

        # --- 变异度分析 ---
        if cadence_cv > 5.0:
            findings.append(f"步频变异度增高 (CV: {cadence_cv}%)，步态稳定性下降")

        if not findings:
            findings.append("步态参数在正常范围内")

        # --- 时序参数建议 ---
        if walking_speed < 0.8:
            timing_params = {
                "stance_to_swing_trigger_pct": 55,
                "swing_to_stance_trigger_pct": 95,
                "hip_flexion_onset_pct": 50,
                "knee_flexion_onset_pct": 55,
                "push_off_assist_onset_pct": 40,
            }
        else:
            timing_params = {
                "stance_to_swing_trigger_pct": 60,
                "swing_to_stance_trigger_pct": 98,
                "hip_flexion_onset_pct": 55,
                "knee_flexion_onset_pct": 60,
                "push_off_assist_onset_pct": 45,
            }

        # --- 跌倒风险 ---
        risk_score = 0
        if cadence > 0 and cadence < 80:
            risk_score += 15
        if cadence_cv > 8:
            risk_score += 25
        elif cadence_cv > 5:
            risk_score += 15
        if walking_speed > 0 and walking_speed < 0.4:
            risk_score += 30
        elif walking_speed > 0 and walking_speed < 0.8:
            risk_score += 15
        if abs(step_length_sym) > 15:
            risk_score += 25
        elif abs(step_length_sym) > 10:
            risk_score += 10

        if risk_score >= 50:
            fall_risk = "high"
        elif risk_score >= 25:
            fall_risk = "medium"
        else:
            fall_risk = "low"

        # --- 步态质量评分 ---
        quality_label = (
            "优秀" if gait_score >= 85 else
            "良好" if gait_score >= 70 else
            "一般" if gait_score >= 55 else
            "较差" if gait_score >= 40 else
            "严重受损"
        )

        # --- 步行速度功能分类 ---
        if walking_speed <= 0:
            speed_category = "未评估"
        elif walking_speed < 0.4:
            speed_category = "家庭性步行者 (household ambulator)"
        elif walking_speed < 0.8:
            speed_category = "有限社区步行者 (limited community ambulator)"
        elif walking_speed < 1.2:
            speed_category = "社区步行者 (community ambulator)"
        else:
            speed_category = "正常社区步行者"

        # --- 外骨骼调整计划 ---
        exo_adjustment_plan = {
            "primary_assist_mode": (
                "高辅助模式 — 全步态周期力矩辅助" if walking_speed < 0.4
                else "中等辅助模式 — 关键步态阶段力矩辅助" if walking_speed < 0.8
                else "轻度辅助模式 — 仅异常阶段力矩辅助"
            ),
            "torque_profile": "基于步态相位的渐变扭矩曲线 (ramp-up / ramp-down)",
            "adaptive_control_strategy": (
                "根据步态质量评分自适应调节辅助水平，目标评分 > 70"
            ),
            "safety_limits": {
                "max_joint_torque_pct": 70,
                "spasticity_detection_threshold": 1.5,
                "emergency_stop_torque_override_pct": 80,
                "imbalance_detection_sensitivity": "medium",
            },
        }

        return {
            "overall_assessment": (
                f"基于规则的增强步态评估: 步态质量 {quality_label} ({gait_score}/100), "
                f"功能分类: {speed_category}"
            ),
            "gait_pattern": (
                "足下垂步态" if torque_params.get("ankle_dorsiflexion_assist_torque_pct", 0) >= 30
                else "Trendelenburg 步态" if abs(step_length_sym) > 15
                else "镇痛步态 (疼痛回避)" if stance_ratio < 0.55
                else "偏瘫步态 (划圈步态)" if abs(step_length_sym) > 10
                else "正常步态模式"
            ),
            "gait_quality_score": gait_score,
            "temporal_spatial_analysis": {
                "step_length_status": (
                    "shortened" if isinstance(step_len, (int, float)) and step_len < 55
                    else "asymmetric" if abs(step_length_sym) > 10
                    else "normal"
                ),
                "cadence_status": (
                    "bradykinetic" if cadence > 0 and cadence < 80
                    else "tachykinetic" if cadence > 120
                    else "normal"
                ),
                "walking_speed_status": (
                    "very_slow" if 0 < walking_speed < 0.4
                    else "slow" if 0 < walking_speed < 0.8
                    else "normal"
                ),
                "stance_swing_ratio_status": (
                    "altered" if stance_ratio and abs(stance_ratio - 0.6) > 0.1
                    else "normal"
                ),
            },
            "kinematic_chain_analysis": (
                "下肢动力链分析: 需结合关节 ROM 评估确定近端/远端功能障碍来源"
            ),
            "abnormalities": findings,
            "symmetry_assessment": (
                f"步长对称指数: {step_length_sym} (|SI| < 10 为正常)"
            ),
            "risk_of_falls": fall_risk,
            "gait_phase_dysfunction": (
                "支撑相稳定性不足" if stance_ratio > 0.65
                else "摆动相廓清不足" if stance_ratio < 0.55
                else "步态相位功能正常"
            ),
            "exoskeleton_recommendations": [
                f"髋屈曲辅助扭矩: {torque_params.get('hip_flexion_assist_torque_pct', 25)}% MVC (摆动相前期)",
                f"膝伸展辅助扭矩: {torque_params.get('knee_extension_assist_torque_pct', 35)}% MVC (支撑相)",
                f"踝背屈辅助扭矩: {torque_params.get('ankle_dorsiflexion_assist_torque_pct', 25)}% MVC (摆动相全程)",
                f"蹬地辅助扭矩: {torque_params.get('ankle_plantarflexion_assist_torque_pct', 15)}% MVC (支撑相末期)",
                "自适应触发: 基于实时步态相位检测的动态触发",
            ],
            "exoskeleton_torque_parameters": torque_params,
            "exoskeleton_timing_parameters": timing_params,
            "exoskeleton_adjustment_plan": exo_adjustment_plan,
            "rehabilitation_plan": [
                "步态训练: 在平行杠内进行对称性步态训练",
                "平衡训练: 单腿站立及动态重心转移训练",
                "下肢肌力训练: 靶向臀中肌、股四头肌、胫前肌",
                "功能性电刺激 (FES): 如适用，用于足下垂矫正",
            ],
            "gait_training_recommendations": [
                "节拍器辅助步态训练以改善步频和对称性",
                "视觉反馈步态训练 (镜子/视频)",
                "逐步减少外骨骼辅助水平的阶梯式训练方案",
            ],
        }

    # ------------------------------------------------------------------ #
    # 进展报告 (增强版)
    # ------------------------------------------------------------------ #

    def _handle_generate_progress_report(self, message: Dict[str, Any]) -> Dict[str, Any]:
        request = message.get("content", {}).get("generate_progress_report", {})
        sender_id = message.get("sender_id", "unknown")
        patient_id = request.get("patient_id", "")
        current_data = request.get("current_data", {})

        # 获取历史数据
        measurements: List[Dict[str, Any]] = []
        baseline = None
        if self.memory_system:
            measurements = self.memory_system.get_rehab_measurements(patient_id)
            baseline = self.memory_system.get_rehab_baseline(patient_id)

        # ★ Inject current_data as synthetic measurements if no history exists
        if not measurements and current_data:
            now_ts = datetime.now(timezone.utc).isoformat()
            latest_angles = current_data.get("latest_angles", {})
            rom_session = current_data.get("rom_session")
            for joint_name, angle in latest_angles.items():
                measurements.append({
                    "joint_name": joint_name,
                    "angle": float(angle),
                    "plane": rom_session.get("plane", "sagittal") if rom_session else "sagittal",
                    "timestamp_utc": now_ts,
                })
            # If ROM session exists, add max/min as additional measurements
            if rom_session:
                jn = rom_session.get("joint", "")
                for label, val in [("_max", rom_session.get("max")), ("_min", rom_session.get("min"))]:
                    if val is not None:
                        measurements.append({
                            "joint_name": jn + label,
                            "angle": float(val),
                            "plane": rom_session.get("plane", "sagittal"),
                            "timestamp_utc": now_ts,
                            "notes": f"ROM session: {rom_session.get('rom')}° over {rom_session.get('samples', 0)} samples",
                        })
            logger.info("注入 %d 条实时测量数据用于报告生成", len(measurements))

        # ★ If still no data, return a helpful message instead of empty report
        if not measurements and not baseline:
            return self.send_message(sender_id, {
                "status": "report_generated",
                "patient_id": patient_id,
                "patient_info": {"name": "N/A", "age": "N/A"},
                "joint_summary": {},
                "progress_report": {
                    "report_title": "Waiting for initial data",
                    "summary": "No joint measurements collected yet. Open camera, select a joint, start ROM recording to capture range-of-motion data. Steps: 1) open camera -> 2) select joint (knee/hip/shoulder/elbow) -> 3) click StartROM -> 4) move joint through full range -> 5) click StopROM (auto-saves) -> 6) click SaveMeasurement -> 7) click SetBaseline -> 8) generate report again.",
                    "overall_trend": "insufficient_data",
                    "key_improvements": [],
                    "remaining_deficits": [],
                    "exoskeleton_adjustment_plan": "Pending baseline data collection",
                    "rehabilitation_goals": ["Complete initial ROM assessment", "Establish personal baseline"],
                    "recommendations": ["Open camera and measure all major joints (knee/hip/shoulder/elbow)", "Record at least 10 seconds of ROM data per joint", "Save measurements and set baseline after collection"],
                    "next_assessment": "Immediately after first measurement",
                },
                "generated_at": datetime.now(timezone.utc).isoformat(),
            })

        patient_info = {}
        if self.memory_system:
            info = self.memory_system.get_patient_info(patient_id)
            if info:
                patient_info = {"name": info.get("name", "未知"), "age": info.get("age", "未知")}

        # 汇总统计
        joint_summary: Dict[str, List[float]] = {}
        joint_timestamps: Dict[str, List[str]] = {}
        for m in measurements:
            jn = m.get("joint_name", "unknown")
            angle = m.get("angle")
            ts = m.get("timestamp_utc", "")
            if angle is not None:
                joint_summary.setdefault(jn, []).append(angle)
                joint_timestamps.setdefault(jn, []).append(ts)

        summary = {}
        for jn, angles in joint_summary.items():
            summary[jn] = {
                "count": len(angles),
                "latest": angles[-1] if angles else None,
                "min": min(angles) if angles else None,
                "max": max(angles) if angles else None,
                "avg": round(sum(angles) / len(angles), 1) if angles else None,
            }

        # ---- 统计趋势分析 ----
        trend_analysis = {}
        for jn, angles in joint_summary.items():
            if len(angles) >= 3:
                trend_analysis[jn] = self._compute_joint_trend(
                    angles, joint_timestamps.get(jn, [])
                )

        # ---- 恢复时间线预测 ----
        recovery_projection = {}
        for jn, angles in joint_summary.items():
            if len(angles) >= 3:
                normal_range = JOINT_NORMALS.get(
                    self._normalize_joint_name(jn), {}
                )
                target = normal_range.get("flexion", 180)
                if angles[-1] < target:
                    recovery_projection[jn] = self._project_recovery(angles, target)

        report: Dict[str, Any]
        if self.llm_service:
            report = self._generate_progress_with_llm(
                patient_id, patient_info, summary, baseline, trend_analysis, recovery_projection
            )
        else:
            report = self._simple_progress_report(
                patient_id, patient_info, summary, baseline, trend_analysis, recovery_projection
            )

        # 保存报告
        if self.pose_analyzer:
            self.pose_analyzer.save_progress_report(patient_id, {
                "report": report,
                "joint_summary": summary,
                "trend_analysis": trend_analysis,
                "recovery_projection": recovery_projection,
            })

        return self.send_message(sender_id, {
            "status": "report_generated",
            "patient_id": patient_id,
            "patient_info": patient_info,
            "joint_summary": summary,
            "trend_analysis": trend_analysis,
            "recovery_projection": recovery_projection,
            "progress_report": report,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        })

    def _compute_joint_trend(
        self, angles: List[float], timestamps: List[str]
    ) -> Dict[str, Any]:
        """计算单个关节的统计趋势 (改进速率/周)。"""
        n = len(angles)
        if n < 2:
            return {"direction": "insufficient_data", "improvement_per_week": 0.0}

        # 使用索引作为时间代理, 同时尝试解析时间戳计算实际天数
        x_vals = list(range(n))
        mean_x = sum(x_vals) / n
        mean_y = sum(angles) / n

        numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_vals, angles))
        denominator = sum((x - mean_x) ** 2 for x in x_vals)

        if abs(denominator) < 1e-10:
            slope = 0.0
        else:
            slope = numerator / denominator

        # 计算实际时间跨度 (天)
        days_span = n  # 默认假设每天一次测量
        if timestamps and len(timestamps) >= 2:
            try:
                from datetime import datetime as dt
                t0 = dt.fromisoformat(timestamps[0].replace("Z", "+00:00"))
                t1 = dt.fromisoformat(timestamps[-1].replace("Z", "+00:00"))
                days_span = max(1, (t1 - t0).total_seconds() / 86400.0)
            except Exception:
                pass

        # 每单位 (测量间隔) 改善量换算为每周改善量
        weeks_span = max(1.0, days_span / 7.0)
        improvement_per_week = round(slope * n / weeks_span, 2) if weeks_span > 0 else round(slope, 2)

        # R²
        ss_res = sum((y - (slope * x + (mean_y - slope * mean_x))) ** 2 for x, y in zip(x_vals, angles))
        ss_tot = sum((y - mean_y) ** 2 for y in angles)
        r_squared = max(0.0, min(1.0, 1.0 - (ss_res / max(ss_tot, 1e-10))))

        # 方向
        threshold = 0.01 * abs(mean_y) if abs(mean_y) > 1e-6 else 0.1
        if abs(slope) < max(threshold, 0.001):
            direction = "stable"
        elif slope > 0:
            direction = "improving"
        else:
            direction = "declining"

        return {
            "direction": direction,
            "improvement_per_week": improvement_per_week,
            "r_squared": round(r_squared, 4),
            "slope_per_measurement": round(slope, 4),
            "sample_size": n,
            "days_span": round(days_span, 1),
            "latest_value": angles[-1],
            "initial_value": angles[0],
            "total_change": round(angles[-1] - angles[0], 1),
        }

    def _project_recovery(self, angles: List[float], target: float) -> Dict[str, Any]:
        """基于线性趋势预测恢复到正常值的时间线。"""
        n = len(angles)
        if n < 2:
            return {"projected_weeks_to_target": None, "confidence": "insufficient_data"}

        x_vals = list(range(n))
        mean_x = sum(x_vals) / n
        mean_y = sum(angles) / n

        numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_vals, angles))
        denominator = sum((x - mean_x) ** 2 for x in x_vals)

        if abs(denominator) < 1e-10 or numerator <= 0:
            # 无改善或改善不足以预测
            return {
                "projected_weeks_to_target": None,
                "current_value": angles[-1],
                "target_value": target,
                "remaining_deficit": round(target - angles[-1], 1),
                "confidence": "no_significant_trend",
            }

        slope = numerator / denominator
        intercept = mean_y - slope * mean_x
        current_val = angles[-1]

        if current_val >= target:
            return {
                "projected_weeks_to_target": 0,
                "current_value": current_val,
                "target_value": target,
                "remaining_deficit": 0,
                "confidence": "already_at_target",
            }

        remaining = target - current_val
        # slope 是每测量间隔的变化量
        # 假设每天一次测量 → weeks = remaining / slope / 7
        if slope > 0.001:
            measurements_needed = remaining / slope
            weeks_needed = max(0, round(measurements_needed / 7, 1))
        else:
            weeks_needed = None

        # 置信度
        ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(x_vals, angles))
        ss_tot = sum((y - mean_y) ** 2 for y in angles)
        r_squared = max(0.0, min(1.0, 1.0 - (ss_res / max(ss_tot, 1e-10))))

        if r_squared > 0.7 and n >= 5:
            confidence = "high"
        elif r_squared > 0.4 or n >= 3:
            confidence = "moderate"
        else:
            confidence = "low"

        return {
            "projected_weeks_to_target": weeks_needed,
            "projected_measurements_needed": round(measurements_needed) if weeks_needed is not None else None,
            "current_value": current_val,
            "target_value": target,
            "remaining_deficit": round(remaining, 1),
            "improvement_per_measurement": round(slope, 2),
            "r_squared": round(r_squared, 4),
            "confidence": confidence,
        }

    def _generate_progress_with_llm(
        self,
        patient_id: str,
        patient_info: Dict[str, Any],
        summary: Dict[str, Any],
        baseline: Optional[Dict[str, Any]],
        trend_analysis: Dict[str, Any],
        recovery_projection: Dict[str, Any],
    ) -> Dict[str, Any]:
        """使用 LLM 生成增强康复进展报告。"""
        prompt = f"""你是一位资深康复医学专家。请根据以下数据生成康复进展综合报告：

## 患者信息
{json.dumps(patient_info, ensure_ascii=False)}

## 关节测量汇总
{json.dumps(summary, ensure_ascii=False, indent=2)}

## 基线数据
{json.dumps(baseline, ensure_ascii=False, indent=2) if baseline else '未设置基线'}

## 统计趋势分析
{json.dumps(trend_analysis, ensure_ascii=False, indent=2)}

## 恢复时间线预测
{json.dumps(recovery_projection, ensure_ascii=False, indent=2)}

## 正常参考值
{json.dumps(JOINT_NORMALS, ensure_ascii=False, indent=2)}

请以 JSON 格式返回：
{{
  "report_title": "报告标题",
  "summary": "综合康复进展总结（中文，300字以内）",
  "overall_trend": "improving / stable / deteriorating",
  "key_improvements": ["改善点1", "改善点2", ...],
  "remaining_deficits": ["仍存在的缺陷1", "缺陷2", ...],
  "trend_summary": "趋势分析总结 (基于统计数据)",
  "recovery_outlook": "恢复前景评估",
  "projected_milestones": [
    {{"milestone": "里程碑描述", "estimated_weeks": "预计周数", "confidence": "high/medium/low"}}
  ],
  "exoskeleton_adjustment_plan": {{
    "current_phase": "当前外骨骼辅助阶段",
    "recommended_changes": "建议调整内容",
    "weaning_plan": "逐步减少辅助的撤除计划",
    "weaning_criteria": ["撤除标准1", "标准2"]
  }},
  "rehabilitation_goals": ["短期目标", "长期目标"],
  "recommendations": ["综合建议1", "建议2", ...],
  "next_assessment": "下次评定时间建议"
}}"""

        try:
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是资深康复医学专家，专精于外骨骼康复评定。请以 JSON 格式返回评估结果。",
                temperature=0.3,
                max_tokens=2000,
            )
            result = extract_json_object(response) if extract_json_object else None
            if result:
                return result
        except Exception as e:
            logger.error("LLM 进展报告生成失败: %s", e)

        return self._simple_progress_report(
            patient_id, patient_info, summary, baseline, trend_analysis, recovery_projection
        )

    @staticmethod
    def _simple_progress_report(
        patient_id: str,
        patient_info: Dict[str, Any],
        summary: Dict[str, Any],
        baseline: Optional[Dict[str, Any]],
        trend_analysis: Dict[str, Any],
        recovery_projection: Dict[str, Any],
    ) -> Dict[str, Any]:
        """无 LLM 时的增强规则进展报告。"""
        # 确定整体趋势
        directions = [t.get("direction") for t in trend_analysis.values()]
        improving_count = directions.count("improving")
        declining_count = directions.count("declining")
        stable_count = directions.count("stable")

        if improving_count > declining_count and improving_count > stable_count:
            overall_trend = "improving"
        elif declining_count > improving_count:
            overall_trend = "declining"
        else:
            overall_trend = "stable"

        # 汇总关键改善
        key_improvements = []
        remaining_deficits = []
        for jn, trend in trend_analysis.items():
            if trend.get("direction") == "improving":
                key_improvements.append(
                    f"{jn}: 每周改善 {trend.get('improvement_per_week', 0):.1f}° "
                    f"(总计变化: {trend.get('total_change', 0):.1f}°)"
                )
            elif trend.get("direction") == "declining":
                remaining_deficits.append(
                    f"{jn}: 趋势下降 {abs(trend.get('improvement_per_week', 0)):.1f}°/周"
                )
            elif trend.get("direction") == "stable":
                remaining_deficits.append(f"{jn}: 进展停滞")

        if not key_improvements:
            key_improvements.append("暂无明显改善趋势")

        # 恢复里程碑
        projected_milestones = []
        for jn, proj in recovery_projection.items():
            weeks = proj.get("projected_weeks_to_target")
            if weeks is not None:
                projected_milestones.append({
                    "milestone": f"{jn} 达到正常活动范围",
                    "estimated_weeks": weeks,
                    "confidence": proj.get("confidence", "moderate"),
                })

        # 外骨骼撤除建议
        weaning_plan: Dict[str, Any] = {
            "current_phase": (
                "初始适应阶段 (高辅助)" if improving_count == 0
                else "积极康复阶段 (中辅助)" if overall_trend == "improving"
                else "维持/评估阶段"
            ),
            "recommended_changes": "",
            "weaning_plan": "",
            "weaning_criteria": [],
        }

        if overall_trend == "improving":
            # 检查是否有任何关节接近正常值 (≥85%)
            near_normal = []
            for jn, data in summary.items():
                latest = data.get("latest")
                if latest is not None:
                    base_joint = RehabAssessmentAgent._normalize_joint_name(jn)
                    norm = JOINT_NORMALS.get(base_joint, {}).get("flexion", 180)
                    if norm > 0 and latest / norm >= 0.85:
                        near_normal.append(jn)

            if near_normal:
                weaning_plan["recommended_changes"] = (
                    f"以下关节已达到正常值 85% 以上: {', '.join(near_normal)}。"
                    "建议逐步降低对应关节的辅助扭矩 10%/周。"
                )
                weaning_plan["weaning_plan"] = (
                    "第1周: 降低辅助扭矩至当前 75%；第2周: 降低至 50%；"
                    "第3周: 降低至 25%；第4周: 仅保留安全监控模式"
                )
                weaning_plan["weaning_criteria"] = [
                    "ROM 达成率 ≥ 85% 正常值",
                    "连续 2 周无明显退步",
                    "步态质量评分 ≥ 60",
                    "患者报告疼痛 VAS ≤ 3/10",
                ]
            else:
                weaning_plan["recommended_changes"] = (
                    "当前改善趋势良好但尚未达到撤除标准。继续维持当前辅助水平，"
                    "每 2 周评估撤除指标。"
                )
                weaning_plan["weaning_criteria"] = [
                    "ROM 达成率 ≥ 80% 正常值",
                    "步态质量评分 ≥ 55",
                    "稳定的改善趋势 (R² > 0.5)",
                ]
        else:
            weaning_plan["recommended_changes"] = (
                "当前不建议减少外骨骼辅助。需先稳定趋势并优化康复方案。"
            )

        return {
            "report_title": f"康复进展报告 — 患者 {patient_id}",
            "summary": (
                f"整体趋势: {overall_trend}。"
                f"{len(trend_analysis)} 个关节有足够数据进行趋势分析，"
                f"其中 {improving_count} 个改善, {stable_count} 个稳定, {declining_count} 个退步。"
            ),
            "overall_trend": overall_trend,
            "key_improvements": key_improvements,
            "remaining_deficits": remaining_deficits or ["所有评估指标均在正常范围"],
            "trend_summary": (
                f"基于 {len(trend_analysis)} 个关节的回归分析, "
                f"总体方向: {overall_trend}"
            ),
            "recovery_outlook": (
                f"预计 {len(projected_milestones)} 个关节可在合理时间内达到康复目标"
                if projected_milestones else "当前数据不足以建立恢复时间线预测"
            ),
            "projected_milestones": projected_milestones,
            "exoskeleton_adjustment_plan": weaning_plan,
            "rehabilitation_goals": [
                "短期 (4周): 各关节 ROM 改善 ≥ 10%",
                "长期 (12周): 功能性独立步行 (FAC ≥ 4)",
            ],
            "recommendations": [
                "持续 ROM 训练及功能性步态训练",
                "每 1-2 周进行标准化评定",
                "根据趋势分析及时调整外骨骼辅助参数",
                "结合患者反馈优化训练强度",
            ],
            "next_assessment": "建议 1-2 周后进行下次评定",
        }

    # ------------------------------------------------------------------ #
    # 基线对比 (增强版)
    # ------------------------------------------------------------------ #

    def _handle_compare_baseline(self, message: Dict[str, Any]) -> Dict[str, Any]:
        request = message.get("content", {}).get("compare_baseline_request", {})
        sender_id = message.get("sender_id", "unknown")
        patient_id = request.get("patient_id", "")

        if not self.pose_analyzer:
            return self.send_message(sender_id, {
                "status": "error",
                "message": "姿态分析器不可用",
            })

        baseline = self.pose_analyzer.get_baseline(patient_id)
        measurements = self.pose_analyzer.get_measurement_history(patient_id)

        # 汇总最近测量
        latest_by_joint: Dict[str, float] = {}
        for m in reversed(measurements):
            jn = m.get("joint_name", "")
            if jn not in latest_by_joint and m.get("angle") is not None:
                latest_by_joint[jn] = m["angle"]

        comparisons = {}
        exo_adjustments = []
        if baseline:
            for jn, base_angle in baseline.get("measurements", {}).items():
                latest_angle = latest_by_joint.get(jn)
                if latest_angle is not None:
                    diff = round(latest_angle - base_angle, 1)
                    base_joint = self._normalize_joint_name(jn)
                    normal_vals = JOINT_NORMALS.get(base_joint, {})
                    normal_target = normal_vals.get("flexion", 180)

                    # 计算达成率
                    baseline_pct = round(base_angle / normal_target * 100, 1) if normal_target > 0 else 0.0
                    latest_pct = round(latest_angle / normal_target * 100, 1) if normal_target > 0 else 0.0
                    improvement_pct = round(latest_pct - baseline_pct, 1)

                    # 确定改善方向 (取决于关节和运动)
                    improved = diff > 0 if "extension" not in jn else diff < 0

                    comparisons[jn] = {
                        "baseline": base_angle,
                        "latest": latest_angle,
                        "difference": diff,
                        "improved": improved,
                        "baseline_pct_of_normal": baseline_pct,
                        "latest_pct_of_normal": latest_pct,
                        "improvement_pct": improvement_pct,
                        "normal_target": normal_target,
                    }

                    # 生成外骨骼调整建议
                    if improved and latest_pct >= 75:
                        exo_adjustments.append(
                            f"{jn}: 改善显著 (基线 {baseline_pct}% → 当前 {latest_pct}%)，"
                            f"建议下调辅助扭矩 15-25%"
                        )
                    elif not improved and latest_pct < 60:
                        exo_adjustments.append(
                            f"{jn}: 改善不足 (当前 {latest_pct}%)，"
                            f"建议上调辅助扭矩或调整辅助策略"
                        )

        return self.send_message(sender_id, {
            "status": "comparison_complete",
            "patient_id": patient_id,
            "has_baseline": baseline is not None,
            "comparisons": comparisons,
            "exoskeleton_adjustment_plan": {
                "based_on": "baseline_comparison",
                "joint_adjustments": exo_adjustments,
                "overall_recommendation": (
                    "多数关节呈改善趋势，可考虑整体下调辅助水平"
                    if len([c for c in comparisons.values() if c.get("improved")])
                    > len([c for c in comparisons.values() if not c.get("improved")])
                    else "改善趋势不足，维持或增加辅助水平"
                ),
            },
            "comparison": {
                "comparisons": comparisons,
                "summary": f"已对比 {len(comparisons)} 个关节的基线与最新测量数据",
            },
        })

    # ------------------------------------------------------------------ #
    # ADL 评定 (新增)
    # ------------------------------------------------------------------ #

    def _handle_assess_adl(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """处理日常生活活动能力 (ADL) 评定请求。"""
        request = message.get("content", {}).get("assess_adl_request", {})
        sender_id = message.get("sender_id", "unknown")
        patient_id = request.get("patient_id", "")

        # 输入: Barthel 各项目分值和/或 FIM 各项目分值
        barthel_scores = request.get("barthel_scores", {})
        fim_scores = request.get("fim_scores", {})
        patient_notes = request.get("notes", "")

        if self.llm_service:
            assessment = self._assess_adl_with_llm(
                patient_id, barthel_scores, fim_scores, patient_notes
            )
        else:
            assessment = self._simple_adl_assessment(
                patient_id, barthel_scores, fim_scores, patient_notes
            )

        return self.send_message(sender_id, {
            "status": "adl_assessment_complete",
            "patient_id": patient_id,
            "adl_assessment": assessment,
        })

    def _assess_adl_with_llm(
        self,
        patient_id: str,
        barthel_scores: Dict[str, int],
        fim_scores: Dict[str, int],
        patient_notes: str,
    ) -> Dict[str, Any]:
        """使用 LLM 进行 ADL 评定。"""
        # 计算部分自动汇总
        barthel_total = sum(barthel_scores.values()) if barthel_scores else None
        barthel_category = self._classify_barthel(barthel_total) if barthel_total is not None else "未评估"

        fim_summary = {}
        if fim_scores:
            for domain, items in FIM_DOMAINS.items():
                domain_scores = {item: fim_scores.get(item, 0) for item in items if item in fim_scores}
                if domain_scores:
                    fim_summary[domain] = {
                        "items": domain_scores,
                        "subtotal": sum(domain_scores.values()),
                    }

        prompt = f"""你是一位资深康复医学专家和作业治疗师，请评估以下患者的日常生活活动能力 (ADL)：

## 患者ID
{patient_id}

## Barthel Index 评分
{json.dumps(barthel_scores, ensure_ascii=False, indent=2)}
**Barthel 总分**: {barthel_total} / 100
**功能分类**: {barthel_category}

## FIM (功能独立性评定) 评分
{json.dumps(fim_summary, ensure_ascii=False, indent=2)}

## 患者备注
{patient_notes if patient_notes else '无'}

## 参考标准
Barthel Index 项目及最高分: {json.dumps(BARTHEL_ITEMS, ensure_ascii=False)}
FIM 领域: {json.dumps(FIM_DOMAINS, ensure_ascii=False)}

请以 JSON 格式返回：
{{
  "barthel_total": "Barthel 总分",
  "barthel_category": "完全独立 / 轻度依赖 / 中度依赖 / 重度依赖 / 完全依赖",
  "fim_motor_subscore": "FIM 运动功能子评分 (如适用)",
  "fim_cognitive_subscore": "FIM 认知功能子评分 (如适用)",
  "fim_total": "FIM 总分 (如适用)",
  "adl_deficit_areas": ["存在缺损的 ADL 领域", ...],
  "adl_strengths": ["功能保留较好的领域", ...],
  "exoskeleton_impact_on_adl": "外骨骼对 ADL 表现的影响分析（中文）",
  "exoskeleton_adjustment_plan": {{
    "adl_specific_adjustments": ["针对 ADL 的外骨骼调整建议1", "建议2"],
    "task_specific_profiles": ["任务特定辅助模式建议"],
    "independence_target": "目标自理水平"
  }},
  "functional_recommendations": ["功能训练建议1", "建议2", ...],
  "adaptive_equipment_suggestions": ["辅助器具建议1", "建议2", ...],
  "caregiver_recommendations": ["照护建议1", "建议2", ...],
  "reassessment_interval": "建议重评间隔"
}}"""

        try:
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是资深康复医学/作业治疗专家，专精于ADL评定和外骨骼辅助功能训练。请以 JSON 格式返回。",
                temperature=0.3,
                max_tokens=1500,
            )
            result = extract_json_object(response) if extract_json_object else None
            if result:
                return result
        except Exception as e:
            logger.error("LLM ADL 评定失败: %s", e)

        return self._simple_adl_assessment(patient_id, barthel_scores, fim_scores, patient_notes)

    @staticmethod
    def _simple_adl_assessment(
        patient_id: str,
        barthel_scores: Dict[str, int],
        fim_scores: Dict[str, int],
        patient_notes: str,
    ) -> Dict[str, Any]:
        """无 LLM 时的规则 ADL 评定。"""
        barthel_total = sum(barthel_scores.values()) if barthel_scores else None
        barthel_category = (
            RehabAssessmentAgent._classify_barthel(barthel_total)
            if barthel_total is not None
            else "未评估"
        )

        # 分析缺损领域
        deficit_areas = []
        strengths = []
        if barthel_scores:
            for item, max_score in BARTHEL_ITEMS.items():
                score = barthel_scores.get(item, max_score)
                pct = score / max_score * 100 if max_score > 0 else 100
                if pct < 60:
                    deficit_areas.append(f"{item}: {score}/{max_score} ({pct:.0f}%)")
                elif pct >= 90:
                    strengths.append(f"{item}: {score}/{max_score}")

        # FIM 汇总
        fim_total = None
        fim_motor = None
        fim_cognitive = None
        if fim_scores:
            fim_total = sum(fim_scores.values())
            motor_domains = {"self_care", "sphincter_control", "transfers", "locomotion"}
            cognitive_domains = {"communication", "social_cognition"}
            fim_motor = sum(
                fim_scores.get(item, 0)
                for domain, items in FIM_DOMAINS.items()
                if domain in motor_domains
                for item in items
            )
            fim_cognitive = sum(
                fim_scores.get(item, 0)
                for domain, items in FIM_DOMAINS.items()
                if domain in cognitive_domains
                for item in items
            )

        # 外骨骼 ADL 调整建议
        exo_adl_adjustments = []
        if barthel_scores:
            if barthel_scores.get("mobility", 15) < 10:
                exo_adl_adjustments.append(
                    "步态辅助模式: 增加支撑相膝伸展锁定辅助，提升转移和行走安全性"
                )
            if barthel_scores.get("transfers", 15) < 10:
                exo_adl_adjustments.append(
                    "坐-站转移模式: 启用髋/膝关节辅助力矩峰值模式，触发阈值降低至坐位角度"
                )
            if barthel_scores.get("dressing", 10) < 7:
                exo_adl_adjustments.append(
                    "ADL辅助模式: 扩展上肢外骨骼ROM限制以允许穿衣动作"
                )
            if barthel_scores.get("stairs", 10) < 7:
                exo_adl_adjustments.append(
                    "上下楼梯模式: 增加膝/踝关节协同辅助，提升蹬踏力量"
                )
            if barthel_scores.get("toilet_use", 10) < 7:
                exo_adl_adjustments.append(
                    "如厕转移模式: 优化坐-站转换的力矩-时间曲线"
                )

        return {
            "barthel_total": barthel_total,
            "barthel_category": barthel_category,
            "fim_motor_subscore": fim_motor,
            "fim_cognitive_subscore": fim_cognitive,
            "fim_total": fim_total,
            "adl_deficit_areas": deficit_areas if deficit_areas else ["无明显 ADL 缺损"],
            "adl_strengths": strengths if strengths else ["需进一步评估"],
            "exoskeleton_impact_on_adl": (
                "外骨骼辅助可显著改善转移、行走和如厕等依赖下肢功能的 ADL 项目。"
                "需根据具体缺损领域调整辅助模式和参数。"
            ),
            "exoskeleton_adjustment_plan": {
                "adl_specific_adjustments": exo_adl_adjustments or [
                    "维持当前通用辅助模式"
                ],
                "task_specific_profiles": [
                    "坐-站转移: 高扭矩瞬态辅助",
                    "平地行走: 标准步态辅助",
                    "上下楼梯: 增强蹬地辅助",
                    "穿衣/洗漱: 被动/低阻力模式",
                ],
                "independence_target": (
                    "轻度依赖 (Barthel ≥ 85)" if barthel_total is not None and barthel_total >= 85
                    else "中度依赖 → 轻度依赖过渡" if barthel_total is not None and barthel_total >= 60
                    else "重度依赖 → 中度依赖过渡"
                ),
            },
            "functional_recommendations": [
                "日常生活活动模拟训练 (进食、穿衣、如厕)",
                "坐-站转移强化训练",
                "功能性步行训练 (在不同地面和环境中)",
                "上下楼梯训练 (如适用)",
            ],
            "adaptive_equipment_suggestions": [
                "加高马桶座 (如如厕转移困难)",
                "长柄穿衣辅助器 (如上肢 ROM 受限)",
                "防滑浴椅 (如沐浴困难)",
                "步行辅助具 (根据实际需要选用手杖/助行器)",
            ],
            "caregiver_recommendations": [
                "根据患者功能水平提供恰当协助 (鼓励最大自主)",
                "学习正确的转移辅助技术",
                "关注皮肤完整性及压疮预防",
            ],
            "reassessment_interval": (
                "每周重评一次" if barthel_total is not None and barthel_total < 60
                else "每两周重评一次" if barthel_total is not None and barthel_total < 85
                else "每月重评一次"
            ),
        }

    @staticmethod
    def _classify_barthel(total: int) -> str:
        """根据 Barthel 总分分类功能独立性等级。"""
        if total >= 95:
            return "完全独立"
        elif total >= 75:
            return "轻度依赖"
        elif total >= 50:
            return "中度依赖"
        elif total >= 25:
            return "重度依赖"
        else:
            return "完全依赖"

    # ------------------------------------------------------------------ #
    # 外骨骼标定 (新增)
    # ------------------------------------------------------------------ #

    def _handle_calibrate_exoskeleton(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """处理外骨骼标定参数生成请求。"""
        request = message.get("content", {}).get("calibrate_exoskeleton_request", {})
        sender_id = message.get("sender_id", "unknown")
        patient_id = request.get("patient_id", "")

        # 输入数据
        rom_assessments = request.get("rom_assessments", {})
        gait_assessment = request.get("gait_assessment", {})
        patient_weight_kg = request.get("patient_weight_kg")
        patient_height_cm = request.get("patient_height_cm")
        affected_side = request.get("affected_side", "bilateral")
        exoskeleton_type = request.get("exoskeleton_type", "lower_limb")

        calibration = self._generate_calibration(
            patient_id, rom_assessments, gait_assessment,
            patient_weight_kg, patient_height_cm, affected_side, exoskeleton_type,
        )

        return self.send_message(sender_id, {
            "status": "calibration_generated",
            "patient_id": patient_id,
            "calibration": calibration,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        })

    def _generate_calibration(
        self,
        patient_id: str,
        rom_assessments: Dict[str, Any],
        gait_assessment: Dict[str, Any],
        patient_weight_kg: Optional[float],
        patient_height_cm: Optional[float],
        affected_side: str,
        exoskeleton_type: str,
    ) -> Dict[str, Any]:
        """基于评定数据生成外骨骼标定参数。"""
        # 默认值
        weight = patient_weight_kg or 70.0
        height = patient_height_cm or 170.0

        # ---- 关节扭矩辅助等级 ----
        torque_levels = self._compute_torque_levels(rom_assessments, gait_assessment, affected_side)

        # ---- ROM 限制设置 ----
        rom_limits = self._compute_rom_limits(rom_assessments, affected_side)

        # ---- 步态相位触发时序 ----
        gait_triggers = self._compute_gait_triggers(gait_assessment)

        # ---- 安全阈值 ----
        safety_thresholds = self._compute_safety_thresholds(
            rom_assessments, gait_assessment, weight, height
        )

        # ---- 外骨骼调整计划 ----
        exo_adjustment_plan = {
            "calibration_version": "1.0",
            "calibration_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "next_calibration_review": "2_weeks",
            "adaptive_strategy": (
                "基于步态质量评分的自适应调节：评分每提高 5 分，"
                "辅助扭矩下调 5%，直至达到目标独立性水平"
            ),
            "expected_outcomes": {
                "1_week": "ROM 改善 5-10%",
                "4_weeks": "步态质量评分提升 10-15 分",
                "12_weeks": "目标: 功能性独立步行 (FAC >= 4)",
            },
        }

        return {
            "patient_id": patient_id,
            "exoskeleton_type": exoskeleton_type,
            "affected_side": affected_side,
            "joint_torque_assist_levels": torque_levels,
            "rom_limit_settings": rom_limits,
            "gait_phase_trigger_timing": gait_triggers,
            "safety_thresholds": safety_thresholds,
            "exoskeleton_adjustment_plan": exo_adjustment_plan,
            "patient_parameters": {
                "weight_kg": weight,
                "height_cm": height,
            },
        }

    def _compute_torque_levels(
        self,
        rom_assessments: Dict[str, Any],
        gait_assessment: Dict[str, Any],
        affected_side: str,
    ) -> Dict[str, Any]:
        """计算关节扭矩辅助等级。"""
        torque_levels: Dict[str, Any] = {
            "global_assist_mode": "adaptive",
            "max_total_assist_pct": 60,
        }

        # 从步态评估中获取扭矩建议
        gait_torque = gait_assessment.get("exoskeleton_torque_parameters", {})

        joints = ["hip", "knee", "ankle"]
        for joint in joints:
            joint_key = f"{joint}_flexion_assist_torque_pct"
            gait_val = gait_torque.get(joint_key, 25)

            # 从 ROM 评估调整
            rom_data = rom_assessments.get(joint)
            if rom_data and isinstance(rom_data, dict):
                deficit = rom_data.get("ipsilateral_deficit", 0)
                # ROM 缺损越大，扭矩建议越高
                rom_adjusted = min(70, max(10, deficit * 0.7))
                # 综合步态和 ROM 建议
                torque_levels[f"{joint}_flexion_assist_pct"] = round(
                    max(gait_val, rom_adjusted), 1
                )
            else:
                torque_levels[f"{joint}_flexion_assist_pct"] = gait_val

            # 伸展也类似处理
            ext_key = f"{joint}_extension_assist_torque_pct"
            gait_ext_val = gait_torque.get(ext_key, 20)
            torque_levels[ext_key] = gait_ext_val

        # 侧别区分 (如果单侧)
        if affected_side in ("right", "left"):
            torque_levels["affected_side_boost_pct"] = 10  # 患侧额外增加 10%
            unaffected_side = "left" if affected_side == "right" else "right"
            torque_levels[f"{unaffected_side}_side_reduction_pct"] = 15  # 健侧降低 15%

        return torque_levels

    def _compute_rom_limits(
        self, rom_assessments: Dict[str, Any], affected_side: str
    ) -> Dict[str, Any]:
        """计算 ROM 限制设置。"""
        rom_limits: Dict[str, Any] = {}

        for joint_name, assessment in rom_assessments.items():
            if not isinstance(assessment, dict):
                continue

            # 从评估或外骨骼调整计划中提取
            exo_plan = assessment.get("exoskeleton_adjustment_plan", {})
            deficit_by_plane = assessment.get("deficit_by_plane", {})

            target_joint = self._normalize_joint_name(joint_name)
            if target_joint not in rom_limits:
                rom_limits[target_joint] = {}

            flex_pct = deficit_by_plane.get("flexion_pct", 100.0)
            ext_pct = deficit_by_plane.get("extension_pct", 100.0)

            rom_limits[target_joint]["max_flexion_limit_pct"] = min(100, round(flex_pct * 1.15, 1))
            rom_limits[target_joint]["max_extension_limit_pct"] = min(100, round(ext_pct * 1.15, 1))
            rom_limits[target_joint]["soft_limit_tolerance_pct"] = 5.0
            rom_limits[target_joint]["hard_stop_pct"] = min(105, round(flex_pct * 1.2, 1))

            # 从 exo_adjustment_plan 补充
            if exo_plan:
                rom_limits[target_joint]["assist_direction"] = exo_plan.get("assist_direction", "flexion")
                rom_limits[target_joint]["safety_stop_torque_pct"] = exo_plan.get("safety_stop_torque_pct", 80)

        # 如果无评估数据，使用安全默认值
        if not rom_limits:
            rom_limits = {
                "hip": {"max_flexion_limit_pct": 90, "max_extension_limit_pct": 95, "soft_limit_tolerance_pct": 5, "hard_stop_pct": 100},
                "knee": {"max_flexion_limit_pct": 90, "max_extension_limit_pct": 95, "soft_limit_tolerance_pct": 5, "hard_stop_pct": 100},
                "ankle": {"max_flexion_limit_pct": 85, "max_extension_limit_pct": 95, "soft_limit_tolerance_pct": 5, "hard_stop_pct": 100},
            }

        return rom_limits

    def _compute_gait_triggers(self, gait_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """计算步态相位触发时序。"""
        # 优先使用 LLM/规则生成的时序参数
        timing = gait_assessment.get(
            "exoskeleton_timing_parameters",
            gait_assessment.get("exoskeleton_timing_parameters", {}),
        )

        if timing:
            return {
                "stance_to_swing_trigger": {
                    "gait_cycle_pct": timing.get("stance_to_swing_trigger_pct", 60),
                    "detection_method": "knee_angular_velocity",
                    "trigger_threshold_deg_per_s": 30.0,
                },
                "swing_to_stance_trigger": {
                    "gait_cycle_pct": timing.get("swing_to_stance_trigger_pct", 98),
                    "detection_method": "heel_contact_force",
                    "trigger_threshold_n": 20.0,
                },
                "hip_flexion_assist_onset": {
                    "gait_cycle_pct": timing.get("hip_flexion_onset_pct", 55),
                },
                "knee_flexion_assist_onset": {
                    "gait_cycle_pct": timing.get("knee_flexion_onset_pct", 60),
                },
                "push_off_assist_onset": {
                    "gait_cycle_pct": timing.get("push_off_assist_onset_pct", 45),
                },
                "ramp_up_time_ms": 100,
                "ramp_down_time_ms": 80,
            }

        # 默认值
        walking_speed = gait_assessment.get("walking_speed_m_s", 0)
        if isinstance(walking_speed, (int, float)) and walking_speed > 0:
            # 根据步行速度调整默认触发时序
            if walking_speed < 0.4:
                stance_to_swing = 50
                swing_to_stance = 92
            elif walking_speed < 0.8:
                stance_to_swing = 55
                swing_to_stance = 95
            else:
                stance_to_swing = 60
                swing_to_stance = 98
        else:
            stance_to_swing = 58
            swing_to_stance = 96

        return {
            "stance_to_swing_trigger": {
                "gait_cycle_pct": stance_to_swing,
                "detection_method": "knee_angular_velocity",
                "trigger_threshold_deg_per_s": 30.0,
            },
            "swing_to_stance_trigger": {
                "gait_cycle_pct": swing_to_stance,
                "detection_method": "heel_contact_force",
                "trigger_threshold_n": 20.0,
            },
            "hip_flexion_assist_onset": {"gait_cycle_pct": stance_to_swing - 5},
            "knee_flexion_assist_onset": {"gait_cycle_pct": stance_to_swing},
            "push_off_assist_onset": {"gait_cycle_pct": 45},
            "ramp_up_time_ms": 100,
            "ramp_down_time_ms": 80,
        }

    def _compute_safety_thresholds(
        self,
        rom_assessments: Dict[str, Any],
        gait_assessment: Dict[str, Any],
        weight_kg: float,
        height_cm: float,
    ) -> Dict[str, Any]:
        """计算安全阈值配置。"""
        # 基于体重的最大关节力矩限制
        # 膝关节峰值力矩约 0.5-0.8 Nm/kg
        max_knee_torque_nm = round(weight_kg * 0.6, 1)
        max_hip_torque_nm = round(weight_kg * 0.7, 1)
        max_ankle_torque_nm = round(weight_kg * 0.3, 1)

        # 痉挛检测参数
        spasticity_threshold = 1.5  # 力矩突变倍数

        # 跌倒检测参数
        fall_risk = gait_assessment.get("risk_of_falls", "medium")
        imbalance_threshold_deg = 20 if fall_risk == "high" else 30 if fall_risk == "medium" else 40

        # 综合
        thresholds = {
            "max_joint_torque_nm": {
                "knee": max_knee_torque_nm,
                "hip": max_hip_torque_nm,
                "ankle": max_ankle_torque_nm,
            },
            "torque_rate_limit_nm_per_s": {
                "knee": round(max_knee_torque_nm * 0.5, 1),
                "hip": round(max_hip_torque_nm * 0.5, 1),
                "ankle": round(max_ankle_torque_nm * 0.4, 1),
            },
            "spasticity_detection": {
                "torque_spike_ratio_threshold": spasticity_threshold,
                "response": "immediate_passive_mode",
                "recovery_time_s": 3.0,
            },
            "falls_prevention": {
                "imbalance_angle_threshold_deg": imbalance_threshold_deg,
                "response": "zero_assist_stiffen_mode",
                "recovery_time_s": 5.0,
            },
            "emergency_stop": {
                "activation": "manual_button_or_voice",
                "override_torque_limit_pct": 80,
                "power_off_time_s": 0.5,
            },
            "temperature_safety": {
                "motor_max_temp_c": 75.0,
                "battery_max_temp_c": 60.0,
                "response": "reduce_assist_50pct",
            },
        }

        # 从 ROM 评估中提取痉挛程度
        if rom_assessments:
            for assessment in rom_assessments.values():
                if isinstance(assessment, dict):
                    spasticity = assessment.get("spasticity_level")
                    if spasticity:
                        # 根据痉挛程度调整
                        spasticity_map = {"mild": 1.3, "moderate": 1.5, "severe": 1.8}
                        thresholds["spasticity_detection"]["torque_spike_ratio_threshold"] = (
                            spasticity_map.get(spasticity, 1.5)

                        )
                        break

        return thresholds
