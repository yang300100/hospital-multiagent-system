#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
运动指导引擎 — 康复训练模板、动作计数、姿态质量评分
"""

from __future__ import annotations

import logging
import math
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from utils.memory_system import MemorySystem
    from utils.pose_analyzer import PoseAnalyzer
except ImportError:
    MemorySystem = None  # type: ignore
    PoseAnalyzer = None  # type: ignore

logger = logging.getLogger("Hospital-MultiAgent-System")

# MediaPipe 关键点索引
KP = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}


class ExerciseTemplate:
    """康复训练动作模板。"""

    def __init__(
        self,
        id: str,
        name: str,
        label_zh: str,
        joint: str,
        side: str = "right",
        plane: str = "sagittal",
        target_rom_min: float = 0,
        target_rom_max: float = 90,
        rep_detect_low: float = 20,
        rep_detect_high: float = 80,
        bilateral: bool = False,
        cues_good: List[str] = None,
        cues_bad: List[str] = None,
    ) -> None:
        self.id = id
        self.name = name
        self.label_zh = label_zh
        self.joint = joint
        self.side = side
        self.plane = plane
        self.target_rom_min = target_rom_min
        self.target_rom_max = target_rom_max
        self.rep_detect_low = rep_detect_low
        self.rep_detect_high = rep_detect_high
        self.bilateral = bilateral
        self.cues_good = cues_good or ["做得好!", "保持节奏", "动作标准"]
        self.cues_bad = cues_bad or ["幅度不够", "再慢一些", "注意姿势"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "label_zh": self.label_zh,
            "joint": self.joint,
            "side": self.side,
            "plane": self.plane,
            "target_rom_min": self.target_rom_min,
            "target_rom_max": self.target_rom_max,
            "bilateral": self.bilateral,
        }


# 预定义的训练模板
EXERCISE_TEMPLATES: Dict[str, ExerciseTemplate] = {
    "knee_bend": ExerciseTemplate(
        id="knee_bend", name="Knee Bend", label_zh="膝弯曲",
        joint="knee", side="right", target_rom_min=5, target_rom_max=90,
        rep_detect_low=20, rep_detect_high=70, bilateral=True,
        cues_good=["弯曲到位!", "保持稳定", "慢慢伸直"],
        cues_bad=["弯得再深一些", "不要锁死膝盖"],
    ),
    "arm_raise_front": ExerciseTemplate(
        id="arm_raise_front", name="Arm Raise Front", label_zh="前举臂",
        joint="shoulder", side="right", target_rom_min=0, target_rom_max=160,
        rep_detect_low=30, rep_detect_high=140, bilateral=True,
        cues_good=["举臂到位!", "保持肩部稳定"],
        cues_bad=["举得再高一些", "不要耸肩"],
    ),
    "arm_raise_lateral": ExerciseTemplate(
        id="arm_raise_lateral", name="Arm Raise Lateral", label_zh="侧举臂",
        joint="shoulder", side="right", plane="coronal",
        target_rom_min=0, target_rom_max=150,
        rep_detect_low=30, rep_detect_high=130, bilateral=True,
        cues_good=["侧举到位!", "保持身体直立"],
        cues_bad=["侧举再高一些", "身体不要倾斜"],
    ),
    "squat": ExerciseTemplate(
        id="squat", name="Squat", label_zh="深蹲",
        joint="knee", side="right", target_rom_min=5, target_rom_max=90,
        rep_detect_low=30, rep_detect_high=80, bilateral=True,
        cues_good=["蹲下到位!", "背部挺直", "慢慢站起"],
        cues_bad=["再蹲深一点", "膝盖不要超过脚尖"],
    ),
    "elbow_curl": ExerciseTemplate(
        id="elbow_curl", name="Elbow Curl", label_zh="肘屈伸",
        joint="elbow", side="right", target_rom_min=10, target_rom_max=140,
        rep_detect_low=30, rep_detect_high=120, bilateral=True,
        cues_good=["屈肘到位!", "保持前臂稳定"],
        cues_bad=["屈肘幅度不够", "保持节奏"],
    ),
}


class ExerciseGuide:
    """实时运动指导引擎 — 管理训练会话、动作计数和姿态反馈。"""

    def __init__(
        self,
        memory_system: Optional[MemorySystem] = None,
        pose_analyzer: Optional[PoseAnalyzer] = None,
    ) -> None:
        self.memory_system = memory_system
        self.pose_analyzer = pose_analyzer

        # 每个患者的训练状态
        self._sessions: Dict[str, Dict[str, Any]] = {}

        # Socket.IO 发射器
        self._socketio_emit: Optional[Callable[..., None]] = None

        # 从设置加载配置
        try:
            from config.settings import SETTINGS
            self.rep_completion_threshold = getattr(SETTINGS, "exercise_rep_completion_threshold", 0.85)
            self.form_score_window = getattr(SETTINGS, "exercise_form_score_window", 10)
        except ImportError:
            self.rep_completion_threshold = 0.85
            self.form_score_window = 10

        logger.info("ExerciseGuide 初始化完成 (模板数=%d)", len(EXERCISE_TEMPLATES))

    # ------------------------------------------------------------------ #
    # Socket.IO 集成
    # ------------------------------------------------------------------ #

    def set_socketio_emitter(self, callback: Callable[..., None]) -> None:
        self._socketio_emit = callback
        logger.info("ExerciseGuide Socket.IO 发射器已注册")

    def _emit(self, event: str, data: Dict[str, Any], room: Optional[str] = None) -> None:
        if self._socketio_emit:
            try:
                if room:
                    self._socketio_emit(event, data, room=room)
                else:
                    self._socketio_emit(event, data)
            except Exception as e:
                logger.warning("ExerciseGuide Socket.IO 发射失败 (%s): %s", event, e)

    # ------------------------------------------------------------------ #
    # 模板管理
    # ------------------------------------------------------------------ #

    def get_available_templates(self) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in EXERCISE_TEMPLATES.values()]

    # ------------------------------------------------------------------ #
    # 训练会话
    # ------------------------------------------------------------------ #

    def start_exercise(
        self, patient_id: str, template_id: str, person_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """开始一次训练会话。"""
        template = EXERCISE_TEMPLATES.get(template_id)
        if not template:
            return {"status": "error", "message": f"未知训练模板: {template_id}"}

        session = {
            "template": template,
            "rep_count": 0,
            "phase": "down",  # down=等待屈曲, up=等待伸展
            "last_angle": None,
            "form_scores": deque(maxlen=self.form_score_window),
            "angle_history": deque(maxlen=50),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "person_id": person_id,
            "patient_id": patient_id,
        }
        self._sessions[patient_id] = session

        logger.info("开始训练: 患者=%s, 模板=%s", patient_id, template.label_zh)
        return {"status": "started", "template": template.to_dict()}

    def stop_exercise(self, patient_id: str) -> Dict[str, Any]:
        """结束训练会话，返回总结。"""
        session = self._sessions.pop(patient_id, None)
        if not session:
            return {"status": "error", "message": "无活跃的训练会话"}

        avg_form = (
            round(sum(session["form_scores"]) / len(session["form_scores"]), 1)
            if session["form_scores"]
            else 0.0
        )
        ended_at = datetime.now(timezone.utc).isoformat()

        summary = {
            "template_id": session["template"].id,
            "total_reps": session["rep_count"],
            "avg_form_score": avg_form,
            "duration_seconds": 0,
            "started_at": session["started_at"],
            "ended_at": ended_at,
        }
        try:
            start_dt = datetime.fromisoformat(session["started_at"].replace("Z", "+00:00"))
            if start_dt.tzinfo is None:
                start_dt = start_dt.replace(tzinfo=timezone.utc)
            summary["duration_seconds"] = round(
                (datetime.now(timezone.utc) - start_dt.astimezone(timezone.utc)).total_seconds(), 1
            )
        except (ValueError, TypeError):
            pass

        # 保存会话
        if self.memory_system:
            try:
                self.memory_system.save_exercise_session(patient_id, summary)
            except Exception as e:
                logger.error("保存训练会话失败: %s", e)

        logger.info("训练结束: 患者=%s, 总次数=%d, 平均质量=%.1f%%", patient_id, summary["total_reps"], avg_form)
        self._emit("exercise_completed", summary, room=patient_id)

        return {"status": "completed", "summary": summary}

    def is_active(self, patient_id: str) -> bool:
        """检查指定患者是否处于活跃训练中。"""
        return patient_id in self._sessions

    def process_frame(
        self,
        patient_id: str,
        keypoints: List[Optional[Dict[str, float]]],
        person_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """处理一帧关键点数据，返回实时指导信息。"""
        session = self._sessions.get(patient_id)
        if not session:
            return None

        template: ExerciseTemplate = session["template"]

        # 计算目标关节角度
        angle = self._get_joint_angle(keypoints, template)
        if angle is None:
            return None

        session["angle_history"].append(angle)

        # --- 动作计数状态机 ---
        phase = session["phase"]
        rep_counted = False

        if phase == "down":
            # 等待患者弯曲关节（角度增大）
            if angle > template.rep_detect_high:
                session["phase"] = "up"
        elif phase == "up":
            # 等待患者伸展关节（角度减小）
            if angle < template.rep_detect_low:
                session["rep_count"] += 1
                session["phase"] = "down"
                rep_counted = True

        # --- 姿态质量评分 ---
        form_score = self._calculate_form_score(angle, template)
        session["form_scores"].append(form_score)

        # --- 当前进度百分比 ---
        if phase == "down":
            # 弯曲阶段: 进度 = angle / rep_detect_high * 100
            progress = min(100, max(0, angle / template.rep_detect_high * 100)) if template.rep_detect_high > 0 else 0
        else:
            # 伸展阶段: 进度 = (rep_detect_high - angle) / (rep_detect_high - rep_detect_low) * 100
            span = template.rep_detect_high - template.rep_detect_low
            progress = min(100, max(0, (template.rep_detect_high - angle) / span * 100)) if span > 0 else 0

        # --- 提示文本 ---
        avg_recent = (
            sum(session["form_scores"]) / len(session["form_scores"])
            if session["form_scores"]
            else 100
        )
        if rep_counted:
            if avg_recent >= 80:
                cue_text = template.cues_good[session["rep_count"] % len(template.cues_good)]
            else:
                cue_text = template.cues_bad[session["rep_count"] % len(template.cues_bad)]
        elif avg_recent < 50:
            cue_text = template.cues_bad[0]
        else:
            cue_text = ""

        guidance = {
            "patient_id": patient_id,
            "template_id": template.id,
            "rep_count": session["rep_count"],
            "current_rep_progress": round(progress, 1),
            "form_score": round(form_score, 1),
            "cue_text": cue_text,
            "target_angle_range": [template.target_rom_min, template.target_rom_max],
            "current_angle": round(angle, 1),
            "phase": session["phase"],
            "exercise_complete": False,
        }

        return guidance

    def _get_joint_angle(
        self,
        keypoints: List[Optional[Dict[str, float]]],
        template: ExerciseTemplate,
    ) -> Optional[float]:
        """计算指定关节的角度。"""
        joint = template.joint
        side = template.side

        # 映射关键点三元组: (近端, 中心, 远端)
        joint_kp_map = {
            "shoulder": {
                "right": (KP["right_elbow"], KP["right_shoulder"], KP["right_hip"]),
                "left": (KP["left_elbow"], KP["left_shoulder"], KP["left_hip"]),
            },
            "elbow": {
                "right": (KP["right_shoulder"], KP["right_elbow"], KP["right_wrist"]),
                "left": (KP["left_shoulder"], KP["left_elbow"], KP["left_wrist"]),
            },
            "hip": {
                "right": (KP["right_shoulder"], KP["right_hip"], KP["right_knee"]),
                "left": (KP["left_shoulder"], KP["left_hip"], KP["left_knee"]),
            },
            "knee": {
                "right": (KP["right_hip"], KP["right_knee"], KP["right_ankle"]),
                "left": (KP["left_hip"], KP["left_knee"], KP["left_ankle"]),
            },
        }

        mapping = joint_kp_map.get(joint, {}).get(side)
        if not mapping:
            return None

        p_idx, c_idx, d_idx = mapping
        if p_idx >= len(keypoints) or c_idx >= len(keypoints) or d_idx >= len(keypoints):
            return None

        a_kp = keypoints[p_idx]
        b_kp = keypoints[c_idx]
        c_kp = keypoints[d_idx]
        if not a_kp or not b_kp or not c_kp:
            return None

        a = (a_kp.get("x", 0), a_kp.get("y", 0), a_kp.get("z", 0))
        b = (b_kp.get("x", 0), b_kp.get("y", 0), b_kp.get("z", 0))
        c = (c_kp.get("x", 0), c_kp.get("y", 0), c_kp.get("z", 0))

        # 根据平面计算角度
        if template.plane == "sagittal":
            ba = (a[1] - b[1], a[2] - b[2])
            bc = (c[1] - b[1], c[2] - b[2])
        elif template.plane == "coronal":
            ba = (a[0] - b[0], a[2] - b[2])
            bc = (c[0] - b[0], c[2] - b[2])
        else:
            ba = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
            bc = (c[0] - b[0], c[1] - b[1], c[2] - b[2])

        dot = ba[0] * bc[0] + ba[1] * bc[1]
        if len(ba) == 3 and len(bc) == 3:
            dot += ba[2] * bc[2]
            mag_ba = math.sqrt(ba[0]**2 + ba[1]**2 + ba[2]**2)
            mag_bc = math.sqrt(bc[0]**2 + bc[1]**2 + bc[2]**2)
        else:
            mag_ba = math.sqrt(ba[0]**2 + ba[1]**2)
            mag_bc = math.sqrt(bc[0]**2 + bc[1]**2)

        if mag_ba < 1e-6 or mag_bc < 1e-6:
            return None

        cos_angle = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
        return math.degrees(math.acos(cos_angle))

    def _calculate_form_score(self, angle: float, template: ExerciseTemplate) -> float:
        """计算动作质量分数 (0-100)。"""
        # ROM 达成度: 角度是否在目标范围内
        rom_min, rom_max = template.target_rom_min, template.target_rom_max
        if rom_min <= angle <= rom_max:
            rom_score = 100.0
        elif angle < rom_min:
            rom_score = max(0, angle / rom_min * 100) if rom_min > 0 else 0
        else:
            rom_score = max(0, (rom_max + (rom_max * 0.5 - angle)) / (rom_max * 0.5) * 100) if rom_max > 0 else 0

        return min(100.0, max(0.0, rom_score))

    def get_exercise_sessions(self, patient_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """获取训练会话历史。"""
        if self.memory_system:
            return self.memory_system.get_exercise_sessions(patient_id, limit=limit)
        return []
