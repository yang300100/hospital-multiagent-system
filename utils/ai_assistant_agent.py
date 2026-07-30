#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
AI 视频助手智能体
在视频问诊过程中实时监控对话转录，提供诊断建议、药物参考和自动病历生成
"""

import json
import logging
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional

from agents.base_agent import BaseAgent

try:
    from utils.llm_service import LLMService
    from utils.memory_system import MemorySystem
    from utils.json_utils import extract_json_object
except ImportError:
    LLMService = None  # type: ignore
    MemorySystem = None  # type: ignore
    extract_json_object = None

logger = logging.getLogger("Hospital-MultiAgent-System")

# 建议类型常量
SUGGESTION_DIAGNOSTIC_HINT = "diagnostic_hint"
SUGGESTION_QUESTION = "question_suggestion"
SUGGESTION_WARNING = "warning"
SUGGESTION_DRUG_INTERACTION = "drug_interaction"
SUGGESTION_INFO_LOOKUP = "info_lookup"
SUGGESTION_GENERAL = "general"


class AIAssistantAgent(BaseAgent):
    """
    AI 视频助手智能体

    在视频问诊过程中：
    1. 监控实时转录文本
    2. 定期（或手动触发）生成诊断建议
    3. 问诊结束时自动生成结构化病历
    """

    def __init__(
        self,
        name: str = "AI视频助手",
        memory_system: Optional[MemorySystem] = None,
        llm_service: Optional[LLMService] = None,
        video_room_manager=None,
    ):
        super().__init__(name=name, role="ai_assistant", memory_system=memory_system)
        self.llm_service = llm_service
        self.video_room_manager = video_room_manager

        if not self.llm_service:
            logger.warning("AI视频助手: LLM 服务未提供，智能建议功能将受限。")

        # 跟踪每个房间的 AI 分析状态
        self._room_analysis_state: Dict[str, Dict[str, Any]] = {}

        logger.info("AI视频助手智能体 %s 初始化完成", name)

    # ------------------------------------------------------------------ #
    # 核心方法
    # ------------------------------------------------------------------ #

    def generate_suggestion(
        self, room_id: str, force: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        根据最近的转录生成 AI 建议

        Args:
            room_id: 视频房间 ID
            force: 是否强制生成（手动触发时设为 True）

        Returns:
            建议字典，若无新建议则返回 None
        """
        if not self.llm_service or not self.video_room_manager:
            return None

        try:
            # 获取最近的转录
            recent_transcript = self.video_room_manager.get_recent_transcript(
                room_id, since_seconds=60
            )

            if not recent_transcript and not force:
                return None

            # 格式化转录文本
            transcript_text = self._format_transcript(recent_transcript)

            if not transcript_text.strip() and not force:
                return None

            # 获取患者上下文
            patient_context = self._get_patient_context(room_id)

            # 调用 LLM 生成建议
            suggestion = self._call_llm_for_suggestion(transcript_text, patient_context)

            return suggestion

        except Exception as e:
            logger.error("生成 AI 建议失败 (房间: %s): %s", room_id, e, exc_info=True)
            return None

    def generate_medical_record(self, room_id: str) -> Optional[Dict[str, Any]]:
        """
        在问诊结束时生成结构化的医疗记录

        Args:
            room_id: 视频房间 ID

        Returns:
            结构化病历字典（与 DoctorAgent 诊断格式兼容）
        """
        if not self.llm_service or not self.video_room_manager:
            logger.error("无法生成医疗记录: LLM 或视频房间管理器不可用")
            return None

        try:
            # 获取完整转录
            full_transcript = self.video_room_manager.get_transcript(room_id)
            ai_suggestions = self.video_room_manager.get_ai_suggestions(room_id)

            if not full_transcript:
                logger.warning("房间 %s 无转录记录，无法生成医疗记录", room_id)
                return self._empty_medical_record()

            # 格式化完整转录
            transcript_text = self._format_transcript(full_transcript)

            # 获取患者上下文
            patient_context = self._get_patient_context(room_id)

            # 格式化 AI 建议历史
            suggestions_text = ""
            if ai_suggestions:
                suggestions_text = "\n".join(
                    f"[{s.get('type', 'general')}] {s.get('content', '')}"
                    for s in ai_suggestions[-10:]  # 最近 10 条
                )

            # 调用 LLM 生成病历
            record = self._call_llm_for_medical_record(
                transcript_text, patient_context, suggestions_text
            )

            # 保存到患者记忆系统
            room = self.video_room_manager.get_room(room_id)
            if room and self.memory_system:
                patient_id = room.get("patient_id")
                if patient_id:
                    try:
                        self.memory_system.add_patient_memory(
                            patient_id,
                            "video_consultation_record",
                            record,
                            metadata={
                                "room_id": room_id,
                                "doctor_name": room.get("doctor_name"),
                                "department": room.get("department"),
                                "generated_by": self.name,
                            },
                        )
                    except Exception as e:
                        logger.warning("保存视频病历到记忆系统失败: %s", e)

            return record

        except Exception as e:
            logger.error("生成医疗记录失败 (房间: %s): %s", room_id, e, exc_info=True)
            return self._empty_medical_record()

    # ------------------------------------------------------------------ #
    # 内部辅助方法
    # ------------------------------------------------------------------ #

    def _format_transcript(self, transcript: List[Dict[str, Any]]) -> str:
        """格式化转录为可读文本"""
        if not transcript:
            return ""

        lines = []
        for entry in transcript:
            speaker = entry.get("speaker", "unknown")
            text = entry.get("text", "")
            timestamp = entry.get("timestamp", "")
            # 简化时间戳
            try:
                ts = timestamp.split("T")[1][:8] if "T" in timestamp else ""
            except (IndexError, AttributeError):
                ts = ""

            role_label = "医生" if speaker == "doctor" else "患者"
            lines.append(f"[{ts}] {role_label}: {text}")

        return "\n".join(lines)

    def _get_patient_context(self, room_id: str) -> Dict[str, Any]:
        """获取患者上下文信息"""
        try:
            room = self.video_room_manager.get_room(room_id)
            if not room:
                return {}

            patient_id = room.get("patient_id", "")
            context = {
                "patient_name": room.get("patient_name", "未知"),
                "department": room.get("department", "未知"),
                "initial_symptoms": room.get("initial_symptoms", []),
            }

            # 从记忆系统获取更多患者历史
            if patient_id and self.memory_system:
                try:
                    info = self.memory_system.get_patient_info(patient_id)
                    if info:
                        context["patient_info"] = info

                    # 获取历史诊断摘要
                    summaries = self.memory_system.get_consolidated_long_term_memories(
                        patient_id, limit=2
                    )
                    if summaries:
                        context["previous_diagnoses"] = [
                            s.get("summary", {}).get("key_diagnoses", [])
                            for s in summaries
                        ]
                except Exception as e:
                    logger.debug("获取患者历史信息失败: %s", e)

            return context

        except Exception as e:
            logger.warning("获取患者上下文失败: %s", e)
            return {}

    def _call_llm_for_suggestion(
        self, transcript_text: str, patient_context: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """调用 LLM 生成实时建议"""
        if not self.llm_service:
            return None

        context_str = json.dumps(patient_context, ensure_ascii=False, indent=2)

        prompt = f"""你是一位资深的 AI 医疗助手，正在实时监控一场医生-患者的视频问诊。

【患者信息】
{context_str}

【最近 60 秒的对话转录】
{transcript_text}

【任务】
请根据上述对话内容，分析并给出 1-2 条简洁的辅助建议。建议类型可以是：

1. diagnostic_hint (诊断提示): 根据提到的症状，提示医生可能需要考虑的疾病或检查
2. question_suggestion (建议追问): 建议医生追问的关键问题
3. warning (警告): 如果对话中出现危险信号（严重症状、药物过敏史等），立即提醒
4. drug_interaction (药物作用): 如果提到了药物，检查与可能用药的相互作用
5. info_lookup (参考信息): 提供相关的医学知识参考

【重要约束】
- 只给出 1-2 条最相关的建议，不要冗长
- 每条建议不超过 80 字
- 置信度 (confidence) 根据信息充分程度给出 (0.0-1.0)
- 如果对话中没有足够的医疗信息，返回空的 suggestions 列表

请严格按照以下 JSON 格式返回：
{{
  "type": "diagnostic_hint",
  "content": "建议内容",
  "confidence": 0.7,
  "source_context": "引用的对话片段（可选）"
}}

只返回一条建议的 JSON 对象（不是数组）。如果无建议，返回：
{{"type": "general", "content": "继续关注对话...", "confidence": 0.1}}
"""
        try:
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是一位专业的 AI 医疗助手，负责在视频问诊中实时提供简洁、准确的辅助建议。",
                temperature=0.3,
                max_tokens=300,
            )

            suggestion = extract_json_object(response) if extract_json_object else None
            if not suggestion:
                logger.warning("AI 建议 JSON 解析失败，原始响应: %s", response[:200])
                return None

            # 验证必要字段
            suggestion.setdefault("type", SUGGESTION_GENERAL)
            suggestion.setdefault("content", "请继续问诊对话。")
            suggestion.setdefault("confidence", 0.3)
            suggestion.setdefault("source_context", "")

            return suggestion

        except Exception as e:
            logger.error("LLM 生成建议失败: %s", e)
            return None

    def _call_llm_for_medical_record(
        self,
        transcript_text: str,
        patient_context: Dict[str, Any],
        suggestions_text: str,
    ) -> Dict[str, Any]:
        """调用 LLM 生成结构化医疗记录"""
        if not self.llm_service:
            return self._empty_medical_record()

        context_str = json.dumps(patient_context, ensure_ascii=False, indent=2)

        # 截断过长的转录文本（保留最后 5000 字符）
        if len(transcript_text) > 5000:
            transcript_text = (
                "...(前略)...\n" + transcript_text[-5000:]
            )

        prompt = f"""你是一位资深的临床医疗记录专家。请根据以下视频问诊的完整对话转录，生成一份结构化的医疗记录。

【患者信息】
{context_str}

【AI 辅助建议历史】
{suggestions_text if suggestions_text else "无"}

【完整问诊对话转录】
{transcript_text}

【任务】
请生成一份完整、专业、结构化的医疗记录。严格按照以下 JSON 格式返回（所有字段都必须填写）：

{{
  "condition": "诊断结果（中西医结合病名）",
  "explanation": "病情分析：详细描述症状如何对应诊断、可能的病因、病理机制。150-300字。",
  "severity": "严重程度：轻度/中度/重度/危重",
  "symptom_analysis": [
    {{"symptom": "症状名", "meaning": "临床意义", "concern_level": "高/中/低"}}
  ],
  "differential_diagnosis": [
    "鉴别诊断1：简述排除/考虑原因",
    "鉴别诊断2：简述排除/考虑原因"
  ],
  "diagnostic_tests": [
    "建议检查1：检查目的",
    "建议检查2：检查目的"
  ],
  "treatment_plan": {{
    "immediate_actions": ["立即处理措施"],
    "medications": [
      {{"name": "药物通用名", "dosage": "用法用量", "frequency": "频次", "duration": "疗程", "purpose": "用药目的"}}
    ],
    "procedures": ["手术或治疗操作（如无则填[]）"]
  }},
  "lifestyle_advice": {{
    "diet": ["饮食建议"],
    "exercise": ["运动建议"],
    "rest": ["作息建议"],
    "monitoring": ["自我监测指标"]
  }},
  "warning_signs": ["需要立即就医的危险信号"],
  "expected_recovery": "预期恢复时间线和病程发展",
  "follow_up": "随访建议：何时复诊、复查项目",
  "prevention": ["预防复发或加重的建议"],
  "references": ["本诊断参考的临床指南或医学知识"]
}}

【重要约束】
- 基于对话中实际提到的内容，不要臆造未讨论的症状或诊断
- 如果某些信息在对话中未涉及，使用空数组 [] 或空字符串 ""
- 药物名称使用通用名，剂量尽可能明确
- 确保 JSON 格式完整可解析
"""
        try:
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是一位拥有 20 年临床经验的资深主任医师，擅长撰写规范、详尽的门诊病历。",
                temperature=0.3,
                max_tokens=3000,
            )

            record = extract_json_object(response) if extract_json_object else None
            if not record:
                logger.error("医疗记录 JSON 解析失败，尝试修复...")
                # 构建简化版记录
                return self._build_simple_record(transcript_text, patient_context)

            # 确保所有必要字段存在
            record = self._ensure_record_fields(record)
            return record

        except Exception as e:
            logger.error("LLM 生成医疗记录失败: %s", e)
            return self._empty_medical_record()

    def _ensure_record_fields(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """确保医疗记录包含所有必要字段"""
        record.setdefault("condition", "需进一步确认")
        record.setdefault("explanation", "根据视频问诊对话综合判断。")
        record.setdefault("severity", "待评估")
        record.setdefault("symptom_analysis", [])
        record.setdefault("differential_diagnosis", [])
        record.setdefault("diagnostic_tests", [])
        record.setdefault("warning_signs", [])
        record.setdefault("expected_recovery", "请遵医嘱，观察病情变化")
        record.setdefault("follow_up", "请遵医嘱复诊")
        record.setdefault("prevention", [])
        record.setdefault("references", [])

        # 确保 treatment_plan 结构完整
        tp = record.setdefault("treatment_plan", {})
        if not isinstance(tp, dict):
            tp = {}
            record["treatment_plan"] = tp
        tp.setdefault("immediate_actions", [])
        tp.setdefault("medications", [])
        tp.setdefault("procedures", [])

        # 确保 lifestyle_advice 结构完整
        la = record.setdefault("lifestyle_advice", {})
        if not isinstance(la, dict):
            la = {}
            record["lifestyle_advice"] = la
        la.setdefault("diet", [])
        la.setdefault("exercise", [])
        la.setdefault("rest", [])
        la.setdefault("monitoring", [])

        # 向后兼容字段
        record["medications"] = tp.get("medications", [])
        record["recommendations"] = (
            tp.get("immediate_actions", []) + la.get("monitoring", [])
        )

        # 确保列表字段确实是列表
        for field in [
            "symptom_analysis", "differential_diagnosis", "diagnostic_tests",
            "warning_signs", "prevention", "references", "recommendations", "medications",
        ]:
            if not isinstance(record.get(field), list):
                record[field] = [str(record[field])] if record.get(field) else []

        return record

    def _build_simple_record(
        self, transcript_text: str, patient_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """构建简化的医疗记录（当 LLM 解析失败时的回退方案）"""
        return {
            "condition": "待医生最终确认",
            "explanation": f"本次视频问诊由 AI 辅助记录。患者主诉: {', '.join(patient_context.get('initial_symptoms', ['未记录']))}。详细诊断请参阅对话转录。",
            "severity": "待评估",
            "symptom_analysis": [],
            "differential_diagnosis": [],
            "diagnostic_tests": ["建议根据问诊情况进行相关检查"],
            "treatment_plan": {
                "immediate_actions": [],
                "medications": [],
                "procedures": [],
            },
            "lifestyle_advice": {
                "diet": [],
                "exercise": [],
                "rest": [],
                "monitoring": [],
            },
            "warning_signs": [],
            "expected_recovery": "请遵医嘱",
            "follow_up": "请遵医嘱复诊",
            "prevention": [],
            "references": [],
            "medications": [],
            "recommendations": ["请参考完整对话转录"],
            "_note": "此记录由 AI 自动生成，因技术原因未能生成完整结构化报告，请人工审核补充。",
        }

    def _empty_medical_record(self) -> Dict[str, Any]:
        """返回空的医疗记录模板"""
        return {
            "condition": "待确认",
            "explanation": "因技术原因未能生成完整的医疗记录。",
            "severity": "未知",
            "symptom_analysis": [],
            "differential_diagnosis": [],
            "diagnostic_tests": [],
            "treatment_plan": {
                "immediate_actions": [],
                "medications": [],
                "procedures": [],
            },
            "lifestyle_advice": {
                "diet": [],
                "exercise": [],
                "rest": [],
                "monitoring": [],
            },
            "warning_signs": [],
            "expected_recovery": "",
            "follow_up": "",
            "prevention": [],
            "references": [],
            "medications": [],
            "recommendations": [],
            "_note": "未能生成医疗记录，请查看对话转录。",
        }

    # ------------------------------------------------------------------ #
    # BaseAgent 接口实现
    # ------------------------------------------------------------------ #

    def _process_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """处理来自其他智能体的消息（预留接口）"""
        content = message.get("content", {})
        sender_id = message.get("sender_id", "unknown")

        if "request_suggestion" in content:
            request = content["request_suggestion"]
            room_id = request.get("room_id", "")
            force = request.get("force", False)

            suggestion = self.generate_suggestion(room_id, force=force)
            return self.send_message(sender_id, {
                "status": "success" if suggestion else "no_suggestion",
                "suggestion": suggestion,
            })

        if "request_medical_record" in content:
            request = content["request_medical_record"]
            room_id = request.get("room_id", "")

            record = self.generate_medical_record(room_id)
            return self.send_message(sender_id, {
                "status": "success",
                "medical_record": record,
            })

        return self.send_message(sender_id, {
            "status": "unhandled",
            "message": "AI 助手无法处理此请求类型。",
        })
