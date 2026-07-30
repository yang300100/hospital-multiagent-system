#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
监护智能体 — 基于 LLM 的生命体征趋势分析与告警报告生成
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .base_agent import BaseAgent

try:
    from utils.llm_service import LLMService
    from utils.memory_system import MemorySystem
    from utils.body_tracker import BodyTracker
    from utils.json_utils import extract_json_object
except ImportError:
    LLMService = None  # type: ignore
    MemorySystem = None  # type: ignore
    BodyTracker = None  # type: ignore
    extract_json_object = None

logger = logging.getLogger("Hospital-MultiAgent-System")


class MonitorAgent(BaseAgent):
    """心脏监护智能体 — 分析生命体征趋势，生成告警和监护报告。"""

    def __init__(
        self,
        name: str = "监护智能体",
        memory_system: Optional[MemorySystem] = None,
        llm_service: Optional[LLMService] = None,
        body_tracker: Optional[BodyTracker] = None,
    ) -> None:
        super().__init__(name=name, role="monitor", memory_system=memory_system)
        self.llm_service = llm_service
        self.body_tracker = body_tracker
        logger.info("MonitorAgent 初始化完成: %s (ID: %s)", name, self.id)

    # ------------------------------------------------------------------ #
    # 消息分发
    # ------------------------------------------------------------------ #

    def _process_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        content = message.get("content", {})
        sender_id = message.get("sender_id", "unknown")

        if "analyze_trends_request" in content:
            return self._handle_analyze_trends(message)
        elif "alert_check_request" in content:
            return self._handle_alert_check(message)
        elif "generate_report_request" in content:
            return self._handle_generate_report(message)
        else:
            return self.send_message(sender_id, {
                "status": "unhandled",
                "message": f"MonitorAgent 无法处理此请求类型。可用: analyze_trends_request, alert_check_request, generate_report_request",
            })

    # ------------------------------------------------------------------ #
    # 趋势分析
    # ------------------------------------------------------------------ #

    def _handle_analyze_trends(self, message: Dict[str, Any]) -> Dict[str, Any]:
        request = message.get("content", {}).get("analyze_trends_request", {})
        sender_id = message.get("sender_id", "unknown")
        patient_id = request.get("patient_id", "")
        time_window = request.get("time_window_seconds", 300)

        # 获取体征数据窗口
        vital_signs = request.get("vital_signs_window", [])
        if not vital_signs and self.body_tracker:
            vital_signs = self.body_tracker.get_vital_window(patient_id, seconds=time_window)

        if not vital_signs:
            return self.send_message(sender_id, {
                "status": "analysis_complete",
                "patient_id": patient_id,
                "trend_analysis": {
                    "pattern_summary": "无足够的体征数据进行分析。请先启动监护。",
                    "risk_level": "unknown",
                    "recommendations": ["启动患者监护以收集数据"],
                },
            })

        # 汇总统计
        hrs = [r.get("heart_rate") for r in vital_signs if r.get("heart_rate") is not None]
        spos = [r.get("spo2") for r in vital_signs if r.get("spo2") is not None]
        sys_bps = [r.get("bp_systolic") for r in vital_signs if r.get("bp_systolic") is not None]
        temps = [r.get("temperature") for r in vital_signs if r.get("temperature") is not None]
        ecg_flags = sum(1 for r in vital_signs if r.get("ecg_abnormal"))

        vital_summary = {
            "total_readings": len(vital_signs),
            "time_window_seconds": time_window,
            "heart_rate": {"min": min(hrs) if hrs else None, "max": max(hrs) if hrs else None,
                           "avg": round(sum(hrs) / len(hrs), 1) if hrs else None},
            "spo2": {"min": min(spos) if spos else None, "max": max(spos) if spos else None,
                     "avg": round(sum(spos) / len(spos), 1) if spos else None},
            "bp_systolic": {"min": min(sys_bps) if sys_bps else None, "max": max(sys_bps) if sys_bps else None,
                            "avg": round(sum(sys_bps) / len(sys_bps), 1) if sys_bps else None},
            "temperature": {"min": min(temps) if temps else None, "max": max(temps) if temps else None,
                            "avg": round(sum(temps) / len(temps), 1) if temps else None},
            "ecg_abnormal_count": ecg_flags,
        }

        # 最近的告警
        recent_alerts: List[Dict[str, Any]] = []
        if self.body_tracker:
            recent_alerts = self.body_tracker.get_alerts(patient_id, limit=10)
        alert_summaries = [
            f"[{a.get('severity', '?')}] {a.get('alert_type', '?')}: {a.get('message', '')}"
            for a in recent_alerts[-5:]
        ]

        if self.llm_service:
            trend_analysis = self._analyze_trends_with_llm(patient_id, vital_summary, alert_summaries)
        else:
            # 无 LLM 时的简单规则评估
            trend_analysis = self._simple_trend_assessment(vital_summary)

        # 获取患者信息
        patient_info = {}
        if self.memory_system:
            info = self.memory_system.get_patient_info(patient_id)
            if info:
                patient_info = {"name": info.get("name", "未知"), "age": info.get("age", "未知")}

        return self.send_message(sender_id, {
            "status": "analysis_complete",
            "patient_id": patient_id,
            "patient_info": patient_info,
            "vital_signs_summary": vital_summary,
            "recent_alerts": alert_summaries,
            "trend_analysis": trend_analysis,
        })

    def _analyze_trends_with_llm(
        self, patient_id: str, vital_summary: Dict[str, Any], alert_summaries: List[str]
    ) -> Dict[str, Any]:
        """使用 LLM 分析生命体征趋势。"""
        prompt = f"""你是一位资深心脏科监护医生。请根据以下患者的生命体征数据，进行专业的趋势分析。

## 患者ID
{patient_id}

## 生命体征汇总
{json.dumps(vital_summary, ensure_ascii=False, indent=2)}

## 最近告警
{chr(10).join(alert_summaries) if alert_summaries else '无告警'}

## 警戒阈值参考
- 心率: 50-120 bpm
- 血氧: >92%
- 收缩压: 90-160 mmHg
- 体温: <38.0°C

请以 JSON 格式返回分析结果：
{{
  "pattern_summary": "对体征趋势的简要总结（中文，100字以内）",
  "risk_level": "normal / low / medium / high / critical",
  "trend_direction": "stable / improving / deteriorating",
  "key_findings": ["发现1", "发现2", ...],
  "recommendations": ["建议1", "建议2", ...],
  "alert_worthy": true/false,
  "alert_suggestion": "如果 alert_worthy 为 true，建议的告警信息；否则为空字符串"
}}

请确保JSON格式正确，所有字段都填写。"""

        try:
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是一位资深心脏科监护医生，擅长根据生命体征数据进行风险评估。请以JSON格式返回分析结果。",
                temperature=0.3,
                max_tokens=800,
            )
            result = extract_json_object(response) if extract_json_object else None
            if result:
                return result
            logger.warning("LLM 趋势分析返回无效 JSON，使用默认评估")
        except Exception as e:
            logger.error("LLM 趋势分析失败: %s", e)

        return self._simple_trend_assessment(vital_summary)

    @staticmethod
    def _simple_trend_assessment(vital_summary: Dict[str, Any]) -> Dict[str, Any]:
        """无 LLM 时的简单规则趋势评估。"""
        hr = vital_summary.get("heart_rate", {})
        spo2 = vital_summary.get("spo2", {})
        bp = vital_summary.get("bp_systolic", {})

        findings: List[str] = []
        risk_level = "normal"

        if hr.get("avg"):
            if hr["avg"] < 50:
                findings.append("平均心率偏低，可能存在心动过缓")
                risk_level = "high"
            elif hr["avg"] > 110:
                findings.append("平均心率偏高，可能存在心动过速")
                risk_level = "high"
            elif hr["avg"] > 90:
                findings.append("平均心率略偏高")
                risk_level = "medium" if risk_level == "normal" else risk_level
        if spo2.get("avg"):
            if spo2["avg"] < 90:
                findings.append("平均血氧偏低，需关注")
                risk_level = "high"
            elif spo2["avg"] < 94:
                findings.append("平均血氧略低于正常")
                risk_level = "medium" if risk_level == "normal" else risk_level
        if bp.get("avg"):
            if bp["avg"] > 150:
                findings.append("平均收缩压偏高")
                risk_level = "high" if risk_level == "normal" else risk_level

        if not findings:
            findings.append("各项生命体征在正常范围内")

        return {
            "pattern_summary": "基于规则的趋势评估（未使用LLM）",
            "risk_level": risk_level,
            "trend_direction": "stable",
            "key_findings": findings,
            "recommendations": ["持续监测生命体征"] if risk_level == "normal" else ["建议医生复核", "持续监测"],
            "alert_worthy": risk_level in ("high", "critical"),
            "alert_suggestion": "检测到生命体征异常，请医生关注" if risk_level in ("high", "critical") else "",
        }

    # ------------------------------------------------------------------ #
    # 告警检查
    # ------------------------------------------------------------------ #

    def _handle_alert_check(self, message: Dict[str, Any]) -> Dict[str, Any]:
        request = message.get("content", {}).get("alert_check_request", {})
        sender_id = message.get("sender_id", "unknown")
        patient_id = request.get("patient_id", "")
        current_vitals = request.get("current_vitals", {})

        # 规则检查
        if self.body_tracker:
            alerts = self.body_tracker.check_thresholds(patient_id, current_vitals)
        else:
            alerts = []

        # LLM 上下文评估（如果有 LLM 服务且有异常）
        llm_assessment = None
        if self.llm_service and alerts:
            llm_assessment = self._check_alerts_with_llm(patient_id, current_vitals, alerts)

        return self.send_message(sender_id, {
            "status": "alert_check_complete",
            "patient_id": patient_id,
            "alerts": alerts,
            "llm_assessment": llm_assessment,
        })

    def _check_alerts_with_llm(
        self, patient_id: str, vitals: Dict[str, Any], alerts: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """使用 LLM 进行上下文告警评估。"""
        alert_texts = [f"[{a['severity']}] {a['alert_type']}: {a['message']}" for a in alerts]
        prompt = f"""评估以下患者告警的临床紧急程度：

患者ID: {patient_id}
当前体征: {json.dumps(vitals, ensure_ascii=False)}
告警列表: {chr(10).join(alert_texts)}

请以 JSON 返回：
{{
  "overall_assessment": "综合评估（中文）",
  "urgency": "routine / attention / urgent / emergency",
  "requires_immediate_attention": true/false,
  "suggested_actions": ["行动1", "行动2"]
}}"""

        try:
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是心脏监护专家。评估告警的紧急性并以JSON返回。",
                temperature=0.2,
                max_tokens=500,
            )
            return extract_json_object(response) if extract_json_object else None
        except Exception as e:
            logger.error("LLM 告警评估失败: %s", e)
            return None

    # ------------------------------------------------------------------ #
    # 综合监护报告
    # ------------------------------------------------------------------ #

    def _handle_generate_report(self, message: Dict[str, Any]) -> Dict[str, Any]:
        request = message.get("content", {}).get("generate_report_request", {})
        sender_id = message.get("sender_id", "unknown")
        patient_id = request.get("patient_id", "")

        # 获取数据
        vitals = []
        alerts = []
        if self.body_tracker:
            vitals = self.body_tracker.get_vital_window(patient_id, seconds=3600)  # 最近1小时
            alerts = self.body_tracker.get_alerts(patient_id, limit=20)

        patient_info = {}
        if self.memory_system:
            info = self.memory_system.get_patient_info(patient_id)
            if info:
                patient_info = {"name": info.get("name", "未知"), "age": info.get("age", "未知"),
                                "phone": info.get("phone", "未知")}

        # 汇总统计（同上逻辑）
        vital_summary = self._summarize_vitals(vitals)

        report: Dict[str, Any]
        if self.llm_service:
            report = self._generate_report_with_llm(patient_id, patient_info, vital_summary, alerts)
        else:
            report = {
                "summary": "监护报告（规则生成）",
                "findings": [],
                "recommendations": ["请使用 LLM 服务以获得更详细的报告"],
            }

        # 保存到 memory
        if self.memory_system:
            self.memory_system.add_patient_memory(
                patient_id, "monitor_report",
                {"report": report, "vital_summary": vital_summary, "alert_count": len(alerts)},
                metadata={"timestamp_utc": datetime.now(timezone.utc).isoformat()},
            )

        return self.send_message(sender_id, {
            "status": "report_generated",
            "patient_id": patient_id,
            "patient_info": patient_info,
            "vital_summary": vital_summary,
            "alert_count": len(alerts),
            "monitor_report": report,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        })

    @staticmethod
    def _summarize_vitals(vitals: List[Dict[str, Any]]) -> Dict[str, Any]:
        """汇总体征数据统计。"""
        if not vitals:
            return {"total_readings": 0, "message": "无数据"}
        hrs = [r.get("heart_rate") for r in vitals if r.get("heart_rate") is not None]
        spos = [r.get("spo2") for r in vitals if r.get("spo2") is not None]
        sys_bps = [r.get("bp_systolic") for r in vitals if r.get("bp_systolic") is not None]
        temps = [r.get("temperature") for r in vitals if r.get("temperature") is not None]
        return {
            "total_readings": len(vitals),
            "time_span_seconds": (len(vitals) * 1.0) if vitals else 0,
            "heart_rate_avg": round(sum(hrs) / len(hrs), 1) if hrs else None,
            "spo2_avg": round(sum(spos) / len(spos), 1) if spos else None,
            "bp_systolic_avg": round(sum(sys_bps) / len(sys_bps), 1) if sys_bps else None,
            "temperature_avg": round(sum(temps) / len(temps), 1) if temps else None,
        }

    def _generate_report_with_llm(
        self,
        patient_id: str,
        patient_info: Dict[str, Any],
        vital_summary: Dict[str, Any],
        alerts: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """使用 LLM 生成综合监护报告。"""
        alert_texts = [f"[{a.get('severity')}] {a.get('alert_type')}: {a.get('message')}" for a in alerts[-10:]]
        prompt = f"""请根据以下监护数据生成一份心脏监护综合报告：

## 患者信息
{json.dumps(patient_info, ensure_ascii=False)}

## 体征汇总
{json.dumps(vital_summary, ensure_ascii=False, indent=2)}

## 告警记录
{chr(10).join(alert_texts) if alert_texts else '无告警'}

请以 JSON 格式返回：
{{
  "report_title": "报告标题",
  "summary": "总体评估（中文，150字以内）",
  "risk_assessment": "风险评估",
  "key_findings": ["发现1", "发现2", ...],
  "trend_assessment": "趋势判断（stable/improving/deteriorating）",
  "recommendations": ["建议1", "建议2", ...],
  "follow_up_plan": "随访计划建议",
  "medication_notes": "用药注意事项（如有）"
}}"""

        try:
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是一位资深心脏科医生，请根据监护数据生成专业、准确的监护报告。以JSON格式返回。",
                temperature=0.3,
                max_tokens=1500,
            )
            result = extract_json_object(response) if extract_json_object else None
            if result:
                return result
        except Exception as e:
            logger.error("LLM 报告生成失败: %s", e)

        return {"report_title": "监护报告", "summary": "LLM 报告生成失败，请重试。",
                "risk_assessment": "unknown", "key_findings": [], "recommendations": []}
