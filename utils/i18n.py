#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Personal Doctor System Internationalization Module.

提供简单的 gettext 风格翻译函数，覆盖所有后端生成的系统消息。
与前端 static/js/i18n.js 共享相同的 key 命名空间。

用法:
    from utils.i18n import _, get_language, set_language, init_i18n

    # 在 Flask 应用工厂中
    init_i18n(app)

    # 在路由/业务逻辑中
    return api_error(_('session_lost'), 400)
"""

from __future__ import annotations

import logging
from typing import Optional

from flask import Flask, g, request, session as flask_session

logger = logging.getLogger("Hospital-I18N")

# --------------------------------------------------------------------------- #
# 支持的语言
# --------------------------------------------------------------------------- #
SUPPORTED_LANGUAGES = ("zh", "en")
DEFAULT_LANGUAGE = "zh"

# =========================================================================== #
# 翻译字典
# =========================================================================== #
TRANSLATIONS: dict = {
    # ==========================================================================
    # 中文 (zh-CN)
    # ==========================================================================
    "zh": {
        # ---- 通用 / Common ----
        "system_not_ready": "系统未初始化，请稍后重试。",
        "server_internal_error": "发生服务器内部错误。",
        "server_communication_error": "系统内部通信错误。",
        "session_lost": "会话ID丢失，请刷新页面开始新的咨询。",
        "message_empty": "发送的消息不能为空。",
        "missing_params": "缺少必要参数。",
        "operation_failed": "操作失败",

        # ---- 咨询流程 / Consultation ----
        "consult_start_standard": "您好，欢迎来到智能医院问诊系统。为了更好地帮助您，请描述您的主要症状，如果方便，也请告知您的年龄。",
        "consult_start_fast": "您好，欢迎使用快速问诊模式。请直接描述您的主要症状，我将尽快为您进行初步分诊和诊断。",
        "consult_start_error": "开始咨询时发生服务器内部错误。",
        "consult_end": "咨询结束。",
        "consult_error_end": "处理出错或处方未通过，咨询结束。",
        "consult_complete": "本次咨询已结束。",
        "consult_processing": "正在处理...",
        "consult_connecting": "连接中...",
        "consult_ended_status": "已达到结束状态",
        "prescription_pending": "处方处理中...",
        "cannot_process": "系统内部错误，无法处理您的请求。",
        "cannot_process_agent": "系统内部错误，核心服务不可用。",
        "agent_comm_error": "系统在与 {agent} 沟通时出现问题，请稍后重试。",
        "triage_failed": "抱歉，分诊失败 ({reason})",
        "triage_success": "分诊完成，现在由医生为您进行问诊。",
        "transfer_doctor_error": "转接医生时出错",
        "doctor_need_more": "医生需了解更多信息",

        # ---- 诊断 / Diagnosis ----
        "diagnosis_processing_error": "处理诊断结果时出错。",
        "diagnosis_internal_error": "内部错误：无法处理诊断结果，患者信息丢失。",
        "diagnosis_complete": "诊断已完成。",
        "diagnosis_error": "医生诊断时出错",
        "prescription_approved": "药剂师已审核通过处方。",
        "prescription_rejected": "但处方审核未通过。",
        "no_medication_needed": "本次诊断无需药物处方。",

        # ---- 药剂师 / Pharmacist ----
        "pharmacist_unavailable": "药剂师服务不可用",
        "pharmacist_error": "药剂师处理时出错",
        "pharmacist_info_provided": "药剂师已提供信息",
        "prescription_review_failed": "无法处理您的问题，当前没有关联的处方信息。",

        # ---- 接待员 / Receptionist ----
        "reception_error": "接待处理时未知错误",
        "reception_no_patient_id": "系统错误：无法确定患者身份。",

        # ---- HIS / Knowledge Base ----
        "his_unavailable": "HIS 服务不可用",
        "patient_not_found_his": "HIS 中未找到该患者",
        "knowledge_base_unavailable": "知识库服务不可用",
        "knowledge_query_empty": "请输入查询内容",

        # ---- 视频问诊 / Video ----
        "video_unavailable": "视频问诊系统不可用",
        "video_room_created": "视频问诊房间已创建，等待医生接入...",
        "video_room_not_found": "房间不存在或已结束",
        "video_join_failed": "无法加入该房间，可能已被其他医生接入或已结束",
        "video_ended": "视频问诊已结束",
        "video_transcript_not_ready": "尚未生成医疗记录",

        # ---- AI 助手 / AI Assistant ----
        "ai_assistant_unavailable": "AI 助手不可用",
        "ai_no_suggestion": "当前无新的 AI 建议",

        # ---- 监护子系统 / Monitor ----
        "monitor_unavailable": "监护模拟器不可用",
        "body_tracker_unavailable": "身体跟踪器不可用",
        "monitor_agent_unavailable": "监护智能体不可用",
        "monitor_started": "已启动患者 {patient_id} 的生命体征监护",
        "monitor_stopped": "已停止患者 {patient_id} 的监护",
        "monitor_not_monitored": "该患者未被监护",
        "invalid_condition": "无效的病情: {condition}",

        # ---- 康复评定 / Rehab ----
        "pose_analyzer_unavailable": "姿态分析器不可用",
        "rehab_agent_unavailable": "康复评定智能体不可用",
        "measurement_saved": "测量已保存",
        "measurements_saved": "已保存 {count} 条测量",
        "baseline_saved": "基线已保存",
        "no_baseline": "该患者尚未设置基线",

        # ---- 导出 / Export ----
        "patient_record_export": "患者病历导出",
        "export_time": "导出时间",
        "basic_info": "基本信息",
        "name_label": "姓名",
        "age_label": "年龄",
        "phone_label": "电话",
        "medical_records": "医疗记录",
        "consultation_record_export": "问诊记录导出",

        # ---- 日志 / Logs ----
        "log_not_found": "找不到指定的交互日志",

        # ---- 阶段 / Stage 名称 ----
        "stage_reception": "接待中",
        "stage_waiting_doctor": "等待医生",
        "stage_doctor_consultation": "医生问诊中",
        "stage_diagnosis_complete": "诊断完成",
        "stage_completed_prescription": "处方已完成",
        "stage_completed_no_prescription": "无需处方",
        "stage_error_prescription_rejected": "处方未通过",
        "stage_error": "出错",
        "stage_unknown": "未知",

        # ---- 状态描述 (orchestrator.py) ----
        "status_in_consultation": "问诊进行中",
        "status_diagnosis_complete": "诊断已完成",
        "status_approved": "处方已通过",
        "status_rejected": "处方未通过",
        "status_info_provided": "已提供用药信息",
        "status_interactions_found": "发现药物相互作用",
        "status_no_interactions_found": "无药物相互作用",
        "status_in_progress": "接待进行中",
        "status_completed": "接待完成",
        "status_error": "出现错误",
        "status_success": "成功",
        "status_unhandled": "未处理",

        # ---- 交互日志行为描述 (orchestrator.py) ----
        "action_user_input": "用户发送消息",
        "action_system": "系统",
        "action_trigger_doctor": "系统将患者转给医生进行诊断",
        "action_trigger_pharmacist": "系统请求药剂师审核处方",
        "action_trigger_service": "系统触发{tgt}服务",
        "action_send_request": "系统向{tgt}发送请求",
        "action_receptionist_done": "接待员完成接待流程",
        "action_doctor_diagnose": "医生开始诊断",
        "action_doctor_complete": "医生完成诊断",
        "action_doctor_reply": "医生回复",
        "action_pharmacist_approved": "药剂师审核通过处方",
        "action_pharmacist_rejected": "药剂师发现处方问题",
        "action_pharmacist_info": "药剂师提供用药指导",
        "action_consult_ended": "咨询结束",
        "action_error": "交互错误",
        "action_trigger_diagnosis": "触发诊断",
        "action_received_response": "收到响应",
        "action_received_review": "收到审核结果",

        # ---- 用户角色 ----
        "role_admin": "管理员",
        "role_doctor": "医生",
        "role_patient": "患者",
        "role_guest": "访客",

        # ---- 科室名称 ----
        "dept_internal": "内科",
        "dept_surgery": "外科",
        "dept_pediatrics": "儿科",
        "dept_gynecology": "妇科",
        "dept_dermatology": "皮肤科",
        "dept_neurology": "神经科",
        "dept_cardiology": "心内科",
        "dept_ophthalmology": "眼科",
    },

    # ==========================================================================
    # English
    # ==========================================================================
    "en": {
        # ---- Common ----
        "system_not_ready": "System is not initialized. Please try again later.",
        "server_internal_error": "An internal server error occurred.",
        "server_communication_error": "Internal communication error.",
        "session_lost": "Session ID lost. Please refresh and start a new consultation.",
        "message_empty": "Message cannot be empty.",
        "missing_params": "Missing required parameters.",
        "operation_failed": "Operation failed",

        # ---- Consultation ----
        "consult_start_standard": "Hello, welcome to the Smart Hospital Consultation System. Please describe your main symptoms to help us assist you better. Feel free to also share your age.",
        "consult_start_fast": "Hello, welcome to Fast Consultation mode. Please describe your main symptoms directly and I will provide a preliminary triage and diagnosis as soon as possible.",
        "consult_start_error": "An internal server error occurred while starting the consultation.",
        "consult_end": "Consultation completed.",
        "consult_error_end": "Error occurred or prescription rejected. Consultation ended.",
        "consult_complete": "This consultation has ended.",
        "consult_processing": "Processing...",
        "consult_connecting": "Connecting...",
        "consult_ended_status": "Consultation has reached a terminal state",
        "prescription_pending": "Processing prescription...",
        "cannot_process": "Internal error, unable to process your request.",
        "cannot_process_agent": "Internal error, core services unavailable.",
        "agent_comm_error": "System encountered an issue communicating with {agent}. Please try again later.",
        "triage_failed": "Sorry, triage failed ({reason})",
        "triage_success": "Triage complete. The doctor will now consult with you.",
        "transfer_doctor_error": "Error transferring to doctor",
        "doctor_need_more": "Doctor needs more information",

        # ---- Diagnosis ----
        "diagnosis_processing_error": "Error processing diagnosis results.",
        "diagnosis_internal_error": "Internal error: unable to process diagnosis, patient information lost.",
        "diagnosis_complete": "Diagnosis complete.",
        "diagnosis_error": "Doctor diagnosis error",
        "prescription_approved": "Pharmacist has approved the prescription.",
        "prescription_rejected": "but the prescription was not approved.",
        "no_medication_needed": "No medication prescription needed for this diagnosis.",

        # ---- Pharmacist ----
        "pharmacist_unavailable": "Pharmacist service unavailable",
        "pharmacist_error": "Pharmacist processing error",
        "pharmacist_info_provided": "Pharmacist has provided information",
        "prescription_review_failed": "Unable to process your query. No associated prescription found.",

        # ---- Receptionist ----
        "reception_error": "Unknown error during reception processing",
        "reception_no_patient_id": "System error: unable to determine patient identity.",

        # ---- HIS / Knowledge Base ----
        "his_unavailable": "HIS service unavailable",
        "patient_not_found_his": "Patient not found in HIS",
        "knowledge_base_unavailable": "Knowledge base service unavailable",
        "knowledge_query_empty": "Please enter a query",

        # ---- Video ----
        "video_unavailable": "Video consultation system unavailable",
        "video_room_created": "Video consultation room created. Waiting for a doctor to join...",
        "video_room_not_found": "Room not found or has ended",
        "video_join_failed": "Cannot join this room. It may have been taken by another doctor or has ended.",
        "video_ended": "Video consultation has ended",
        "video_transcript_not_ready": "Medical record not yet generated",

        # ---- AI Assistant ----
        "ai_assistant_unavailable": "AI assistant unavailable",
        "ai_no_suggestion": "No new AI suggestions at this time",

        # ---- Monitor ----
        "monitor_unavailable": "Monitoring simulator unavailable",
        "body_tracker_unavailable": "Body tracker unavailable",
        "monitor_agent_unavailable": "Monitor agent unavailable",
        "monitor_started": "Started vital signs monitoring for patient {patient_id}",
        "monitor_stopped": "Stopped monitoring for patient {patient_id}",
        "monitor_not_monitored": "This patient is not currently being monitored",
        "invalid_condition": "Invalid condition: {condition}",

        # ---- Rehab ----
        "pose_analyzer_unavailable": "Pose analyzer unavailable",
        "rehab_agent_unavailable": "Rehab assessment agent unavailable",
        "measurement_saved": "Measurement saved",
        "measurements_saved": "Saved {count} measurements",
        "baseline_saved": "Baseline saved",
        "no_baseline": "No baseline set for this patient",

        # ---- Export ----
        "patient_record_export": "Patient Medical Record Export",
        "export_time": "Export Time",
        "basic_info": "Basic Information",
        "name_label": "Name",
        "age_label": "Age",
        "phone_label": "Phone",
        "medical_records": "Medical Records",
        "consultation_record_export": "Consultation Record Export",

        # ---- Logs ----
        "log_not_found": "Specified interaction log not found",

        # ---- Stage Names ----
        "stage_reception": "Reception",
        "stage_waiting_doctor": "Waiting for Doctor",
        "stage_doctor_consultation": "Doctor Consultation",
        "stage_diagnosis_complete": "Diagnosis Complete",
        "stage_completed_prescription": "Prescription Complete",
        "stage_completed_no_prescription": "No Prescription Needed",
        "stage_error_prescription_rejected": "Prescription Rejected",
        "stage_error": "Error",
        "stage_unknown": "Unknown",

        # ---- Status Descriptions ----
        "status_in_consultation": "In Consultation",
        "status_diagnosis_complete": "Diagnosis Complete",
        "status_approved": "Prescription Approved",
        "status_rejected": "Prescription Rejected",
        "status_info_provided": "Information Provided",
        "status_interactions_found": "Drug Interactions Found",
        "status_no_interactions_found": "No Drug Interactions",
        "status_in_progress": "In Progress",
        "status_completed": "Completed",
        "status_error": "Error",
        "status_success": "Success",
        "status_unhandled": "Unhandled",

        # ---- Interaction Log Actions ----
        "action_user_input": "User sent a message",
        "action_system": "System",
        "action_trigger_doctor": "System transfers patient to doctor for diagnosis",
        "action_trigger_pharmacist": "System requests pharmacist prescription review",
        "action_trigger_service": "System triggers {tgt} service",
        "action_send_request": "System sends request to {tgt}",
        "action_receptionist_done": "Receptionist completed triage process",
        "action_doctor_diagnose": "Doctor begins diagnosis",
        "action_doctor_complete": "Doctor completes diagnosis",
        "action_doctor_reply": "Doctor reply",
        "action_pharmacist_approved": "Pharmacist approved the prescription",
        "action_pharmacist_rejected": "Pharmacist found issues with the prescription",
        "action_pharmacist_info": "Pharmacist provides medication guidance",
        "action_consult_ended": "Consultation ended",
        "action_error": "Interaction error",
        "action_trigger_diagnosis": "Trigger diagnosis",
        "action_received_response": "Response received",
        "action_received_review": "Review result received",

        # ---- User Roles ----
        "role_admin": "Admin",
        "role_doctor": "Doctor",
        "role_patient": "Patient",
        "role_guest": "Guest",

        # ---- Department Names ----
        "dept_internal": "Internal Medicine",
        "dept_surgery": "Surgery",
        "dept_pediatrics": "Pediatrics",
        "dept_gynecology": "Gynecology",
        "dept_dermatology": "Dermatology",
        "dept_neurology": "Neurology",
        "dept_cardiology": "Cardiology",
        "dept_ophthalmology": "Ophthalmology",
    },
}

# =========================================================================== #
# 科室名称映射 (中文 <-> 英文 key / 英文名)
# =========================================================================== #
# 中文名 → 英文 key
DEPARTMENT_ZH_TO_KEY: dict = {
    "内科": "dept_internal",
    "外科": "dept_surgery",
    "儿科": "dept_pediatrics",
    "妇科": "dept_gynecology",
    "皮肤科": "dept_dermatology",
    "神经科": "dept_neurology",
    "心内科": "dept_cardiology",
    "眼科": "dept_ophthalmology",
}

# 英文 key → slug (用于调度/HIS/内部逻辑)
DEPARTMENT_KEY_TO_SLUG: dict = {
    "dept_internal": "internal",
    "dept_surgery": "surgery",
    "dept_pediatrics": "pediatrics",
    "dept_gynecology": "gynecology",
    "dept_dermatology": "dermatology",
    "dept_neurology": "neurology",
    "dept_cardiology": "cardiology",
    "dept_ophthalmology": "ophthalmology",
}

# 中文名 → slug (向后兼容，web_app.py 中的 dept_map)
DEPARTMENT_ZH_TO_SLUG: dict = {
    zh: DEPARTMENT_KEY_TO_SLUG.get(key, zh.lower())
    for zh, key in DEPARTMENT_ZH_TO_KEY.items()
}


# =========================================================================== #
# 核心函数
# =========================================================================== #


def get_language() -> str:
    """确定当前请求的语言。

    优先级:
    1. URL 查询参数 ?lang=
    2. Flask session['language']
    3. Accept-Language 请求头
    4. 默认语言 (zh)
    """
    # 尝试从 Flask 请求上下文获取
    try:
        # 1. URL 查询参数 (最高优先级，用于显式切换)
        lang_param = request.args.get("lang", "")
        if lang_param in SUPPORTED_LANGUAGES:
            flask_session["language"] = lang_param
            return lang_param

        # 2. Flask session
        session_lang = flask_session.get("language")
        if session_lang in SUPPORTED_LANGUAGES:
            return session_lang

        # 3. Accept-Language header
        accept_lang = request.headers.get("Accept-Language", "")
        if accept_lang:
            accept_lang_lower = accept_lang.lower()
            if "zh" in accept_lang_lower:
                return "zh"
            if "en" in accept_lang_lower:
                return "en"

    except RuntimeError:
        # 不在请求上下文中（例如 CLI 模式）
        pass

    return DEFAULT_LANGUAGE


def set_language(lang: str) -> bool:
    """在 Flask session 中设置语言。"""
    if lang not in SUPPORTED_LANGUAGES:
        return False
    try:
        flask_session["language"] = lang
        return True
    except RuntimeError:
        return False


def _(key: str, **kwargs) -> str:
    """翻译一个 key 到当前语言。

    用法:
        _('session_lost')
        _('agent_comm_error', agent='doctor')
        _('monitor_started', patient_id='P123')

    如果 key 在当前语言的字典中不存在，返回 key 本身作为回退。
    """
    lang = DEFAULT_LANGUAGE
    try:
        lang = get_language()
    except RuntimeError:
        pass

    text = TRANSLATIONS.get(lang, {}).get(key)
    if text is None:
        # 回退到中文
        text = TRANSLATIONS.get("zh", {}).get(key)
    if text is None:
        # 最终回退：返回 key 本身
        return key

    if kwargs:
        try:
            text = text.format(**kwargs)
        except (KeyError, ValueError):
            pass

    return text


def translate_department(name: str, to_lang: Optional[str] = None) -> str:
    """翻译科室名称。

    如果传入中文名，返回对应语言的名称。
    如果传入英文名/slug，返回中文名。

    Args:
        name: 中文科室名、英文 key、或 slug
        to_lang: 目标语言 (默认为当前语言)

    Returns:
        翻译后的科室名
    """
    if to_lang is None:
        try:
            to_lang = get_language()
        except RuntimeError:
            to_lang = DEFAULT_LANGUAGE

    # 中文名 → 翻译
    if name in DEPARTMENT_ZH_TO_KEY:
        dept_key = DEPARTMENT_ZH_TO_KEY[name]
        return _(dept_key) if to_lang != "zh" else name

    # 英文 key → 翻译
    if name in DEPARTMENT_KEY_TO_SLUG:
        return _(name)

    # slug (internal/surgery/...) → 翻译
    for key, slug in DEPARTMENT_KEY_TO_SLUG.items():
        if slug == name:
            return _(key)

    return name


# =========================================================================== #
# Flask 集成
# =========================================================================== #


def init_i18n(app: Flask) -> None:
    """为 Flask 应用注册 i18n 支持。

    注册 before_request 钩子检测语言，
    并将 _() 注入到 Jinja2 模板全局。
    """

    @app.before_request
    def _detect_language() -> None:
        """在每个请求前检测并设置语言到 Flask g 对象。"""
        g.language = get_language()

    # 注入到 Jinja2 模板
    app.jinja_env.globals["_"] = _
    app.jinja_env.globals["get_language"] = get_language

    logger.info("i18n 模块已初始化，支持语言: %s", ", ".join(SUPPORTED_LANGUAGES))
