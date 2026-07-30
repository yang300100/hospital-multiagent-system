#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
康复评定增强子系统 Socket.IO 事件处理
为姿态异常检测、跌倒检测和运动指导提供实时数据通道
同时支持外骨骼标定、ADL评估、趋势分析和步态分析
"""

from __future__ import annotations

import logging
import json
import os
from datetime import datetime
from typing import Any, Dict, Optional

from flask import request as flask_request
from flask_socketio import SocketIO, emit

logger = logging.getLogger("Hospital-MultiAgent-System")


def register_rehab_socketio_handlers(socketio: SocketIO, hospital_system) -> None:
    """注册康复评定增强子系统的所有 Socket.IO 事件处理器。"""
    posture_monitor = getattr(hospital_system, "posture_monitor", None)
    exercise_guide = getattr(hospital_system, "exercise_guide", None)
    exoskeleton_calibrator = getattr(hospital_system, "exoskeleton_calibrator", None)
    adl_assessor = getattr(hospital_system, "adl_assessor", None)
    trend_analyzer = getattr(hospital_system, "trend_analyzer", None)
    gait_analyzer = getattr(hospital_system, "gait_analyzer", None)

    # ------------------------------------------------------------------ #
    # 连接生命周期
    # ------------------------------------------------------------------ #

    @socketio.on("rehab_subscribe")
    def handle_rehab_subscribe(data: Dict[str, Any]) -> None:
        """客户端订阅指定患者的康复评定数据推送。"""
        sid = flask_request.sid
        patient_id = (data.get("patient_id") or "").strip()

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        from flask_socketio import join_room
        join_room(patient_id)

        logger.info("客户端 %s 订阅患者 %s 的康复评定数据", sid, patient_id)

        emit("rehab_subscribed", {
            "patient_id": patient_id,
            "message": f"已订阅患者 {patient_id} 的康复评定数据",
        })

    @socketio.on("rehab_unsubscribe")
    def handle_rehab_unsubscribe(data: Dict[str, Any]) -> None:
        """客户端取消订阅。"""
        sid = flask_request.sid
        patient_id = (data.get("patient_id") or "").strip()

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        from flask_socketio import leave_room
        leave_room(patient_id)

        logger.info("客户端 %s 取消订阅患者 %s", sid, patient_id)

        emit("rehab_unsubscribed", {
            "patient_id": patient_id,
            "message": f"已取消订阅患者 {patient_id}",
        })

    # ------------------------------------------------------------------ #
    # 关键点帧摄入 — Feature 1+2 的核心数据通道
    # ------------------------------------------------------------------ #

    @socketio.on("rehab_keypoint_frame")
    def handle_rehab_keypoint_frame(data: Dict[str, Any]) -> None:
        """客户端发送一帧关键点数据，触发服务端姿态异常和跌倒检测。"""
        patient_id = (data.get("patient_id") or "").strip()
        keypoints = data.get("keypoints")
        person_id = data.get("person_id")

        if not patient_id or not keypoints:
            return  # 静默忽略无效数据

        if posture_monitor:
            try:
                kp_list = [{
                    "x": float(kp.get("x", 0)),
                    "y": float(kp.get("y", 0)),
                    "z": float(kp.get("z", 0)),
                } if kp and isinstance(kp, dict) else None for kp in keypoints]
                posture_monitor.ingest_keypoints(patient_id, kp_list, person_id=person_id)
            except Exception as e:
                logger.error("处理关键点帧失败: %s", e)

        # ★ 仅在训练活跃时才处理运动指导 (节省 CPU)
        if exercise_guide and getattr(exercise_guide, "is_active", lambda pid: False)(patient_id):
            try:
                kp_list = [{
                    "x": float(kp.get("x", 0)),
                    "y": float(kp.get("y", 0)),
                    "z": float(kp.get("z", 0)),
                } if kp and isinstance(kp, dict) else None for kp in keypoints]
                guidance = exercise_guide.process_frame(patient_id, kp_list, person_id=person_id)
                if guidance:
                    emit("exercise_guidance", guidance, room=patient_id)
            except Exception as e:
                logger.error("处理运动指导帧失败: %s", e)

        # ★ 同时推送步态事件检测 (如果步态分析仪可用)
        if gait_analyzer:
            try:
                kp_dict = {}
                for i, kp in enumerate(keypoints):
                    if kp and isinstance(kp, dict):
                        kp_dict[i] = kp
                gait_events = gait_analyzer.detect_events(patient_id, kp_dict)
                if gait_events:
                    emit("gait_phase_update", {
                        "patient_id": patient_id,
                        "events": gait_events,
                        "timestamp": datetime.now().isoformat(),
                    }, room=patient_id)
            except Exception as e:
                logger.debug("步态事件检测跳过(帧): %s", e)

    # ------------------------------------------------------------------ #
    # 运动训练 — Feature 3
    # ------------------------------------------------------------------ #

    @socketio.on("rehab_start_exercise")
    def handle_rehab_start_exercise(data: Dict[str, Any]) -> None:
        """客户端请求开始训练。"""
        patient_id = (data.get("patient_id") or "").strip()
        template_id = (data.get("template_id") or "").strip()
        person_id = data.get("person_id")

        if not patient_id or not template_id:
            emit("error", {"message": "缺少 patient_id 或 template_id", "code": "MISSING_PARAMS"})
            return

        if exercise_guide:
            result = exercise_guide.start_exercise(patient_id, template_id, person_id=person_id)
            if result.get("status") == "error":
                emit("error", {"message": result.get("message", "未知错误"), "code": "EXERCISE_ERROR"})
            else:
                emit("exercise_guidance", {
                    "patient_id": patient_id,
                    "template_id": template_id,
                    "rep_count": 0,
                    "current_rep_progress": 0,
                    "form_score": 100,
                    "cue_text": "训练已开始，请开始动作!",
                    "phase": "down",
                    "exercise_complete": False,
                }, room=patient_id)
                logger.info("患者 %s 开始训练: %s", patient_id, template_id)
        else:
            emit("error", {"message": "运动指导引擎不可用", "code": "EXERCISE_UNAVAILABLE"})

    @socketio.on("rehab_stop_exercise")
    def handle_rehab_stop_exercise(data: Dict[str, Any]) -> None:
        """客户端请求停止训练。"""
        patient_id = (data.get("patient_id") or "").strip()

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if exercise_guide:
            result = exercise_guide.stop_exercise(patient_id)
            emit("exercise_completed", result.get("summary", {}), room=patient_id)
            logger.info("患者 %s 训练已停止", patient_id)
        else:
            emit("error", {"message": "运动指导引擎不可用", "code": "EXERCISE_UNAVAILABLE"})

    # ------------------------------------------------------------------ #
    # 历史查询
    # ------------------------------------------------------------------ #

    @socketio.on("rehab_request_posture_alerts")
    def handle_rehab_request_posture_alerts(data: Dict[str, Any]) -> None:
        """客户端请求姿态告警历史。"""
        patient_id = (data.get("patient_id") or "").strip()
        limit = int(data.get("limit", 50))

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if posture_monitor:
            alerts = posture_monitor.get_posture_alerts(patient_id, limit=limit)
            emit("posture_alert_history", {
                "patient_id": patient_id,
                "alerts": alerts,
            })
        else:
            emit("error", {"message": "姿态监控器不可用", "code": "MONITOR_UNAVAILABLE"})

    @socketio.on("rehab_request_fall_alerts")
    def handle_rehab_request_fall_alerts(data: Dict[str, Any]) -> None:
        """客户端请求跌倒事件历史。"""
        patient_id = (data.get("patient_id") or "").strip()
        limit = int(data.get("limit", 50))

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if posture_monitor:
            events = posture_monitor.get_fall_events(patient_id, limit=limit)
            emit("fall_alert_history", {
                "patient_id": patient_id,
                "events": events,
            })
        else:
            emit("error", {"message": "姿态监控器不可用", "code": "MONITOR_UNAVAILABLE"})

    @socketio.on("rehab_acknowledge_alert")
    def handle_rehab_acknowledge_alert(data: Dict[str, Any]) -> None:
        """客户端确认告警。"""
        alert_id = (data.get("alert_id") or "").strip()
        patient_id = (data.get("patient_id") or "").strip()

        logger.info("客户端确认告警: %s (患者 %s)", alert_id, patient_id)

        emit("alert_acknowledged", {
            "alert_id": alert_id,
            "patient_id": patient_id,
        })

    # ================================================================== #
    # 外骨骼标定事件
    # ================================================================== #

    @socketio.on("rehab_request_calibration")
    def handle_rehab_request_calibration(data: Dict[str, Any]) -> None:
        """客户端请求外骨骼标定配置档案。

        服务端根据患者 ROM 数据、运动能力等级和关节限制生成个性化标定参数。
        """
        patient_id = (data.get("patient_id") or "").strip()
        joint_filter = data.get("joints")  # 可选: ["hip", "knee", "ankle"]
        exo_model = data.get("exo_model", "default")

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if not exoskeleton_calibrator:
            emit("error", {"message": "外骨骼标定器不可用", "code": "CALIBRATOR_UNAVAILABLE"})
            return

        try:
            profile = exoskeleton_calibrator.generate_calibration_profile(
                patient_id,
                joint_filter=joint_filter,
                exo_model=exo_model,
            )
            emit("rehab_calibration_profile", {
                "patient_id": patient_id,
                "profile": profile,
                "generated_at": datetime.now().isoformat(),
            })
            logger.info("已为患者 %s 生成外骨骼标定档案", patient_id)
        except Exception as exc:
            logger.error("生成标定档案失败 (patient=%s): %s", patient_id, exc)
            emit("error", {"message": f"标定档案生成失败: {exc}", "code": "CALIBRATION_ERROR"})

    @socketio.on("rehab_apply_calibration")
    def handle_rehab_apply_calibration(data: Dict[str, Any]) -> None:
        """客户端应用标定设置到外骨骼设备。

        确认标定参数已被写入硬件并开始生效。
        """
        patient_id = (data.get("patient_id") or "").strip()
        calibration_id = data.get("calibration_id", "")
        settings = data.get("settings")  # 客户端确认的最终参数集

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if not exoskeleton_calibrator:
            emit("error", {"message": "外骨骼标定器不可用", "code": "CALIBRATOR_UNAVAILABLE"})
            return

        try:
            result = exoskeleton_calibrator.apply_calibration(
                patient_id,
                calibration_id=calibration_id,
                settings=settings,
            )
            emit("rehab_calibration_applied", {
                "patient_id": patient_id,
                "calibration_id": calibration_id,
                "status": result.get("status", "applied"),
                "applied_at": datetime.now().isoformat(),
            })
            logger.info("患者 %s 外骨骼标定已应用: %s", patient_id, calibration_id)
        except Exception as exc:
            logger.error("应用标定失败 (patient=%s): %s", patient_id, exc)
            emit("error", {"message": f"标定应用失败: {exc}", "code": "CALIBRATION_APPLY_ERROR"})

    # ================================================================== #
    # ADL 评估事件
    # ================================================================== #

    @socketio.on("rehab_request_adl_assessment")
    def handle_rehab_request_adl_assessment(data: Dict[str, Any]) -> None:
        """客户端请求 ADL (日常生活活动能力) 评估。

        支持 Barthel Index 和 FIM 两种量表。
        前端可发送观测数据，后端返回评估结论。
        """
        patient_id = (data.get("patient_id") or "").strip()
        assessment_type = data.get("assessment_type", "barthel")  # "barthel" 或 "fim"
        observations = data.get("observations", {})

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if assessment_type not in ("barthel", "fim"):
            emit("error", {"message": "不支持的评估类型，请使用 barthel 或 fim", "code": "INVALID_ASSESSMENT_TYPE"})
            return

        if not adl_assessor:
            emit("error", {"message": "ADL 评估器不可用", "code": "ADL_UNAVAILABLE"})
            return

        try:
            result = adl_assessor.evaluate(
                patient_id,
                assessment_type=assessment_type,
                observations=observations,
            )
            emit("adl_assessment_result", {
                "patient_id": patient_id,
                "assessment_type": assessment_type,
                "result": result,
                "generated_at": datetime.now().isoformat(),
            }, room=patient_id)
            logger.info("患者 %s ADL评估完成 (type=%s)", patient_id, assessment_type)
        except Exception as exc:
            logger.error("ADL 评估失败 (patient=%s): %s", patient_id, exc)
            emit("error", {"message": f"ADL 评估失败: {exc}", "code": "ADL_ERROR"})

    # ================================================================== #
    # 趋势分析事件
    # ================================================================== #

    @socketio.on("rehab_request_trend_analysis")
    def handle_rehab_request_trend_analysis(data: Dict[str, Any]) -> None:
        """客户端请求康复趋势分析。

        分析患者 ROM / 步速 / 功能量表等时序数据，计算趋势方向、
        预测未来值，并判断是否达到 MCID 显著性阈值。
        """
        patient_id = (data.get("patient_id") or "").strip()
        metric = data.get("metric", "rom")  # "rom", "gait_speed", "barthel", "womac"
        time_range_days = int(data.get("time_range_days", 30))

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if not trend_analyzer:
            emit("error", {"message": "趋势分析器不可用", "code": "TREND_UNAVAILABLE"})
            return

        try:
            analysis = trend_analyzer.analyze(
                patient_id,
                metric=metric,
                time_range_days=time_range_days,
            )
            emit("trend_analysis_result", {
                "patient_id": patient_id,
                "metric": metric,
                "analysis": analysis,
                "generated_at": datetime.now().isoformat(),
            }, room=patient_id)
            logger.info("患者 %s 趋势分析完成 (metric=%s)", patient_id, metric)
        except Exception as exc:
            logger.error("趋势分析失败 (patient=%s): %s", patient_id, exc)
            emit("error", {"message": f"趋势分析失败: {exc}", "code": "TREND_ERROR"})

    # ================================================================== #
    # 报告导出事件 (触发后端生成)
    # ================================================================== #

    @socketio.on("rehab_export_report")
    def handle_rehab_export_report(data: Dict[str, Any]) -> None:
        """客户端请求导出康复报告。

        后端生成 PDF / CSV / JSON 格式的康复评估综合报告，
        通过 Socket.IO 推送生成进度和最终下载链接。
        """
        patient_id = (data.get("patient_id") or "").strip()
        report_format = data.get("format", "pdf").lower()  # pdf, csv, json
        include_sections = data.get("include_sections", [])  # 可选: ["rom", "gait", "adl", "trends"]
        date_range = data.get("date_range")  # {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if report_format not in ("pdf", "csv", "json"):
            emit("error", {"message": "不支持的报告格式，请使用 pdf、csv 或 json", "code": "INVALID_FORMAT"})
            return

        if not hospital_system.rehab_assessment_agent:
            emit("error", {"message": "康复评定智能体不可用", "code": "REHAB_AGENT_UNAVAILABLE"})
            return

        try:
            # 通知客户端开始生成
            emit("report_generation_started", {
                "patient_id": patient_id,
                "format": report_format,
            })

            # 委托评定智能体生成报告
            msg = {
                "sender_id": "socketio_rehab_export",
                "content": {
                    "generate_progress_report": {
                        "patient_id": patient_id,
                        "format": report_format,
                        "include_sections": include_sections,
                        "date_range": date_range,
                    }
                },
            }
            response = hospital_system.rehab_assessment_agent.receive_message(msg)
            content = response.get("content", {})

            emit("report_generation_complete", {
                "patient_id": patient_id,
                "format": report_format,
                "report": content.get("progress_report"),
                "download_url": content.get("download_url"),
                "generated_at": datetime.now().isoformat(),
            }, room=patient_id)
            logger.info("患者 %s 康复报告已生成 (format=%s)", patient_id, report_format)
        except Exception as exc:
            logger.error("报告导出失败 (patient=%s): %s", patient_id, exc)
            emit("error", {"message": f"报告导出失败: {exc}", "code": "EXPORT_ERROR"})

    # ================================================================== #
    # 步态相位实时流
    # ================================================================== #

    @socketio.on("rehab_gait_phase_update")
    def handle_rehab_gait_phase_update(data: Dict[str, Any]) -> None:
        """客户端(前端)上送步态观测帧，由后端分析后回推步态相位。

        此事件双向:
        - 前端上送 → 后端分析 → emit("gait_phase_update") 回推结果
        - 后端也可主动 emit 到 room 以流式推送连续步态相位
        """
        patient_id = (data.get("patient_id") or "").strip()
        gait_observations = data.get("observations", {})
        timestamp = data.get("timestamp", datetime.now().isoformat())

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if not gait_analyzer:
            emit("error", {"message": "步态分析器不可用", "code": "GAIT_ANALYZER_UNAVAILABLE"})
            return

        try:
            # 处理步态观测，检测当前步态相位
            phase_result = gait_analyzer.process_gait_frame(patient_id, gait_observations)

            # 将步态相位回推给订阅该患者的客户端
            emit("gait_phase_update", {
                "patient_id": patient_id,
                "phase": phase_result.get("phase", "unknown"),
                "sub_phase": phase_result.get("sub_phase"),
                "side": phase_result.get("side", "unknown"),
                "confidence": phase_result.get("confidence", 0.0),
                "gait_cycle_progress": phase_result.get("cycle_progress", 0.0),
                "metrics_snapshot": phase_result.get("metrics", {}),
                "timestamp": timestamp,
            }, room=patient_id)

            # 如果检测到完整的步态周期，额外发送周期汇总
            if phase_result.get("cycle_complete"):
                emit("gait_cycle_complete", {
                    "patient_id": patient_id,
                    "cycle_summary": phase_result.get("cycle_summary", {}),
                    "timestamp": datetime.now().isoformat(),
                }, room=patient_id)

        except Exception as exc:
            logger.error("步态相位处理失败 (patient=%s): %s", patient_id, exc)
            emit("error", {"message": f"步态分析失败: {exc}", "code": "GAIT_PHASE_ERROR"})

    logger.info("康复评定增强子系统 Socket.IO 事件处理器注册完成")
