#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
视频问诊 Socket.IO 信令处理器
负责 WebRTC 信令转发、房间事件、转录消息、AI 建议等实时通信
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from flask import request as flask_request
from flask_socketio import SocketIO, join_room, leave_room, emit, rooms as socket_rooms

from config.video_config import VIDEO_CONFIG

logger = logging.getLogger("Hospital-MultiAgent-System")


def register_socketio_handlers(socketio: SocketIO, hospital_system) -> None:
    """
    向 SocketIO 实例注册所有视频问诊事件处理器

    Args:
        socketio: Flask-SocketIO 实例
        hospital_system: HospitalSystem 实例（包含 video_room_manager、ai_assistant 等）
    """

    video_room_manager = getattr(hospital_system, "video_room_manager", None)
    ai_assistant = getattr(hospital_system, "ai_assistant", None)

    if not video_room_manager:
        logger.critical("视频房间管理器未初始化，无法注册信令处理器！")
        return

    # ------------------------------------------------------------------ #
    # 连接事件
    # ------------------------------------------------------------------ #

    @socketio.on("connect")
    def handle_connect():
        """客户端连接"""
        sid = flask_request.sid
        logger.debug("Socket.IO 客户端连接: %s", sid)
        emit("connected", {"sid": sid, "message": "已连接到信令服务器"})

    @socketio.on("disconnect")
    def handle_disconnect():
        """客户端断开"""
        sid = flask_request.sid
        logger.debug("Socket.IO 客户端断开: %s", sid)
        # 通知相关房间该用户已离开
        for room_id in list(socket_rooms(sid)):
            if room_id != sid:  # Socket.IO 自动创建的同名房间跳过
                emit(
                    "peer_disconnected",
                    {"room_id": room_id, "sid": sid},
                    room=room_id,
                    include_self=False,
                )
                leave_room(room_id)

    # ------------------------------------------------------------------ #
    # 房间事件
    # ------------------------------------------------------------------ #

    @socketio.on("join_room")
    def handle_join_room(data: Dict[str, Any]):
        """用户加入视频房间"""
        sid = flask_request.sid
        room_id = data.get("room_id", "").strip()
        user_role = data.get("role", "patient").strip()
        user_name = data.get("user_name", "未知用户")
        user_id = data.get("user_id", "").strip()

        if not room_id:
            emit("error", {"message": "缺少 room_id", "code": "MISSING_ROOM_ID"})
            return

        room = video_room_manager.get_room(room_id)
        if not room:
            emit("error", {"message": "房间不存在或已过期", "code": "ROOM_NOT_FOUND"})
            return

        # 加入 Socket.IO 房间
        join_room(room_id)

        # 获取 ICE 服务器配置
        ice_servers = VIDEO_CONFIG.get_ice_servers()

        # 患者加入
        if user_role == "patient":
            video_room_manager.update_activity(room_id)
            room_status = room.get("status", "waiting")

            emit(
                "room_joined",
                {
                    "room_id": room_id,
                    "status": room_status,
                    "role": "patient",
                    "ice_servers": ice_servers,
                    "peer_name": room.get("doctor_name", "医生"),
                    "message": "已加入视频问诊房间，等待医生接入...",
                },
            )
            logger.info("患者 %s (SID: %s) 加入房间 %s (状态: %s)", user_name, sid, room_id, room_status)

            # ★ 如果房间已被医生激活（竞态：医生比患者先到），补发 peer_joined
            if room_status == "active" and room.get("doctor_name"):
                emit(
                    "peer_joined",
                    {
                        "role": "doctor",
                        "name": room.get("doctor_name", "医生"),
                        "message": "医生已接入，正在建立视频连接...",
                    },
                )
                logger.info("房间 %s 已是活跃状态，向患者 %s 补发 peer_joined", room_id, user_name)

        # 医生加入
        elif user_role == "doctor":
            updated_room = video_room_manager.join_room(
                room_id, user_id, user_name
            )
            if not updated_room:
                emit(
                    "error",
                    {"message": "无法加入该房间，可能已被其他医生接入或已结束", "code": "JOIN_FAILED"},
                )
                leave_room(room_id)
                return

            emit(
                "room_joined",
                {
                    "room_id": room_id,
                    "status": "active",
                    "role": "doctor",
                    "ice_servers": ice_servers,
                    "patient_info": {
                        "patient_id": room.get("patient_id"),
                        "patient_name": room.get("patient_name"),
                        "department": room.get("department"),
                        "initial_symptoms": room.get("initial_symptoms", []),
                    },
                    "message": "已加入视频问诊房间",
                },
            )

            # 通知患者医生已加入
            emit(
                "peer_joined",
                {
                    "role": "doctor",
                    "name": user_name,
                    "message": "医生已接入，正在建立视频连接...",
                },
                room=room_id,
                include_self=False,
            )
            logger.info("医生 %s (SID: %s) 加入房间 %s", user_name, sid, room_id)

        else:
            emit("error", {"message": f"未知角色: {user_role}", "code": "UNKNOWN_ROLE"})

    @socketio.on("leave_room")
    def handle_leave_room(data: Dict[str, Any]):
        """用户离开视频房间"""
        sid = flask_request.sid
        room_id = data.get("room_id", "").strip()
        user_role = data.get("role", "unknown")

        if not room_id:
            return

        leave_room(room_id)
        emit(
            "peer_disconnected",
            {
                "role": user_role,
                "message": f"{user_role} 已离开房间",
            },
            room=room_id,
            include_self=False,
        )
        logger.info("%s (SID: %s) 离开房间 %s", user_role, sid, room_id)

    # ------------------------------------------------------------------ #
    # WebRTC 信令中继
    # ------------------------------------------------------------------ #

    @socketio.on("signal")
    def handle_signal(data: Dict[str, Any]):
        """中继 WebRTC SDP（offer/answer）"""
        room_id = data.get("room_id", "").strip()
        sdp = data.get("sdp", {})
        from_role = data.get("from_role", "unknown")

        if not room_id or not sdp:
            emit("error", {"message": "缺少 room_id 或 sdp", "code": "MISSING_SIGNAL_DATA"})
            return

        # 更新房间活动时间
        video_room_manager.update_activity(room_id)

        # 广播给房间内其他成员
        emit(
            "signal",
            {
                "sdp": sdp,
                "from_role": from_role,
            },
            room=room_id,
            include_self=False,
        )
        logger.debug("WebRTC 信令中继 (房间: %s, 来自: %s)", room_id, from_role)

    @socketio.on("ice_candidate")
    def handle_ice_candidate(data: Dict[str, Any]):
        """中继 ICE 候选"""
        room_id = data.get("room_id", "").strip()
        candidate = data.get("candidate", {})
        from_role = data.get("from_role", "unknown")

        if not room_id or not candidate:
            return

        # 更新房间活动时间
        video_room_manager.update_activity(room_id)

        emit(
            "ice_candidate",
            {
                "candidate": candidate,
                "from_role": from_role,
            },
            room=room_id,
            include_self=False,
        )

    # ------------------------------------------------------------------ #
    # 转录事件
    # ------------------------------------------------------------------ #

    @socketio.on("transcription")
    def handle_transcription(data: Dict[str, Any]):
        """接收并广播转录文本"""
        room_id = data.get("room_id", "").strip()
        speaker = data.get("speaker", "unknown")
        text = data.get("text", "").strip()

        if not room_id or not text:
            return

        # 保存到房间管理器
        entry = video_room_manager.add_transcript_entry(room_id, speaker, text)

        if entry:
            # 广播给房间内所有成员
            emit(
                "transcription_update",
                {
                    "speaker": speaker,
                    "text": text,
                    "timestamp": entry.get("timestamp"),
                },
                room=room_id,
            )

            # 检查是否需要触发 AI 分析
            _maybe_trigger_ai_analysis(room_id)

    # ------------------------------------------------------------------ #
    # 屏幕共享事件
    # ------------------------------------------------------------------ #

    @socketio.on("screen_share_started")
    def handle_screen_share_started(data: Dict[str, Any]):
        """通知屏幕共享开始"""
        room_id = data.get("room_id", "").strip()
        if not room_id:
            return

        video_room_manager.update_activity(room_id)
        emit(
            "screen_share_started",
            {"message": "对方开始屏幕共享"},
            room=room_id,
            include_self=False,
        )
        logger.info("房间 %s 屏幕共享已开始", room_id)

    @socketio.on("screen_share_stopped")
    def handle_screen_share_stopped(data: Dict[str, Any]):
        """通知屏幕共享结束"""
        room_id = data.get("room_id", "").strip()
        if not room_id:
            return

        emit(
            "screen_share_stopped",
            {"message": "对方结束屏幕共享"},
            room=room_id,
            include_self=False,
        )

    # ------------------------------------------------------------------ #
    # 文本聊天事件
    # ------------------------------------------------------------------ #

    @socketio.on("chat_message")
    def handle_chat_message(data: Dict[str, Any]):
        """处理文本聊天消息"""
        room_id = data.get("room_id", "").strip()
        text = data.get("text", "").strip()
        sender_role = data.get("sender_role", "unknown")

        if not room_id or not text:
            return

        entry = video_room_manager.add_chat_message(room_id, sender_role, text)
        timestamp = entry.get("timestamp") if entry else datetime.now(timezone.utc).isoformat()

        emit(
            "chat_message",
            {
                "sender_role": sender_role,
                "text": text,
                "timestamp": timestamp,
            },
            room=room_id,
        )
        logger.debug("房间 %s 聊天消息 (来自: %s)", room_id, sender_role)

    # ------------------------------------------------------------------ #
    # AI 建议事件
    # ------------------------------------------------------------------ #

    @socketio.on("request_ai_suggestion")
    def handle_request_ai_suggestion(data: Dict[str, Any]):
        """手动触发 AI 建议"""
        room_id = data.get("room_id", "").strip()

        if not room_id or not ai_assistant:
            emit(
                "error",
                {"message": "AI 助手不可用", "code": "AI_UNAVAILABLE"},
            )
            return

        try:
            suggestion = ai_assistant.generate_suggestion(room_id)
            if suggestion:
                video_room_manager.add_ai_suggestion(
                    room_id,
                    suggestion.get("type", "general"),
                    suggestion.get("content", ""),
                    suggestion.get("confidence", 0.5),
                )
                emit("ai_suggestion", suggestion, room=room_id)
        except Exception as e:
            logger.error("生成 AI 建议失败 (房间: %s): %s", room_id, e)
            emit(
                "error",
                {"message": f"AI 建议生成失败: {str(e)}", "code": "AI_ERROR"},
            )

    @socketio.on("update_medical_record")
    def handle_update_medical_record(data: Dict[str, Any]):
        """医生编辑病历草稿"""
        room_id = data.get("room_id", "").strip()
        record = data.get("record", {})

        if not room_id or not record:
            emit(
                "error",
                {"message": "缺少 room_id 或 record", "code": "MISSING_DATA"},
            )
            return

        success = video_room_manager.update_medical_record_draft(room_id, record)
        if success:
            emit(
                "medical_record_updated",
                {
                    "message": "病历草稿已更新",
                    "record": record,
                },
                room=room_id,
            )

    # ------------------------------------------------------------------ #
    # 房间结束事件
    # ------------------------------------------------------------------ #

    @socketio.on("end_room")
    def handle_end_room(data: Dict[str, Any]):
        """结束视频问诊（由医生触发）"""
        room_id = data.get("room_id", "").strip()
        ended_by = data.get("ended_by", "doctor")

        if not room_id:
            return

        room = video_room_manager.end_room(room_id, ended_by)
        if room:
            # 尝试生成 AI 医疗记录
            medical_record = None
            if ai_assistant:
                try:
                    medical_record = ai_assistant.generate_medical_record(room_id)
                    if medical_record:
                        video_room_manager.finalize_medical_record(
                            room_id, medical_record
                        )
                except Exception as e:
                    logger.error("生成医疗记录失败 (房间: %s): %s", room_id, e)

            emit(
                "room_ended",
                {
                    "reason": f"{ended_by} 结束了视频问诊",
                    "medical_record": medical_record,
                    "transcript": room.get("transcript", []),
                },
                room=room_id,
            )
            logger.info("房间 %s 视频问诊已结束", room_id)

    # ------------------------------------------------------------------ #
    # 辅助函数
    # ------------------------------------------------------------------ #

    def _maybe_trigger_ai_analysis(room_id: str) -> None:
        """检查是否应该触发 AI 分析（基于转录量）"""
        if not ai_assistant:
            return

        try:
            recent = video_room_manager.get_recent_transcript(
                room_id, since_seconds=VIDEO_CONFIG.transcription_chunk_interval
            )

            # 至少需要 5 条新转录才触发
            if len(recent) < 5:
                return

            # 检查距离上次建议是否足够久
            suggestions = video_room_manager.get_ai_suggestions(room_id)
            if suggestions:
                last_suggestion_time = suggestions[-1].get("timestamp", "")
                try:
                    last_dt = datetime.fromisoformat(
                        last_suggestion_time.replace("Z", "+00:00")
                    )
                    elapsed = (datetime.now(timezone.utc) - last_dt).total_seconds()
                    if elapsed < VIDEO_CONFIG.ai_suggestion_min_interval:
                        return
                except (ValueError, TypeError):
                    pass

            # 触发 AI 建议
            suggestion = ai_assistant.generate_suggestion(room_id, force=False)
            if suggestion:
                video_room_manager.add_ai_suggestion(
                    room_id,
                    suggestion.get("type", "general"),
                    suggestion.get("content", ""),
                    suggestion.get("confidence", 0.5),
                )
                # 通过 Socket.IO 广播给房间内所有成员
                socketio.emit("ai_suggestion", suggestion, room=room_id)

        except Exception as e:
            logger.error("自动 AI 分析失败 (房间: %s): %s", room_id, e)

    logger.info("视频问诊 Socket.IO 事件处理器已注册")
