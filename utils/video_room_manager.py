#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
视频问诊房间管理器
负责视频房间的创建、加入、结束、过期清理等生命周期管理
"""

import os
import json
import uuid
import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Any, Optional, Set

from config.video_config import VIDEO_CONFIG

logger = logging.getLogger("Hospital-MultiAgent-System")

# 房间状态常量
ROOM_WAITING = "waiting"       # 患者等待医生加入
ROOM_ACTIVE = "active"         # 双方已连接，视频进行中
ROOM_COMPLETED = "completed"   # 问诊正常结束
ROOM_EXPIRED = "expired"       # 超时过期
ROOM_CANCELLED = "cancelled"   # 患者取消

VALID_ROOM_STATUSES: Set[str] = {
    ROOM_WAITING, ROOM_ACTIVE, ROOM_COMPLETED, ROOM_EXPIRED, ROOM_CANCELLED
}


class VideoRoomManager:
    """视频问诊房间管理器，管理房间的完整生命周期"""

    def __init__(self, memory_system=None):
        """
        初始化房间管理器

        Args:
            memory_system: MemorySystem 实例，用于持久化存储
        """
        self.memory_system = memory_system
        self._lock = threading.RLock()
        # 活跃房间的内存缓存（主数据源）
        self._rooms: Dict[str, Dict[str, Any]] = {}
        # 脏标记
        self._dirty = False
        # 后台清理线程
        self._cleanup_thread: Optional[threading.Thread] = None
        self._stop_cleanup = threading.Event()

        # 从持久化存储加载
        self._load_from_disk()
        # 启动清理线程
        self._start_cleanup_thread()

        logger.info("视频房间管理器初始化完成，已加载 %d 个房间", len(self._rooms))

    # ------------------------------------------------------------------ #
    # 房间 CRUD
    # ------------------------------------------------------------------ #

    def create_room(
        self,
        patient_id: str,
        patient_name: str = "未知患者",
        department: Optional[str] = None,
        initial_symptoms: Optional[List[str]] = None,
        consultation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        创建新的视频问诊房间

        Args:
            patient_id: 患者 ID
            patient_name: 患者姓名
            department: 意向科室
            initial_symptoms: 初始症状列表
            consultation_id: 关联的文本问诊 ID（可选）

        Returns:
            房间信息字典
        """
        with self._lock:
            room_id = f"video_{uuid.uuid4().hex[:12]}"
            now_utc = datetime.now(timezone.utc)

            room = {
                "room_id": room_id,
                "status": ROOM_WAITING,
                "patient_id": patient_id,
                "patient_name": patient_name,
                "doctor_id": None,
                "doctor_name": None,
                "department": department or "内科",
                "initial_symptoms": initial_symptoms or [],
                "consultation_id": consultation_id,
                "created_at": now_utc.isoformat(),
                "started_at": None,
                "ended_at": None,
                "last_activity_at": now_utc.isoformat(),
                "participant_count": 1,
                "transcript": [],
                "ai_suggestions": [],
                "chat_messages": [],
                "medical_record_draft": None,
                "medical_record_final": None,
                "notes": "",
            }

            self._rooms[room_id] = room
            self._mark_dirty()
            self._save_to_disk()

            logger.info(
                "创建视频房间 %s (患者: %s, 科室: %s)",
                room_id, patient_id, room["department"]
            )
            return dict(room)

    def get_room(self, room_id: str) -> Optional[Dict[str, Any]]:
        """获取房间信息"""
        with self._lock:
            room = self._rooms.get(room_id)
            if room:
                return dict(room)
            return None

    def get_all_rooms(
        self, status_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """获取所有房间列表，可按状态过滤"""
        with self._lock:
            rooms = list(self._rooms.values())
            if status_filter and status_filter in VALID_ROOM_STATUSES:
                rooms = [r for r in rooms if r.get("status") == status_filter]
            # 按创建时间倒序
            rooms.sort(key=lambda r: r.get("created_at", ""), reverse=True)
            return [dict(r) for r in rooms]

    def get_rooms_by_patient(self, patient_id: str) -> List[Dict[str, Any]]:
        """获取指定患者的所有房间"""
        with self._lock:
            return [
                dict(r) for r in self._rooms.values()
                if r.get("patient_id") == patient_id
            ]

    def get_rooms_by_doctor(self, doctor_id: str) -> List[Dict[str, Any]]:
        """获取指定医生的所有房间"""
        with self._lock:
            return [
                dict(r) for r in self._rooms.values()
                if r.get("doctor_id") == doctor_id
            ]

    def join_room(self, room_id: str, doctor_id: str, doctor_name: str = "医生") -> Optional[Dict[str, Any]]:
        """
        医生加入视频房间

        Args:
            room_id: 房间 ID
            doctor_id: 医生用户 ID
            doctor_name: 医生姓名

        Returns:
            更新后的房间信息，若房间不可加入则返回 None
        """
        with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                logger.warning("尝试加入不存在的房间: %s", room_id)
                return None

            if room["status"] not in (ROOM_WAITING, ROOM_ACTIVE):
                logger.warning(
                    "房间 %s 状态为 %s，无法加入", room_id, room["status"]
                )
                return None

            # 允许同一医生重新加入活跃房间（刷新/重连场景）
            if room["status"] == ROOM_ACTIVE and room.get("doctor_id") == doctor_id:
                now_utc = datetime.now(timezone.utc)
                room["last_activity_at"] = now_utc.isoformat()
                self._mark_dirty()
                logger.info(
                    "医生 %s 重新加入活跃房间 %s", doctor_name, room_id
                )
                return dict(room)

            if room["status"] != ROOM_WAITING:
                logger.warning(
                    "房间 %s 已被其他医生接入", room_id
                )
                return None

            now_utc = datetime.now(timezone.utc)
            room["doctor_id"] = doctor_id
            room["doctor_name"] = doctor_name
            room["status"] = ROOM_ACTIVE
            room["started_at"] = now_utc.isoformat()
            room["last_activity_at"] = now_utc.isoformat()
            room["participant_count"] = 2

            self._mark_dirty()
            self._save_to_disk()

            logger.info(
                "医生 %s 加入视频房间 %s (患者: %s)",
                doctor_name, room_id, room.get("patient_name")
            )
            return dict(room)

    def end_room(self, room_id: str, ended_by: str = "doctor") -> Optional[Dict[str, Any]]:
        """
        结束视频问诊

        Args:
            room_id: 房间 ID
            ended_by: 结束发起方 ("doctor" 或 "patient")

        Returns:
            更新后的房间信息
        """
        with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                logger.warning("尝试结束不存在的房间: %s", room_id)
                return None

            if room["status"] not in (ROOM_WAITING, ROOM_ACTIVE):
                logger.warning("房间 %s 已处于结束状态", room_id)
                return dict(room)

            now_utc = datetime.now(timezone.utc)
            room["status"] = ROOM_COMPLETED
            room["ended_at"] = now_utc.isoformat()
            room["last_activity_at"] = now_utc.isoformat()
            room["ended_by"] = ended_by

            self._mark_dirty()
            self._save_to_disk()
            self._archive_room(room)

            # 从活跃房间中移除
            self._rooms.pop(room_id, None)

            logger.info(
                "视频房间 %s 已结束 (由 %s 结束)", room_id, ended_by
            )
            return dict(room)

    def cancel_room(self, room_id: str) -> Optional[Dict[str, Any]]:
        """患者取消等待中的房间"""
        with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                return None

            if room["status"] != ROOM_WAITING:
                return None

            room["status"] = ROOM_CANCELLED
            room["ended_at"] = datetime.now(timezone.utc).isoformat()
            room["last_activity_at"] = room["ended_at"]

            self._mark_dirty()
            self._save_to_disk()

            self._rooms.pop(room_id, None)
            logger.info("视频房间 %s 已被患者取消", room_id)
            return dict(room)

    def update_activity(self, room_id: str) -> None:
        """更新房间最后活动时间"""
        with self._lock:
            room = self._rooms.get(room_id)
            if room:
                room["last_activity_at"] = datetime.now(timezone.utc).isoformat()
                self._mark_dirty()

    # ------------------------------------------------------------------ #
    # 转录管理
    # ------------------------------------------------------------------ #

    def add_transcript_entry(
        self, room_id: str, speaker: str, text: str
    ) -> Optional[Dict[str, Any]]:
        """添加一条转录记录"""
        with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                return None

            entry = {
                "speaker": speaker,
                "text": text,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            room.setdefault("transcript", []).append(entry)
            # 保留最近 500 条
            if len(room["transcript"]) > 500:
                room["transcript"] = room["transcript"][-500:]

            room["last_activity_at"] = entry["timestamp"]
            self._mark_dirty()
            return entry

    def get_transcript(self, room_id: str) -> List[Dict[str, Any]]:
        """获取房间完整转录"""
        room = self._rooms.get(room_id)
        if not room:
            # 尝试从归档加载
            archived = self._load_archived_room(room_id)
            if archived:
                return archived.get("transcript", [])
            return []
        return list(room.get("transcript", []))

    def get_recent_transcript(
        self, room_id: str, since_seconds: int = 60
    ) -> List[Dict[str, Any]]:
        """获取最近 N 秒的转录记录"""
        transcript = self.get_transcript(room_id)
        if not transcript:
            return []

        cutoff = datetime.now(timezone.utc) - timedelta(seconds=since_seconds)
        recent = []
        for entry in reversed(transcript):
            try:
                ts = datetime.fromisoformat(entry["timestamp"].replace("Z", "+00:00"))
                if ts >= cutoff:
                    recent.append(entry)
                else:
                    break
            except (ValueError, KeyError):
                continue
        return list(reversed(recent))

    # ------------------------------------------------------------------ #
    # AI 建议管理
    # ------------------------------------------------------------------ #

    def add_ai_suggestion(
        self, room_id: str, suggestion_type: str, content: str, confidence: float = 0.5
    ) -> Optional[Dict[str, Any]]:
        """添加 AI 建议"""
        with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                return None

            entry = {
                "type": suggestion_type,
                "content": content,
                "confidence": confidence,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            room.setdefault("ai_suggestions", []).append(entry)
            room["last_activity_at"] = entry["timestamp"]
            self._mark_dirty()
            return entry

    def get_ai_suggestions(self, room_id: str) -> List[Dict[str, Any]]:
        """获取房间的所有 AI 建议"""
        room = self._rooms.get(room_id)
        if not room:
            return []
        return list(room.get("ai_suggestions", []))

    # ------------------------------------------------------------------ #
    # 聊天消息
    # ------------------------------------------------------------------ #

    def add_chat_message(
        self, room_id: str, sender_role: str, text: str
    ) -> Optional[Dict[str, Any]]:
        """添加文本聊天消息"""
        with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                return None

            entry = {
                "sender_role": sender_role,
                "text": text,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            room.setdefault("chat_messages", []).append(entry)
            room["last_activity_at"] = entry["timestamp"]
            self._mark_dirty()
            return entry

    # ------------------------------------------------------------------ #
    # 病历草稿
    # ------------------------------------------------------------------ #

    def update_medical_record_draft(
        self, room_id: str, record: Dict[str, Any]
    ) -> bool:
        """更新病历草稿"""
        with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                return False
            room["medical_record_draft"] = record
            room["last_activity_at"] = datetime.now(timezone.utc).isoformat()
            self._mark_dirty()
            self._save_to_disk()
            return True

    def finalize_medical_record(
        self, room_id: str, record: Dict[str, Any]
    ) -> bool:
        """确认最终病历"""
        with self._lock:
            room = self._rooms.get(room_id)
            if not room:
                return False
            room["medical_record_final"] = record
            room["medical_record_draft"] = record
            room["last_activity_at"] = datetime.now(timezone.utc).isoformat()
            self._mark_dirty()
            self._save_to_disk()
            # 同步到患者记忆系统
            if self.memory_system and room.get("patient_id"):
                try:
                    self.memory_system.add_patient_memory(
                        room["patient_id"],
                        "video_consultation_record",
                        record,
                        metadata={
                            "room_id": room_id,
                            "doctor_name": room.get("doctor_name"),
                            "department": room.get("department"),
                        }
                    )
                except Exception as e:
                    logger.error("保存视频问诊病历到记忆系统失败: %s", e)
            return True

    # ------------------------------------------------------------------ #
    # 过期清理
    # ------------------------------------------------------------------ #

    def cleanup_expired_rooms(self) -> int:
        """清理过期的房间，返回清理数量"""
        with self._lock:
            now_utc = datetime.now(timezone.utc)
            timeout_delta = timedelta(seconds=VIDEO_CONFIG.room_timeout)
            expired_ids = []

            for room_id, room in list(self._rooms.items()):
                status = room.get("status")
                if status in (ROOM_COMPLETED, ROOM_CANCELLED):
                    expired_ids.append(room_id)
                    continue

                last_activity = room.get("last_activity_at", "")
                try:
                    last_dt = datetime.fromisoformat(
                        last_activity.replace("Z", "+00:00")
                    )
                    if now_utc - last_dt > timeout_delta:
                        expired_ids.append(room_id)
                except (ValueError, TypeError):
                    # 无法解析时间戳，用创建时间
                    created = room.get("created_at", "")
                    try:
                        created_dt = datetime.fromisoformat(
                            created.replace("Z", "+00:00")
                        )
                        if now_utc - created_dt > timeout_delta:
                            expired_ids.append(room_id)
                    except (ValueError, TypeError):
                        expired_ids.append(room_id)

            for room_id in expired_ids:
                room = self._rooms.pop(room_id, None)
                if room:
                    room["status"] = ROOM_EXPIRED
                    room["ended_at"] = now_utc.isoformat()
                    self._archive_room(room)

            if expired_ids:
                self._mark_dirty()
                self._save_to_disk()
                logger.info("清理了 %d 个过期视频房间", len(expired_ids))

            return len(expired_ids)

    def get_room_count(self) -> Dict[str, int]:
        """获取各状态房间数量统计"""
        with self._lock:
            counts = {}
            for room in self._rooms.values():
                status = room.get("status", "unknown")
                counts[status] = counts.get(status, 0) + 1
            return counts

    # ------------------------------------------------------------------ #
    # 内部方法：持久化与清理线程
    # ------------------------------------------------------------------ #

    def _mark_dirty(self) -> None:
        """标记数据已修改"""
        self._dirty = True

    def _save_to_disk(self) -> None:
        """保存房间数据到 JSON 文件"""
        if not self._dirty:
            return
        try:
            data_dir = os.path.dirname(VIDEO_CONFIG.rooms_data_path)
            os.makedirs(data_dir, exist_ok=True)

            with open(VIDEO_CONFIG.rooms_data_path, "w", encoding="utf-8") as f:
                json.dump(self._rooms, f, ensure_ascii=False, indent=2, default=str)

            self._dirty = False
            logger.debug("视频房间数据已保存到 %s", VIDEO_CONFIG.rooms_data_path)
        except (IOError, OSError) as e:
            logger.error("保存视频房间数据失败: %s", e)

    def _load_from_disk(self) -> None:
        """从 JSON 文件加载房间数据"""
        try:
            if os.path.exists(VIDEO_CONFIG.rooms_data_path):
                with open(VIDEO_CONFIG.rooms_data_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict):
                        # 只加载非终态的房间
                        for room_id, room in loaded.items():
                            status = room.get("status", "")
                            if status in (ROOM_WAITING, ROOM_ACTIVE):
                                self._rooms[room_id] = room
                        logger.info("从磁盘加载了 %d 个活跃房间", len(self._rooms))
        except (IOError, json.JSONDecodeError) as e:
            logger.warning("加载视频房间数据失败，将使用空房间列表: %s", e)
            self._rooms = {}

    def _archive_room(self, room: Dict[str, Any]) -> None:
        """将完成的房间归档到独立文件"""
        try:
            archive_dir = VIDEO_CONFIG.archive_dir
            os.makedirs(archive_dir, exist_ok=True)

            room_id = room.get("room_id", "unknown")
            archive_path = os.path.join(archive_dir, f"room_{room_id}.json")

            with open(archive_path, "w", encoding="utf-8") as f:
                json.dump(room, f, ensure_ascii=False, indent=2, default=str)

            logger.debug("房间 %s 已归档到 %s", room_id, archive_path)
        except (IOError, OSError) as e:
            logger.error("归档房间 %s 失败: %s", room.get("room_id"), e)

    def _load_archived_room(self, room_id: str) -> Optional[Dict[str, Any]]:
        """从归档加载已完成的房间"""
        try:
            archive_path = os.path.join(
                VIDEO_CONFIG.archive_dir, f"room_{room_id}.json"
            )
            if os.path.exists(archive_path):
                with open(archive_path, "r", encoding="utf-8") as f:
                    return json.load(f)
        except (IOError, json.JSONDecodeError) as e:
            logger.warning("加载归档房间 %s 失败: %s", room_id, e)
        return None

    def _start_cleanup_thread(self) -> None:
        """启动后台清理线程"""
        if self._cleanup_thread and self._cleanup_thread.is_alive():
            return

        self._stop_cleanup.clear()

        def _cleanup_loop():
            logger.info(
                "视频房间清理线程已启动，间隔 %d 秒",
                VIDEO_CONFIG.cleanup_interval
            )
            while not self._stop_cleanup.wait(VIDEO_CONFIG.cleanup_interval):
                try:
                    self.cleanup_expired_rooms()
                except Exception as e:
                    logger.error("清理视频房间时出错: %s", e, exc_info=True)

        self._cleanup_thread = threading.Thread(
            target=_cleanup_loop, daemon=True, name="video-room-cleanup"
        )
        self._cleanup_thread.start()

    def shutdown(self) -> None:
        """关闭房间管理器，停止清理线程并保存数据"""
        logger.info("正在关闭视频房间管理器...")
        self._stop_cleanup.set()
        if self._cleanup_thread and self._cleanup_thread.is_alive():
            self._cleanup_thread.join(timeout=5)
        self._save_to_disk()
        logger.info("视频房间管理器已关闭")
