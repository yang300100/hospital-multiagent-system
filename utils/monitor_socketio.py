#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
监护子系统 Socket.IO 事件处理 — 为心脏病患者身体跟踪提供实时数据通道
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict

from flask import request as flask_request
from flask_socketio import SocketIO, emit

logger = logging.getLogger("Hospital-MultiAgent-System")


def register_monitor_socketio_handlers(socketio: SocketIO, hospital_system) -> None:
    """
    注册监护子系统所有 Socket.IO 事件处理器。

    采用与 video_signaling.py 相同的闭包模式：
    通过外层函数作用域持有 socketio 和 hospital_system 的引用。
    """
    body_tracker = getattr(hospital_system, "body_tracker", None)
    wearable_simulator = getattr(hospital_system, "wearable_simulator", None)

    # ------------------------------------------------------------------ #
    # 连接生命周期
    # ------------------------------------------------------------------ #

    @socketio.on("monitor_subscribe")
    def handle_monitor_subscribe(data: Dict[str, Any]) -> None:
        """客户端订阅指定患者的监护数据推送。"""
        sid = flask_request.sid
        patient_id = (data.get("patient_id") or "").strip()

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        # 加入以 patient_id 命名的 Socket.IO 房间
        from flask_socketio import join_room
        join_room(patient_id)

        logger.info("客户端 %s 订阅患者 %s 的监护数据", sid, patient_id)

        # 如果模拟器未运行，自动启动
        if wearable_simulator and patient_id not in [p["patient_id"] for p in wearable_simulator.get_active_patients()]:
            wearable_simulator.start_simulation(patient_id, condition="normal")

        emit("monitor_subscribed", {
            "patient_id": patient_id,
            "message": f"已订阅患者 {patient_id} 的监护数据",
        })

    @socketio.on("monitor_unsubscribe")
    def handle_monitor_unsubscribe(data: Dict[str, Any]) -> None:
        """客户端取消订阅。"""
        sid = flask_request.sid
        patient_id = (data.get("patient_id") or "").strip()

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        from flask_socketio import leave_room
        leave_room(patient_id)

        logger.info("客户端 %s 取消订阅患者 %s", sid, patient_id)

        emit("monitor_unsubscribed", {
            "patient_id": patient_id,
            "message": f"已取消订阅患者 {patient_id}",
        })

    @socketio.on("monitor_set_condition")
    def handle_monitor_set_condition(data: Dict[str, Any]) -> None:
        """切换模拟病情。"""
        patient_id = (data.get("patient_id") or "").strip()
        condition = (data.get("condition") or "normal").strip()

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if wearable_simulator:
            result = wearable_simulator.set_condition(patient_id, condition)
            if result:
                emit("condition_changed", result)
                logger.info("患者 %s 模拟条件切换为: %s", patient_id, condition)
            else:
                emit("error", {"message": f"无效的病情: {condition}", "code": "INVALID_CONDITION"})
        else:
            emit("error", {"message": "模拟器不可用", "code": "SIMULATOR_UNAVAILABLE"})

    # ------------------------------------------------------------------ #
    # 数据查询
    # ------------------------------------------------------------------ #

    @socketio.on("monitor_request_vitals")
    def handle_monitor_request_vitals(data: Dict[str, Any]) -> None:
        """客户端请求历史体征数据。"""
        patient_id = (data.get("patient_id") or "").strip()
        seconds = int(data.get("seconds", 60))

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if body_tracker:
            vitals = body_tracker.get_vital_window(patient_id, seconds=seconds)
            emit("vital_history", {
                "patient_id": patient_id,
                "seconds": seconds,
                "readings": vitals,
            })
        else:
            emit("error", {"message": "身体跟踪器不可用", "code": "TRACKER_UNAVAILABLE"})

    @socketio.on("monitor_request_alerts")
    def handle_monitor_request_alerts(data: Dict[str, Any]) -> None:
        """客户端请求告警历史。"""
        patient_id = (data.get("patient_id") or "").strip()
        limit = int(data.get("limit", 50))

        if not patient_id:
            emit("error", {"message": "缺少 patient_id", "code": "MISSING_PATIENT_ID"})
            return

        if body_tracker:
            alerts = body_tracker.get_alerts(patient_id, limit=limit)
            emit("alert_history", {
                "patient_id": patient_id,
                "alerts": alerts,
            })
        else:
            emit("error", {"message": "身体跟踪器不可用", "code": "TRACKER_UNAVAILABLE"})

    # ------------------------------------------------------------------ #
    # 设备管理
    # ------------------------------------------------------------------ #

    device_manager = getattr(hospital_system, "device_manager", None)

    @socketio.on("monitor_device_subscribe")
    def handle_monitor_device_subscribe(data: Dict[str, Any]) -> None:
        """客户端订阅设备状态事件。"""
        sid = flask_request.sid
        device_id = (data.get("device_id") or "").strip()

        if not device_id:
            emit("error", {"message": "缺少 device_id", "code": "MISSING_DEVICE_ID"})
            return

        from flask_socketio import join_room
        room_name = f"device_{device_id}"
        join_room(room_name)

        logger.info("客户端 %s 订阅设备 %s", sid, device_id)

        emit("device_subscribed", {
            "device_id": device_id,
            "message": f"已订阅设备 {device_id} 的状态更新",
        })

    @socketio.on("monitor_list_devices")
    def handle_monitor_list_devices(data: Dict[str, Any]) -> None:
        """客户端请求设备列表。"""
        patient_id = (data.get("patient_id") or "").strip() or None

        if device_manager:
            devices = device_manager.list_devices(patient_id=patient_id)
            emit("device_list", {"devices": devices, "count": len(devices)})
        else:
            emit("error", {"message": "设备管理器不可用", "code": "DEVICE_MANAGER_UNAVAILABLE"})

    @socketio.on("monitor_get_device_status")
    def handle_monitor_get_device_status(data: Dict[str, Any]) -> None:
        """客户端请求单个设备状态。"""
        device_id = (data.get("device_id") or "").strip()

        if not device_id:
            emit("error", {"message": "缺少 device_id", "code": "MISSING_DEVICE_ID"})
            return

        if device_manager:
            device = device_manager.get_device(device_id)
            if device:
                emit("device_status", {"device": device.to_dict()})
            else:
                emit("error", {
                    "message": f"设备 {device_id} 不存在",
                    "code": "DEVICE_NOT_FOUND",
                })
        else:
            emit("error", {"message": "设备管理器不可用", "code": "DEVICE_MANAGER_UNAVAILABLE"})

    @socketio.on("monitor_control_device")
    def handle_monitor_control_device(data: Dict[str, Any]) -> None:
        """客户端控制设备（连接/断开/启动/停止）。"""
        device_id = (data.get("device_id") or "").strip()
        action = (data.get("action") or "").strip()

        if not device_id or not action:
            emit("error", {"message": "缺少 device_id 或 action", "code": "MISSING_PARAMS"})
            return

        if not device_manager:
            emit("error", {"message": "设备管理器不可用", "code": "DEVICE_MANAGER_UNAVAILABLE"})
            return

        device = device_manager.get_device(device_id)
        if not device:
            emit("error", {
                "message": f"设备 {device_id} 不存在",
                "code": "DEVICE_NOT_FOUND",
            })
            return

        result: Dict[str, Any] = {"device_id": device_id, "action": action, "success": False}
        try:
            if action == "connect":
                result["success"] = device.connect()
            elif action == "disconnect":
                result["success"] = device.disconnect()
            elif action == "start":
                kwargs = data.get("kwargs", {})
                if isinstance(kwargs, dict):
                    result["success"] = device.start_streaming(**kwargs)
                else:
                    result["success"] = device.start_streaming()
            elif action == "stop":
                result["success"] = device.stop_streaming()
            else:
                emit("error", {
                    "message": f"未知操作: {action}。支持: connect, disconnect, start, stop",
                    "code": "UNKNOWN_ACTION",
                })
                return
            result["device"] = device.to_dict()
            emit("device_control_result", result)
        except Exception as e:
            logger.error("设备 %s 操作 %s 失败: %s", device_id, action, e)
            emit("error", {
                "message": f"设备操作失败: {e}",
                "code": "DEVICE_ACTION_ERROR",
            })

    # ------------------------------------------------------------------ #
    # 外部设备数据接入 (Socket.IO 通道)
    # ------------------------------------------------------------------ #

    @socketio.on("device_data_push")
    def handle_device_data_push(data: Dict[str, Any]) -> None:
        """外部设备通过 Socket.IO 推送读数（用于持久连接的长时监护设备）。

        事件格式:
        {
            "device_id": "abc12345",
            "api_key": "dhk_...",
            "readings": [{"heart_rate": 78, "spo2": 97, ...}, ...]
        }
        """
        device_id = (data.get("device_id") or "").strip()
        api_key = (data.get("api_key") or "").strip()
        readings = data.get("readings", [])

        if not device_id or not api_key:
            emit("error", {
                "message": "缺少 device_id 或 api_key",
                "code": "MISSING_PARAMS",
            })
            return

        # 验证 API Key
        device_auth = getattr(hospital_system, "device_auth", None)
        if device_auth is None or not device_auth.validate_api_key(device_id, api_key):
            emit("error", {
                "message": "设备认证失败: API Key 无效",
                "code": "DEVICE_AUTH_FAILED",
            })
            return

        if not device_manager:
            emit("error", {
                "message": "设备管理器不可用",
                "code": "DEVICE_MANAGER_UNAVAILABLE",
            })
            return

        # 查找设备并推送读数
        device = device_manager.get_device(device_id)
        if device is None or not hasattr(device, "push_reading"):
            emit("error", {
                "message": f"设备 {device_id} 不存在或不是外部设备",
                "code": "DEVICE_NOT_FOUND",
            })
            return

        count = 0
        if isinstance(readings, list):
            for reading in readings:
                device.push_reading(reading)
                count += 1
        elif isinstance(readings, dict):
            device.push_reading(readings)
            count = 1

        # 同时作为心跳
        if hasattr(device, "heartbeat"):
            device.heartbeat()

        emit("device_push_ack", {
            "device_id": device_id,
            "status": "ok",
            "count": count,
        })
        logger.info(
            "Socket.IO 设备 %s 推送 %d 条读数", device_id, count,
        )

    @socketio.on("device_heartbeat")
    def handle_device_heartbeat(data: Dict[str, Any]) -> None:
        """外部设备通过 Socket.IO 发送心跳保持在线。

        事件格式:
        {
            "device_id": "abc12345",
            "api_key": "dhk_..."
        }
        """
        device_id = (data.get("device_id") or "").strip()
        api_key = (data.get("api_key") or "").strip()

        if not device_id or not api_key:
            emit("error", {
                "message": "缺少 device_id 或 api_key",
                "code": "MISSING_PARAMS",
            })
            return

        device_auth = getattr(hospital_system, "device_auth", None)
        if device_auth is None or not device_auth.validate_api_key(device_id, api_key):
            emit("error", {
                "message": "设备认证失败: API Key 无效",
                "code": "DEVICE_AUTH_FAILED",
            })
            return

        if device_manager:
            device = device_manager.get_device(device_id)
            if device is not None and hasattr(device, "heartbeat"):
                device.heartbeat()
                emit("device_heartbeat_ack", {
                    "device_id": device_id,
                    "status": device.status.value if device.status else "unknown",
                    "server_time_utc": datetime.now(timezone.utc).isoformat(),
                })
                return

        emit("error", {
            "message": f"设备 {device_id} 不存在",
            "code": "DEVICE_NOT_FOUND",
        })

    logger.info("监护子系统 Socket.IO 事件处理器注册完成")
