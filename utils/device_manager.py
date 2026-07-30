#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
设备管理器 — 统一的设备注册、发现、生命周期管理和数据路由

DeviceManager 是设备抽象层的核心组件，负责:
    - 设备注册表维护 (device_id -> device)
    - 设备数据路由 (device -> BodyTracker)
    - 设备状态事件推送 (状态变更 -> Socket.IO)
    - 按照 patient_id 查询设备索引
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

try:
    from utils.device_interface import BaseDevice, DeviceStatus, DeviceType
    from utils.body_tracker import BodyTracker
except ImportError:
    BaseDevice = object   # type: ignore
    DeviceStatus = None   # type: ignore
    DeviceType = None     # type: ignore
    BodyTracker = None    # type: ignore

logger = logging.getLogger("Hospital-MultiAgent-System")


class DeviceManager:
    """设备管理中心 — 统一管理所有医疗设备的注册、发现、生命周期和数据路由。

    职责:
        - 设备注册表维护 (device_id -> device)
        - 设备数据路由 (device -> BodyTracker.ingest_reading)
        - 设备状态事件推送 (状态变更 -> Socket.IO)
        - 按 patient_id 查询设备
        - 设备数量上限控制

    使用方式:
        dm = DeviceManager(body_tracker=body_tracker)
        dm.register_device(wearable_simulator)
        dm.set_socketio_emitter(socketio_emit)
    """

    def __init__(self, body_tracker: Optional[BodyTracker] = None) -> None:
        self.body_tracker = body_tracker
        self._devices: Dict[str, BaseDevice] = {}
        self._lock = threading.RLock()

        # Socket.IO 发射器回调 — 由 web_app 注册
        self._socketio_emit: Optional[Callable[..., None]] = None

        # 按患者索引: patient_id -> [device_id, ...]
        self._patient_device_index: Dict[str, List[str]] = {}

        # 从配置加载最大设备数
        try:
            from config.settings import SETTINGS
            self._max_devices = SETTINGS.device_max_registered
            self._heartbeat_timeout = SETTINGS.device_heartbeat_timeout
            self._heartbeat_check_interval = SETTINGS.device_heartbeat_check_interval
        except (ImportError, AttributeError):
            self._max_devices = 50
            self._heartbeat_timeout = 30
            self._heartbeat_check_interval = 10

        # 外部设备心跳监控
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._heartbeat_running = False
        self._device_auth: Optional[Any] = None  # DeviceAuthManager 引用

        logger.info("DeviceManager 初始化完成 (最大设备数=%d)", self._max_devices)
        self._start_heartbeat_monitor()

    # ------------------------------------------------------------------ #
    # Socket.IO 集成
    # ------------------------------------------------------------------ #

    def set_socketio_emitter(self, callback: Callable[..., None]) -> None:
        """注册 Socket.IO emit 回调，用于实时推送设备事件到前端。"""
        self._socketio_emit = callback
        logger.info("DeviceManager Socket.IO 发射器已注册")

    def _emit(self, event: str, data: Dict[str, Any], room: Optional[str] = None) -> None:
        """通过注册的回调安全发送 Socket.IO 事件。"""
        if self._socketio_emit:
            try:
                if room:
                    self._socketio_emit(event, data, room=room)
                else:
                    self._socketio_emit(event, data)
            except Exception as e:
                logger.warning("DeviceManager Socket.IO 发射失败 (%s): %s", event, e)

    # ------------------------------------------------------------------ #
    # 设备注册与注销
    # ------------------------------------------------------------------ #

    def register_device(self, device: BaseDevice) -> Dict[str, Any]:
        """注册一个设备到管理器。自动注入 on_reading 和 on_status_change 回调。

        Args:
            device: 实现了 BaseDevice 接口的设备实例

        Returns:
            device.to_dict() — 设备的序列化信息

        Raises:
            RuntimeError: 已达到最大设备数限制
            ValueError: 设备已注册
        """
        with self._lock:
            if len(self._devices) >= self._max_devices:
                raise RuntimeError(f"已达到最大设备数限制 ({self._max_devices})")

            if device.device_id in self._devices:
                raise ValueError(f"设备 {device.device_id} 已注册")

            # 注入数据路由回调 — 设备读数 → BodyTracker
            device.on_reading = self._on_device_reading
            device.on_status_change = self._on_device_status_change

            self._devices[device.device_id] = device

            # 更新患者索引
            if device.patient_id:
                self._patient_device_index.setdefault(device.patient_id, []).append(device.device_id)

            logger.info(
                "设备已注册: %s (类型=%s, 患者=%s)",
                device.device_id,
                device.device_type.value if device.device_type else "?",
                device.patient_id or "(未绑定)",
            )

            # 推送设备注册事件
            self._emit("device_registered", {
                "device": device.to_dict(),
                "total_devices": len(self._devices),
            })

            return device.to_dict()

    def unregister_device(self, device_id: str) -> bool:
        """注销一个设备。自动停止数据流并清理索引。

        Returns:
            True 表示成功注销，False 表示设备不存在。
        """
        with self._lock:
            device = self._devices.pop(device_id, None)
            if device is None:
                return False

            # 停止数据流（忽略错误）
            try:
                device.stop_streaming()
            except Exception as e:
                logger.warning("注销设备时停止流失败 %s: %s", device_id, e)

            # 清除回调引用
            device.on_reading = None
            device.on_status_change = None

            # 清理患者索引
            if device.patient_id:
                idx_list = self._patient_device_index.get(device.patient_id, [])
                if device_id in idx_list:
                    idx_list.remove(device_id)
                if not idx_list:
                    self._patient_device_index.pop(device.patient_id, None)

            logger.info("设备已注销: %s", device_id)

            self._emit("device_unregistered", {
                "device_id": device_id,
                "total_devices": len(self._devices),
            })

            return True

    # ------------------------------------------------------------------ #
    # 设备查询
    # ------------------------------------------------------------------ #

    def get_device(self, device_id: str) -> Optional[BaseDevice]:
        """通过设备 ID 获取设备实例。"""
        return self._devices.get(device_id)

    def list_devices(
        self,
        device_type: Optional[DeviceType] = None,
        patient_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """列出已注册设备，支持按类型和患者筛选。

        Args:
            device_type: 按 DeviceType 枚举值筛选
            patient_id: 按绑定的患者ID筛选

        Returns:
            设备信息字典列表
        """
        with self._lock:
            devices = list(self._devices.values())
            if device_type:
                devices = [d for d in devices if d.device_type == device_type]
            if patient_id:
                devices = [d for d in devices if d.patient_id == patient_id]
            return [d.to_dict() for d in devices]

    def get_devices_for_patient(self, patient_id: str) -> List[Dict[str, Any]]:
        """获取指定患者绑定的所有设备。"""
        return self.list_devices(patient_id=patient_id)

    def get_device_count(self) -> int:
        """返回当前已注册设备总数。"""
        with self._lock:
            return len(self._devices)

    # ------------------------------------------------------------------ #
    # 批量控制
    # ------------------------------------------------------------------ #

    def start_all(self, patient_id: Optional[str] = None) -> int:
        """启动指定患者的所有设备数据流。如果不指定 patient_id，则启动全部。

        Returns:
            成功启动的设备数量。
        """
        count = 0
        devices = self._filter_devices(patient_id)
        for device in devices:
            try:
                if device.connect():
                    device.start_streaming()
                    count += 1
            except Exception as e:
                logger.error("启动设备 %s 失败: %s", device.device_id, e)
        logger.info("批量启动完成: %d/%d 个设备", count, len(devices))
        return count

    def stop_all(self, patient_id: Optional[str] = None) -> int:
        """停止指定患者的所有设备数据流。如果不指定 patient_id，则停止全部。

        Returns:
            成功停止的设备数量。
        """
        count = 0
        devices = self._filter_devices(patient_id)
        for device in devices:
            try:
                device.stop_streaming()
                device.disconnect()
                count += 1
            except Exception as e:
                logger.error("停止设备 %s 失败: %s", device.device_id, e)
        logger.info("批量停止完成: %d/%d 个设备", count, len(devices))
        return count

    def _filter_devices(self, patient_id: Optional[str] = None) -> List[BaseDevice]:
        """根据 patient_id 过滤设备列表（线程安全）。"""
        with self._lock:
            if patient_id:
                device_ids = self._patient_device_index.get(patient_id, [])
                return [self._devices[did] for did in device_ids if did in self._devices]
            return list(self._devices.values())

    # ------------------------------------------------------------------ #
    # 数据路由回调
    # ------------------------------------------------------------------ #

    def _on_device_reading(
        self, device_id: str, patient_id: str, reading: Dict[str, Any]
    ) -> None:
        """设备读数回调 — 将数据路由到 BodyTracker 摄入管线。

        由 BaseDevice._emit_reading() 调用。
        """
        # 确保 patient_id 正确（设备可能未在 reading 中设置）
        if not reading.get("patient_id"):
            reading["patient_id"] = patient_id

        # 路由到 BodyTracker
        if self.body_tracker and patient_id:
            try:
                alerts = self.body_tracker.ingest_reading(patient_id, reading)
                if alerts:
                    logger.debug(
                        "设备 %s 读数触发 %d 条告警 (患者=%s)",
                        device_id, len(alerts), patient_id,
                    )
            except Exception as e:
                logger.error("BodyTracker 摄入失败 (设备=%s, 患者=%s): %s", device_id, patient_id, e)

        # 推送设备读数事件到 Socket.IO
        self._emit("device_reading", {
            "device_id": device_id,
            "patient_id": patient_id,
            "reading": reading,
        })

    def _on_device_status_change(
        self, device_id: str, old_status: str, new_status: str
    ) -> None:
        """设备状态变更回调 — 推送事件到 Socket.IO。

        由 BaseDevice._set_status() 调用。
        """
        device_dict = {}
        if device_id in self._devices:
            device_dict = self._devices[device_id].to_dict()

        self._emit("device_status_changed", {
            "device_id": device_id,
            "old_status": old_status,
            "new_status": new_status,
            "device": device_dict,
        })

        # 错误状态告警
        if new_status == "error":
            logger.warning("设备 %s 进入错误状态", device_id)

    # ------------------------------------------------------------------ #
    # 设备认证集成
    # ------------------------------------------------------------------ #

    def set_device_auth(self, auth_manager: Any) -> None:
        """注入 DeviceAuthManager 实例（由 HospitalSystem.init() 调用）。"""
        self._device_auth = auth_manager
        logger.info("DeviceAuthManager 已注入 DeviceManager")

    # ------------------------------------------------------------------ #
    # 外部设备心跳监控
    # ------------------------------------------------------------------ #

    def _start_heartbeat_monitor(self) -> None:
        """启动后台心跳监控线程，检测外部设备超时离线。"""
        self._heartbeat_running = True
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_check_loop,
            daemon=True,
            name="DeviceHeartbeatMonitor",
        )
        self._heartbeat_thread.start()
        logger.info(
            "外部设备心跳监控已启动 (超时=%d s, 检查间隔=%d s)",
            self._heartbeat_timeout,
            self._heartbeat_check_interval,
        )

    def _heartbeat_check_loop(self) -> None:
        """后台循环：周期性检查 ExternalDeviceProxy 的 last_seen。

        超时设备自动标记为 OFFLINE，通过状态变更回调推送事件。
        """
        while self._heartbeat_running:
            time.sleep(self._heartbeat_check_interval)

            stale_devices: List[str] = []
            with self._lock:
                for device_id, device in self._devices.items():
                    # 仅检查 ExternalDeviceProxy（通过 duck-typing）
                    if not hasattr(device, "heartbeat"):
                        continue
                    if not hasattr(device, "_last_seen"):
                        continue
                    last_seen = getattr(device, "_last_seen", None)
                    if last_seen is None:
                        continue
                    delta = (datetime.now(timezone.utc) - last_seen).total_seconds()
                    if delta > self._heartbeat_timeout:
                        stale_devices.append(device_id)

            for device_id in stale_devices:
                with self._lock:
                    device = self._devices.get(device_id)
                if device and hasattr(device, "mark_offline"):
                    try:
                        device.mark_offline()
                    except Exception as e:
                        logger.error("标记设备 %s 离线时出错: %s", device_id, e)

    def stop_heartbeat_monitor(self) -> None:
        """停止心跳监控线程。"""
        self._heartbeat_running = False
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=3.0)
        logger.info("心跳监控线程已停止")

    def get_external_devices(self) -> List[Dict[str, Any]]:
        """仅返回外部设备（非模拟器）列表。"""
        with self._lock:
            return [
                d.to_dict() for d in self._devices.values()
                if hasattr(d, "heartbeat")
            ]
