#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
外部设备代理 — 为真实硬件设备/外部系统提供 BaseDevice 兼容的接入层

ExternalDeviceProxy 代表一个通过 REST API 或 Socket.IO 接入的真实医疗设备。
它实现了 BaseDevice 的全部抽象方法，但不主动生成数据 — 数据由外部设备
通过 push_reading() 推送，经 _emit_reading() 注入标准管线。

使用方式:
    proxy = ExternalDeviceProxy(
        device_type=DeviceType.ECG_MONITOR,
        device_name="迈瑞 R12 - ICU",
        patient_id="P001",
        connection_type="rest",
        remote_address="192.168.1.100",
    )
    device_manager.register_device(proxy)
    # 外部设备注册后，通过 REST/Socket.IO 推送数据:
    proxy.push_reading({"heart_rate": 78, "spo2": 97, ...})
"""

from __future__ import annotations

import logging
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, Optional

try:
    from utils.device_interface import BaseDevice, DeviceStatus, DeviceType
except ImportError:
    BaseDevice = object  # type: ignore
    DeviceStatus = None  # type: ignore
    DeviceType = None    # type: ignore

logger = logging.getLogger("Hospital-MultiAgent-System")


class ExternalDeviceProxy(BaseDevice):
    """代理外部真实医疗设备，使其在系统中表现一致。

    适用于:
        - 通过 REST API POST /api/devices/{id}/data 推送数据的设备
        - 通过 Socket.IO device_data_push 事件推送数据的设备
        - 任何遵循标准读数字典格式的外部数据源

    与模拟器的区别:
        - 不主动生成数据 (无数据生成线程)
        - connect/disconnect/start/stop 仅做状态标记
        - 通过 push_reading() 接收外部数据
        - 依赖心跳机制维持在线状态
    """

    def __init__(
        self,
        device_type: DeviceType,
        device_name: str,
        patient_id: str = "",
        manufacturer: str = "外部设备",
        model: str = "未知型号",
        connection_type: str = "rest",
        remote_address: str = "",
    ) -> None:
        super().__init__(
            device_type=device_type,
            device_name=device_name,
            patient_id=patient_id,
            manufacturer=manufacturer,
            model=model,
        )
        self.connection_type = connection_type  # "rest" | "socketio"
        self.remote_address = remote_address
        self._last_reading: Optional[Dict[str, Any]] = None
        self._last_seen: Optional[datetime] = None
        self._config: Dict[str, Any] = {}

        logger.info(
            "外部设备代理已创建 %s (类型=%s, 连接=%s, 来源=%s)",
            self.device_id,
            device_type.value if device_type else "?",
            connection_type,
            remote_address or "未知",
        )

    # ------------------------------------------------------------------ #
    # BaseDevice 抽象方法实现
    # ------------------------------------------------------------------ #

    def connect(self) -> bool:
        """标记设备为在线（外部设备自行管理物理连接）。"""
        if self.status == DeviceStatus.ONLINE:
            return True
        self._set_status(DeviceStatus.CONNECTING)
        self._set_status(DeviceStatus.ONLINE)
        self._last_seen = datetime.now(timezone.utc)
        logger.info("外部设备 %s 标记为在线", self.device_id)
        return True

    def disconnect(self) -> bool:
        """标记设备为断开。"""
        if self._running():
            self.stop_streaming()
        self._set_status(DeviceStatus.DISCONNECTED)
        self._last_seen = None
        logger.info("外部设备 %s 已断开", self.device_id)
        return True

    def start_streaming(self, **kwargs: Any) -> bool:
        """标记设备开始数据流传输。"""
        if kwargs.get("patient_id"):
            self.patient_id = kwargs["patient_id"]
        self._set_status(DeviceStatus.STREAMING)
        self._last_seen = datetime.now(timezone.utc)
        logger.info("外部设备 %s 开始数据流 (患者=%s)", self.device_id, self.patient_id)
        return True

    def stop_streaming(self) -> bool:
        """标记设备停止数据流传输。"""
        self._set_status(DeviceStatus.ONLINE)
        logger.info("外部设备 %s 停止数据流", self.device_id)
        return True

    def get_reading(self) -> Optional[Dict[str, Any]]:
        """返回最近一次 push_reading() 收到的读数。"""
        if self._last_reading:
            return deepcopy(self._last_reading)
        return None

    def get_status(self) -> Dict[str, Any]:
        """返回设备的详细状态信息，包含外部设备特有字段。"""
        return {
            **self.to_dict(),
            "connection_type": self.connection_type,
            "remote_address": self.remote_address,
            "is_external": True,
            "last_seen": self._last_seen.isoformat() if self._last_seen else None,
            "last_seen_seconds_ago": self._seconds_since_last_seen(),
            "has_reading": self._last_reading is not None,
            "config": self._config,
        }

    def configure(self, config: Dict[str, Any]) -> bool:
        """存储设备配置参数（采样率、导联数等元信息）。"""
        try:
            self._config.update(config)
            logger.info("外部设备 %s 配置已更新: %s", self.device_id, config)
            return True
        except Exception as e:
            logger.error("外部设备 %s 配置失败: %s", self.device_id, e)
            return False

    # ------------------------------------------------------------------ #
    # 序列化
    # ------------------------------------------------------------------ #

    def to_dict(self) -> Dict[str, Any]:
        """覆盖 BaseDevice.to_dict()，添加外部设备特有字段。"""
        base = super().to_dict()
        base["is_external"] = True
        base["connection_type"] = self.connection_type
        base["remote_address"] = self.remote_address
        if self._last_seen:
            base["last_seen"] = self._last_seen.isoformat()
            base["last_seen_seconds_ago"] = self._seconds_since_last_seen()
        return base

    # ------------------------------------------------------------------ #
    # 外部设备特有的核心方法
    # ------------------------------------------------------------------ #

    def push_reading(self, reading: Dict[str, Any]) -> None:
        """推送一条读数到标准管线。

        外部设备通过 REST API 或 Socket.IO 发送的读数，
        经此方法注入到 _emit_reading() → DeviceManager → BodyTracker 管线。

        Args:
            reading: 标准体征读数字典，支持的 key:
                heart_rate, spo2, bp_systolic, bp_diastolic, temperature,
                ecg_waveform, ecg_abnormal, st_elevation_mv, qtc_ms,
                rhythm, timestamp_utc, 等
        """
        # 确保 patient_id 正确
        if self.patient_id and not reading.get("patient_id"):
            reading["patient_id"] = self.patient_id

        # 保存最近读数
        self._last_reading = reading

        # 注入标准管线: _emit_reading → DeviceManager._on_device_reading
        # → BodyTracker.ingest_reading → 阈值检查 + 持久化 + Socket.IO 推送
        self._emit_reading(reading)

        # 自动标记为在线（如果离线后再收到数据）
        if self.status in (DeviceStatus.OFFLINE, DeviceStatus.DISCONNECTED):
            self._set_status(DeviceStatus.ONLINE)

        self._last_seen = datetime.now(timezone.utc)

    def heartbeat(self) -> None:
        """更新心跳时间戳。由 REST heartbeat 端点或 Socket.IO 事件调用。"""
        self._last_seen = datetime.now(timezone.utc)
        # 自动恢复在线状态
        if self.status in (DeviceStatus.OFFLINE, DeviceStatus.ERROR):
            self._set_status(DeviceStatus.ONLINE)
            logger.info("外部设备 %s 通过心跳恢复在线", self.device_id)

    def mark_offline(self) -> None:
        """心跳超时时由 DeviceManager 调用，将设备标记为离线。"""
        if self.status != DeviceStatus.OFFLINE:
            logger.warning(
                "外部设备 %s 心跳超时 (最后心跳: %s 秒前)，标记为离线",
                self.device_id,
                self._seconds_since_last_seen(),
            )
            self._set_status(DeviceStatus.OFFLINE)

    # ------------------------------------------------------------------ #
    # 辅助
    # ------------------------------------------------------------------ #

    def _running(self) -> bool:
        """检查是否处于流式传输状态。"""
        return self.status == DeviceStatus.STREAMING

    def _seconds_since_last_seen(self) -> Optional[float]:
        """计算距上一次心跳/数据推送的秒数。"""
        if self._last_seen is None:
            return None
        delta = datetime.now(timezone.utc) - self._last_seen
        return round(delta.total_seconds(), 1)

    def __repr__(self) -> str:
        return (
            f"<ExternalDeviceProxy id={self.device_id} "
            f"type={self.device_type.value if self.device_type else '?'} "
            f"conn={self.connection_type} patient={self.patient_id or '-'}>"
        )
