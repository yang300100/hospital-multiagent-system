#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
设备抽象层 — 定义医疗设备的基础接口和类型枚举

提供统一的设备抽象，支持可穿戴设备、心电监护仪、血压计、
脉搏血氧仪、体温计等多种医疗设备类型。所有设备实现必须继承
BaseDevice 并实现全部抽象方法。
"""

from __future__ import annotations

import logging
import threading
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("Hospital-MultiAgent-System")


class DeviceType(Enum):
    """支持的医疗设备类型枚举。"""
    WEARABLE = "wearable"               # 可穿戴手环/手表
    ECG_MONITOR = "ecg_monitor"         # 心电监护仪
    BP_MONITOR = "bp_monitor"           # 血压监护仪
    PULSE_OXIMETER = "pulse_oximeter"   # 脉搏血氧仪
    THERMOMETER = "thermometer"         # 体温计

    @classmethod
    def get_label(cls, device_type: "DeviceType") -> str:
        """获取设备类型的中文标签。"""
        labels = {
            cls.WEARABLE: "可穿戴设备",
            cls.ECG_MONITOR: "心电监护仪",
            cls.BP_MONITOR: "血压监护仪",
            cls.PULSE_OXIMETER: "脉搏血氧仪",
            cls.THERMOMETER: "体温计",
        }
        return labels.get(device_type, "未知设备")


class DeviceStatus(Enum):
    """设备运行状态枚举。"""
    OFFLINE = "offline"
    ONLINE = "online"
    CONNECTING = "connecting"
    STREAMING = "streaming"
    ERROR = "error"
    CALIBRATING = "calibrating"
    DISCONNECTED = "disconnected"


class BaseDevice(ABC):
    """医疗设备抽象基类，定义所有设备必须实现的接口。

    子类必须实现:
        connect()          - 建立设备连接
        disconnect()       - 断开设备连接
        start_streaming()  - 启动数据流传输
        stop_streaming()   - 停止数据流传输
        get_reading()      - 获取一次即时读数
        get_status()       - 返回设备的详细状态信息
        configure()        - 配置设备参数

    设计理念:
        - 每个设备实例绑定一个 patient_id
        - 设备通过 on_reading 回调将数据推送到外部管线
        - 设备状态变更通过 on_status_change 回调通知
        - 所有状态变更通过 _set_status() 统一管理，确保线程安全
    """

    def __init__(
        self,
        device_type: DeviceType,
        device_name: str,
        patient_id: str = "",
        manufacturer: str = "未知厂商",
        model: str = "未知型号",
    ) -> None:
        self.device_id = str(uuid.uuid4())[:8]  # 短ID方便前端展示
        self.device_type = device_type
        self.device_name = device_name
        self.patient_id = patient_id
        self.manufacturer = manufacturer
        self.model = model
        self._status = DeviceStatus.OFFLINE
        self._lock = threading.RLock()
        self._created_at = datetime.now(timezone.utc).isoformat()

        # 回调函数 — 由 DeviceManager 注入
        self.on_reading: Optional[Callable[..., None]] = None
        """(device_id, patient_id, reading) -> None"""
        self.on_status_change: Optional[Callable[..., None]] = None
        """(device_id, old_status, new_status) -> None"""

        logger.info(
            "初始化设备 %s (%s): %s (PID: %s)",
            device_type.value, self.device_id, device_name, patient_id or "(未绑定)",
        )

    # ------------------------------------------------------------------ #
    # 状态管理
    # ------------------------------------------------------------------ #

    @property
    def status(self) -> DeviceStatus:
        """获取当前设备状态（线程安全）。"""
        with self._lock:
            return self._status

    def _set_status(self, new_status: DeviceStatus) -> None:
        """设置设备状态并触发回调（线程安全）。"""
        with self._lock:
            old = self._status
            self._status = new_status

        logger.info(
            "设备 %s 状态变更: %s -> %s",
            self.device_id, old.value, new_status.value,
        )
        if self.on_status_change:
            try:
                self.on_status_change(self.device_id, old.value, new_status.value)
            except Exception as e:
                logger.error("设备状态回调失败: %s", e)

    # ------------------------------------------------------------------ #
    # 抽象方法 — 子类必须实现
    # ------------------------------------------------------------------ #

    @abstractmethod
    def connect(self) -> bool:
        """建立与设备的连接（或初始化仿真）。返回 True 表示成功。"""
        ...

    @abstractmethod
    def disconnect(self) -> bool:
        """断开与设备的连接（或停止仿真）。返回 True 表示成功。"""
        ...

    @abstractmethod
    def start_streaming(self, **kwargs: Any) -> bool:
        """启动数据流传输。返回 True 表示成功。

        kwargs 可包含设备特定的流参数，如 patient_id、condition 等。
        """
        ...

    @abstractmethod
    def stop_streaming(self) -> bool:
        """停止数据流传输。返回 True 表示成功。"""
        ...

    @abstractmethod
    def get_reading(self) -> Optional[Dict[str, Any]]:
        """获取一次即时读数。返回标准化读数字典或 None（如果没有可用数据）。"""
        ...

    @abstractmethod
    def get_status(self) -> Dict[str, Any]:
        """返回设备的详细状态信息字典（包含 to_dict() 内容及设备特定字段）。"""
        ...

    @abstractmethod
    def configure(self, config: Dict[str, Any]) -> bool:
        """配置设备参数。config 格式由子类定义。返回 True 表示成功。"""
        ...

    # ------------------------------------------------------------------ #
    # 通用方法
    # ------------------------------------------------------------------ #

    def to_dict(self) -> Dict[str, Any]:
        """将设备基本信息序列化为字典（用于 API 响应）。"""
        return {
            "device_id": self.device_id,
            "device_type": self.device_type.value,
            "device_type_label": DeviceType.get_label(self.device_type),
            "device_name": self.device_name,
            "patient_id": self.patient_id,
            "manufacturer": self.manufacturer,
            "model": self.model,
            "status": self._status.value,
            "created_at": self._created_at,
        }

    def _emit_reading(self, reading: Dict[str, Any]) -> None:
        """通过注册的 on_reading 回调将读数推送到 DeviceManager。

        自动补充 device_id、device_type 和时间戳。
        """
        reading.setdefault("device_id", self.device_id)
        reading.setdefault("device_type", self.device_type.value)
        reading.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
        if self.on_reading:
            try:
                self.on_reading(self.device_id, self.patient_id, reading)
            except Exception as e:
                logger.error("设备 %s 读数回调失败: %s", self.device_id, e)

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} id={self.device_id} "
            f"type={self.device_type.value} patient={self.patient_id or '-'}>"
        )
