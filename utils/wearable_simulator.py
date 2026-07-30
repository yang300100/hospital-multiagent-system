#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
可穿戴设备模拟器 — 为 MVP 演示生成模拟的生命体征数据流

实现 BaseDevice 接口，可注册到 DeviceManager 进行统一管理。
同时保留独立使用的向后兼容性。
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    from utils.body_tracker import BodyTracker
except ImportError:
    BodyTracker = None  # type: ignore

try:
    from utils.device_interface import BaseDevice, DeviceStatus, DeviceType
except ImportError:
    BaseDevice = object   # type: ignore
    DeviceStatus = None   # type: ignore
    DeviceType = None     # type: ignore

logger = logging.getLogger("Hospital-MultiAgent-System")

# 模拟病情配置文件
CONDITION_PROFILES: Dict[str, Dict[str, Any]] = {
    "normal": {
        "label": "正常",
        "hr_base": 75, "hr_amplitude": 8,
        "spo2_base": 98, "spo2_amplitude": 1,
        "bp_sys_base": 120, "bp_dia_base": 80, "bp_amplitude": 8,
        "temp_base": 36.6, "temp_amplitude": 0.3,
        "ecg_abnormal_prob": 0.0,
    },
    "arrhythmia": {
        "label": "心律失常",
        "hr_base": 85, "hr_amplitude": 25,
        "spo2_base": 96, "spo2_amplitude": 3,
        "bp_sys_base": 130, "bp_dia_base": 85, "bp_amplitude": 15,
        "temp_base": 36.7, "temp_amplitude": 0.4,
        "ecg_abnormal_prob": 0.25,  # 25% 概率出现异常 ECG
    },
    "hypertension": {
        "label": "高血压",
        "hr_base": 80, "hr_amplitude": 10,
        "spo2_base": 97, "spo2_amplitude": 2,
        "bp_sys_base": 155, "bp_dia_base": 98, "bp_amplitude": 10,
        "temp_base": 36.7, "temp_amplitude": 0.3,
        "ecg_abnormal_prob": 0.05,
    },
    "hypoxia": {
        "label": "低氧血症",
        "hr_base": 95, "hr_amplitude": 12,
        "spo2_base": 89, "spo2_amplitude": 3,
        "bp_sys_base": 110, "bp_dia_base": 72, "bp_amplitude": 10,
        "temp_base": 37.0, "temp_amplitude": 0.5,
        "ecg_abnormal_prob": 0.10,
    },
    "bradycardia": {
        "label": "心动过缓",
        "hr_base": 48, "hr_amplitude": 5,
        "spo2_base": 96, "spo2_amplitude": 2,
        "bp_sys_base": 100, "bp_dia_base": 62, "bp_amplitude": 6,
        "temp_base": 36.3, "temp_amplitude": 0.3,
        "ecg_abnormal_prob": 0.05,
    },
}


class WearableSimulator(BaseDevice):
    """模拟可穿戴设备，在后台线程中生成生命体征数据。

    实现 BaseDevice 接口，支持:
        - 作为独立模拟器直接对接 BodyTracker（向后兼容）
        - 注册到 DeviceManager 进行统一管理
        - 多患者同时模拟
        - 5种预设病情 + 动态切换
    """

    def __init__(
        self,
        body_tracker: Optional[BodyTracker] = None,
        sampling_interval: float = 1.0,
        device_name: str = "仿真可穿戴设备",
        manufacturer: str = "华为",
        model: str = "Huawei Band 9 Pro",
    ) -> None:
        # 调用 BaseDevice 初始化
        super().__init__(
            device_type=DeviceType.WEARABLE if DeviceType else None,
            device_name=device_name,
            patient_id="",  # WearableSimulator 是多患者的，运行时动态绑定
            manufacturer=manufacturer,
            model=model,
        )
        self.body_tracker = body_tracker
        self.sampling_interval = sampling_interval

        self._active: Dict[str, Dict[str, Any]] = {}  # patient_id -> state
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._running = False

        # 设置为 ONLINE 状态（模拟器无需物理连接）
        self._set_status(DeviceStatus.ONLINE)

        logger.info("WearableSimulator 初始化完成 (间隔=%.1f s)", sampling_interval)

    # ================================================================== #
    # BaseDevice 抽象方法实现
    # ================================================================== #

    def connect(self) -> bool:
        """模拟可穿戴设备连接（模拟器始终可用）。"""
        if self.status not in (DeviceStatus.OFFLINE, DeviceStatus.DISCONNECTED):
            return True
        self._set_status(DeviceStatus.CONNECTING)
        time.sleep(0.05)
        self._set_status(DeviceStatus.ONLINE)
        return True

    def disconnect(self) -> bool:
        """断开设备连接（停止所有模拟）。"""
        self.stop_all()
        self._set_status(DeviceStatus.DISCONNECTED)
        return True

    def start_streaming(self, **kwargs: Any) -> bool:
        """启动数据流。kwargs 可包含 patient_id 和 condition。"""
        patient_id = kwargs.get("patient_id", "")
        condition = kwargs.get("condition", "normal")
        if patient_id:
            self.start_simulation(patient_id, condition=str(condition))
            return True
        # 如果没有指定 patient_id，为活跃患者全部启动
        with self._lock:
            active_pids = list(self._active.keys())
        for pid in active_pids:
            self.start_simulation(pid)
        return len(active_pids) > 0

    def stop_streaming(self) -> bool:
        """停止所有数据流。"""
        self.stop_all()
        return True

    def get_reading(self) -> Optional[Dict[str, Any]]:
        """获取一次即时读数（从第一个活跃患者生成）。"""
        with self._lock:
            active_items = list(self._active.items())
        if not active_items:
            return None
        _, state = active_items[0]
        reading = self._generate_reading(self._tick_counter(), state["profile"])
        reading["patient_id"] = active_items[0][0]
        return reading

    def get_status(self) -> Dict[str, Any]:
        """返回可穿戴模拟器的详细状态。"""
        active_patients = self.get_active_patients()
        return {
            **self.to_dict(),
            "sampling_interval": self.sampling_interval,
            "active_patients": active_patients,
            "active_count": len(active_patients),
            "is_thread_running": self._thread is not None and self._thread.is_alive(),
            "available_conditions": self.get_available_conditions(),
        }

    def configure(self, config: Dict[str, Any]) -> bool:
        """配置模拟器参数。支持: sampling_interval。"""
        try:
            if "sampling_interval" in config:
                self.sampling_interval = float(config["sampling_interval"])
            logger.info("WearableSimulator 配置已更新: %s", config)
            return True
        except (ValueError, TypeError) as e:
            logger.error("WearableSimulator 配置失败: %s", e)
            return False

    # ================================================================== #
    # 原有公共接口（向后兼容）
    # ================================================================== #

    def start_simulation(self, patient_id: str, condition: str = "normal") -> Dict[str, Any]:
        """开始为指定患者生成模拟数据。"""
        profile = CONDITION_PROFILES.get(condition, CONDITION_PROFILES["normal"])
        with self._lock:
            if patient_id in self._active:
                self._active[patient_id]["condition"] = condition
                self._active[patient_id]["profile"] = profile
                logger.info("更新患者 %s 模拟条件: %s", patient_id, profile["label"])
            else:
                self._active[patient_id] = {
                    "condition": condition,
                    "profile": profile,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                }
                # 更新 patient_id（如果尚未设置）
                if not self.patient_id:
                    self.patient_id = patient_id
                logger.info("开始模拟患者 %s: %s", patient_id, profile["label"])

        # 确保后台线程运行
        self._ensure_thread()
        return {"patient_id": patient_id, "condition": condition, "label": profile["label"]}

    def stop_simulation(self, patient_id: str) -> bool:
        """停止指定患者的模拟。"""
        with self._lock:
            if patient_id in self._active:
                del self._active[patient_id]
                logger.info("停止模拟患者 %s", patient_id)
                return True
        return False

    def set_condition(self, patient_id: str, condition: str) -> Optional[Dict[str, Any]]:
        """切换患者模拟病情。"""
        profile = CONDITION_PROFILES.get(condition)
        if profile is None:
            return None
        need_thread = False
        with self._lock:
            if patient_id in self._active:
                self._active[patient_id]["condition"] = condition
                self._active[patient_id]["profile"] = profile
            else:
                self._active[patient_id] = {
                    "condition": condition,
                    "profile": profile,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                }
                if not self.patient_id:
                    self.patient_id = patient_id
                need_thread = True
        if need_thread:
            self._ensure_thread()
        return {"patient_id": patient_id, "condition": condition, "label": profile["label"]}

    def get_active_patients(self) -> List[Dict[str, Any]]:
        """返回当前活跃的模拟患者列表。"""
        with self._lock:
            return [
                {
                    "patient_id": pid,
                    "condition": state["condition"],
                    "label": state["profile"]["label"],
                    "started_at": state.get("started_at"),
                }
                for pid, state in self._active.items()
            ]

    def get_available_conditions(self) -> List[Dict[str, str]]:
        """返回所有可用的模拟病情列表。"""
        return [{"id": k, "label": v["label"]} for k, v in CONDITION_PROFILES.items()]

    def stop_all(self) -> None:
        """停止所有模拟。"""
        with self._lock:
            self._active.clear()
        self._running = False
        if self.status == DeviceStatus.STREAMING:
            self._set_status(DeviceStatus.ONLINE)
        logger.info("所有模拟已停止")

    # ================================================================== #
    # 后台线程
    # ================================================================== #

    def _ensure_thread(self) -> None:
        """确保后台生成线程已启动。"""
        need_status_update = False
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._running = True
                self._thread = threading.Thread(
                    target=self._generation_loop, daemon=True, name="WearableSimulator",
                )
                self._thread.start()
                need_status_update = True

        if need_status_update:
            self._set_status(DeviceStatus.STREAMING)
            logger.info("可穿戴模拟器后台线程已启动")

    def _generation_loop(self) -> None:
        """后台主循环，以配置的频率为所有活跃患者生成数据。"""
        tick = 0
        while self._running:
            with self._lock:
                patients_snapshot = dict(self._active)

            if not patients_snapshot:
                time.sleep(0.5)
                # 如果没有活跃患者且线程还在运行，保持在 STREAMING（等待新患者）
                continue

            for patient_id, state in patients_snapshot.items():
                try:
                    profile = state["profile"]
                    reading = self._generate_reading(tick, profile)

                    # 通过回调注入管线（DeviceManager -> BodyTracker）
                    if self.on_reading:
                        # 临时设置 patient_id 以正确路由
                        self.patient_id = patient_id
                        self._emit_reading(reading)
                    elif self.body_tracker:
                        # 向后兼容：直接调用 BodyTracker
                        self.body_tracker.ingest_reading(patient_id, reading)
                except Exception as e:
                    logger.error("为患者 %s 生成体征数据失败: %s", patient_id, e)

            tick += 1
            time.sleep(self.sampling_interval)

    # ================================================================== #
    # 数据生成
    # ================================================================== #

    @staticmethod
    def _tick_counter() -> int:
        """返回一个简单的 tick 计数器（用于 get_reading 快照）。"""
        return int(time.time())

    def _generate_reading(self, tick: int, profile: Dict[str, Any]) -> Dict[str, Any]:
        """根据病情配置生成一条模拟体征读数。"""
        # 心率 — 正弦波动 + 随机噪声
        hr = profile["hr_base"] + profile["hr_amplitude"] * math.sin(tick * 0.3)
        hr += random.gauss(0, 2)
        hr = round(max(30, min(200, hr)), 1)

        # SpO₂
        spo2 = profile["spo2_base"] + random.gauss(0, profile["spo2_amplitude"])
        spo2 = round(max(70, min(100, spo2)), 1)

        # 血压
        bp_sys = profile["bp_sys_base"] + random.gauss(0, profile["bp_amplitude"])
        bp_dia = profile["bp_dia_base"] + random.gauss(0, profile["bp_amplitude"] * 0.7)
        bp_sys = round(max(60, min(220, bp_sys)))
        bp_dia = round(max(30, min(130, bp_dia)))

        # 体温 — 昼夜节律
        hour_of_day = (datetime.now(timezone.utc).hour + 8) % 24  # 假设 UTC+8 时区
        circadian = 0.3 * math.sin((hour_of_day - 6) * math.pi / 12)
        temp = profile["temp_base"] + circadian + random.gauss(0, profile["temp_amplitude"])
        temp = round(max(34.0, min(42.0, temp)), 1)

        # ECG 波形 — 简单 PQRST 近似
        ecg_waveform = self._generate_ecg_waveform(hr)
        ecg_abnormal = random.random() < profile["ecg_abnormal_prob"]

        return {
            "heart_rate": hr,
            "spo2": spo2,
            "bp_systolic": bp_sys,
            "bp_diastolic": bp_dia,
            "temperature": temp,
            "ecg_waveform": ecg_waveform if tick % 5 == 0 else [],  # 每5秒发一次波形减轻负载
            "ecg_abnormal": ecg_abnormal,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    def _generate_ecg_waveform(hr: float) -> List[float]:
        """生成逼真的单导联 ECG 波形（168 个采样点，约 0.8s 窗口）。"""
        n_points = 168
        rr_interval_ms = 60000.0 / max(hr, 1.0)  # 完整心跳周期(ms)
        # 将 168 点映射到一个约 800ms 的窗口
        window_ms = min(rr_interval_ms * 1.3, 1200.0)
        waveform: List[float] = []

        for i in range(n_points):
            t_ms = (i / n_points) * window_ms  # 当前时间点(ms)
            # 归一化到一次心跳周期内
            t_norm = (t_ms % rr_interval_ms) / rr_interval_ms  # [0, 1)
            val = 0.0

            # P 波 (心房除极): 占心跳周期 0-12%
            if 0.0 <= t_norm < 0.12:
                p_phase = t_norm / 0.12
                val += 0.20 * math.sin(math.pi * p_phase)
            # PR 段: 12-18%
            elif 0.12 <= t_norm < 0.18:
                pr_phase = (t_norm - 0.12) / 0.06
                val += -0.05 * math.sin(math.pi * pr_phase * 0.5)  # 轻微凹陷

            # Q 波: 18-20.5%
            elif 0.18 <= t_norm < 0.205:
                q_phase = (t_norm - 0.18) / 0.025
                val += -0.15 * math.sin(math.pi * q_phase)
            # R 波 (心室除极,主峰): 20.5-24%
            elif 0.205 <= t_norm < 0.24:
                r_phase = (t_norm - 0.205) / 0.035
                val += 1.05 * math.sin(math.pi * r_phase)
            # S 波: 24-27%
            elif 0.24 <= t_norm < 0.27:
                s_phase = (t_norm - 0.24) / 0.03
                val += -0.40 * math.sin(math.pi * s_phase)

            # ST 段: 27-40%
            elif 0.27 <= t_norm < 0.40:
                st_phase = (t_norm - 0.27) / 0.13
                # ST 段轻微上斜（正常变异）
                val += 0.02 * math.sin(math.pi * st_phase * 0.3)

            # T 波 (心室复极): 40-60%
            elif 0.40 <= t_norm < 0.60:
                t_phase = (t_norm - 0.40) / 0.20
                val += 0.30 * math.sin(math.pi * t_phase)

            # TP 段 (等电位线): 60-100%
            # 保持基线 0

            # 添加模拟噪声 (基线漂移 + 高频噪声)
            baseline_wander = 0.015 * math.sin(2.0 * math.pi * i / n_points)
            high_freq_noise = random.gauss(0, 0.012)
            val += baseline_wander + high_freq_noise

            waveform.append(round(val, 4))

        return waveform
