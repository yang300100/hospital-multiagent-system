#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
心电监护仪设备模拟器 — 模拟多导联 ECG 监护仪，提供专业心电数据流

提供 12 导联 ECG 波形模拟、ST 段分析、QTc 间期计算和心律分类，
生成符合标准化读数字典格式的数据，通过 BaseDevice 回调注入管线。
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
    from utils.device_interface import BaseDevice, DeviceStatus, DeviceType
except ImportError:
    BaseDevice = object  # type: ignore
    DeviceStatus = None   # type: ignore
    DeviceType = None     # type: ignore

logger = logging.getLogger("Hospital-MultiAgent-System")

# ECG 波形模板 — 各导联的相对幅度因子（基于标准 12 导联 ECG 特征）
LEAD_SCALE_FACTORS: Dict[str, float] = {
    "I": 1.0, "II": 1.2, "III": 0.5,
    "aVR": -0.8, "aVL": -0.3, "aVF": 0.9,
    "V1": 0.4, "V2": 0.8, "V3": 1.2,
    "V4": 1.5, "V5": 1.2, "V6": 0.6,
}

# 心律类型中文标签
RHYTHM_LABELS: Dict[str, str] = {
    "sinus": "窦性心律",
    "afib": "房颤",
    "pvc": "室性早搏",
    "svt": "室上性心动过速",
    "vtach": "室性心动过速",
    "brady": "窦性心动过缓",
    "tachy": "窦性心动过速",
}


class ECGMonitorDevice(BaseDevice):
    """模拟 12 导联心电监护仪。

    生成包含以下内容的标准化 ECG 读数:
        - 多导联波形 (I/II/III/aVR/aVL/aVF/V1-V6)
        - 心率与心律分类
        - ST 段抬高分析
        - QTc 间期
        - 异常标志位

    可在多种模拟心律下运行，通过 configure() 动态切换。
    """

    def __init__(
        self,
        patient_id: str = "",
        device_name: str = "ECG-1200 监护仪",
        sampling_rate: float = 500.0,
        lead_count: int = 12,
        manufacturer: str = "迈瑞医疗",
        model: str = "BeneHeart R12",
    ) -> None:
        super().__init__(
            device_type=DeviceType.ECG_MONITOR if DeviceType else None,
            device_name=device_name,
            patient_id=patient_id,
            manufacturer=manufacturer,
            model=model,
        )
        self.sampling_rate = sampling_rate       # Hz（内部模拟精度）
        self.lead_count = min(lead_count, 12)     # 最多12导联
        self._streaming_thread: Optional[threading.Thread] = None
        self._running = False
        self._tick = 0
        # 前端渲染间隔：每 1 秒推送一次，避免 Chart.js 被高频数据冲垮
        self._push_interval = 1.0
        self._stream_interval = 1.0 / max(sampling_rate, 0.1)

        # 模拟基础参数（可通过 configure() 调整）
        self._hr_base = 75.0        # bpm
        self._hr_variability = 5.0  # bpm
        self._st_elevation = 0.0    # mV
        self._qtc_ms = 400.0        # ms
        self._arrhythmia_prob = 0.0   # 默认正常心律，无心律失常
        self._rhythm_mode = "sinus"   # 基础心律模式

        # 从配置加载阈值
        try:
            from config.settings import SETTINGS
            self._hr_high = SETTINGS.ecg_monitor_hr_high
            self._hr_low = SETTINGS.ecg_monitor_hr_low
            self._st_threshold = SETTINGS.ecg_monitor_st_elevation_mv
            self._qtc_max = SETTINGS.ecg_monitor_qtc_max_ms
        except (ImportError, AttributeError):
            self._hr_high = 120
            self._hr_low = 50
            self._st_threshold = 0.2
            self._qtc_max = 450

        logger.info(
            "ECG监护仪 %s 初始化完成 (导联=%d, 采样率=%.0f Hz, 厂商=%s)",
            self.device_id, lead_count, sampling_rate, manufacturer,
        )

    # ------------------------------------------------------------------ #
    # 抽象方法实现
    # ------------------------------------------------------------------ #

    def connect(self) -> bool:
        """模拟 ECG 监护仪连接流程。"""
        try:
            self._set_status(DeviceStatus.CONNECTING)
            time.sleep(0.1)  # 模拟连接握手
            self._set_status(DeviceStatus.ONLINE)
            logger.info("ECG监护仪 %s 已连接", self.device_id)
            return True
        except Exception as e:
            self._set_status(DeviceStatus.ERROR)
            logger.error("ECG监护仪 %s 连接失败: %s", self.device_id, e)
            return False

    def disconnect(self) -> bool:
        """断开 ECG 监护仪连接。"""
        if self._running:
            self.stop_streaming()
        self._set_status(DeviceStatus.DISCONNECTED)
        logger.info("ECG监护仪 %s 已断开", self.device_id)
        return True

    def start_streaming(self, **kwargs: Any) -> bool:
        """启动 ECG 数据流。

        kwargs 可包含: patient_id (覆盖绑定患者), condition (设置心律模式)
        """
        if "patient_id" in kwargs and kwargs["patient_id"]:
            self.patient_id = kwargs["patient_id"]
        if "condition" in kwargs and kwargs["condition"]:
            self.set_rhythm_mode(kwargs["condition"])

        if self._running:
            return True

        self._running = True
        self._set_status(DeviceStatus.STREAMING)
        self._streaming_thread = threading.Thread(
            target=self._streaming_loop,
            daemon=True,
            name=f"ECGMonitor-{self.device_id}",
        )
        self._streaming_thread.start()
        logger.info("ECG监护仪 %s 开始数据流 (患者=%s)", self.device_id, self.patient_id)
        return True

    def stop_streaming(self) -> bool:
        """停止 ECG 数据流。"""
        self._running = False
        if self._streaming_thread and self._streaming_thread.is_alive():
            self._streaming_thread.join(timeout=2.0)
        self._set_status(DeviceStatus.ONLINE)
        logger.info("ECG监护仪 %s 停止数据流", self.device_id)
        return True

    def get_reading(self) -> Optional[Dict[str, Any]]:
        """获取一次即时 ECG 读数快照。"""
        return self._generate_ecg_snapshot(self._tick)

    def get_status(self) -> Dict[str, Any]:
        """返回 ECG 监护仪的详细状态信息。"""
        return {
            **self.to_dict(),
            "sampling_rate": self.sampling_rate,
            "lead_count": self.lead_count,
            "hr_base": self._hr_base,
            "rhythm_mode": self._rhythm_mode,
            "rhythm_mode_label": RHYTHM_LABELS.get(self._rhythm_mode, self._rhythm_mode),
            "st_elevation_mv": self._st_elevation,
            "qtc_ms": self._qtc_ms,
            "is_streaming": self._running,
            "current_tick": self._tick,
        }

    def configure(self, config: Dict[str, Any]) -> bool:
        """配置 ECG 监护仪参数。

        可配置项:
            hr_base (float)          — 基础心率 bpm
            st_elevation (float)      — ST段抬高幅度 mV
            qtc_ms (float)            — QTc间期 ms
            arrhythmia_prob (float)   — 心律失常概率 [0, 1]
            rhythm_mode (str)         — 心律模式
        """
        try:
            if "hr_base" in config:
                self._hr_base = float(config["hr_base"])
            if "hr_variability" in config:
                self._hr_variability = float(config["hr_variability"])
            if "st_elevation" in config:
                self._st_elevation = float(config["st_elevation"])
            if "qtc_ms" in config:
                self._qtc_ms = float(config["qtc_ms"])
            if "arrhythmia_prob" in config:
                self._arrhythmia_prob = float(config["arrhythmia_prob"])
            if "rhythm_mode" in config:
                self.set_rhythm_mode(str(config["rhythm_mode"]))
            logger.info("ECG监护仪 %s 配置已更新: %s", self.device_id, config)
            return True
        except (ValueError, TypeError) as e:
            logger.error("ECG监护仪 %s 配置失败: %s", self.device_id, e)
            return False

    # ------------------------------------------------------------------ #
    # 心律模式切换
    # ------------------------------------------------------------------ #

    def set_rhythm_mode(self, mode: str) -> None:
        """设置模拟心律模式并自动调整所有相关参数。

        每次切换时先重置为正常默认值，再应用目标模式参数，
        避免模式切换时参数残留（例如从 vtach 切到 brady 时 ST 抬高未清除）。
        """
        mode = mode.lower()
        # 先统一重置为正常默认值
        self._hr_base = 75.0
        self._hr_variability = 5.0
        self._st_elevation = 0.0
        self._qtc_ms = 400.0
        self._arrhythmia_prob = 0.0

        if mode == "normal" or mode == "sinus":
            self._rhythm_mode = "sinus"
            # 全部使用默认正常值
        elif mode == "afib":
            self._rhythm_mode = "afib"
            self._hr_base = 100.0
            self._hr_variability = 20.0
            self._arrhythmia_prob = 0.60
        elif mode == "pvc":
            self._rhythm_mode = "pvc"
            self._hr_base = 72.0
            self._arrhythmia_prob = 0.30
        elif mode == "svt":
            self._rhythm_mode = "svt"
            self._hr_base = 160.0
            self._hr_variability = 8.0
            self._arrhythmia_prob = 0.80
        elif mode == "vtach":
            self._rhythm_mode = "vtach"
            self._hr_base = 180.0
            self._hr_variability = 10.0
            self._arrhythmia_prob = 0.90
            self._st_elevation = 0.3
        elif mode == "brady":
            self._rhythm_mode = "brady"
            self._hr_base = 42.0
            self._hr_variability = 3.0
            self._arrhythmia_prob = 0.10
        elif mode == "tachy":
            self._rhythm_mode = "tachy"
            self._hr_base = 130.0
            self._hr_variability = 8.0
            self._arrhythmia_prob = 0.15
        elif mode == "st_elevation":
            self._rhythm_mode = "sinus"
            self._st_elevation = 0.35
            self._arrhythmia_prob = 0.10
        elif mode == "long_qt":
            self._rhythm_mode = "sinus"
            self._qtc_ms = 520.0
            self._arrhythmia_prob = 0.20
        else:
            logger.warning("未知心律模式: %s，保持为 %s", mode, self._rhythm_mode)
            return

        logger.info(
            "ECG监护仪 %s 心律模式切换: %s (HR=%.0f, ST=%.2f mV, QTc=%.0f ms, ArrhythmiaProb=%.2f)",
            self.device_id, mode, self._hr_base, self._st_elevation, self._qtc_ms, self._arrhythmia_prob,
        )

    def get_available_rhythm_modes(self) -> List[Dict[str, Any]]:
        """返回所有可用的心律模式列表。"""
        return [
            {"id": "sinus", "label": "窦性心律 (正常)", "hr_base": 75, "description": "正常窦性心律"},
            {"id": "afib", "label": "房颤 (AFib)", "hr_base": 100, "description": "心房颤动，心率不规则"},
            {"id": "pvc", "label": "室性早搏 (PVC)", "hr_base": 72, "description": "偶发室性早搏"},
            {"id": "svt", "label": "室上速 (SVT)", "hr_base": 160, "description": "室上性心动过速"},
            {"id": "vtach", "label": "室速 (VTach)", "hr_base": 180, "description": "室性心动过速，危急"},
            {"id": "brady", "label": "心动过缓", "hr_base": 42, "description": "窦性心动过缓"},
            {"id": "tachy", "label": "心动过速", "hr_base": 130, "description": "窦性心动过速"},
            {"id": "st_elevation", "label": "ST段抬高", "hr_base": 75, "description": "模拟心肌缺血/梗死 ECG 表现"},
            {"id": "long_qt", "label": "长QT综合征", "hr_base": 70, "description": "QTc间期延长，尖端扭转型室速风险"},
        ]

    # ------------------------------------------------------------------ #
    # 数据生成
    # ------------------------------------------------------------------ #

    def _streaming_loop(self) -> None:
        """后台数据生成主循环。每 1 秒推送一次心电图快照（避免高频数据冲垮前端 Chart.js）。"""
        while self._running:
            try:
                snapshot = self._generate_ecg_snapshot(self._tick)
                self._emit_reading(snapshot)
                self._tick += 1
                # 使用 1 秒间隔推送，保证前端渲染流畅
                time.sleep(1.0)
            except Exception as e:
                logger.error("ECG监护仪 %s 数据流错误: %s", self.device_id, e)
                time.sleep(0.5)

    def _generate_ecg_snapshot(self, tick: int) -> Dict[str, Any]:
        """生成一条完整的 ECG 读数快照。"""
        # 心率计算（叠加正弦波动和随机噪声）
        hr = self._hr_base + self._hr_variability * math.sin(tick * 0.02)
        hr += random.gauss(0, 3)
        hr = round(max(30, min(220, hr)), 1)

        # ST 段分析
        st_elevation_actual = self._st_elevation + random.gauss(0, 0.02)
        st_elevation_actual = round(st_elevation_actual, 3)
        st_alert = abs(st_elevation_actual) > self._st_threshold

        # QTc 间期
        qtc = self._qtc_ms + random.gauss(0, 10)
        qtc = round(qtc, 0)
        qtc_alert = qtc > self._qtc_max

        # 心律判断
        is_arrhythmic = random.random() < self._arrhythmia_prob
        rhythm_label = self._rhythm_mode
        if is_arrhythmic and self._rhythm_mode == "sinus":
            # 正常窦性下偶发心律失常
            rhythm_label = random.choices(
                ["afib", "pvc", "svt"],
                weights=[0.3, 0.5, 0.2],
                k=1,
            )[0]

        # 多导联波形（每次推送都生成，推送频率已是 1Hz）
        waveform: Dict[str, List[float]] = {}
        lead_ii_waveform: List[float] = []
        actual_leads = list(LEAD_SCALE_FACTORS.items())[:self.lead_count]
        for lead_name, scale in actual_leads:
            lead_data = self._generate_lead_waveform(hr, scale)
            waveform[lead_name] = lead_data
            if lead_name == "II":
                lead_ii_waveform = lead_data

        # 心率是否越界
        hr_alert = hr < self._hr_low or hr > self._hr_high

        return {
            "device_id": self.device_id,
            "device_type": self.device_type.value if self.device_type else "ecg_monitor",
            "patient_id": self.patient_id,
            "heart_rate": hr,
            "hr_alert": hr_alert,
            "rhythm": rhythm_label,
            "rhythm_label": RHYTHM_LABELS.get(rhythm_label, rhythm_label),
            "st_elevation_mv": st_elevation_actual,
            "st_elevation_alert": st_alert,
            "qtc_ms": qtc,
            "qtc_alert": qtc_alert,
            "ecg_waveform": waveform,
            "lead_ii_waveform": lead_ii_waveform,  # 扁平数组，前端可直接渲染
            "ecg_abnormal": is_arrhythmic or st_alert or qtc_alert or hr_alert,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    def _generate_lead_waveform(hr: float, scale: float) -> List[float]:
        """生成逼真的单导联 ECG 波形（168 个采样点）。"""
        n_points = 168
        rr_interval_ms = 60000.0 / max(hr, 1.0)  # 完整心跳周期(ms)
        window_ms = min(rr_interval_ms * 1.3, 1200.0)
        waveform: List[float] = []

        for i in range(n_points):
            t_ms = (i / n_points) * window_ms
            t_norm = (t_ms % rr_interval_ms) / rr_interval_ms  # [0, 1)
            val = 0.0

            # P 波 (心房除极): 0-12%
            if 0.0 <= t_norm < 0.12:
                p_phase = t_norm / 0.12
                val += 0.20 * math.sin(math.pi * p_phase)
            # PR 段: 12-18%
            elif 0.12 <= t_norm < 0.18:
                pr_phase = (t_norm - 0.12) / 0.06
                val += -0.05 * math.sin(math.pi * pr_phase * 0.5)
            # Q 波: 18-20.5%
            elif 0.18 <= t_norm < 0.205:
                q_phase = (t_norm - 0.18) / 0.025
                val += -0.15 * math.sin(math.pi * q_phase)
            # R 波 (主峰): 20.5-24%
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
                val += 0.02 * math.sin(math.pi * st_phase * 0.3)
            # T 波: 40-60%
            elif 0.40 <= t_norm < 0.60:
                t_phase = (t_norm - 0.40) / 0.20
                val += 0.30 * math.sin(math.pi * t_phase)

            # 应用导联缩放 + 噪声
            val *= scale
            baseline_wander = 0.015 * math.sin(2.0 * math.pi * i / n_points)
            val += baseline_wander + random.gauss(0, 0.012)

            waveform.append(round(val, 4))
        return waveform
