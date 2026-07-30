#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
身体跟踪器 — 管理可穿戴设备时序数据、阈值检测与告警
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    from utils.memory_system import MemorySystem
except ImportError:
    MemorySystem = None  # type: ignore

logger = logging.getLogger("Hospital-MultiAgent-System")

# 告警类型常量
ALERT_TYPES = [
    "ARRHYTHMIA",
    "BP_SPIKE",
    "BP_DROP",
    "SPO2_DROP",
    "FEVER",
    "BRADYCARDIA",
    "TACHYCARDIA",
    "ABNORMAL_ECG",
]

SEVERITY_LEVELS = {"critical": 3, "warning": 2, "info": 1}


class BodyTracker:
    """管理生命体征时序数据存储、阈值检测和实时告警。"""

    def __init__(
        self,
        memory_system: MemorySystem,
        sampling_rate: float = 1.0,
        data_retention_hours: int = 72,
    ) -> None:
        self.memory_system = memory_system
        self.sampling_rate = sampling_rate
        self.data_retention_hours = data_retention_hours

        # 告警冷却计时器 — 防止同一类型告警频繁触发
        self._alert_cooldowns: Dict[str, Dict[str, datetime]] = {}

        # Socket.IO 发射器回调 — 由 web_app 注册
        self._socketio_emit: Optional[Callable[..., None]] = None

        # 阈值配置
        from config.settings import SETTINGS

        self.thresholds = {
            "heart_rate": {"low": SETTINGS.monitor_hr_low, "high": SETTINGS.monitor_hr_high},
            "spo2": {"low": SETTINGS.monitor_spo2_low},
            "bp_systolic": {
                "low": SETTINGS.monitor_bp_systolic_low,
                "high": SETTINGS.monitor_bp_systolic_high,
            },
            "bp_diastolic": {"low": 60, "high": 100},
            "temperature": {"high": SETTINGS.monitor_temp_high, "low": 35.0},
        }
        self.alert_cooldown_seconds = SETTINGS.monitor_alert_cooldown

        # 磁盘持久化目录
        self._vital_data_dir = Path(SETTINGS.monitor_vital_data_dir)
        os.makedirs(self._vital_data_dir, exist_ok=True)

        logger.info(
            "BodyTracker 初始化完成 (采样率=%.1f Hz, 保留=%d h, 冷却=%d s)",
            sampling_rate,
            data_retention_hours,
            self.alert_cooldown_seconds,
        )

    # ------------------------------------------------------------------ #
    # Socket.IO 集成
    # ------------------------------------------------------------------ #

    def set_socketio_emitter(self, callback: Callable[..., None]) -> None:
        """注册 Socket.IO emit 回调，用于实时推送数据到前端。"""
        self._socketio_emit = callback
        logger.info("BodyTracker Socket.IO 发射器已注册")

    def _emit(self, event: str, data: Dict[str, Any], room: Optional[str] = None) -> None:
        """通过注册的回调安全发送 Socket.IO 事件。"""
        if self._socketio_emit:
            try:
                if room:
                    self._socketio_emit(event, data, room=room)
                else:
                    self._socketio_emit(event, data)
            except Exception as e:
                logger.warning("Socket.IO 发射失败 (%s): %s", event, e)

    # ------------------------------------------------------------------ #
    # 数据摄入
    # ------------------------------------------------------------------ #

    def ingest_reading(self, patient_id: str, reading: Dict[str, Any]) -> List[Dict[str, Any]]:
        """摄入一条生命体征读数，执行阈值检查，返回触发的告警列表。"""
        if not patient_id:
            return []

        # 确保时间戳
        reading.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())

        # 保存到 MemorySystem
        try:
            self.memory_system.save_vital_reading(patient_id, reading)
        except Exception as e:
            logger.error("保存体征读数失败 (Patient: %s): %s", patient_id, e)

        # 阈值检查
        alerts = self.check_thresholds(patient_id, reading)

        # 持久化到磁盘（批量追加）
        self._flush_to_disk(patient_id, reading)

        # 实时推送体征数据
        self._emit("vital_sign_update", reading, room=patient_id)

        return alerts

    # ------------------------------------------------------------------ #
    # 阈值检测
    # ------------------------------------------------------------------ #

    def check_thresholds(self, patient_id: str, reading: Dict[str, Any]) -> List[Dict[str, Any]]:
        """基于规则引擎检查体征是否越界，返回告警列表。"""
        alerts: List[Dict[str, Any]] = []
        now_utc = datetime.now(timezone.utc)

        hr = reading.get("heart_rate")
        spo2 = reading.get("spo2")
        bp_sys = reading.get("bp_systolic")
        bp_dia = reading.get("bp_diastolic")
        temp = reading.get("temperature")
        ecg_flag = reading.get("ecg_abnormal", False)

        t = self.thresholds

        # --- 心率 ---
        if hr is not None:
            if hr < t["heart_rate"]["low"]:
                alerts.append(self._build_alert(patient_id, "BRADYCARDIA", "critical",
                    f"心动过缓: 心率 {hr} bpm < {t['heart_rate']['low']} bpm", reading))
            elif hr > t["heart_rate"]["high"]:
                alerts.append(self._build_alert(patient_id, "TACHYCARDIA", "warning",
                    f"心动过速: 心率 {hr} bpm > {t['heart_rate']['high']} bpm", reading))

        # --- 血氧 ---
        if spo2 is not None and spo2 < t["spo2"]["low"]:
            sev = "critical" if spo2 < 88 else "warning"
            alerts.append(self._build_alert(patient_id, "SPO2_DROP", sev,
                f"血氧过低: SpO₂ {spo2}% < {t['spo2']['low']}%", reading))

        # --- 血压 ---
        if bp_sys is not None:
            if bp_sys > t["bp_systolic"]["high"]:
                alerts.append(self._build_alert(patient_id, "BP_SPIKE", "warning",
                    f"收缩压过高: {bp_sys} mmHg > {t['bp_systolic']['high']} mmHg", reading))
            elif bp_sys < t["bp_systolic"]["low"]:
                alerts.append(self._build_alert(patient_id, "BP_DROP", "warning",
                    f"收缩压过低: {bp_sys} mmHg < {t['bp_systolic']['low']} mmHg", reading))

        # --- 体温 ---
        if temp is not None:
            if temp > t["temperature"]["high"]:
                alerts.append(self._build_alert(patient_id, "FEVER", "warning",
                    f"发热: 体温 {temp}°C > {t['temperature']['high']}°C", reading))
            elif temp < t["temperature"]["low"]:
                alerts.append(self._build_alert(patient_id, "FEVER", "info",
                    f"体温过低: {temp}°C < {t['temperature']['low']}°C", reading))

        # --- 异常 ECG ---
        if ecg_flag:
            alerts.append(self._build_alert(patient_id, "ABNORMAL_ECG", "warning",
                "检测到心电图异常波形", reading))

        # 冷却过滤
        filtered_alerts: List[Dict[str, Any]] = []
        cooldowns = self._alert_cooldowns.setdefault(patient_id, {})
        for alert in alerts:
            alert_type = alert["alert_type"]
            last_time = cooldowns.get(alert_type)
            if last_time and (now_utc - last_time).total_seconds() < self.alert_cooldown_seconds:
                continue  # 冷却中，跳过
            cooldowns[alert_type] = now_utc
            filtered_alerts.append(alert)

        # 保存并推送告警
        for alert in filtered_alerts:
            self.add_alert(patient_id, alert)

        return filtered_alerts

    def _build_alert(
        self,
        patient_id: str,
        alert_type: str,
        severity: str,
        message: str,
        vital_snapshot: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "alert_id": str(uuid.uuid4()),
            "patient_id": patient_id,
            "alert_type": alert_type,
            "severity": severity,
            "message": message,
            "vital_snapshot": {
                k: v for k, v in vital_snapshot.items()
                if k in ("heart_rate", "spo2", "bp_systolic", "bp_diastolic", "temperature")
            },
            "acknowledged": False,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------ #
    # 告警管理
    # ------------------------------------------------------------------ #

    def add_alert(self, patient_id: str, alert: Dict[str, Any]) -> None:
        """保存告警并实时推送。"""
        try:
            self.memory_system.save_alert(patient_id, alert)
        except Exception as e:
            logger.error("保存告警失败: %s", e)
        self._emit("alert_triggered", alert, room=patient_id)

    def get_alerts(self, patient_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        return self.memory_system.get_alerts(patient_id, limit=limit)

    # ------------------------------------------------------------------ #
    # 数据查询
    # ------------------------------------------------------------------ #

    def get_vital_window(self, patient_id: str, seconds: int = 60) -> List[Dict[str, Any]]:
        """获取最近 N 秒的体征数据窗口。"""
        return self.memory_system.get_vital_readings(patient_id, since_seconds=seconds)

    def get_latest_reading(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """获取最近一次体征读数。"""
        readings = self.memory_system.get_vital_readings(patient_id)
        return readings[-1] if readings else None

    # ------------------------------------------------------------------ #
    # 磁盘持久化
    # ------------------------------------------------------------------ #

    def _get_daily_file(self, patient_id: str) -> Path:
        """获取患者当天的体征数据文件路径。"""
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return self._vital_data_dir / f"{patient_id}_{date_str}.json"

    def _flush_to_disk(self, patient_id: str, reading: Dict[str, Any]) -> None:
        """将单条读数追加到磁盘文件（简单追加，不保证原子性，MVP 可接受）。"""
        try:
            file_path = self._get_daily_file(patient_id)
            # 使用紧凑格式写入，每行一条 JSON 记录（JSONL）
            line = json.dumps(reading, ensure_ascii=False, default=str) + "\n"
            with open(file_path, "a", encoding="utf-8") as f:
                f.write(line)
        except OSError as e:
            logger.error("持久化体征数据到磁盘失败: %s", e)

    def load_history_from_disk(self, patient_id: str, date_str: Optional[str] = None) -> List[Dict[str, Any]]:
        """从磁盘加载患者指定日期的历史体征数据。"""
        if date_str is None:
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        file_path = self._vital_data_dir / f"{patient_id}_{date_str}.json"
        if not file_path.exists():
            return []
        readings: List[Dict[str, Any]] = []
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            readings.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
        except OSError as e:
            logger.error("读取体征历史文件失败: %s", e)
        return readings
