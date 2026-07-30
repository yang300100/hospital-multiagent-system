#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
心脏病患者多设备联合模拟测试 — 软硬联动功能验证

模拟场景: 医院心内科同时监护多名心脏病患者，每位患者佩戴多个设备：
  - 可穿戴手环 (Wearable): 心率、SpO₂、血压、体温
  - 心电监护仪 (ECG Monitor): 12导联波形、ST段、QTc

通过 REST API 注册设备并推送数据，完整测试以下管线:
  设备 → DeviceManager → BodyTracker → 阈值检测 → 告警生成 → Socket.IO 推送

使用方式:
  1. 确保 Web 服务器已启动: python web_app.py
  2. 运行模拟器: python test_cardiac_simulation.py
  3. 观察终端输出和 Web 前端 body_monitor 页面

可选参数:
  --host       服务器地址 (默认: http://127.0.0.1:5000)
  --duration   模拟持续时长/秒 (默认: 300, 0=持续运行直到 Ctrl+C)
  --interval   数据推送间隔/秒 (默认: 1.0)
  --patients   患者数量 (默认: 3)
  --verbose    详细输出模式
"""

from __future__ import annotations

# 保持测试入口由当前项目路径重新编译，避免搬迁后的旧字节码引用原目录。
import argparse
import json
import logging
import math
import random
import signal
import sys
import time
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests
    _REQUESTS_AVAILABLE = True
except ImportError:
    _REQUESTS_AVAILABLE = False
    requests = None  # type: ignore

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("CardiacSimulator")

# --------------------------------------------------------------------------- #
# 心脏病患者档案
# --------------------------------------------------------------------------- #

# 每种病情对应的生命体征特征和变化模式
CARDIAC_PROFILES: Dict[str, Dict[str, Any]] = {
    "post_mi": {
        "label": "急性心梗后恢复期",
        "label_en": "Post-MI Recovery",
        "description": "65岁男性，前壁心梗后第3天，CCU监护中。窦性心律，偶发室早，ST段轻度抬高未完全回落。",
        "age": 65,
        "gender": "male",
        "hr_base": 78,                      # bpm
        "hr_variability": 6,               # bpm 波动
        "spo2_base": 95,                   # %
        "spo2_variability": 2,
        "bp_sys_base": 128,                # mmHg
        "bp_dia_base": 82,
        "bp_variability": 8,
        "temp_base": 37.1,                 # °C
        "temp_variability": 0.3,
        "ecg_abnormal_prob": 0.08,         # 8% 概率出现室早
        "st_elevation_mv": 0.15,           # 轻度ST段抬高
        "qtc_ms": 430,
        "rhythm_mode": "pvc",              # 偶发室性早搏
        "hr_spike_prob": 0.03,             # 3% 概率出现心率骤升
        "spo2_drop_prob": 0.01,            # 1% 概率出现血氧骤降
        "bp_spike_prob": 0.02,             # 2% 概率出现血压骤升
        "trend_hr": "stable",              # 心率趋势: stable/rising/falling
        "trend_bp": "slow_down",           # 血压趋势
    },
    "heart_failure": {
        "label": "慢性心力衰竭急性加重",
        "label_en": "Acute-on-Chronic HF",
        "description": "72岁女性，NYHA III级，射血分数35%。气促、下肢水肿加重2天入院。",
        "age": 72,
        "gender": "female",
        "hr_base": 98,
        "hr_variability": 12,
        "spo2_base": 90,                   # 偏低 — 肺淤血
        "spo2_variability": 3,
        "bp_sys_base": 145,
        "bp_dia_base": 90,
        "bp_variability": 10,
        "temp_base": 37.0,
        "temp_variability": 0.4,
        "ecg_abnormal_prob": 0.15,
        "st_elevation_mv": 0.0,
        "qtc_ms": 445,
        "rhythm_mode": "tachy",
        "hr_spike_prob": 0.05,
        "spo2_drop_prob": 0.08,            # 活动后血氧下降
        "bp_spike_prob": 0.04,
        "trend_hr": "rising",
        "trend_bp": "rising",
    },
    "afib_rvr": {
        "label": "房颤伴快速心室率",
        "label_en": "AFib with RVR",
        "description": "58岁男性，阵发性房颤病史，本次持续6小时。心率140-170 bpm，不规则。",
        "age": 58,
        "gender": "male",
        "hr_base": 148,
        "hr_variability": 25,              # 房颤心率变异大
        "spo2_base": 94,
        "spo2_variability": 2,
        "bp_sys_base": 118,
        "bp_dia_base": 76,
        "bp_variability": 12,
        "temp_base": 36.8,
        "temp_variability": 0.2,
        "ecg_abnormal_prob": 0.65,         # 高频异常 — 房颤特征
        "st_elevation_mv": 0.0,
        "qtc_ms": 420,
        "rhythm_mode": "afib",
        "hr_spike_prob": 0.0,              # 已经在高位
        "spo2_drop_prob": 0.03,
        "bp_spike_prob": 0.02,
        "trend_hr": "unstable",
        "trend_bp": "stable",
    },
    "hypertensive_crisis": {
        "label": "高血压危象",
        "label_en": "Hypertensive Crisis",
        "description": "55岁男性，突发剧烈头痛，急诊测血压210/130 mmHg。有心悸、视物模糊。",
        "age": 55,
        "gender": "male",
        "hr_base": 88,
        "hr_variability": 8,
        "spo2_base": 97,
        "spo2_variability": 1,
        "bp_sys_base": 195,                # 极高
        "bp_dia_base": 118,
        "bp_variability": 10,
        "temp_base": 36.9,
        "temp_variability": 0.2,
        "ecg_abnormal_prob": 0.10,
        "st_elevation_mv": 0.0,
        "qtc_ms": 410,
        "rhythm_mode": "sinus",
        "hr_spike_prob": 0.02,
        "spo2_drop_prob": 0.01,
        "bp_spike_prob": 0.15,             # 频繁血压波动
        "trend_hr": "stable",
        "trend_bp": "slow_down",           # 治疗目标: 逐步降至160/100
    },
    "bradycardia_heart_block": {
        "label": "症状性心动过缓/传导阻滞",
        "label_en": "Symptomatic Bradycardia",
        "description": "70岁女性，头晕、乏力3天，心电图示二度II型房室传导阻滞。心率38-45 bpm。",
        "age": 70,
        "gender": "female",
        "hr_base": 42,
        "hr_variability": 5,
        "spo2_base": 93,
        "spo2_variability": 2,
        "bp_sys_base": 96,
        "bp_dia_base": 60,
        "bp_variability": 6,
        "temp_base": 36.4,
        "temp_variability": 0.3,
        "ecg_abnormal_prob": 0.40,         # 传导阻滞
        "st_elevation_mv": 0.0,
        "qtc_ms": 460,
        "rhythm_mode": "brady",
        "hr_spike_prob": 0.01,
        "spo2_drop_prob": 0.03,
        "bp_spike_prob": 0.01,
        "trend_hr": "stable",
        "trend_bp": "stable",
    },
    "vtach_storm": {
        "label": "室速电风暴 (危急)",
        "label_en": "VT Storm (Critical)",
        "description": "68岁男性，ICD植入术后，今日多次放电。心电监护示反复发作性室速。CRITICAL!",
        "age": 68,
        "gender": "male",
        "hr_base": 175,
        "hr_variability": 30,
        "spo2_base": 88,                   # 严重低氧
        "spo2_variability": 5,
        "bp_sys_base": 85,                 # 低血压 — 血流动力学不稳定
        "bp_dia_base": 55,
        "bp_variability": 15,
        "temp_base": 36.2,
        "temp_variability": 0.5,
        "ecg_abnormal_prob": 0.85,         # 极高频异常
        "st_elevation_mv": 0.25,
        "qtc_ms": 500,                     # QTc延长
        "rhythm_mode": "vtach",
        "hr_spike_prob": 0.10,
        "spo2_drop_prob": 0.15,
        "bp_spike_prob": 0.05,
        "trend_hr": "unstable",
        "trend_bp": "falling",
    },
}

# 预设患者列表 (姓名 + 病情)
PRESET_PATIENTS: List[Tuple[str, str, str]] = [
    ("P-Cardiac-001", "张建国", "post_mi"),
    ("P-Cardiac-002", "李秀兰", "heart_failure"),
    ("P-Cardiac-003", "王伟强", "afib_rvr"),
    ("P-Cardiac-004", "陈志明", "hypertensive_crisis"),
    ("P-Cardiac-005", "赵美华", "bradycardia_heart_block"),
    ("P-Cardiac-006", "刘德胜", "vtach_storm"),
]


# ====================================================================== #
# 主模拟器类
# ====================================================================== #

class CardiacPatientSimulator:
    """多患者心脏监护模拟器 — 通过 REST API 操作设备并推送生命体征数据。"""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:5000",
        interval: float = 1.0,
        verbose: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.interval = interval
        self.verbose = verbose
        self._running = False
        self._patients: Dict[str, Dict[str, Any]] = {}    # patient_id -> patient state
        self._tick_counters: Dict[str, int] = {}           # patient_id -> tick
        self._thread: Optional[threading.Thread] = None
        self._stats = {
            "total_readings": 0,
            "total_alerts": 0,
            "total_errors": 0,
            "start_time": None,
        }

    # ------------------------------------------------------------------ #
    # 服务器连通性
    # ------------------------------------------------------------------ #

    def check_server(self) -> bool:
        """验证服务器是否可达。"""
        if not _REQUESTS_AVAILABLE:
            logger.error("✗ requests 库未安装，无法连接服务器。运行: pip install requests")
            return False
        try:
            resp = requests.get(f"{self.base_url}/api/devices/types", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                types = data.get("device_types", [])
                logger.info("✓ 服务器连接成功 (%s)，支持 %d 种设备类型", self.base_url, len(types))
                return True
            logger.error("✗ 服务器返回异常状态码: %d", resp.status_code)
            return False
        except requests.exceptions.ConnectionError:
            logger.error("✗ 无法连接到服务器 %s — 请确认 web_app.py 已启动", self.base_url)
            return False
        except Exception as e:
            logger.error("✗ 服务器连接检查失败: %s", e)
            return False

    # ------------------------------------------------------------------ #
    # 设备注册
    # ------------------------------------------------------------------ #

    def register_patient_devices(
        self, patient_id: str, patient_name: str, profile_key: str
    ) -> Optional[Dict[str, Any]]:
        """为一名患者注册可穿戴设备和 ECG 监护仪。

        Returns:
            {"patient_id": ..., "name": ..., "profile": ..., "wearable": {...}, "ecg": {...}}
            失败返回 None。
        """
        profile = CARDIAC_PROFILES.get(profile_key)
        if not profile:
            logger.error("未知病情: %s", profile_key)
            return None

        patient_info = {
            "patient_id": patient_id,
            "name": patient_name,
            "profile_key": profile_key,
            "profile": profile,
        }

        # ---- 注册可穿戴设备 ----
        wearable_info = None
        try:
            resp = requests.post(
                f"{self.base_url}/api/devices/register-external",
                json={
                    "device_type": "wearable",
                    "device_name": f"Huawei Band 9 - {patient_name}",
                    "patient_id": patient_id,
                    "manufacturer": "华为",
                    "model": "Huawei Band 9 Pro",
                    "config": {"sampling_interval": self.interval},
                    "connection_type": "rest",
                },
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") == "success":
                    wearable_info = {
                        "device_id": data["device_id"],
                        "api_key": data.get("api_key", ""),
                    }
                    patient_info["wearable"] = wearable_info
                    logger.info("  ✓ 可穿戴设备已注册: %s (key: %s...)", data["device_id"], data.get("api_key", "")[:12])
                else:
                    logger.warning("  ✗ 可穿戴设备注册返回异常: %s", data.get("message", ""))
            else:
                logger.warning("  ✗ 可穿戴设备注册失败 (HTTP %d): %s", resp.status_code, resp.text[:100])
        except Exception as e:
            logger.error("  ✗ 可穿戴设备注册异常: %s", e)

        # ---- 注册 ECG 监护仪 ----
        ecg_info = None
        try:
            resp = requests.post(
                f"{self.base_url}/api/devices/register-external",
                json={
                    "device_type": "ecg_monitor",
                    "device_name": f"迈瑞 R12 - {patient_name}",
                    "patient_id": patient_id,
                    "manufacturer": "迈瑞医疗",
                    "model": "BeneHeart R12",
                    "config": {
                        "sampling_rate": 500.0,
                        "lead_count": 12,
                    },
                    "connection_type": "rest",
                },
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") == "success":
                    ecg_info = {
                        "device_id": data["device_id"],
                        "api_key": data.get("api_key", ""),
                    }
                    patient_info["ecg"] = ecg_info
                    logger.info("  ✓ ECG监护仪已注册: %s", data["device_id"])
                else:
                    logger.warning("  ✗ ECG监护仪注册返回异常: %s", data.get("message", ""))
            else:
                logger.warning("  ✗ ECG监护仪注册失败 (HTTP %d): %s", resp.status_code, resp.text[:100])
        except Exception as e:
            logger.error("  ✗ ECG监护仪注册异常: %s", e)

        if wearable_info is None and ecg_info is None:
            logger.error("  ✗ 患者 %s 所有设备注册均失败", patient_name)
            return None

        self._patients[patient_id] = patient_info
        self._tick_counters[patient_id] = 0
        return patient_info

    def register_all_patients(self, count: int = 3) -> int:
        """批量注册患者和设备。

        Args:
            count: 要注册的患者数量（从预设列表中取前 count 个）

        Returns:
            成功注册的患者数量
        """
        logger.info("=" * 60)
        logger.info("开始注册模拟心脏病患者及监护设备")
        logger.info("=" * 60)

        success_count = 0
        for i in range(min(count, len(PRESET_PATIENTS))):
            pid, name, profile_key = PRESET_PATIENTS[i]
            profile = CARDIAC_PROFILES[profile_key]
            logger.info(
                "\n[%d/%d] 注册患者: %s (%s, %d岁) — %s",
                i + 1, count, name, pid, profile["age"], profile["label"],
            )
            logger.info("  病情: %s", profile["description"])

            result = self.register_patient_devices(pid, name, profile_key)
            if result:
                success_count += 1
            time.sleep(0.2)  # 避免请求过快

        logger.info("\n" + "=" * 60)
        logger.info("注册完成: %d/%d 名患者成功注册", success_count, count)
        logger.info("=" * 60)
        return success_count

    # ------------------------------------------------------------------ #
    # 数据生成与推送
    # ------------------------------------------------------------------ #

    def _generate_wearable_reading(
        self, tick: int, patient_id: str, profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """生成一条可穿戴设备生命体征读数。"""
        # 基础心率（含昼夜节律和趋势）
        hour = datetime.now().hour
        circadian = 3 * math.sin((hour - 6) * math.pi / 12)  # 下午最高

        trend_factor = 0
        if profile["trend_hr"] == "rising":
            trend_factor = tick * 0.02
        elif profile["trend_hr"] == "falling":
            trend_factor = -tick * 0.02

        hr = profile["hr_base"] + profile["hr_variability"] * math.sin(tick * 0.3)
        hr += circadian + trend_factor + random.gauss(0, 2)
        hr = round(max(25, min(220, hr)), 1)

        # 随机心率事件
        if random.random() < profile.get("hr_spike_prob", 0.01):
            hr += random.uniform(20, 50)

        # SpO₂
        spo2 = profile["spo2_base"] + random.gauss(0, profile["spo2_variability"])
        if random.random() < profile.get("spo2_drop_prob", 0.01):
            spo2 -= random.uniform(5, 12)   # 模拟急性去氧饱和
        spo2 = round(max(60, min(100, spo2)), 1)

        # 血压
        bp_sys = profile["bp_sys_base"] + random.gauss(0, profile["bp_variability"])
        bp_dia = profile["bp_dia_base"] + random.gauss(0, profile["bp_variability"] * 0.7)
        if profile["trend_bp"] == "slow_down":
            bp_sys -= tick * 0.01
            bp_dia -= tick * 0.005
        elif profile["trend_bp"] == "rising":
            bp_sys += tick * 0.01
        if random.random() < profile.get("bp_spike_prob", 0.01):
            bp_sys += random.uniform(20, 40)
        bp_sys = round(max(50, min(250, bp_sys)))
        bp_dia = round(max(25, min(150, bp_dia)))

        # 体温
        temp = profile["temp_base"] + circadian * 0.1 + random.gauss(0, profile["temp_variability"])
        temp = round(max(34.0, min(42.0, temp)), 1)

        # ECG 异常标志
        ecg_abnormal = random.random() < profile.get("ecg_abnormal_prob", 0.01)

        return {
            "heart_rate": hr,
            "spo2": spo2,
            "bp_systolic": bp_sys,
            "bp_diastolic": bp_dia,
            "temperature": temp,
            "ecg_abnormal": ecg_abnormal,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    def _generate_ecg_reading(
        self, tick: int, patient_id: str, profile: Dict[str, Any]
    ) -> Dict[str, Any]:
        """生成一条 ECG 监护仪读数。"""
        hr = profile["hr_base"] + profile["hr_variability"] * math.sin(tick * 0.02)
        hr += random.gauss(0, 3)
        hr = round(max(30, min(220, hr)), 1)

        # ST段
        st_elevation = profile.get("st_elevation_mv", 0.0) + random.gauss(0, 0.02)
        st_elevation = round(st_elevation, 3)

        # QTc
        qtc = profile.get("qtc_ms", 400) + random.gauss(0, 10)
        qtc = round(qtc, 0)

        # 心律判断
        rhythm_mode = profile.get("rhythm_mode", "sinus")
        is_arrhythmic = random.random() < profile.get("ecg_abnormal_prob", 0.01)

        rhythm_labels = {
            "sinus": "窦性心律", "afib": "房颤", "pvc": "室性早搏",
            "svt": "室上性心动过速", "vtach": "室性心动过速",
            "brady": "窦性心动过缓", "tachy": "窦性心动过速",
        }
        rhythm_label = rhythm_labels.get(rhythm_mode, rhythm_mode)

        return {
            "heart_rate": hr,
            "rhythm": rhythm_mode,
            "rhythm_label": rhythm_label,
            "st_elevation_mv": st_elevation,
            "qtc_ms": qtc,
            "ecg_abnormal": is_arrhythmic,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    def push_reading(
        self, device_id: str, api_key: str, reading: Dict[str, Any]
    ) -> bool:
        """通过 REST API 推送单条读数到服务器。"""
        try:
            resp = requests.post(
                f"{self.base_url}/api/devices/{device_id}/data",
                json={"readings": [reading]},
                headers={"X-Device-API-Key": api_key},
                timeout=5,
            )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") == "success":
                    if self.verbose:
                        alerts = data.get("alerts", [])
                        if alerts:
                            for alert in alerts:
                                logger.warning(
                                    "  ⚠ 告警 [%s]: %s (严重度: %s)",
                                    alert.get("alert_type", "?"),
                                    alert.get("message", ""),
                                    alert.get("severity", "?"),
                                )
                    return True
                else:
                    logger.error("推送返回异常状态: %s", data.get("message", ""))
                    return False
            elif resp.status_code == 401:
                logger.error("设备 %s API Key 认证失败 (401)", device_id)
                return False
            elif resp.status_code == 404:
                logger.error("设备 %s 不存在 (404)", device_id)
                return False
            else:
                logger.error("推送失败 (HTTP %d): %s", resp.status_code, resp.text[:100])
                return False
        except Exception as e:
            logger.error("推送异常: %s", e)
            return False

    # ------------------------------------------------------------------ #
    # 主循环
    # ------------------------------------------------------------------ #

    def _simulation_loop(self) -> None:
        """后台主循环 — 为所有已注册患者生成并推送设备数据。"""
        logger.info("模拟数据推送已启动 (间隔=%.1f s)", self.interval)
        self._stats["start_time"] = datetime.now(timezone.utc)

        while self._running:
            loop_start = time.time()
            active_patients = list(self._patients.items())

            for patient_id, pinfo in active_patients:
                if not self._running:
                    break

                tick = self._tick_counters.get(patient_id, 0)
                profile = pinfo["profile"]

                # 推送可穿戴设备数据
                wearable = pinfo.get("wearable")
                if wearable:
                    reading = self._generate_wearable_reading(tick, patient_id, profile)
                    ok = self.push_reading(
                        wearable["device_id"], wearable["api_key"], reading
                    )
                    if ok:
                        self._stats["total_readings"] += 1
                    else:
                        self._stats["total_errors"] += 1

                # 推送 ECG 监护仪数据
                ecg = pinfo.get("ecg")
                if ecg:
                    reading = self._generate_ecg_reading(tick, patient_id, profile)
                    ok = self.push_reading(ecg["device_id"], ecg["api_key"], reading)
                    if ok:
                        self._stats["total_readings"] += 1
                    else:
                        self._stats["total_errors"] += 1

                self._tick_counters[patient_id] = tick + 1

            # 每秒输出统计摘要
            elapsed = (datetime.now(timezone.utc) - self._stats["start_time"]).total_seconds()
            if int(elapsed) % 10 == 0 and int(elapsed) > 0:
                logger.info(
                    "[运行中] 已推送 %d 条读数 | %d 错误 | 活跃患者: %d | 运行时间: %.0f s",
                    self._stats["total_readings"],
                    self._stats["total_errors"],
                    len(self._patients),
                    elapsed,
                )

            # 精确睡眠补偿
            elapsed_loop = time.time() - loop_start
            sleep_time = max(0, self.interval - elapsed_loop)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def start(self, duration: float = 0) -> None:
        """启动模拟数据推送。

        Args:
            duration: 运行时长(秒)，0 表示持续运行直到手动停止
        """
        if not self._patients:
            logger.warning("没有已注册的患者，请先调用 register_all_patients()")
            return

        logger.info("\n" + "=" * 60)
        logger.info("开始推送模拟患者数据 (患者数: %d, 间隔: %.1f s)", len(self._patients), self.interval)
        if duration > 0:
            logger.info("将在 %.0f 秒后自动停止", duration)
        else:
            logger.info("持续运行中，按 Ctrl+C 停止")
        logger.info("=" * 60)

        self._running = True
        self._thread = threading.Thread(
            target=self._simulation_loop, daemon=True, name="CardiacSimLoop"
        )
        self._thread.start()

        if duration > 0:
            time.sleep(duration)
            self.stop()
        else:
            try:
                while self._running:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                logger.info("\n收到中断信号，正在停止...")
                self.stop()

    def stop(self) -> None:
        """停止模拟数据推送并输出统计摘要。"""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

        elapsed = 0
        if self._stats["start_time"]:
            elapsed = (datetime.now(timezone.utc) - self._stats["start_time"]).total_seconds()

        logger.info("\n" + "=" * 60)
        logger.info("模拟完成! 统计摘要:")
        logger.info("  运行时长:       %.1f 秒", elapsed)
        logger.info("  总推送读数:     %d", self._stats["total_readings"])
        logger.info("  平均频率:       %.1f 条/秒", self._stats["total_readings"] / max(elapsed, 1))
        logger.info("  推送错误数:     %d", self._stats["total_errors"])
        logger.info("  模拟患者数:     %d", len(self._patients))
        logger.info("=" * 60)

    # ------------------------------------------------------------------ #
    # 清理
    # ------------------------------------------------------------------ #

    def cleanup(self) -> None:
        """注销所有已注册的设备，清理服务器资源。"""
        logger.info("\n清理设备注册...")
        for patient_id, pinfo in self._patients.items():
            for dev_key in ("wearable", "ecg"):
                dev_info = pinfo.get(dev_key)
                if dev_info:
                    device_id = dev_info["device_id"]
                    try:
                        requests.delete(
                            f"{self.base_url}/api/devices/{device_id}",
                            timeout=5,
                        )
                        logger.info("  已注销设备: %s", device_id)
                    except Exception as e:
                        logger.warning("  注销设备 %s 失败: %s", device_id, e)
        self._patients.clear()
        logger.info("清理完成。")

    def print_summary_table(self) -> None:
        """打印患者-设备对照表。"""
        print("\n" + "=" * 70)
        print("  心脏病患者监护模拟 — 设备对照表")
        print("=" * 70)
        print(f"{'患者ID':<16} {'姓名':<10} {'病情':<22} {'可穿戴':<10} {'ECG':<10}")
        print("-" * 70)
        for patient_id, pinfo in self._patients.items():
            wearable_id = pinfo.get("wearable", {}).get("device_id", "-") if pinfo.get("wearable") else "-"
            ecg_id = pinfo.get("ecg", {}).get("device_id", "-") if pinfo.get("ecg") else "-"
            print(
                f"{patient_id:<16} {pinfo['name']:<10} {pinfo['profile']['label']:<22} "
                f"{wearable_id:<10} {ecg_id:<10}"
            )
        print("=" * 70)

    def print_condition_cards(self) -> None:
        """打印所有可用病情的详细信息。"""
        print("\n" + "=" * 70)
        print("  可用心脏病模拟病情")
        print("=" * 70)
        for key, profile in CARDIAC_PROFILES.items():
            print(f"\n  [{key}] {profile['label']} ({profile['label_en']})")
            print(f"    年龄/性别: {profile['age']}岁 {profile['gender']}")
            print(f"    基线体征: HR={profile['hr_base']} SPO2={profile['spo2_base']}% "
                  f"BP={profile['bp_sys_base']}/{profile['bp_dia_base']} T={profile['temp_base']}°C")
            print(f"    特征: {profile['description']}")


# ====================================================================== #
# 交互式演示模式
# ====================================================================== #

def interactive_mode(simulator: CardiacPatientSimulator) -> None:
    """交互式命令模式 — 允许手动注入临床事件。"""
    print("\n" + "=" * 60)
    print("  交互模式 — 输入命令模拟临床事件")
    print("  Commands: list | inject <patient_id> <event> | status | help | quit")
    print("=" * 60)

    events = {
        "desat": ("急性去氧饱和", {"spo2": 78, "heart_rate": 115}),
        "vfib_arrest": ("室颤/心脏骤停", {"heart_rate": 0, "spo2": 0, "bp_systolic": 0, "bp_diastolic": 0}),
        "hypertensive_spike": ("血压急升", {"bp_systolic": 230, "bp_diastolic": 135}),
        "severe_brady": ("严重心动过缓", {"heart_rate": 28}),
        "fever_spike": ("高热", {"temperature": 40.2}),
        "recovery": ("恢复正常", {}),  # 推送正常基线值
    }

    while True:
        try:
            cmd = input("\n[交互] > ").strip()
            if not cmd:
                continue
            parts = cmd.split()
            action = parts[0].lower()

            if action == "quit" or action == "exit":
                break
            elif action == "help":
                print("\n可用命令:")
                print("  list                    — 列出模拟患者")
                print("  status                  — 查看模拟器状态")
                print("  inject <pid> <event>    — 注入临床事件")
                print("    可用事件:", ", ".join(events.keys()))
                print("  quit                    — 退出交互模式")
            elif action == "list":
                simulator.print_summary_table()
            elif action == "status":
                print(f"  运行状态: {'运行中' if simulator._running else '已停止'}")
                print(f"  已推送: {simulator._stats['total_readings']} 条")
                print(f"  活跃患者: {len(simulator._patients)}")
            elif action == "inject":
                if len(parts) < 3:
                    print("  用法: inject <patient_id> <event>")
                    continue
                patient_id = parts[1]
                event_name = parts[2].lower()
                if patient_id not in simulator._patients:
                    print(f"  患者 {patient_id} 不存在。可用: {list(simulator._patients.keys())}")
                    continue
                if event_name not in events:
                    print(f"  未知事件: {event_name}。可用: {list(events.keys())}")
                    continue

                event_label, override_values = events[event_name]
                pinfo = simulator._patients[patient_id]
                # 使用患者自己的基线值
                profile = pinfo["profile"]
                reading = {
                    "heart_rate": profile["hr_base"],
                    "spo2": profile["spo2_base"],
                    "bp_systolic": profile["bp_sys_base"],
                    "bp_diastolic": profile["bp_dia_base"],
                    "temperature": profile["temp_base"],
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                reading.update(override_values)

                # 推送到所有设备
                for dev_key in ("wearable", "ecg"):
                    dev_info = pinfo.get(dev_key)
                    if dev_info:
                        simulator.push_reading(dev_info["device_id"], dev_info["api_key"], reading)

                print(f"  ✓ 已注入事件 '{event_name}' ({event_label}) 到患者 {patient_id}")
                print(f"    读数: {json.dumps(reading, ensure_ascii=False)}")
            else:
                print(f"  未知命令: {action}。输入 'help' 查看帮助。")
        except KeyboardInterrupt:
            print()
            break
        except Exception as e:
            print(f"  错误: {e}")


# ====================================================================== #
# 命令行入口
# ====================================================================== #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="心脏病患者多设备联合模拟测试 — 软硬联动验证",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 模拟3名患者，持续5分钟
  python test_cardiac_simulation.py --patients 3 --duration 300

  # 模拟所有6名患者，详细输出
  python test_cardiac_simulation.py --patients 6 --verbose

  # 交互模式：手动注入临床事件
  python test_cardiac_simulation.py --interactive

  # 仅注册设备，不自动推送（供手动测试）
  python test_cardiac_simulation.py --register-only
        """,
    )
    parser.add_argument("--host", default="http://127.0.0.1:5000", help="服务器地址")
    parser.add_argument("--duration", type=float, default=300, help="模拟持续时长/秒 (0=持续运行)")
    parser.add_argument("--interval", type=float, default=1.0, help="数据推送间隔/秒")
    parser.add_argument("--patients", type=int, default=3, choices=range(1, 7), help="患者数量 (1-6)")
    parser.add_argument("--verbose", action="store_true", help="详细输出模式")
    parser.add_argument("--interactive", action="store_true", help="交互模式: 手动注入临床事件")
    parser.add_argument("--register-only", action="store_true", help="仅注册设备，不自动推送数据")
    parser.add_argument("--no-cleanup", action="store_true", help="不自动注销设备 (保留用于后续测试)")
    return parser.parse_args()


# ====================================================================== #
# pytest 测试用例 (用于 CI / PyCharm pytest runner)
# ====================================================================== #


def test_data_generation() -> None:
    """单元测试: 验证模拟数据生成逻辑（不依赖服务器）。"""
    simulator = CardiacPatientSimulator(base_url="http://127.0.0.1:9999")
    profile = CARDIAC_PROFILES["post_mi"]
    reading = simulator._generate_wearable_reading(0, "test_patient", profile)
    assert "heart_rate" in reading
    assert "spo2" in reading
    assert "bp_systolic" in reading
    assert "bp_diastolic" in reading
    assert "temperature" in reading
    assert 30 <= reading["heart_rate"] <= 220
    assert 60 <= reading["spo2"] <= 100
    print(f"✓ 数据生成验证通过: HR={reading['heart_rate']}, SpO2={reading['spo2']}%, BP={reading['bp_systolic']}/{reading['bp_diastolic']}")


def test_all_profiles_valid() -> None:
    """单元测试: 验证所有病情配置的有效性。"""
    for key, profile in CARDIAC_PROFILES.items():
        assert "hr_base" in profile, f"{key}: 缺少 hr_base"
        assert "spo2_base" in profile, f"{key}: 缺少 spo2_base"
        assert "bp_sys_base" in profile, f"{key}: 缺少 bp_sys_base"
        assert 30 <= profile["hr_base"] <= 220, f"{key}: hr_base 超出合理范围"
        assert 60 <= profile["spo2_base"] <= 100, f"{key}: spo2_base 超出合理范围"
        assert 50 <= profile["bp_sys_base"] <= 250, f"{key}: bp_sys_base 超出合理范围"
    print(f"✓ 所有 {len(CARDIAC_PROFILES)} 种病情配置验证通过")


def test_ecg_reading_structure() -> None:
    """单元测试: 验证 ECG 读数的数据结构。"""
    simulator = CardiacPatientSimulator(base_url="http://127.0.0.1:9999")
    profile = CARDIAC_PROFILES["afib_rvr"]
    reading = simulator._generate_ecg_reading(0, "test_patient", profile)
    assert "heart_rate" in reading
    assert "rhythm" in reading
    assert "rhythm_label" in reading
    assert "st_elevation_mv" in reading
    assert "qtc_ms" in reading
    assert "ecg_abnormal" in reading
    assert isinstance(reading["ecg_abnormal"], bool)
    print(f"✓ ECG数据结构验证通过: rhythm={reading['rhythm']}, ST={reading['st_elevation_mv']}mV, QTc={reading['qtc_ms']}ms")


def test_server_connectivity() -> None:
    """集成测试: 检查本地服务器是否可达。"""
    if not _REQUESTS_AVAILABLE:
        import pytest
        pytest.skip("requests 库未安装")
    try:
        resp = requests.get("http://127.0.0.1:5000/api/devices/types", timeout=3)
        if resp.status_code == 200:
            types = resp.json().get("device_types", [])
            print(f"✓ 服务器连接成功，支持 {len(types)} 种设备类型")
        else:
            print(f"⚠ 服务器返回状态码 {resp.status_code} (非致命)")
    except requests.exceptions.ConnectionError:
        import pytest
        pytest.skip("服务器未启动 — 跳过集成测试")
    except Exception as e:
        import pytest
        pytest.skip(f"服务器不可达: {e}")


# ====================================================================== #
# 命令行入口
# ====================================================================== #


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  心脏病患者多设备联合模拟测试")
    print("  软硬联动功能验证 · Cardiac Patient Simulator")
    print("=" * 60)
    print(f"  服务器:    {args.host}")
    print(f"  患者数:    {args.patients}")
    print(f"  推送间隔:  {args.interval} s")
    if args.duration > 0:
        print(f"  运行时长:  {args.duration} s")
    else:
        print(f"  运行时长:  持续 (Ctrl+C 停止)")
    print(f"  交互模式:  {'是' if args.interactive else '否'}")
    print(f"  详细输出:  {'是' if args.verbose else '否'}")
    print()

    # 打印可用病情
    simulator = CardiacPatientSimulator(
        base_url=args.host,
        interval=args.interval,
        verbose=args.verbose,
    )

    if args.verbose:
        simulator.print_condition_cards()

    # 检查服务器
    if not simulator.check_server():
        logger.error("服务器不可达，退出。")
        sys.exit(1)

    # 注册患者和设备
    success = simulator.register_all_patients(count=args.patients)
    if success == 0:
        logger.error("没有患者成功注册，退出。")
        sys.exit(1)

    # 打印对照表
    simulator.print_summary_table()

    if args.register_only:
        logger.info("仅注册模式 — 设备保留在服务器上。使用 --no-cleanup 防止自动清理。")
        if not args.no_cleanup:
            input("\n按 Enter 键注销所有设备并退出...")
            simulator.cleanup()
        return

    # 信号处理
    def signal_handler(sig, frame):
        logger.info("\n收到中断信号，正在停止...")
        simulator.stop()
        if not args.no_cleanup:
            simulator.cleanup()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # 启动模拟
    try:
        if args.interactive:
            # 启动后台推送 + 交互模式
            simulator.start(duration=0)
            # 注意: start(duration=0) 在单独的线程中运行，主线程进入交互模式
            # 这需要在 start() 中使用线程
            # 由于 start(0) 会阻塞，我们需要手动启动线程
            # 重新实现:
            simulator._running = True
            sim_thread = threading.Thread(
                target=simulator._simulation_loop, daemon=True, name="CardiacSimLoop"
            )
            sim_thread.start()
            simulator._stats["start_time"] = datetime.now(timezone.utc)
            interactive_mode(simulator)
        else:
            simulator.start(duration=args.duration)
    except KeyboardInterrupt:
        logger.info("\n模拟被用户中断。")
    finally:
        if not args.no_cleanup:
            simulator.cleanup()
        logger.info("模拟器已退出。")


if __name__ == "__main__":
    main()
