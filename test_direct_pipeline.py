#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
直接内部测试 — 绕过 HTTP，直接使用 Python 类测试完整管线

用于快速验证软硬联动功能，无需启动 Web 服务器。

运行方式:
  python test_direct_pipeline.py
  python test_direct_pipeline.py --verbose
  python test_direct_pipeline.py --duration 60  # 运行60秒
"""

from __future__ import annotations

# 保持测试入口由当前项目路径重新编译，避免搬迁后的旧字节码引用原目录。
import argparse
import logging
import math
import random
import sys
import time
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------- #
# 路径设置
# --------------------------------------------------------------------------- #
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from config.settings import SETTINGS
from utils.memory_system import MemorySystem
from utils.body_tracker import BodyTracker
from utils.device_manager import DeviceManager
from utils.device_interface import DeviceType
from utils.wearable_simulator import WearableSimulator, CONDITION_PROFILES
from utils.ecg_monitor_device import ECGMonitorDevice

# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("DirectPipelineTest")

# --------------------------------------------------------------------------- #
# 扩展的患者模拟配置
# --------------------------------------------------------------------------- #
TEST_PATIENTS = [
    {
        "patient_id": "DIRECT-P001",
        "name": "心梗恢复期-张建国",
        "condition": "normal",
        "ecg_rhythm": "st_elevation",
        "ecg_config": {
            "hr_base": 78, "st_elevation": 0.15, "arrhythmia_prob": 0.08,
        },
    },
    {
        "patient_id": "DIRECT-P002",
        "name": "心力衰竭-李秀兰",
        "condition": "hypoxia",
        "ecg_rhythm": "tachy",
        "ecg_config": {
            "hr_base": 98, "st_elevation": 0.0, "arrhythmia_prob": 0.15,
        },
    },
    {
        "patient_id": "DIRECT-P003",
        "name": "房颤-RVR-王伟强",
        "condition": "arrhythmia",
        "ecg_rhythm": "afib",
        "ecg_config": {
            "hr_base": 148, "hr_variability": 25, "arrhythmia_prob": 0.65,
        },
    },
    {
        "patient_id": "DIRECT-P004",
        "name": "室速电风暴-CRITICAL",
        "condition": "bradycardia",  # 会被覆盖
        "ecg_rhythm": "vtach",
        "ecg_config": {
            "hr_base": 175, "st_elevation": 0.25, "arrhythmia_prob": 0.85,
        },
    },
]


# ====================================================================== #
# 主测试类
# ====================================================================== #

class DirectPipelineTest:
    """直接使用 Python 类测试设备→BodyTracker→告警管线。"""

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self.memory = None
        self.body_tracker = None
        self.device_manager = None
        self.wearable: Optional[WearableSimulator] = None
        self.ecg_devices: Dict[str, ECGMonitorDevice] = {}
        self._alert_count = 0
        self._reading_count = 0

    def setup(self) -> bool:
        """初始化管线组件。"""
        logger.info("=" * 60)
        logger.info("初始化测试管线...")
        logger.info("=" * 60)

        # 1. 记忆系统（内存模式）
        self.memory = MemorySystem(persistence_path=None)
        logger.info("✓ 记忆系统已初始化 (内存模式)")

        # 2. BodyTracker
        self.body_tracker = BodyTracker(memory_system=self.memory)
        logger.info("✓ BodyTracker 已初始化 (阈值: HR %d-%d, SpO2 < %d%%)",
                     SETTINGS.monitor_hr_low, SETTINGS.monitor_hr_high, SETTINGS.monitor_spo2_low)

        # 3. DeviceManager
        self.device_manager = DeviceManager(body_tracker=self.body_tracker)
        logger.info("✓ DeviceManager 已初始化 (最大设备数=%d)", SETTINGS.device_max_registered)

        # 4. 注册告警监听
        self._alert_count = 0
        self._reading_count = 0

        def on_alert(alert: Dict[str, Any]) -> None:
            self._alert_count += 1
            logger.warning(
                "  ⚠ 告警 #%d [%s] %s: %s (严重度: %s)",
                self._alert_count,
                alert.get("patient_id", "?")[:20],
                alert.get("alert_type", "?"),
                alert.get("message", ""),
                alert.get("severity", "?"),
            )

        def on_reading(reading: Dict[str, Any]) -> None:
            self._reading_count += 1
            if self.verbose:
                logger.debug("  📊 读数 #%d: %s", self._reading_count,
                             {k: v for k, v in reading.items()
                              if k not in ("ecg_waveform",)})

        # 覆盖 BodyTracker 的 emit 来捕获告警
        original_emit = self.body_tracker._emit
        def emit_wrapper(event: str, data: Dict[str, Any], room: Optional[str] = None) -> None:
            if event == "alert_triggered":
                on_alert(data)
            elif event == "vital_sign_update":
                on_reading(data)
        self.body_tracker._emit = emit_wrapper  # type: ignore

        logger.info("✓ 告警和读数监听器已注册")
        return True

    def register_devices(self) -> int:
        """注册所有测试设备和患者。"""
        logger.info("\n" + "=" * 60)
        logger.info("注册测试设备和患者...")
        logger.info("=" * 60)

        # 创建 WearableSimulator（共享，支持多患者）
        self.wearable = WearableSimulator(
            body_tracker=self.body_tracker,
            sampling_interval=1.0,
            device_name="测试可穿戴设备",
            manufacturer="华为",
            model="Huawei Band 9 Pro",
        )
        self.device_manager.register_device(self.wearable)
        wearable_id = self.wearable.device_id
        logger.info("✓ 可穿戴设备已注册: %s (支持多患者)", wearable_id)

        # 为每位患者创建独立的 ECG 监护仪
        for i, patient in enumerate(TEST_PATIENTS):
            pid = patient["patient_id"]
            name = patient["name"]

            ecg = ECGMonitorDevice(
                patient_id=pid,
                device_name=f"ECG-1200 - {name}",
                sampling_rate=500.0,
                lead_count=12,
                manufacturer="迈瑞医疗",
                model="BeneHeart R12",
            )
            # 应用特殊 ECG 配置
            if patient.get("ecg_config"):
                ecg.configure(patient["ecg_config"])
            # 设置心律模式
            if patient.get("ecg_rhythm"):
                ecg.set_rhythm_mode(patient["ecg_rhythm"])

            self.device_manager.register_device(ecg)
            self.ecg_devices[pid] = ecg
            logger.info("✓ ECG监护仪已注册: %s → %s (%s)",
                         ecg.device_id, name, patient.get("ecg_rhythm", "sinus"))

        logger.info("\n注册完成: %d 台设备", self.device_manager.get_device_count())
        return self.device_manager.get_device_count()

    def start_simulation(self, duration: float = 30) -> None:
        """启动模拟数据流并运行指定时长。"""
        logger.info("\n" + "=" * 60)
        logger.info("开始模拟数据流 (时长=%d s)...", int(duration))
        logger.info("=" * 60)

        # 为每位患者启动可穿戴设备模拟
        for patient in TEST_PATIENTS:
            pid = patient["patient_id"]
            condition = patient["condition"]
            self.wearable.start_simulation(pid, condition=condition)
            logger.info("  启动可穿戴模拟: %s → %s", pid, condition)

        # 启动所有 ECG 设备
        for pid, ecg in self.ecg_devices.items():
            ecg.connect()
            ecg.start_streaming()
            logger.info("  启动ECG数据流: %s → %s", pid, ecg._rhythm_mode)

        logger.info("\n所有设备数据流已启动，等待数据产生...")

        # 运行指定时长
        start_time = time.time()
        try:
            while time.time() - start_time < duration:
                time.sleep(1.0)
                elapsed = time.time() - start_time
                if int(elapsed) % 10 == 0 and int(elapsed) > 0:
                    logger.info(
                        "[运行中] 已耗时 %d s | 读数: %d | 告警: %d",
                        int(elapsed), self._reading_count, self._alert_count,
                    )
        except KeyboardInterrupt:
            logger.info("\n收到中断信号，正在停止...")

        # 停止
        logger.info("\n停止数据流...")
        self.wearable.stop_all()
        for ecg in self.ecg_devices.values():
            ecg.stop_streaming()
            ecg.disconnect()

    def print_summary(self, elapsed: float) -> None:
        """打印测试摘要。"""
        logger.info("\n" + "=" * 60)
        logger.info("测试摘要")
        logger.info("=" * 60)
        logger.info("  运行时长:       %.1f s", elapsed)
        logger.info("  总读数:         %d", self._reading_count)
        logger.info("  触发的告警:     %d", self._alert_count)
        logger.info("  平均频率:       %.1f 读数/秒", self._reading_count / max(elapsed, 1))
        logger.info("  注册设备数:     %d", self.device_manager.get_device_count())
        logger.info("  模拟患者数:     %d", len(TEST_PATIENTS))

        # 检查每名患者的告警
        logger.info("\n  各患者告警统计:")
        for patient in TEST_PATIENTS:
            pid = patient["patient_id"]
            alerts = self.body_tracker.get_alerts(pid, limit=100)
            logger.info("    %s (%s): %d 条告警", pid, patient["name"], len(alerts))
            if alerts:
                # 按类型统计
                from collections import Counter
                type_counts = Counter(a["alert_type"] for a in alerts)
                for atype, count in type_counts.items():
                    logger.info("      - %s: %d", atype, count)

        logger.info("=" * 60)

    def cleanup(self) -> None:
        """清理资源。"""
        if self.wearable:
            self.wearable.stop_all()
        if self.ecg_devices:
            for ecg in self.ecg_devices.values():
                try:
                    ecg.stop_streaming()
                except Exception:
                    pass
        logger.info("资源清理完成。")


# ====================================================================== #
# pytest 测试用例 (用于 CI / PyCharm pytest runner — 不需要服务器)
# ====================================================================== #


def test_body_tracker_thresholds() -> None:
    """单元测试: 验证 BodyTracker 的阈值检测逻辑。"""
    from utils.memory_system import MemorySystem
    from utils.body_tracker import BodyTracker
    memory = MemorySystem(persistence_path=None)
    tracker = BodyTracker(memory_system=memory)

    # 心动过速
    alerts = tracker.check_thresholds("test", {"heart_rate": 150, "spo2": 98})
    types = [a["alert_type"] for a in alerts]
    assert "TACHYCARDIA" in types, f"预期 TACHYCARDIA，实际: {types}"

    # 心动过缓
    alerts = tracker.check_thresholds("test2", {"heart_rate": 40, "spo2": 98})
    types = [a["alert_type"] for a in alerts]
    assert "BRADYCARDIA" in types, f"预期 BRADYCARDIA，实际: {types}"

    # 低血氧
    alerts = tracker.check_thresholds("test3", {"heart_rate": 75, "spo2": 85})
    types = [a["alert_type"] for a in alerts]
    assert "SPO2_DROP" in types, f"预期 SPO2_DROP，实际: {types}"

    print("✓ BodyTracker 阈值检测验证通过")


def test_device_registration() -> None:
    """单元测试: 验证设备注册和管线连接。"""
    from utils.memory_system import MemorySystem
    from utils.body_tracker import BodyTracker
    from utils.device_manager import DeviceManager
    from utils.wearable_simulator import WearableSimulator

    memory = MemorySystem(persistence_path=None)
    tracker = BodyTracker(memory_system=memory)
    manager = DeviceManager(body_tracker=tracker)
    wearable = WearableSimulator(body_tracker=tracker)

    result = manager.register_device(wearable)
    assert result["device_id"] == wearable.device_id
    assert manager.get_device_count() == 1

    # 启动/停止
    wearable.patient_id = "test_p001"
    wearable.start_simulation("test_p001", condition="normal")
    assert wearable.status.value in ("streaming", "online")

    wearable.stop_all()
    manager.unregister_device(wearable.device_id)
    assert manager.get_device_count() == 0

    print("✓ 设备注册/注销管线验证通过")


def test_ecg_device_modes() -> None:
    """单元测试: 验证 ECG 监护仪各种心律模式切换。"""
    from utils.ecg_monitor_device import ECGMonitorDevice
    ecg = ECGMonitorDevice(patient_id="test_patient")
    modes = ecg.get_available_rhythm_modes()
    assert len(modes) >= 8, f"预期至少 8 种心律模式，实际: {len(modes)}"

    for mode_info in modes:
        mode_id = mode_info["id"]
        ecg.set_rhythm_mode(mode_id)
        reading = ecg.get_reading()
        assert reading is not None, f"心律模式 {mode_id} 无法生成读数"
        assert "heart_rate" in reading

    ecg.disconnect()
    print(f"✓ 所有 {len(modes)} 种 ECG 心律模式验证通过")


def test_condition_profiles() -> None:
    """单元测试: 验证 WearableSimulator 病情配置。"""
    from utils.wearable_simulator import CONDITION_PROFILES
    assert len(CONDITION_PROFILES) >= 5
    for key, profile in CONDITION_PROFILES.items():
        assert "hr_base" in profile
        assert "spo2_base" in profile
        assert "bp_sys_base" in profile
        assert "temp_base" in profile
    print(f"✓ {len(CONDITION_PROFILES)} 种病情配置验证通过")


def test_full_pipeline_brief() -> None:
    """集成测试: 运行完整管线 3 秒，验证数据流通。"""
    test = DirectPipelineTest(verbose=False)
    try:
        assert test.setup()
        assert test.register_devices() >= 3
        test.start_simulation(duration=3)
        assert test._reading_count > 0, "管线未产生任何读数!"
        print(f"✓ 完整管线集成测试通过: {test._reading_count} 条读数")
    finally:
        test.cleanup()


# ====================================================================== #
# 命令行入口
# ====================================================================== #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="直接内部管线测试")
    parser.add_argument("--duration", type=float, default=30, help="运行时长/秒 (默认: 30)")
    parser.add_argument("--verbose", action="store_true", help="详细输出模式")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  心脏病患者监护 — 直接管线测试")
    print("  (绕过 HTTP，直接测试 Python 类)")
    print("=" * 60)
    print(f"  患者数:    {len(TEST_PATIENTS)}")
    print(f"  运行时长:  {args.duration} s")
    print()

    test = DirectPipelineTest(verbose=args.verbose)

    # 初始化
    if not test.setup():
        logger.error("管线初始化失败")
        sys.exit(1)

    # 注册设备
    test.register_devices()

    # 运行模拟
    start = time.time()
    test.start_simulation(duration=args.duration)
    elapsed = time.time() - start

    # 输出摘要
    test.print_summary(elapsed)

    # 清理
    test.cleanup()

    # 验证结果
    if test._reading_count > 0:
        logger.info("\n✓ 测试通过: 数据成功流经完整管线")
        if test._alert_count > 0:
            logger.info("✓ 告警系统正常工作")
    else:
        logger.error("\n✗ 测试失败: 未收到任何读数")
        sys.exit(1)


if __name__ == "__main__":
    main()
