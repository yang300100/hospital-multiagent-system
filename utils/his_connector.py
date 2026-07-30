#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
模拟 HIS (医院信息系统) 对接模块
提供患者基本信息查询、挂号记录查询等 mock 接口
"""

import logging
from typing import Dict, List, Any, Optional
from datetime import datetime, timezone

logger = logging.getLogger("Hospital-MultiAgent-System")


class HISConnector:
    """模拟 HIS 系统连接器"""

    def __init__(self):
        # 模拟 HIS 数据库
        self._mock_patients = {
            "P100001": {
                "patient_id": "P100001",
                "name": "张三",
                "gender": "男",
                "age": 45,
                "id_card": "110101198001011234",
                "phone": "13800138001",
                "address": "北京市朝阳区xxx街道",
                "blood_type": "A",
                "allergies": ["青霉素"],
                "chronic_diseases": ["高血压"],
            },
            "P100002": {
                "patient_id": "P100002",
                "name": "李四",
                "gender": "女",
                "age": 32,
                "id_card": "110101199201011235",
                "phone": "13900139002",
                "address": "北京市海淀区xxx街道",
                "blood_type": "O",
                "allergies": [],
                "chronic_diseases": [],
            },
            "P100003": {
                "patient_id": "P100003",
                "name": "王五",
                "gender": "男",
                "age": 68,
                "id_card": "110101195601011236",
                "phone": "13700137003",
                "address": "北京市西城区xxx街道",
                "blood_type": "B",
                "allergies": ["磺胺"],
                "chronic_diseases": ["糖尿病", "冠心病"],
            }
        }
        self._mock_registrations = {
            "P100001": [
                {"reg_id": "R20250601001", "department": "心内科", "doctor": "周医生", "date": "2025-06-01", "status": "已完成"},
                {"reg_id": "R20250615002", "department": "内科", "doctor": "王医生", "date": "2025-06-15", "status": "已完成"},
            ],
            "P100002": [
                {"reg_id": "R20250610001", "department": "妇科", "doctor": "郑医生", "date": "2025-06-10", "status": "已完成"},
            ],
            "P100003": [
                {"reg_id": "R20250605001", "department": "内分泌科", "doctor": "王医生", "date": "2025-06-05", "status": "已完成"},
                {"reg_id": "R20250620001", "department": "心内科", "doctor": "周医生", "date": "2025-06-20", "status": "已预约"},
            ]
        }
        logger.info("HIS 连接器初始化完成（模拟模式）")

    def get_patient_info(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """从 HIS 获取患者基本信息"""
        info = self._mock_patients.get(patient_id)
        if info:
            logger.info(f"HIS: 查询到患者 {patient_id} 信息")
            return {"source": "HIS", "data": info}
        logger.warning(f"HIS: 未找到患者 {patient_id}")
        return None

    def get_registration_history(self, patient_id: str) -> List[Dict[str, Any]]:
        """从 HIS 获取挂号记录"""
        records = self._mock_registrations.get(patient_id, [])
        logger.info(f"HIS: 查询到患者 {patient_id} 的 {len(records)} 条挂号记录")
        return records

    def sync_patient_record(self, patient_id: str, record_data: Dict[str, Any]) -> bool:
        """模拟向 HIS 同步电子病历"""
        logger.info(f"HIS: 同步患者 {patient_id} 的病历数据（模拟）")
        return True

    def query_available_beds(self, department: str = "") -> Dict[str, Any]:
        """查询可用床位（模拟）"""
        return {
            "department": department or "全院",
            "total_beds": 200,
            "occupied_beds": 145,
            "available_beds": 55,
            "last_updated": datetime.now(timezone.utc).isoformat()
        }
