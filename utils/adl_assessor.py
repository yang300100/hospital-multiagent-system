#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
日常生活活动能力 (ADL) 评估器 — 面向外骨骼康复患者的综合 ADL 评定引擎

功能覆盖:
- 改良 Barthel Index 评定 (0-100 分，含外骨骼场景化评分描述)
- 功能性移动评估 (Timed Up and Go、6 分钟步行、10 米步行)
- Berg 平衡量表简化评定
- 外骨骼辅助影响量化评分 (使用/不使用外骨骼对比)
- ADL 训练建议生成
- 时序 ADL 进展追踪 (对比历史评分并计算有意义的变化)

外骨骼特有 ADL 项目:
- 独立穿/脱外骨骼
- 操作外骨骼控制装置
- 佩戴外骨骼进行转移
- 佩戴外骨骼社区行走

使用示例:
    from utils.adl_assessor import ADLAssessor, ADLAssessmentResult

    assessor = ADLAssessor()
    barthel = assessor.assess_barthel_index({"dressing": 5, "transfers": 10, ...})
    tug = assessor.assess_functional_mobility(patient_data, "tug")
    impact = assessor.compute_exoskeleton_impact_score(adl_with_exo, adl_without_exo)
    recommendations = assessor.generate_adl_recommendations(barthel)
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("Hospital-MultiAgent-System")

# ============================================================================ #
# Barthel Index 项目表 — 含外骨骼场景化评分描述
# ============================================================================ #

BARTHEL_ITEMS_DETAILED: Dict[str, Dict[str, Any]] = {
    "feeding": {
        "max_score": 10,
        "label": "进食",
        "descriptions": {
            10: (
                "可独立使用餐具进食，无需辅助。佩戴外骨骼时，上肢活动不受限，"
                "可自行在坐位下完成完整进餐过程。"
            ),
            5: (
                "需部分辅助（如切食物、开瓶盖），或需使用辅助餐具。"
                "佩戴外骨骼时，可能因坐姿调整需求间歇性需要他人帮助。"
            ),
            0: "完全依赖他人喂食，或依赖鼻饲/胃造瘘管饲。",
        },
        "exoskeleton_considerations": (
            "外骨骼坐姿需调节至进食高度（桌面高度适配），"
            "上肢 ROM 受限者需评估是否需要上肢外骨骼辅助进食模式。"
        ),
    },
    "bathing": {
        "max_score": 5,
        "label": "洗澡",
        "descriptions": {
            5: (
                "可独立淋浴或盆浴，包括进出浴室、调节水温。"
                "佩戴防水外骨骼或脱下外骨骼后独立完成。"
            ),
            0: "需他人辅助洗澡（部分或完全），包括无法安全转移至浴室。",
        },
        "exoskeleton_considerations": (
            "非防水外骨骼需脱下后方可沐浴；评估患者独立脱/穿外骨骼能力。"
            "防水型外骨骼可在沐浴场景中提供站立支持。"
        ),
    },
    "grooming": {
        "max_score": 5,
        "label": "修饰",
        "descriptions": {
            5: "可独立完成洗脸、刷牙、梳头、刮胡子/化妆等全部修饰活动。",
            0: "需他人辅助完成个人卫生修饰。",
        },
        "exoskeleton_considerations": (
            "上肢外骨骼可提供手臂支撑以便进行面部修饰；"
            "洗手池高度需适配外骨骼坐立位。"
        ),
    },
    "dressing": {
        "max_score": 10,
        "label": "穿衣",
        "descriptions": {
            10: (
                "可独立完成全部穿衣活动（含扣扣子、拉拉链、穿鞋）。"
                "外骨骼穿着者需评估独立脱/穿外骨骼及衣物顺序能力。"
            ),
            5: (
                "需部分辅助（如复杂衣物处理、鞋袜穿着）。"
                "可在他人最小辅助下完成穿脱外骨骼及衣物。"
            ),
            0: "完全依赖他人辅助穿衣。",
        },
        "exoskeleton_considerations": (
            "衣物需适配外骨骼结构（如宽筒裤、开襟上衣）；"
            "穿衣顺序：先穿内衣/裤子 → 穿外骨骼 → 穿外衣。"
        ),
    },
    "bowels": {
        "max_score": 10,
        "label": "大便控制",
        "descriptions": {
            10: "完全自主控制排便，可独立使用通便措施（栓剂、灌肠等）。",
            5: "偶有失禁（< 每周1次），或需部分辅助使用通便措施。",
            0: "失禁频率 ≥ 每周1次，或完全依赖他人处理排便。",
        },
        "exoskeleton_considerations": (
            "外骨骼急救释放时间应 ≤ 30 秒，以确保紧急如厕需求；"
            "评估如厕转移时间是否满足肠道管理需求。"
        ),
    },
    "bladder": {
        "max_score": 10,
        "label": "小便控制",
        "descriptions": {
            10: "完全自主控制排尿（日/夜），可独立使用导尿管或尿袋管理。",
            5: "偶有失禁（< 每日1次），或需部分辅助使用导尿装置。",
            0: "失禁频率 ≥ 每日1次，或留置导尿管需他人管理。",
        },
        "exoskeleton_considerations": (
            "导尿管/尿袋需与外骨骼绑带兼容，避免管路压迫；"
            "外骨骼快速脱卸机制对于尿急患者尤为重要。"
        ),
    },
    "toilet_use": {
        "max_score": 10,
        "label": "如厕",
        "descriptions": {
            10: (
                "可独立完成如厕全过程（转移至马桶、清洁、整理衣物）。"
                "佩戴外骨骼时，可独立执行坐-站转移并完成如厕。"
            ),
            5: "需部分辅助（如转移、衣物整理），但可参与完成大部分动作。",
            0: "完全依赖他人辅助或使用便盆/尿布。",
        },
        "exoskeleton_considerations": (
            "外骨骼需具备「如厕模式」：膝关节解锁范围适配坐位深度，"
            "髋关节 ROM 保障坐-站转换；马桶高度建议加高。"
        ),
    },
    "transfers": {
        "max_score": 15,
        "label": "转移",
        "descriptions": {
            15: (
                "可完全独立进行床-椅-轮椅转移，包括轮椅刹车、扶手使用。"
                "佩戴外骨骼时，可独立完成坐-站-坐完整转移序列。"
            ),
            10: (
                "需最小辅助（口头提示或监护），或需辅助完成一处转移环节。"
                "外骨骼提供坐-站力矩辅助，但仍需他人监护确保安全。"
            ),
            5: "需中等量辅助（一人物理辅助），可部分参与转移动作。",
            0: "完全依赖他人完成转移（不能坐起，需二人辅助）。",
        },
        "exoskeleton_considerations": (
            "坐-站转移模式：膝关节锁定角度 90° → 0°，髋关节辅助力矩 ≥ 40% MVC；"
            "需评估床面/椅面高度与外骨骼几何兼容性。"
        ),
    },
    "mobility": {
        "max_score": 15,
        "label": "平地行走",
        "descriptions": {
            15: (
                "可独立行走至少 50 米（可用步行辅助具，但无需他人辅助）。"
                "佩戴外骨骼时，可独立完成 ≥ 50 米平地步行。"
            ),
            10: "需一人监护/最小辅助行走 ≥ 50 米。",
            5: "可操作轮椅/电动轮椅独立移动 ≥ 50 米（不适用行走时）。",
            0: "不能独立行走或操作轮椅 ≥ 50 米。",
        },
        "exoskeleton_considerations": (
            "外骨骼步态辅助模式（平地）：支撑相膝伸展锁定 + 摆动相屈膝辅助；"
            "行走距离 ≥ 50 米且站立平衡稳定方可评 15 分。"
        ),
    },
    "stairs": {
        "max_score": 10,
        "label": "上下楼梯",
        "descriptions": {
            10: (
                "可独立上下楼梯（可用扶手或辅助具）。"
                "佩戴外骨骼时，可完成至少一层楼（约 12 级台阶）独立上下。"
            ),
            5: "需他人辅助或监护上下楼梯。",
            0: "完全不能上下楼梯。",
        },
        "exoskeleton_considerations": (
            "楼梯模式：增强膝/踝蹬踏力矩、蹬离触发角度适配台阶高度；"
            "MET ≥ 3.5 时可考虑楼梯训练。"
        ),
    },
}

# ============================================================================ #
# Barthel 功能分类阈值
# ============================================================================ #

BARTHEL_CLASSIFICATION: Dict[str, Dict[str, Any]] = {
    "fully_independent": {"min": 95, "max": 100, "label": "完全独立", "level": 5},
    "mildly_dependent": {"min": 75, "max": 94, "label": "轻度依赖", "level": 4},
    "moderately_dependent": {"min": 50, "max": 74, "label": "中度依赖", "level": 3},
    "severely_dependent": {"min": 25, "max": 49, "label": "重度依赖", "level": 2},
    "totally_dependent": {"min": 0, "max": 24, "label": "完全依赖", "level": 1},
}

# ============================================================================ #
# 外骨骼特有 ADL 项目 — 扩展评估维度
# ============================================================================ #

EXOSKELETON_SPECIFIC_ADL: Dict[str, Dict[str, Any]] = {
    "donning_exoskeleton": {
        "max_score": 10,
        "label": "穿外骨骼",
        "descriptions": {
            10: (
                "可独立在 5 分钟内完成外骨骼穿戴，包括所有绑带/卡扣固定、"
                "传感器对齐、初始化上电及自检确认。"
            ),
            7: (
                "可独立完成穿戴但时间 > 5 分钟，或需口头提示完成某一步骤"
                "（如特定卡扣位置）。"
            ),
            4: "需一人最少辅助完成穿戴（如协助固定背侧绑带、对齐髋关节铰链）。",
            0: "完全依赖他人完成外骨骼穿戴。",
        },
    },
    "doffing_exoskeleton": {
        "max_score": 10,
        "label": "脱外骨骼",
        "descriptions": {
            10: (
                "可独立在 3 分钟内完成外骨骼脱卸，包括安全断电、"
                "卡扣解除、设备收纳或充电放置。"
            ),
            7: "可独立脱卸但时间 > 3 分钟，或需口头提示。",
            4: "需一人最少辅助完成脱卸。",
            0: "完全依赖他人完成脱卸。",
        },
    },
    "operating_exoskeleton_controls": {
        "max_score": 10,
        "label": "外骨骼操控",
        "descriptions": {
            10: (
                "可独立完成模式切换（站立/行走/坐下/楼梯），调整辅助等级，"
                "阅读显示屏信息并响应警报。"
            ),
            7: "可操作基本模式切换但无法调整辅助等级参数。",
            4: "仅可在指导下操作单一预设模式。",
            0: "完全不能操作外骨骼控制界面。",
        },
    },
    "transfers_with_exoskeleton": {
        "max_score": 15,
        "label": "佩戴外骨骼转移",
        "descriptions": {
            15: "可独立完成佩戴外骨骼的床-椅-马桶-车辆全套转移，无需他人辅助。",
            10: (
                "可完成大部分转移（床-椅、椅-马桶），但至少一处转移"
                "（如车辆转移）需辅助或监护。"
            ),
            5: "仅能完成一种佩戴外骨骼转移，其余转移需辅助。",
            0: "佩戴外骨骼时无法安全完成任何转移。",
        },
    },
    "community_ambulation_exoskeleton": {
        "max_score": 10,
        "label": "外骨骼社区行走",
        "descriptions": {
            10: (
                "可佩戴外骨骼在社区环境中独立行走 ≥ 300 米，"
                "包括不同地面（人行道、草地、坡道）、可上下路缘。"
            ),
            7: "可在社区中行走 100-300 米，但需监护或限于熟悉环境。",
            4: "仅可在室内或封闭环境中佩戴外骨骼行走。",
            0: "不能佩戴外骨骼在任何室外环境中行走。",
        },
    },
}

# ============================================================================ #
# 功能性移动评估标准 — 年龄/性别分层参考值
# ============================================================================ #

# Timed Up and Go (TUG) 参考值 (秒)
TUG_NORMATIVE: Dict[str, Any] = {
    "age_groups": {
        "60-69": {"mean_s": 8.1, "sd_s": 1.6, "fall_risk_threshold_s": 13.5},
        "70-79": {"mean_s": 9.2, "sd_s": 2.0, "fall_risk_threshold_s": 14.0},
        "80-89": {"mean_s": 11.3, "sd_s": 3.0, "fall_risk_threshold_s": 15.0},
        "90+": {"mean_s": 13.5, "sd_s": 4.0, "fall_risk_threshold_s": 16.0},
    },
    "default": {"mean_s": 10.0, "sd_s": 3.0, "fall_risk_threshold_s": 14.0},
    "mcid_seconds": 1.2,  # Minimal Clinically Important Difference
    "exoskeleton_note": (
        "外骨骼使用者 TUG 测试需考量：① 设备重量对站立启动的影响；"
        "② 转身半径因外骨骼宽度增大；③ 坐下阶段膝关节解锁延迟。"
    ),
}

# 6 分钟步行测试 (6MWT) 参考值 (米)
SIX_MWT_NORMATIVE: Dict[str, Any] = {
    "age_groups": {
        "60-69": {"male_mean_m": 570, "female_mean_m": 535, "sd_m": 85},
        "70-79": {"male_mean_m": 520, "female_mean_m": 470, "sd_m": 90},
        "80-89": {"male_mean_m": 450, "female_mean_m": 400, "sd_m": 95},
        "90+": {"male_mean_m": 380, "female_mean_m": 320, "sd_m": 100},
    },
    "default": {"mean_m": 500, "sd_m": 90},
    "mcid_meters": 30.0,     # Minimal Clinically Important Difference
    "exoskeleton_mcid_meters": 50.0,  # 外骨骼使用者 MCID (更高基线变异)
    "prediction_equation": {
        "male": "6MWD = 7.57 × height_cm − 5.02 × age_years − 1.76 × weight_kg − 309",
        "female": "6MWD = 2.11 × height_cm − 2.29 × age_years − 5.78 × weight_kg + 667",
    },
    "exoskeleton_note": (
        "外骨骼辅助下的 6MWT 可反映持续步行耐力；起步阶段扭矩辅助预热 "
        "（前 30 秒）可能使总距离偏长约 5-10%。建议测试前后记录 RPE 和生理消耗指数。"
    ),
}

# 10 米步行测试 (10MWT) 参考值 (m/s)
TEN_MWT_NORMATIVE: Dict[str, Any] = {
    "age_groups": {
        "60-69": {"comfortable_m_s": 1.35, "fast_m_s": 1.80, "sd_m_s": 0.25},
        "70-79": {"comfortable_m_s": 1.20, "fast_m_s": 1.60, "sd_m_s": 0.25},
        "80-89": {"comfortable_m_s": 1.00, "fast_m_s": 1.35, "sd_m_s": 0.28},
        "90+": {"comfortable_m_s": 0.80, "fast_m_s": 1.05, "sd_m_s": 0.30},
    },
    "default": {"comfortable_m_s": 1.20, "fast_m_s": 1.55, "sd_m_s": 0.27},
    "mcid_m_s": 0.10,  # Minimal Clinically Important Difference
    "exoskeleton_mcid_m_s": 0.15,
    "exoskeleton_note": (
        "外骨骼 10MWT 需设加速区（2 米）和减速区（2 米）以确保稳定步态；"
        "建议测试舒适速度和最大速度两种条件。"
    ),
}

# ============================================================================ #
# Berg 平衡量表 — 简化评定项目 (外骨骼场景)
# ============================================================================ #

BERG_BALANCE_ITEMS_SIMPLIFIED: Dict[str, Dict[str, Any]] = {
    "sitting_to_standing": {
        "max_score": 4,
        "label": "坐-站起立",
        "descriptions": {
            4: "无需使用手即可独立站起并稳定。",
            3: "需使用手协助（推扶手/撑大腿）但可独立站起。",
            2: "需多次尝试使用手方可站起。",
            1: "需最少辅助（他人或外骨骼最大力矩模式）方可站起。",
            0: "需中等或大量辅助方可站起。",
        },
        "exoskeleton_key": "膝关节解锁力矩 + 髋关节伸展辅助可提升评分。",
    },
    "standing_unsupported": {
        "max_score": 4,
        "label": "无支持站立",
        "descriptions": {
            4: "可安全独立站立 2 分钟。",
            3: "可在监护下站立 2 分钟。",
            2: "可无支持站立 30 秒。",
            1: "需多次尝试方可无支持站立 30 秒。",
            0: "不能无支持站立 30 秒。",
        },
        "exoskeleton_key": "外骨骼站立模式（膝锁定 + 髋伸展稳定）支持长时间站立。",
    },
    "sitting_unsupported": {
        "max_score": 4,
        "label": "无支持坐位",
        "descriptions": {
            4: "可安全独立坐 2 分钟。",
            3: "可在监护下坐 2 分钟。",
            2: "可无支持坐 30 秒。",
            1: "可无支持坐 10 秒。",
            0: "不能无支持坐 10 秒。",
        },
        "exoskeleton_key": "外骨骼坐位模式需调节膝关节角度以适配不同椅面高度。",
    },
    "transfers": {
        "max_score": 4,
        "label": "转移",
        "descriptions": {
            4: "可安全独立完成双向床-椅转移（最少用手）。",
            3: "需用手辅助但可安全完成双向转移。",
            2: "需口头提示或监护下完成转移。",
            1: "需一人辅助完成转移。",
            0: "需二人辅助或监护下完成转移。",
        },
        "exoskeleton_key": "佩戴外骨骼时的 180° 转身策略对转移安全至关重要。",
    },
    "standing_to_sitting": {
        "max_score": 4,
        "label": "站-坐下",
        "descriptions": {
            4: "可安全独立坐下（最少用手）。",
            3: "需用上肢控制下降动作方可安全坐下。",
            2: "用下肢后侧接触椅子控制下降，但下降不够流畅。",
            1: "可独立坐下但下降不受控（跌落）。",
            0: "需辅助方可坐下。",
        },
        "exoskeleton_key": "外骨骼离心控制：膝关节屈曲受控下降，力矩限速。",
    },
    "picking_up_object": {
        "max_score": 4,
        "label": "捡起物品",
        "descriptions": {
            4: "可安全独立从地板捡起小物品（如鞋子）。",
            3: "需监护下方可捡起物品。",
            2: "不能独立捡起但可伸手至距地面 2-5 厘米处（需外骨骼辅助平衡）。",
            1: "不能尝试，需监护，但可伸手至距地面 5-12 厘米处。",
            0: "完全不能尝试/需要辅助以防失平衡。",
        },
        "exoskeleton_key": "外骨骼屈髋 + 踝策略辅助；弯腰动作需足底压力中心前移补偿。",
    },
}

BERG_CLASSIFICATION: Dict[str, Dict[str, Any]] = {
    "high_fall_risk": {"min": 0, "max": 36, "label": "高跌倒风险", "total_max": 56},
    "medium_fall_risk": {"min": 37, "max": 45, "label": "中跌倒风险", "total_max": 56},
    "low_fall_risk": {"min": 46, "max": 56, "label": "低跌倒风险", "total_max": 56},
}

# ============================================================================ #
# 辅助器具类别定义
# ============================================================================ #

ASSISTIVE_DEVICE_CATEGORIES: Dict[str, Dict[str, Any]] = {
    "none": {"label": "无辅助器具", "met_multiplier": 0.0, "tug_penalty_s": 0.0},
    "cane_single_point": {"label": "单点手杖", "met_multiplier": 0.05, "tug_penalty_s": 2.0},
    "cane_quad": {"label": "四脚手杖", "met_multiplier": 0.07, "tug_penalty_s": 2.5},
    "crutches_axillary": {"label": "腋下拐杖(双侧)", "met_multiplier": 0.15, "tug_penalty_s": 4.0},
    "crutches_forearm": {"label": "前臂拐杖(双侧)", "met_multiplier": 0.12, "tug_penalty_s": 3.5},
    "walker_standard": {"label": "标准助行器", "met_multiplier": 0.10, "tug_penalty_s": 4.5},
    "walker_wheeled": {"label": "轮式助行器", "met_multiplier": 0.08, "tug_penalty_s": 3.0},
    "exoskeleton": {"label": "外骨骼辅助", "met_multiplier": 0.25, "tug_penalty_s": 0.0},
    "wheelchair_manual": {"label": "手动轮椅", "met_multiplier": 0.0, "tug_penalty_s": None},
    "wheelchair_powered": {"label": "电动轮椅", "met_multiplier": 0.0, "tug_penalty_s": None},
}

# ============================================================================ #
# 有意义的最小临床差异 (MCID) 阈值
# ============================================================================ #

MCID_THRESHOLDS: Dict[str, float] = {
    "barthel_total": 10.0,          # Barthel 总分 MCID
    "barthel_mobility": 2.0,        # 移动子项 MCID
    "barthel_transfers": 2.0,       # 转移子项 MCID
    "tug_seconds": -1.2,            # TUG MCID (减少 = 改善)
    "six_mwt_meters": 30.0,         # 6MWT MCID
    "ten_mwt_m_s": 0.10,            # 10MWT MCID
    "berg_total": 5.0,              # BBS 总分 MCID
    "exoskeleton_impact_pct": 15.0, # 外骨骼影响评分 MCID
}

# ============================================================================ #
# 数据类 — ADL 评估结果
# ============================================================================ #

@dataclass
class ADLAssessmentResult:
    """单次 ADL 评估的完整结果容器。"""

    assessment_id: str = ""
    patient_id: str = ""
    assessment_date_utc: str = ""
    assessment_type: str = ""  # "barthel" / "tug" / "6mwt" / "10mwt" / "berg" / "composite"

    # Barthel
    barthel_scores: Dict[str, int] = field(default_factory=dict)
    barthel_total: Optional[int] = None
    barthel_category: str = "未评估"

    # 外骨骼特有 ADL
    exoskeleton_adl_scores: Dict[str, int] = field(default_factory=dict)
    exoskeleton_adl_total: Optional[int] = None

    # 功能性移动
    tug_seconds: Optional[float] = None
    tug_fall_risk: str = ""
    six_mwt_meters: Optional[float] = None
    six_mwt_percent_predicted: Optional[float] = None
    ten_mwt_comfortable_m_s: Optional[float] = None
    ten_mwt_fast_m_s: Optional[float] = None

    # 平衡
    berg_scores: Dict[str, int] = field(default_factory=dict)
    berg_total: Optional[int] = None
    berg_fall_risk: str = ""

    # 外骨骼影响
    exoskeleton_impact: Optional[Dict[str, Any]] = None

    # 元数据
    assistive_device: str = "none"
    exoskeleton_type: str = ""  # "lower_limb", "upper_limb", "hybrid"
    exoskeleton_mode: str = ""  # "full_assist", "partial_assist", "passive", "off"
    notes: str = ""
    rater: str = ""

    # 建议
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典（适合 JSON 序列化）。"""
        return {
            "assessment_id": self.assessment_id,
            "patient_id": self.patient_id,
            "assessment_date_utc": self.assessment_date_utc,
            "assessment_type": self.assessment_type,
            "barthel_scores": self.barthel_scores,
            "barthel_total": self.barthel_total,
            "barthel_category": self.barthel_category,
            "exoskeleton_adl_scores": self.exoskeleton_adl_scores,
            "exoskeleton_adl_total": self.exoskeleton_adl_total,
            "tug_seconds": self.tug_seconds,
            "tug_fall_risk": self.tug_fall_risk,
            "six_mwt_meters": self.six_mwt_meters,
            "six_mwt_percent_predicted": self.six_mwt_percent_predicted,
            "ten_mwt_comfortable_m_s": self.ten_mwt_comfortable_m_s,
            "ten_mwt_fast_m_s": self.ten_mwt_fast_m_s,
            "berg_scores": self.berg_scores,
            "berg_total": self.berg_total,
            "berg_fall_risk": self.berg_fall_risk,
            "exoskeleton_impact": self.exoskeleton_impact,
            "assistive_device": self.assistive_device,
            "exoskeleton_type": self.exoskeleton_type,
            "exoskeleton_mode": self.exoskeleton_mode,
            "notes": self.notes,
            "rater": self.rater,
            "recommendations": self.recommendations,
        }


# ============================================================================ #
# ADLAssessor 类
# ============================================================================ #

class ADLAssessor:
    """日常生活活动能力评估器 — 面向外骨骼康复场景。

    提供 Barthel Index 评定、功能性移动测试、平衡评定、
    外骨骼影响量化及 ADL 训练建议的综合评估引擎。

    使用示例:
        assessor = ADLAssessor(use_exoskeleton_context=True)
        result = assessor.assess_barthel_index({
            "feeding": 10, "bathing": 5, "dressing": 5,
            "transfers": 10, "mobility": 10, "toilet_use": 7,
        })
    """

    def __init__(
        self,
        memory_system: Optional[Any] = None,
        settings: Optional[Any] = None,
        use_exoskeleton_context: bool = True,
    ) -> None:
        """初始化 ADL 评估器。

        Args:
            memory_system: MemorySystem 实例（用于持久化 ADL 评估结果）
            settings: Settings 配置实例
            use_exoskeleton_context: 是否启用外骨骼场景评分及特有项目。
        """
        self.memory_system = memory_system
        self.settings = settings
        self.use_exoskeleton_context = use_exoskeleton_context
        logger.info(
            "ADLAssessor 初始化完成 (外骨骼场景: %s)",
            "启用" if use_exoskeleton_context else "关闭",
        )

    # ------------------------------------------------------------------ #
    # Barthel Index 评定
    # ------------------------------------------------------------------ #

    def assess_barthel_index(
        self,
        patient_data: Dict[str, Any],
        include_exoskeleton_items: bool = True,
    ) -> Dict[str, Any]:
        """改良 Barthel Index 评定 (0-100 分)，含外骨骼场景化描述。

        对每个 ADL 项目进行评分，计算总分和分类，并识别缺损领域。
        可选包含外骨骼特有 ADL 项目（脱/穿外骨骼、操控、转移、社区行走）。

        Args:
            patient_data: 可选键：
                - barthel_scores: Dict[str, int] — 各项目评分 (可选)
                - exoskeleton_adl_scores: Dict[str, int] — 外骨骼 ADL 项目 (可选)
                - patient_id: str
                - assessor_notes: str
                - assistive_device: str — 辅助器具类别
                - exoskeleton_type: str
                - exoskeleton_mode: str
            include_exoskeleton_items: 是否包含外骨骼特有 ADL 项目评分。

        Returns:
            评估结果字典：
                - barthel_scores: 各项目评分
                - barthel_total: 总分 (0-100)
                - barthel_category: 功能分类
                - barthel_level: 功能等级 (1-5)
                - deficit_areas: 缺损领域列表
                - strengths: 功能保留较好的领域
                - exoskeleton_adl_total: 外骨骼 ADL 总分 (如适用)
                - item_details: 每项的详细描述和考量
                - total_max_possible: 最大可能分值
        """
        scores: Dict[str, int] = {}
        item_details: Dict[str, Dict[str, Any]] = {}

        # ---- 处理每个 Barthel 项目 ----
        for item_key, item_config in BARTHEL_ITEMS_DETAILED.items():
            raw_score = patient_data.get("barthel_scores", {}).get(
                item_key, patient_data.get(item_key)
            )
            validated_score = self._validate_score(
                raw_score, item_config["max_score"], item_key
            )
            scores[item_key] = validated_score

            # 构建项目详情
            detail = {
                "label": item_config["label"],
                "score": validated_score,
                "max_score": item_config["max_score"],
                "percentage": round(validated_score / item_config["max_score"] * 100, 1),
                "description": item_config["descriptions"].get(
                    validated_score,
                    item_config["descriptions"].get(
                        self._nearest_score_key(validated_score, item_config["descriptions"]),
                        "评分级别无描述",
                    ),
                ),
            }
            if self.use_exoskeleton_context:
                detail["exoskeleton_considerations"] = item_config.get(
                    "exoskeleton_considerations", ""
                )
            item_details[item_key] = detail

        # ---- 计算总分与分类 ----
        barthel_total = sum(scores.values())
        category, level = self._classify_barthel(barthel_total)

        # ---- 分析缺损与优势领域 ----
        deficit_areas, strengths = self._analyze_adl_profile(scores, BARTHEL_ITEMS_DETAILED)

        result: Dict[str, Any] = {
            "barthel_scores": scores,
            "barthel_total": barthel_total,
            "barthel_category": category,
            "barthel_level": level,
            "deficit_areas": deficit_areas,
            "strengths": strengths,
            "item_details": item_details,
            "total_max_possible": 100,
        }

        # ---- 外骨骼特有 ADL 项目 ----
        if include_exoskeleton_items and self.use_exoskeleton_context:
            exo_scores = self._assess_exoskeleton_adl_items(
                patient_data.get("exoskeleton_adl_scores", {}),
            )
            exo_total = sum(exo_scores.values()) if exo_scores else 0
            exo_max = sum(
                item["max_score"] for item in EXOSKELETON_SPECIFIC_ADL.values()
            )
            exo_item_details = self._build_exoskeleton_item_details(exo_scores)

            result.update({
                "exoskeleton_adl_scores": exo_scores,
                "exoskeleton_adl_total": exo_total,
                "exoskeleton_adl_max": exo_max,
                "exoskeleton_adl_percentage": (
                    round(exo_total / exo_max * 100, 1) if exo_max > 0 else 0.0
                ),
                "exoskeleton_item_details": exo_item_details,
            })

        # ---- 外骨骼综合影响描述 ----
        if self.use_exoskeleton_context:
            result["exoskeleton_impact_on_adl"] = self._describe_exoskeleton_impact(
                scores, result.get("exoskeleton_adl_scores", {})
            )

        return result

    def _validate_score(self, raw_score: Any, max_score: int, item_name: str) -> int:
        """校验和规范化单项评分。

        Args:
            raw_score: 原始评分值。
            max_score: 该项目最大分值。
            item_name: 项目名称（用于日志）。

        Returns:
            合法评分（整数，0 到 max_score 之间）。
        """
        if raw_score is None:
            logger.warning("ADL 项目 '%s' 评分为空，默认为 0", item_name)
            return 0

        try:
            score = int(raw_score)
        except (ValueError, TypeError):
            logger.warning(
                "ADL 项目 '%s' 评分无效: %s，默认为 0", item_name, raw_score
            )
            return 0

        if score < 0:
            logger.warning("ADL 项目 '%s' 评分为负 (%d)，钳制为 0", item_name, score)
            return 0
        if score > max_score:
            logger.warning(
                "ADL 项目 '%s' 评分超出最大值 (%d > %d)，钳制为 %d",
                item_name,
                score,
                max_score,
                max_score,
            )
            return max_score

        return score

    @staticmethod
    def _nearest_score_key(
        score: int, descriptions: Dict[int, str]
    ) -> int:
        """找到与给定分值最接近的描述键。

        用于当用户输入的非标准分值（如 8）时，查找最匹配的描述级别（如 10 或 5）。
        """
        if not descriptions:
            return score
        valid_keys = sorted(descriptions.keys())
        # 选择 >= score 的最小键，或最接近的
        for key in valid_keys:
            if key >= score:
                return key
        return valid_keys[-1]

    @staticmethod
    def _classify_barthel(total: int) -> Tuple[str, int]:
        """根据 Barthel 总分分类功能独立性等级。

        Returns:
            (类别标签, 功能等级 1-5)
        """
        for category_key, ranges in BARTHEL_CLASSIFICATION.items():
            if ranges["min"] <= total <= ranges["max"]:
                return ranges["label"], ranges["level"]
        return "未分类", 0

    @staticmethod
    def _analyze_adl_profile(
        scores: Dict[str, int],
        items_config: Dict[str, Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """分析 ADL 评分中的缺损领域和功能优势。

        Returns:
            (deficit_areas, strengths) — 各为包含详细信息的字典列表。
        """
        deficit_areas: List[Dict[str, Any]] = []
        strengths: List[Dict[str, Any]] = []

        for item_key, config in items_config.items():
            score = scores.get(item_key, 0)
            max_score = config["max_score"]
            pct = score / max_score * 100 if max_score > 0 else 100.0

            entry = {
                "item": item_key,
                "label": config.get("label", item_key),
                "score": score,
                "max_score": max_score,
                "percentage": round(pct, 1),
            }

            if pct < 60:
                entry["severity"] = (
                    "severe" if pct == 0 else "moderate" if pct < 35 else "mild"
                )
                deficit_areas.append(entry)
            elif pct >= 90:
                strengths.append(entry)

        # 按严重程度排序
        deficit_areas.sort(key=lambda x: x["percentage"])
        strengths.sort(key=lambda x: x["percentage"], reverse=True)

        return deficit_areas, strengths

    # ------------------------------------------------------------------ #
    # 外骨骼特有 ADL 项目评定
    # ------------------------------------------------------------------ #

    def _assess_exoskeleton_adl_items(
        self, scores: Dict[str, int]
    ) -> Dict[str, int]:
        """评定外骨骼特有 ADL 项目，校验并填充缺失评分。

        若某项目未提供评分，且 `use_exoskeleton_context` 为 True，
        则尝试从其他 Barthel 项目推断合理默认值。
        """
        validated: Dict[str, int] = {}

        for item_key, config in EXOSKELETON_SPECIFIC_ADL.items():
            raw = scores.get(item_key)
            max_s = config["max_score"]
            if raw is not None:
                validated[item_key] = self._validate_score(raw, max_s, item_key)
            else:
                # 未提供评分 — 标记为 0 (需评估) 并记录警告
                logger.warning(
                    "外骨骼 ADL 项目 '%s' (%s) 未提供评分，记为 0",
                    item_key,
                    config["label"],
                )
                validated[item_key] = 0

        return validated

    def _build_exoskeleton_item_details(
        self, scores: Dict[str, int]
    ) -> Dict[str, Dict[str, Any]]:
        """构建外骨骼 ADL 项目详细信息字典。"""
        details: Dict[str, Dict[str, Any]] = {}
        for item_key, config in EXOSKELETON_SPECIFIC_ADL.items():
            score = scores.get(item_key, 0)
            desc = config["descriptions"].get(
                score,
                config["descriptions"].get(
                    self._nearest_score_key(score, config["descriptions"]),
                    "无描述",
                ),
            )
            details[item_key] = {
                "label": config["label"],
                "score": score,
                "max_score": config["max_score"],
                "percentage": (
                    round(score / config["max_score"] * 100, 1)
                    if config["max_score"] > 0
                    else 0.0
                ),
                "description": desc,
            }
        return details

    @staticmethod
    def _describe_exoskeleton_impact(
        barthel_scores: Dict[str, int],
        exo_adl_scores: Dict[str, int],
    ) -> str:
        """生成外骨骼对 ADL 影响的中文描述。"""
        impacts: List[str] = []

        # 依据 Barthel 移动相关项目
        mobility_score = barthel_scores.get("mobility", 0)
        transfer_score = barthel_scores.get("transfers", 0)
        toilet_score = barthel_scores.get("toilet_use", 0)
        stairs_score = barthel_scores.get("stairs", 0)

        if mobility_score >= 15 and transfer_score >= 15:
            impacts.append(
                "外骨骼辅助下患者已实现独立行走与转移，ADL 移动域功能良好。"
            )
        elif mobility_score >= 10 or transfer_score >= 10:
            impacts.append(
                "外骨骼提供坐-站和行走辅助，显著减少转移和移动所需的他人帮助。"
            )
        else:
            impacts.append(
                "当前外骨骼辅助水平下转移和移动仍需较多人工辅助，"
                "建议增加坐-站辅助力矩并优化步态触发参数。"
            )

        if toilet_score >= 10:
            impacts.append(
                "外骨骼「如厕模式」有效支持独立如厕；马桶高度适配和外骨骼快速脱卸机制运行良好。"
            )
        elif toilet_score >= 5:
            impacts.append(
                "佩戴外骨骼如厕需部分辅助；建议提高马桶高度并增加坐-站力矩辅助。"
            )

        if stairs_score >= 10:
            impacts.append(
                "楼梯模式辅助显著，膝/踝协同蹬踏提升上下楼安全性。"
            )
        elif stairs_score >= 5:
            impacts.append(
                "上下楼梯仍需监护；建议启用「楼梯训练模式」增强蹬地辅助力矩。"
            )

        # 依据外骨骼特有 ADL
        donning = exo_adl_scores.get("donning_exoskeleton", 0)
        doffing = exo_adl_scores.get("doffing_exoskeleton", 0)
        controls = exo_adl_scores.get("operating_exoskeleton_controls", 0)
        community = exo_adl_scores.get("community_ambulation_exoskeleton", 0)

        if donning >= 7 and doffing >= 7:
            impacts.append("患者已可独立完成外骨骼穿脱，居家使用可行性良好。")
        elif donning < 4 or doffing < 4:
            impacts.append(
                "外骨骼穿脱依赖辅助；简化穿戴流程和更直观的卡扣设计可提升独立性。"
            )

        if controls >= 7:
            impacts.append("患者可独立操控外骨骼模式，设备操作训练达标。")
        else:
            impacts.append(
                "建议加强外骨骼操控训练（模式切换、紧急停止、辅助等级调整）。"
            )

        if community >= 7:
            impacts.append("社区行走能力初具，可逐步扩展户外活动范围。")
        else:
            impacts.append(
                "社区行走尚未达标；当前以室内环境步态训练为主。"
            )

        return "；".join(impacts) if impacts else "暂无充分数据描述外骨骼对 ADL 的影响。"

    # ------------------------------------------------------------------ #
    # 功能性移动评估
    # ------------------------------------------------------------------ #

    def assess_functional_mobility(
        self,
        patient_data: Dict[str, Any],
        assessment_type: str,
    ) -> Dict[str, Any]:
        """评估功能性移动能力。

        支持三种测试类型：
        - "tug": Timed Up and Go 测试
        - "6mwt": 6 分钟步行测试
        - "10mwt": 10 米步行测试

        Args:
            patient_data: 包含 age, sex, height_cm, weight_kg 等人口学数据
                          以及特定测试参数。
            assessment_type: 测试类型 ("tug" / "6mwt" / "10mwt")。

        Returns:
            评估结果字典，包含原始值、预测值百分比、解释和 MCID 对比。
        """
        assessment_type_lower = assessment_type.lower().strip()

        if assessment_type_lower == "tug":
            return self._assess_tug(patient_data)
        elif assessment_type_lower == "6mwt":
            return self._assess_six_mwt(patient_data)
        elif assessment_type_lower == "10mwt":
            return self._assess_ten_mwt(patient_data)
        else:
            logger.warning("未知的功能性移动评估类型: %s", assessment_type)
            return {
                "status": "error",
                "assessment_type": assessment_type,
                "error": f"不支持的评估类型 '{assessment_type}'。支持: tug, 6mwt, 10mwt",
            }

    def _assess_tug(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """Timed Up and Go 测试评估。"""
        tug_seconds = patient_data.get("tug_seconds")
        if tug_seconds is None:
            return {"status": "error", "error": "缺少 tug_seconds 参数"}

        try:
            tug_seconds = float(tug_seconds)
        except (ValueError, TypeError):
            return {"status": "error", "error": f"无效的 tug_seconds: {tug_seconds}"}

        age = patient_data.get("age", 70)
        sex = patient_data.get("sex", "").lower()
        assistive_device = patient_data.get("assistive_device", "none")
        exoskeleton_mode = patient_data.get("exoskeleton_mode", "")
        previous_tug = patient_data.get("previous_tug_seconds")

        # 选择年龄组参考值
        age_group = self._get_age_group(age)
        norms = TUG_NORMATIVE["age_groups"].get(
            age_group, TUG_NORMATIVE["default"]
        )

        # 计算 z 值和百分位
        z_score = (tug_seconds - norms["mean_s"]) / norms["sd_s"] if norms["sd_s"] > 0 else 0.0
        percentile = self._z_score_to_percentile(z_score)

        # 跌倒风险评估
        fall_risk_threshold = norms["fall_risk_threshold_s"]
        if tug_seconds >= fall_risk_threshold:
            fall_risk = "high"
        elif tug_seconds >= fall_risk_threshold - 2.0:
            fall_risk = "medium"
        else:
            fall_risk = "low"

        # 辅助器具修正
        device_info = ASSISTIVE_DEVICE_CATEGORIES.get(assistive_device, {})
        adjusted_tug = tug_seconds - device_info.get("tug_penalty_s", 0.0) if device_info.get("tug_penalty_s") is not None else tug_seconds

        # 变化分析
        change_info: Dict[str, Any] = {}
        if previous_tug is not None:
            delta = tug_seconds - float(previous_tug)
            mcid = TUG_NORMATIVE.get("mcid_seconds", 1.2)
            change_info = {
                "delta_seconds": round(delta, 2),
                "is_clinically_significant": abs(delta) >= mcid,
                "direction": "improved" if delta < 0 else "declined" if delta > 0 else "stable",
                "mcid_seconds": mcid,
            }

        result: Dict[str, Any] = {
            "assessment_type": "tug",
            "tug_seconds": tug_seconds,
            "adjusted_tug_seconds": round(adjusted_tug, 2),
            "age_group": age_group,
            "normative_mean_s": norms["mean_s"],
            "normative_sd_s": norms["sd_s"],
            "z_score": round(z_score, 2),
            "percentile": percentile,
            "fall_risk": fall_risk,
            "fall_risk_threshold_s": fall_risk_threshold,
            "assistive_device": assistive_device,
            "device_label": device_info.get("label", "未知"),
            "interpretation": self._interpret_tug(tug_seconds, age_group, fall_risk),
        }

        if change_info:
            result["change_from_previous"] = change_info

        if exoskeleton_mode:
            result["exoskeleton_mode"] = exoskeleton_mode
            result["exoskeleton_tug_note"] = TUG_NORMATIVE.get("exoskeleton_note", "")

        return result

    def _assess_six_mwt(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """6 分钟步行测试评估。"""
        distance_m = patient_data.get("six_mwt_meters")
        if distance_m is None:
            return {"status": "error", "error": "缺少 six_mwt_meters 参数"}

        try:
            distance_m = float(distance_m)
        except (ValueError, TypeError):
            return {"status": "error", "error": f"无效的 six_mwt_meters: {distance_m}"}

        age = patient_data.get("age", 70)
        sex = patient_data.get("sex", "male").lower()
        height_cm = patient_data.get("height_cm")
        weight_kg = patient_data.get("weight_kg")
        exoskeleton_mode = patient_data.get("exoskeleton_mode", "")
        previous_distance = patient_data.get("previous_six_mwt_meters")

        # 预测值计算
        predicted_distance = self._predict_six_mwt(sex, age, height_cm, weight_kg)
        percent_predicted = round(distance_m / predicted_distance * 100, 1) if predicted_distance > 0 else None

        # 年龄组参考值
        age_group = self._get_age_group(age)
        norms = SIX_MWT_NORMATIVE["age_groups"].get(
            age_group, SIX_MWT_NORMATIVE["default"]
        )
        sex_key = "male_mean_m" if sex in ("male", "m") else "female_mean_m"
        norm_mean = norms.get(sex_key, norms.get("male_mean_m", 500))
        norm_sd = norms.get("sd_m", 90)

        z_score = (distance_m - norm_mean) / norm_sd if norm_sd > 0 else 0.0

        # 功能分类
        if percent_predicted is not None:
            if percent_predicted >= 80:
                functional_level = "normal"
            elif percent_predicted >= 60:
                functional_level = "mildly_reduced"
            elif percent_predicted >= 40:
                functional_level = "moderately_reduced"
            else:
                functional_level = "severely_reduced"
        else:
            functional_level = "unclassified"

        # 变化分析
        change_info: Dict[str, Any] = {}
        if previous_distance is not None:
            delta = distance_m - float(previous_distance)
            mcid = (
                SIX_MWT_NORMATIVE.get("exoskeleton_mcid_meters", 50.0)
                if self.use_exoskeleton_context
                else SIX_MWT_NORMATIVE.get("mcid_meters", 30.0)
            )
            change_info = {
                "delta_meters": round(delta, 1),
                "is_clinically_significant": abs(delta) >= mcid,
                "direction": "improved" if delta > 0 else "declined" if delta < 0 else "stable",
                "mcid_meters": mcid,
            }

        result: Dict[str, Any] = {
            "assessment_type": "6mwt",
            "distance_meters": distance_m,
            "predicted_distance_meters": round(predicted_distance, 1),
            "percent_predicted": percent_predicted,
            "age_group": age_group,
            "normative_mean_m": norm_mean,
            "normative_sd_m": norm_sd,
            "z_score": round(z_score, 2),
            "functional_level": functional_level,
            "interpretation": self._interpret_six_mwt(
                distance_m, percent_predicted, functional_level
            ),
        }

        if change_info:
            result["change_from_previous"] = change_info

        if exoskeleton_mode:
            result["exoskeleton_mode"] = exoskeleton_mode
            result["exoskeleton_6mwt_note"] = SIX_MWT_NORMATIVE.get("exoskeleton_note", "")

        return result

    def _assess_ten_mwt(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """10 米步行测试评估。"""
        comfortable_speed = patient_data.get("ten_mwt_comfortable_m_s")
        fast_speed = patient_data.get("ten_mwt_fast_m_s")

        if comfortable_speed is None and fast_speed is None:
            return {"status": "error", "error": "缺少 ten_mwt_comfortable_m_s 和/或 ten_mwt_fast_m_s 参数"}

        age = patient_data.get("age", 70)
        exoskeleton_mode = patient_data.get("exoskeleton_mode", "")
        previous_comfortable = patient_data.get("previous_ten_mwt_comfortable_m_s")
        previous_fast = patient_data.get("previous_ten_mwt_fast_m_s")

        age_group = self._get_age_group(age)
        norms = TEN_MWT_NORMATIVE["age_groups"].get(
            age_group, TEN_MWT_NORMATIVE["default"]
        )

        result: Dict[str, Any] = {
            "assessment_type": "10mwt",
            "age_group": age_group,
            "normative_comfortable_m_s": norms["comfortable_m_s"],
            "normative_fast_m_s": norms["fast_m_s"],
            "normative_sd_m_s": norms["sd_m_s"],
        }

        # 舒适速度分析
        if comfortable_speed is not None:
            try:
                comfortable_speed = float(comfortable_speed)
            except (ValueError, TypeError):
                return {"status": "error", "error": f"无效 ten_mwt_comfortable_m_s: {comfortable_speed}"}

            pct_norm = round(comfortable_speed / norms["comfortable_m_s"] * 100, 1)
            z_score = (
                (comfortable_speed - norms["comfortable_m_s"]) / norms["sd_m_s"]
                if norms["sd_m_s"] > 0
                else 0.0
            )

            if pct_norm >= 80:
                speed_category = "community_ambulator"
            elif pct_norm >= 60:
                speed_category = "limited_community_ambulator"
            elif pct_norm >= 40:
                speed_category = "household_ambulator"
            else:
                speed_category = "minimal_ambulator"

            comfortable_result: Dict[str, Any] = {
                "speed_m_s": comfortable_speed,
                "speed_km_h": round(comfortable_speed * 3.6, 2),
                "percent_of_norm": pct_norm,
                "z_score": round(z_score, 2),
                "speed_category": speed_category,
                "interpretation": self._interpret_gait_speed(
                    comfortable_speed, speed_category
                ),
            }

            if previous_comfortable is not None:
                delta = comfortable_speed - float(previous_comfortable)
                mcid = (
                    TEN_MWT_NORMATIVE.get("exoskeleton_mcid_m_s", 0.15)
                    if self.use_exoskeleton_context
                    else TEN_MWT_NORMATIVE.get("mcid_m_s", 0.10)
                )
                comfortable_result["change_from_previous"] = {
                    "delta_m_s": round(delta, 3),
                    "is_clinically_significant": abs(delta) >= mcid,
                    "direction": (
                        "improved" if delta > 0
                        else "declined" if delta < 0
                        else "stable"
                    ),
                    "mcid_m_s": mcid,
                }

            result["comfortable_gait"] = comfortable_result

        # 快速速度分析
        if fast_speed is not None:
            try:
                fast_speed = float(fast_speed)
            except (ValueError, TypeError):
                return {"status": "error", "error": f"无效 ten_mwt_fast_m_s: {fast_speed}"}

            pct_norm_fast = round(fast_speed / norms["fast_m_s"] * 100, 1)
            fast_result: Dict[str, Any] = {
                "speed_m_s": fast_speed,
                "speed_km_h": round(fast_speed * 3.6, 2),
                "percent_of_norm_fast": pct_norm_fast,
            }

            if comfortable_speed is not None and comfortable_speed > 0:
                speed_ratio = fast_speed / comfortable_speed
                fast_result["speed_reserve_ratio"] = round(speed_ratio, 2)
                fast_result["speed_reserve_interpretation"] = (
                    "速度储备充足 (≥ 1.4)" if speed_ratio >= 1.4
                    else "速度储备一般 (1.15-1.4)" if speed_ratio >= 1.15
                    else "速度储备不足 (< 1.15)，提示社区行走能力受限"
                )

            if previous_fast is not None:
                delta_fast = fast_speed - float(previous_fast)
                mcid = (
                    TEN_MWT_NORMATIVE.get("exoskeleton_mcid_m_s", 0.15)
                    if self.use_exoskeleton_context
                    else TEN_MWT_NORMATIVE.get("mcid_m_s", 0.10)
                )
                fast_result["change_from_previous"] = {
                    "delta_m_s": round(delta_fast, 3),
                    "is_clinically_significant": abs(delta_fast) >= mcid,
                    "direction": (
                        "improved" if delta_fast > 0
                        else "declined" if delta_fast < 0
                        else "stable"
                    ),
                }

            result["fast_gait"] = fast_result

        if exoskeleton_mode:
            result["exoskeleton_mode"] = exoskeleton_mode
            result["exoskeleton_10mwt_note"] = TEN_MWT_NORMATIVE.get("exoskeleton_note", "")

        return result

    @staticmethod
    def _predict_six_mwt(
        sex: str,
        age: float,
        height_cm: Optional[float],
        weight_kg: Optional[float],
    ) -> float:
        """使用参考公式预测 6 分钟步行距离。"""
        h = height_cm if height_cm else 170.0
        w = weight_kg if weight_kg else 70.0
        a = max(40, min(100, age))

        if sex in ("male", "m"):
            predicted = 7.57 * h - 5.02 * a - 1.76 * w - 309
        else:
            predicted = 2.11 * h - 2.29 * a - 5.78 * w + 667

        # 低限保护
        return max(100.0, predicted)

    @staticmethod
    def _get_age_group(age: float) -> str:
        """将年龄映射到参考值年龄组。"""
        if age < 60:
            return "60-69"
        elif age < 70:
            return "60-69"
        elif age < 80:
            return "70-79"
        elif age < 90:
            return "80-89"
        else:
            return "90+"

    @staticmethod
    def _z_score_to_percentile(z: float) -> float:
        """将 z 值近似转换为百分位 (使用 Sigmoid 近似)。"""
        if z > 3.5:
            return 99.9
        if z < -3.5:
            return 0.1
        return round(1.0 / (1.0 + math.exp(-1.704 * z)) * 100.0, 1)

    # ---- 移动测试解释 ----

    @staticmethod
    def _interpret_tug(seconds: float, age_group: str, fall_risk: str) -> str:
        """生成 TUG 测试的中文临床解释。"""
        risk_text = {
            "high": "高跌倒风险 — 需立即干预",
            "medium": "中跌倒风险 — 需监护和训练",
            "low": "低跌倒风险 — 维持现有功能即可",
        }
        base = (
            f"TUG 完成时间 {seconds:.1f} 秒，年龄组 {age_group}。"
            f"{risk_text.get(fall_risk, '风险未分')}。"
        )
        if seconds > 20:
            base += " 移动能力严重受限，日常社区活动需辅助。"
        elif seconds > 14:
            base += " 移动能力受限，可进行室内步行但社区移动需辅助。"
        else:
            base += " 移动能力良好，可独立进行社区活动。"
        return base

    @staticmethod
    def _interpret_six_mwt(
        distance: float,
        percent_predicted: Optional[float],
        functional_level: str,
    ) -> str:
        """生成 6MWT 的中文临床解释。"""
        level_text = {
            "normal": "步行耐力正常",
            "mildly_reduced": "步行耐力轻度下降",
            "moderately_reduced": "步行耐力中度下降",
            "severely_reduced": "步行耐力严重下降",
            "unclassified": "未分类",
        }
        base = f"6 分钟步行距离 {distance:.1f} 米"
        if percent_predicted is not None:
            base += f"（预测值 {percent_predicted:.0f}%），{level_text.get(functional_level, '')}。"

        if distance < 200:
            base += " 步行耐力严重受限；日常室内活动可能需辅助，社区行走不具备条件。"
        elif distance < 350:
            base += " 步行耐力中度受限；可进行受限社区行走（短距离、平路）。"
        elif distance < 500:
            base += " 步行耐力轻度受限；大多数社区活动可独立完成。"
        else:
            base += " 步行耐力良好；社区活动无限制。"
        return base

    @staticmethod
    def _interpret_gait_speed(speed_m_s: float, category: str) -> str:
        """生成步速的中文临床解释。"""
        cat_text = {
            "community_ambulator": "社区行走者",
            "limited_community_ambulator": "受限社区行走者",
            "household_ambulator": "室内行走者",
            "minimal_ambulator": "最低限度行走者",
        }
        return (
            f"步速 {speed_m_s:.2f} m/s — {cat_text.get(category, category)}。"
        )

    # ------------------------------------------------------------------ #
    # Berg 平衡量表评定
    # ------------------------------------------------------------------ #

    def assess_balance(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """简化 Berg 平衡量表评定 (外骨骼场景适配版)。

        对 6 个核心 BBS 项目进行评分，计算总分并根据阈值分类跌倒风险。
        含外骨骼特有的平衡考量说明。

        Args:
            patient_data: 可选键：
                - berg_scores: Dict[str, int] — 各项目评分
                - use_exoskeleton_during_test: bool — 测试时是否佩戴外骨骼
                - previous_berg_total: int — 前次 BBS 总分 (用于比较)

        Returns:
            评估结果字典，包含总分、跌倒风险分类、项目详情和建议。
        """
        scores: Dict[str, int] = {}
        item_details: Dict[str, Dict[str, Any]] = {}
        use_exo = patient_data.get("use_exoskeleton_during_test", True)

        for item_key, config in BERG_BALANCE_ITEMS_SIMPLIFIED.items():
            raw = patient_data.get("berg_scores", {}).get(
                item_key, patient_data.get(item_key)
            )
            max_s = config["max_score"]
            validated = self._validate_score(raw, max_s, item_key)
            scores[item_key] = validated

            detail: Dict[str, Any] = {
                "label": config["label"],
                "score": validated,
                "max_score": max_s,
                "percentage": round(validated / max_s * 100, 1) if max_s > 0 else 0.0,
                "description": config["descriptions"].get(
                    validated,
                    config["descriptions"].get(
                        self._nearest_score_key(validated, config["descriptions"]),
                        "评分级别无描述",
                    ),
                ),
            }
            if self.use_exoskeleton_context and use_exo:
                detail["exoskeleton_note"] = config.get("exoskeleton_key", "")
            item_details[item_key] = detail

        berg_total = sum(scores.values())
        max_possible = sum(
            item["max_score"] for item in BERG_BALANCE_ITEMS_SIMPLIFIED.values()
        )

        # 跌倒风险分类
        fall_risk = self._classify_berg_fall_risk(berg_total)

        # 与上次对比
        change_info: Dict[str, Any] = {}
        previous_total = patient_data.get("previous_berg_total")
        if previous_total is not None:
            delta = berg_total - int(previous_total)
            mcid = MCID_THRESHOLDS["berg_total"]
            change_info = {
                "delta": delta,
                "is_clinically_significant": abs(delta) >= mcid,
                "direction": (
                    "improved" if delta > 0
                    else "declined" if delta < 0
                    else "stable"
                ),
                "mcid": mcid,
            }

        result: Dict[str, Any] = {
            "assessment_type": "berg_balance",
            "berg_scores": scores,
            "berg_total": berg_total,
            "berg_max_possible": max_possible,
            "berg_total_scaled_to_56": round(berg_total / max_possible * 56, 1),
            "fall_risk": fall_risk["label"],
            "fall_risk_level": fall_risk["level"],
            "item_details": item_details,
            "use_exoskeleton_during_test": use_exo,
            "interpretation": self._interpret_berg(berg_total, fall_risk),
        }

        if change_info:
            result["change_from_previous"] = change_info

        # 平衡训练建议
        result["balance_recommendations"] = self._generate_balance_recommendations(
            scores, berg_total
        )

        return result

    @staticmethod
    def _classify_berg_fall_risk(total: int) -> Dict[str, Any]:
        """根据 BBS 总分分类跌倒风险。"""
        max_possible = sum(
            item["max_score"] for item in BERG_BALANCE_ITEMS_SIMPLIFIED.values()
        )
        scaled = round(total / max_possible * 56, 1) if max_possible > 0 else 0.0

        for category_key, ranges in BERG_CLASSIFICATION.items():
            if ranges["min"] <= scaled <= ranges["max"]:
                return {"label": ranges["label"], "level": category_key, "scaled": scaled}
        return {"label": "未分类", "level": "unclassified", "scaled": scaled}

    @staticmethod
    def _interpret_berg(total: int, fall_risk: Dict[str, Any]) -> str:
        """生成 Berg 平衡量表的中文临床解释。"""
        max_s = sum(
            item["max_score"] for item in BERG_BALANCE_ITEMS_SIMPLIFIED.values()
        )
        scaled = fall_risk.get("scaled", 0)

        base = (
            f"Berg 平衡量表简化版评分 {total}/{max_s}（换算至全量表约 {scaled}/56）。"
            f"跌倒风险: {fall_risk['label']}。"
        )

        if scaled >= 46:
            base += " 平衡功能良好，可进行大多数日常活动。"
        elif scaled >= 37:
            base += " 平衡功能中等，建议在监护下进行转移和行走活动。"
        elif scaled >= 20:
            base += " 平衡功能显著受限，需辅助完成转移和行走。"
        else:
            base += " 平衡功能严重受损；轮椅为主要移动方式，转移需二人辅助。"
        return base

    @staticmethod
    def _generate_balance_recommendations(
        scores: Dict[str, int],
        total: int,
    ) -> List[str]:
        """基于 BBS 项目评分生成平衡训练建议。"""
        recommendations: List[str] = []

        # 坐-站起立
        if scores.get("sitting_to_standing", 4) <= 2:
            recommendations.append(
                "坐-站起立训练: 从加高座椅开始，逐步降低椅面高度；"
                "外骨骼启用最大力矩辅助模式。"
            )

        # 站立
        if scores.get("standing_unsupported", 4) <= 2:
            recommendations.append(
                "站立耐力训练: 每日练习独立站立，从 30 秒开始逐步递增；"
                "外骨骼膝锁定功能确保安全。"
            )

        # 转移
        if scores.get("transfers", 4) <= 2:
            recommendations.append(
                "转移训练: 强化 180° 转身策略，外骨骼重心投影练习；"
                "从床-椅双向转移开始。"
            )

        # 站-坐下
        if scores.get("standing_to_sitting", 4) <= 2:
            recommendations.append(
                "受控下降训练: 练习外骨骼离心屈膝控制；"
                "利用扶手或平行杠辅助直至可独立完成。"
            )

        # 捡物
        if scores.get("picking_up_object", 4) <= 2:
            recommendations.append(
                "功能性前屈训练: 在平行杠内练习弯腰拾物；"
                "外骨骼踝策略辅助维持平衡，逐步降低目标高度。"
            )

        if not recommendations:
            recommendations.append("平衡功能维持训练，每周至少 3 次。")

        return recommendations

    # ------------------------------------------------------------------ #
    # 外骨骼影响评分
    # ------------------------------------------------------------------ #

    def compute_exoskeleton_impact_score(
        self,
        adl_with: Dict[str, Any],
        adl_without: Dict[str, Any],
    ) -> Dict[str, Any]:
        """量化外骨骼对 ADL 表现的辅助效果。

        比较佩戴外骨骼和不佩戴外骨骼的 ADL 评分，计算影响分数，
        同时按 ADL 领域分解分析。

        Args:
            adl_with: 佩戴外骨骼时的评估结果 (来自 assess_barthel_index 的输出)。
            adl_without: 不佩戴外骨骼时的评估结果 (同样结构)。

        Returns:
            影响分析字典：
                - overall_impact_score: 综合外骨骼影响分数 (0-100)
                - impact_category: 影响分类 (transformative / substantial / moderate / minimal)
                - domain_impacts: 各 ADL 领域的对比分析
                - net_improvement_items: 改善项目数
                - key_benefits: 主要获益领域
                - limitations: 外骨骼辅助局限
                - bar_plot_data: 用于可视化的数据结构
        """
        barthel_with = adl_with.get("barthel_scores", {})
        barthel_without = adl_without.get("barthel_scores", {})

        # 逐个领域对比
        domain_impacts: Dict[str, Dict[str, Any]] = {}
        total_improvement_pct = 0.0
        n_improved = 0
        n_items = 0
        key_benefits: List[str] = []
        limitations: List[str] = []

        for item_key, config in BARTHEL_ITEMS_DETAILED.items():
            score_with = barthel_with.get(item_key, 0)
            score_without = barthel_without.get(item_key, 0)
            max_score = config["max_score"]
            n_items += 1

            delta = score_with - score_without
            delta_pct = delta / max_score * 100 if max_score > 0 else 0.0

            domain_impacts[item_key] = {
                "label": config["label"],
                "with_exoskeleton": score_with,
                "without_exoskeleton": score_without,
                "max_score": max_score,
                "delta": delta,
                "delta_percent": round(delta_pct, 1),
                "improvement": "improved" if delta > 0 else "declined" if delta < 0 else "unchanged",
            }

            if delta > 0:
                total_improvement_pct += delta_pct
                n_improved += 1
                if delta_pct >= 30:
                    key_benefits.append(
                        f"{config['label']}: 外骨骼改善 {delta_pct:.0f}% (从 {score_without} 到 {score_with})"
                    )
            elif delta < 0:
                limitations.append(
                    f"{config['label']}: 佩戴外骨骼评分下降 {abs(delta)} 分 "
                    f"({score_without} → {score_with})"
                )

        # 综合影响分数 (0-100)
        # 加权设计：改善项目百分比权重 0.6，平均改善幅度权重 0.4
        avg_improvement_pct = total_improvement_pct / n_items if n_items > 0 else 0.0
        improvement_rate = n_improved / n_items * 100 if n_items > 0 else 0.0
        overall_impact = round(improvement_rate * 0.6 + avg_improvement_pct * 2.5 * 0.4, 1)
        overall_impact = max(0.0, min(100.0, overall_impact))

        # 影响分类
        if overall_impact >= 50:
            impact_category = "transformative"
            category_label = "变革性影响 — 外骨骼从根本上改变了 ADL 自理水平"
        elif overall_impact >= 30:
            impact_category = "substantial"
            category_label = "实质性影响 — 外骨骼在多个关键领域显著改善功能"
        elif overall_impact >= 15:
            impact_category = "moderate"
            category_label = "中度影响 — 外骨骼在某些领域提供功能性增益"
        else:
            impact_category = "minimal"
            category_label = "微弱影响 — 外骨骼辅助效益有限，需优化参数或训练方案"

        # 外骨骼特有 ADL 对比
        exo_adl_with = adl_with.get("exoskeleton_adl_scores", {})
        exo_adl_without = adl_without.get("exoskeleton_adl_scores", {})
        exo_domain_impacts: Dict[str, Dict[str, Any]] = {}
        for item_key, config in EXOSKELETON_SPECIFIC_ADL.items():
            score_with = exo_adl_with.get(item_key, 0)
            score_without = exo_adl_without.get(item_key, 0)
            max_score = config["max_score"]
            delta = score_with - score_without
            exo_domain_impacts[item_key] = {
                "label": config["label"],
                "with_exoskeleton": score_with,
                "without_exoskeleton": score_without,
                "max_score": max_score,
                "delta": delta,
                "delta_percent": (
                    round(delta / max_score * 100, 1) if max_score > 0 else 0.0
                ),
            }

        # 构建可视化数据
        bar_plot_data = {
            "categories": [
                domain_impacts[k]["label"] for k in BARTHEL_ITEMS_DETAILED
            ],
            "with_exoskeleton": [
                domain_impacts[k]["with_exoskeleton"] for k in BARTHEL_ITEMS_DETAILED
            ],
            "without_exoskeleton": [
                domain_impacts[k]["without_exoskeleton"] for k in BARTHEL_ITEMS_DETAILED
            ],
            "max_scores": [
                domain_impacts[k]["max_score"] for k in BARTHEL_ITEMS_DETAILED
            ],
        }

        result: Dict[str, Any] = {
            "overall_impact_score": overall_impact,
            "impact_category": impact_category,
            "impact_category_label": category_label,
            "domain_impacts": domain_impacts,
            "exoskeleton_specific_domain_impacts": exo_domain_impacts,
            "items_improved": n_improved,
            "total_items": n_items,
            "improvement_rate_pct": round(improvement_rate, 1),
            "avg_improvement_per_item_pct": round(avg_improvement_pct, 1),
            "key_benefits": key_benefits,
            "limitations": limitations,
            "bar_plot_data": bar_plot_data,
        }

        # Barthel 总分对比
        total_with = barthel_with.get("_total") or sum(barthel_with.values()) if barthel_with else 0
        total_without = barthel_without.get("_total") or sum(barthel_without.values()) if barthel_without else 0
        result["barthel_with_exoskeleton"] = total_with
        result["barthel_without_exoskeleton"] = total_without
        result["barthel_delta"] = total_with - total_without

        return result

    # ------------------------------------------------------------------ #
    # ADL 训练建议生成
    # ------------------------------------------------------------------ #

    def generate_adl_recommendations(
        self,
        assessment_results: Dict[str, Any],
    ) -> List[str]:
        """基于评估结果生成 ADL 特定训练建议。

        综合分析 Barthel、外骨骼 ADL、功能性移动和平衡评估结果，
        生成分领域的个性化 ADL 训练建议列表。

        Args:
            assessment_results: 可包含以下键的字典 (均为可选):
                - barthel_scores / barthel_total
                - exoskeleton_adl_scores
                - balanced_assessment (Berg 结果)
                - mobility_assessment (TUG/6MWT/10MWT 结果)
                - exoskeleton_impact
                - exoskeleton_mode

        Returns:
            ADL 训练建议字符串列表，按优先级排序。
        """
        recommendations: List[str] = []
        barthel_scores = assessment_results.get("barthel_scores", {})
        barthel_total = assessment_results.get(
            "barthel_total", sum(barthel_scores.values()) if barthel_scores else 0
        )
        exo_adl = assessment_results.get("exoskeleton_adl_scores", {})
        berg_data = assessment_results.get("balance_assessment", {})
        mobility_data = assessment_results.get("mobility_assessment", {})
        exo_impact = assessment_results.get("exoskeleton_impact", {})
        exo_mode = assessment_results.get("exoskeleton_mode", "")

        # ---------- 转移训练 ----------
        transfer_score = barthel_scores.get("transfers", 0)
        if transfer_score < 15:
            if transfer_score <= 5:
                recommendations.append(
                    "[高优先级] 坐-站转移基础训练: 从高椅面 (50+ cm) 开始，"
                    "外骨骼膝/髋最大力矩辅助。每日 3 组 × 5 次。"
                )
            elif transfer_score <= 10:
                recommendations.append(
                    "[中优先级] 坐-站转移进阶训练: 降低椅面至标准高度 (45 cm)，"
                    "减少上肢辅助依赖。每日 3 组 × 8 次。"
                )
            else:
                recommendations.append(
                    "[低优先级] 多场景转移训练: "
                    "床↔椅、椅↔马桶、车辆转移。外骨骼 180° 转身策略练习。"
                )

        # ---------- 行走/移动训练 ----------
        mobility_score = barthel_scores.get("mobility", 0)
        if mobility_score < 15:
            if mobility_score <= 5:
                recommendations.append(
                    "[高优先级] 室内步行基础训练: 平行杠内往返步行，"
                    "距离从 5 米递增至 20 米。外骨骼平地步态模式。"
                )
            elif mobility_score <= 10:
                recommendations.append(
                    "[中优先级] 室内步行耐力训练: 目标连续步行 50 米，"
                    "配外骨骼防跌倒检测。每日至少 2 次。"
                )
            else:
                recommendations.append(
                    "[低优先级] 社区步行训练: 不同地面 (地毯、人行道、坡道) "
                    "行走，外骨骼模式自适应切换练习。"
                )

        # ---------- 上下楼梯 ----------
        stairs_score = barthel_scores.get("stairs", 0)
        if stairs_score < 10:
            if stairs_score == 0:
                recommendations.append(
                    "[条件性] 阶梯训练前需满足: MET ≥ 3.5、坐-站转移独立、"
                    "BBS 评分 ≥ 37。满足后方可启用外骨骼楼梯辅助模式。"
                )
            elif stairs_score <= 5:
                recommendations.append(
                    "[中优先级] 上下楼梯训练: 从 3 级台阶开始，使用扶手，"
                    "外骨骼蹬踏力矩增强模式。逐步增至一层楼。"
                )

        # ---------- 如厕 ----------
        toilet_score = barthel_scores.get("toilet_use", 0)
        if toilet_score < 7:
            recommendations.append(
                "[中优先级] 如厕 ADL 训练: 加高马桶座 (≥ 48 cm) + 扶手安装。"
                "外骨骼如厕模式练习: 坐-站转移 + 衣物管理。"
            )

        # ---------- 穿衣 ----------
        dressing_score = barthel_scores.get("dressing", 0)
        if dressing_score < 7:
            recommendations.append(
                "[中优先级] 穿衣 ADL 训练: 开襟上衣、宽筒裤适配外骨骼；"
                "练习穿衣顺序 (内衣 → 裤子 → 外骨骼 → 外衣)。"
                "辅助器具: 长柄穿衣钩、弹性鞋带。"
            )

        # ---------- 进食 ----------
        feeding_score = barthel_scores.get("feeding", 0)
        if feeding_score < 10:
            recommendations.append(
                "[低优先级] 进食 ADL 训练: 外骨骼坐姿桌面高度适配，"
                "上肢 ROM 受限者评估是否需要上肢外骨骼辅助。"
                "辅助器具: 防滑餐垫、加粗手柄餐具。"
            )

        # ---------- 外骨骼操控 ----------
        controls_score = exo_adl.get("operating_exoskeleton_controls", 0)
        if controls_score < 7:
            recommendations.append(
                "[中优先级] 外骨骼操控训练: 模式切换练习 (站/坐/行/楼梯)，"
                "紧急停止操作实训，辅助等级调节演练。每周至少 2 次。"
            )

        # ---------- 外骨骼穿脱 ----------
        donning_score = exo_adl.get("donning_exoskeleton", 0)
        doffing_score = exo_adl.get("doffing_exoskeleton", 0)
        if donning_score < 7 or doffing_score < 7:
            recommendations.append(
                "[中优先级] 外骨骼穿脱训练: 标准化穿脱流程练习 "
                "(绑带→卡扣→传感器对齐→上电→自检)。"
                "目标: 穿戴 < 5 分钟, 脱卸 < 3 分钟。"
            )

        # ---------- 社区行走 ----------
        community_score = exo_adl.get("community_ambulation_exoskeleton", 0)
        if community_score < 7 and mobility_score >= 10:
            recommendations.append(
                "[低优先级] 社区行走进阶训练: 从医院走廊→医院广场→社区人行道，"
                "逐步扩展户外活动范围。需外骨骼社区模式 (地形自适应)。"
            )

        # ---------- 平衡训练 ----------
        berg_total = berg_data.get("berg_total", 0)
        if berg_total > 0:
            berg_max = sum(
                item["max_score"] for item in BERG_BALANCE_ITEMS_SIMPLIFIED.values()
            )
            berg_scaled = berg_total / berg_max * 56 if berg_max > 0 else 0
            if berg_scaled < 37:
                recommendations.append(
                    "[高优先级] 平衡功能训练: 坐位/站立重心转移、单腿站立 "
                    "(外骨骼锁定对侧)、功能性前屈拾物。每周 5 次。"
                )
            elif berg_scaled < 46:
                recommendations.append(
                    "[中优先级] 平衡维持训练: 动态平衡挑战 (软垫站立、"
                    "转身移动)、外骨骼踝策略反应训练。"
                )

        # ---------- 功能性移动训练 ----------
        if mobility_data:
            mobility_type = mobility_data.get("assessment_type", "")
            if mobility_type == "tug":
                tug_seconds = mobility_data.get("tug_seconds", 0)
                if tug_seconds >= 14:
                    recommendations.append(
                        "[中优先级] TUG 改善训练: 坐-站启动速度、转身步幅协调、"
                        "坐下受控减速。每周评估进展，目标 TUG < 14 秒。"
                    )
            elif mobility_type == "6mwt":
                distance = mobility_data.get("distance_meters", 0)
                if distance < 350:
                    recommendations.append(
                        "[中优先级] 步行耐力训练: 间歇步行方案 "
                        "(步行 3 分钟 + 休息 1 分钟 × 6 组)，"
                        "每周 3-5 次，逐步增加持续步行时间。"
                    )

        # ---------- 外骨骼参数优化 ----------

        if exo_impact and exo_impact.get("impact_category") in ("minimal",):
            recommendations.append(
                "[高优先级] 外骨骼参数重评估: 当前外骨骼 ADL 辅助效益有限，"
                "建议: (1) 重测未佩戴外骨骼的 ADL 基线；"
                "(2) 检查关节扭矩辅助是否匹配缺损模式；"
                "(3) 评估 ROM 限制是否过度保守。"
            )

        # ---------- 环境改造 ----------
        if barthel_total < 60:
            recommendations.append(
                "[环境改造] 家居环境评估: "
                "加高马桶座、浴室扶手、床头护栏、消除地面障碍。"
            )

        # ---------- 照护者教育 ----------
        if barthel_total < 75:
            recommendations.append(
                "[照护者教育] 培训照护者: "
                "正确的转移辅助技术、外骨骼紧急脱卸程序、"
                "鼓励患者最大自主参与 ADL。"
            )

        # 无特定建议时的通用方案
        if not recommendations:
            recommendations.append(
                "[维持] 当前 ADL 功能良好，维持现有外骨骼辅助模式和日常训练方案。"
                "每 2-4 周重评一次 ADL 功能。"
            )

        return recommendations

    # ------------------------------------------------------------------ #
    # 时序进展追踪
    # ------------------------------------------------------------------ #

    def track_adl_progress(
        self,
        historical_assessments: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """时序 ADL 进展追踪 — 对比多次 ADL 评估，计算有意义的变化。

        Args:
            historical_assessments: ADL 评估结果列表 (按时间升序)。
                每个元素应至少包含 "barthel_total" 或 "barthel_scores"，
                以及可选的时间戳键 "assessment_date_utc"。
                建议使用 `ADLAssessmentResult.to_dict()` 输出。

        Returns:
            进展报告字典：
                - trend: 趋势方向 ("improving" / "declining" / "stable" / "fluctuating")
                - total_change: 首次到最后一次的变化
                - mcid_achieved: 是否达到 MCID
                - trajectory: 每次评估的汇总数据
                - velocity: 每项的变化速率 (分/周)
                - estimated_time_to_target: 预估达到目标 Barthel 的时间
                - domain_trends: 各项 ADL 领域的趋势
        """
        if not historical_assessments:
            return {"status": "error", "error": "无历史评估数据"}

        if len(historical_assessments) < 2:
            return {
                "status": "insufficient_data",
                "message": "至少需要 2 次评估方可计算进展趋势",
                "n_assessments": len(historical_assessments),
            }

        # ---- 抽取评分数列 ----
        dates: List[str] = []
        barthel_totals: List[float] = []
        exo_adl_totals: List[float] = []
        domain_series: Dict[str, List[int]] = {
            key: [] for key in BARTHEL_ITEMS_DETAILED
        }

        for i, assessment in enumerate(historical_assessments):
            date = assessment.get(
                "assessment_date_utc",
                assessment.get("date", f"assessment_{i + 1}"),
            )
            dates.append(str(date))

            # Barthel 总分
            bt = assessment.get("barthel_total")
            if bt is None:
                scores = assessment.get("barthel_scores", {})
                bt = sum(scores.values()) if scores else 0
            barthel_totals.append(float(bt))

            # 外骨骼 ADL 总分
            eat = assessment.get("exoskeleton_adl_total")
            if eat is None:
                exo_scores = assessment.get("exoskeleton_adl_scores", {})
                eat = sum(exo_scores.values()) if exo_scores else 0
            exo_adl_totals.append(float(eat))

            # 领域分数
            scores = assessment.get("barthel_scores", {})
            for key in BARTHEL_ITEMS_DETAILED:
                domain_series[key].append(scores.get(key, 0))

        # ---- 整体趋势分析 ----
        n = len(barthel_totals)
        first = barthel_totals[0]
        last = barthel_totals[-1]
        total_change = last - first

        # 趋势方向判定 (结合回归和方向稳定性)
        trend_direction, trend_confidence = self._determine_trend(barthel_totals)

        # MCID 达成
        mcid = MCID_THRESHOLDS["barthel_total"]
        mcid_achieved = total_change >= mcid

        # 变化速率
        if n >= 2 and dates:
            try:
                # 尝试解析日期，失败则假定均匀间隔
                total_days = self._estimate_days_between(dates[0], dates[-1])
                if total_days is None:
                    total_days = (n - 1) * 7  # 默认每周评估一次
            except Exception:
                total_days = (n - 1) * 7

            total_weeks = max(1, total_days / 7)
            velocity_per_week = total_change / total_weeks
        else:
            velocity_per_week = 0.0
            total_weeks = 0.0

        # ---- 各领域趋势 ----
        domain_trends: Dict[str, Dict[str, Any]] = {}
        for domain_key, series in domain_series.items():
            if len(series) >= 2:
                d_first = series[0]
                d_last = series[-1]
                d_delta = d_last - d_first
                d_trend, _ = self._determine_trend([float(s) for s in series])
                config = BARTHEL_ITEMS_DETAILED.get(domain_key, {})
                domain_trends[domain_key] = {
                    "label": config.get("label", domain_key),
                    "max_score": config.get("max_score", 0),
                    "first": d_first,
                    "last": d_last,
                    "delta": d_delta,
                    "delta_percent": (
                        round(d_delta / config["max_score"] * 100, 1)
                        if config.get("max_score", 0) > 0
                        else 0.0
                    ),
                    "trend": d_trend,
                    "values": series,
                }

        # ---- 轨迹构建 ----
        trajectory = []
        for i in range(n):
            entry: Dict[str, Any] = {
                "index": i,
                "date": dates[i] if i < len(dates) else f"assessment_{i + 1}",
                "barthel_total": barthel_totals[i],
                "exoskeleton_adl_total": exo_adl_totals[i] if i < len(exo_adl_totals) else None,
            }
            if i > 0:
                entry["delta_from_previous"] = barthel_totals[i] - barthel_totals[i - 1]
            trajectory.append(entry)

        # ---- 预估达到目标时间 ----
        target_barthel = 85  # 轻度依赖阈值
        estimated_time_to_target: Optional[Dict[str, Any]] = None
        if last < target_barthel and velocity_per_week > 0.5:
            weeks_to_target = (target_barthel - last) / velocity_per_week
            estimated_time_to_target = {
                "target_barthel": target_barthel,
                "current_barthel": round(last),
                "weeks_to_target": round(weeks_to_target, 1),
                "estimated_date": (
                    f"约 {weeks_to_target:.0f} 周后"
                    if weeks_to_target < 52
                    else f"约 {weeks_to_target / 4:.0f} 月后"
                ),
                "feasibility": (
                    "likely" if weeks_to_target < 12
                    else "possible" if weeks_to_target < 26
                    else "requires_sustained_progress"
                ),
            }

        # ---- 波动性分析 ----
        volatility = self._compute_volatility(barthel_totals)

        return {
            "status": "complete",
            "n_assessments": n,
            "date_range_start": dates[0],
            "date_range_end": dates[-1] if len(dates) > 1 else dates[0],
            "trend_direction": trend_direction,
            "trend_confidence": trend_confidence,
            "total_change": total_change,
            "mcid": mcid,
            "mcid_achieved": mcid_achieved,
            "velocity_per_week": round(velocity_per_week, 2),
            "total_weeks_observed": round(total_weeks, 1),
            "volatility_score": volatility,
            "trajectory": trajectory,
            "domain_trends": domain_trends,
            "estimated_time_to_target": estimated_time_to_target,
            "interpretation": self._interpret_progress(
                trend_direction, total_change, mcid_achieved, velocity_per_week, volatility
            ),
        }

    @staticmethod
    def _determine_trend(values: List[float]) -> Tuple[str, str]:
        """基于数列判定趋势方向和置信度。

        Returns:
            (trend_direction: improving/declining/stable/fluctuating,
             confidence: high/medium/low)
        """
        if len(values) < 2:
            return ("stable", "low")

        n = len(values)

        # 简易线性回归斜率
        x_mean = (n - 1) / 2.0
        y_mean = statistics.mean(values)
        numerator = sum(
            (i - x_mean) * (values[i] - y_mean) for i in range(n)
        )
        denominator = sum((i - x_mean) ** 2 for i in range(n))

        if denominator == 0:
            slope = 0.0
        else:
            slope = numerator / denominator

        # 总变化
        total_delta = values[-1] - values[0]

        # 方向变更次数
        direction_changes = 0
        for i in range(2, n):
            prev_delta = values[i - 1] - values[i - 2]
            curr_delta = values[i] - values[i - 1]
            if (prev_delta > 0 and curr_delta < 0) or (prev_delta < 0 and curr_delta > 0):
                direction_changes += 1

        volatility_ratio = direction_changes / max(1, n - 2)

        # 判定
        if volatility_ratio > 0.6:
            trend = "fluctuating"
            confidence = "low"
        elif abs(total_delta) < 2:
            trend = "stable"
            confidence = "high" if volatility_ratio < 0.3 else "medium"
        elif total_delta > 0:
            trend = "improving"
            confidence = "high" if slope > 0.5 and volatility_ratio < 0.3 else "medium"
        else:
            trend = "declining"
            confidence = "high" if slope < -0.5 and volatility_ratio < 0.3 else "medium"

        return trend, confidence

    @staticmethod
    def _compute_volatility(values: List[float]) -> float:
        """计算数据序列的波动性 (变异系数，0-100)。"""
        if len(values) < 2:
            return 0.0
        mean_val = statistics.mean(values)
        if mean_val == 0:
            return 0.0
        try:
            stdev = statistics.stdev(values)
        except statistics.StatisticsError:
            return 0.0
        cv = stdev / abs(mean_val) * 100
        return round(min(100, cv), 1)

    @staticmethod
    def _estimate_days_between(date_str_1: str, date_str_2: str) -> Optional[float]:
        """尝试从 ISO 格式日期字符串估算天数差。"""
        try:
            dt1 = datetime.fromisoformat(date_str_1.replace("Z", "+00:00"))
            dt2 = datetime.fromisoformat(date_str_2.replace("Z", "+00:00"))
            return abs((dt2 - dt1).total_seconds()) / 86400.0
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _interpret_progress(
        trend: str,
        total_change: float,
        mcid_achieved: bool,
        velocity: float,
        volatility: float,
    ) -> str:
        """生成进展中文解释。"""
        parts: List[str] = []

        if trend == "improving":
            parts.append("ADL 功能呈持续改善趋势")
            if mcid_achieved:
                parts.append(
                    f"且已达到最小临床重要差异 (MCID = {MCID_THRESHOLDS['barthel_total']} 分)"
                )
            if velocity > 3:
                parts.append(f"，改善速度较快 (约 {velocity:.1f} 分/周)")
            elif velocity > 0:
                parts.append(f"，改善速度适中 (约 {velocity:.1f} 分/周)")
        elif trend == "declining":
            parts.append("ADL 功能呈下降趋势，需重新评估外骨骼参数和训练方案")
        elif trend == "fluctuating":
            parts.append(
                "ADL 功能波动较大，提示功能状态不稳定，"
                "建议评估医学稳定性、疼痛及疲劳因素"
            )
        else:
            parts.append("ADL 功能稳定，无明显变化")

        if volatility > 20:
            parts.append("。注意: 评分波动性较高，建议增加评估频率以确认趋势")

        if total_change > 0 and not mcid_achieved:
            parts.append(
                f"。当前改善 {total_change:.0f} 分尚未达到 MCID "
                f"({MCID_THRESHOLDS['barthel_total']} 分)，需继续训练"
            )

        return "".join(parts) + "。"

    # ------------------------------------------------------------------ #
    # 综合评估报告
    # ------------------------------------------------------------------ #

    def generate_comprehensive_report(
        self,
        patient_id: str,
        barthel_result: Dict[str, Any],
        mobility_result: Optional[Dict[str, Any]] = None,
        balance_result: Optional[Dict[str, Any]] = None,
        exoskeleton_impact: Optional[Dict[str, Any]] = None,
        progress_data: Optional[Dict[str, Any]] = None,
    ) -> ADLAssessmentResult:
        """生成综合 ADL 评估结果容器。

        聚合各项评估输出，生成统一的 ADLAssessmentResult 数据类实例，
        附带综合建议。

        Args:
            patient_id: 患者标识。
            barthel_result: assess_barthel_index 的输出。
            mobility_result: assess_functional_mobility 的输出 (可选)。
            balance_result: assess_balance 的输出 (可选)。
            exoskeleton_impact: compute_exoskeleton_impact_score 的输出 (可选)。
            progress_data: track_adl_progress 的输出 (可选)。

        Returns:
            ADLAssessmentResult 数据类实例，包含所有可用信息。
        """
        now_utc = datetime.now(timezone.utc).isoformat()

        result = ADLAssessmentResult(
            assessment_id=f"ADL-{patient_id}-{now_utc[:19]}",
            patient_id=patient_id,
            assessment_date_utc=now_utc,
            assessment_type="composite",
        )

        # 填充 Barthel 数据
        if barthel_result:
            result.barthel_scores = barthel_result.get("barthel_scores", {})
            result.barthel_total = barthel_result.get("barthel_total")
            result.barthel_category = barthel_result.get("barthel_category", "")
            result.exoskeleton_adl_scores = barthel_result.get(
                "exoskeleton_adl_scores", {}
            )
            result.exoskeleton_adl_total = barthel_result.get("exoskeleton_adl_total")

        # 填充功能性移动数据
        if mobility_result:
            mt = mobility_result.get("assessment_type", "")
            if mt == "tug":
                result.tug_seconds = mobility_result.get("tug_seconds")
                result.tug_fall_risk = mobility_result.get("fall_risk", "")
            elif mt == "6mwt":
                result.six_mwt_meters = mobility_result.get("distance_meters")
                result.six_mwt_percent_predicted = mobility_result.get(
                    "percent_predicted"
                )
            elif mt == "10mwt":
                cg = mobility_result.get("comfortable_gait", {})
                fg = mobility_result.get("fast_gait", {})
                result.ten_mwt_comfortable_m_s = cg.get("speed_m_s")
                result.ten_mwt_fast_m_s = fg.get("speed_m_s")

        # 填充平衡数据
        if balance_result:
            result.berg_scores = balance_result.get("berg_scores", {})
            result.berg_total = balance_result.get("berg_total")
            result.berg_fall_risk = balance_result.get("fall_risk", "")

        # 填充外骨骼影响
        if exoskeleton_impact:
            result.exoskeleton_impact = exoskeleton_impact

        # 生成综合建议
        recommendations_input: Dict[str, Any] = {
            "barthel_scores": result.barthel_scores,
            "barthel_total": result.barthel_total,
            "exoskeleton_adl_scores": result.exoskeleton_adl_scores,
            "balance_assessment": {
                "berg_total": result.berg_total,
                "berg_scores": result.berg_scores,
            },
            "exoskeleton_impact": result.exoskeleton_impact,
        }
        if mobility_result:
            recommendations_input["mobility_assessment"] = mobility_result

        result.recommendations = self.generate_adl_recommendations(recommendations_input)

        if progress_data:
            result.notes = (
                f"趋势: {progress_data.get('trend_direction', 'N/A')}, "
                f"变化: {progress_data.get('total_change', 'N/A')}分, "
                f"MCID达成: {progress_data.get('mcid_achieved', False)}"
            )

        return result

    # ------------------------------------------------------------------ #
    # 全项 ADL 评定
    # ------------------------------------------------------------------ #

    def assess_full_adl(
        self,
        patient_id: str,
        observations: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """执行全项 ADL 评定：Barthel + 功能性移动 + 平衡。

        Args:
            patient_id: 患者ID
            observations: 包含各评定子项的观察数据

        Returns:
            综合评定结果，包含 barthel, mobility, balance 三个子结果
        """
        if observations is None:
            observations = {}
        result: Dict[str, Any] = {
            "status": "success",
            "assessment_type": "full_adl",
            "patient_id": patient_id,
        }
        # Barthel Index
        try:
            barthel = self.assess_barthel_index(observations)
            result["barthel"] = barthel
            result["barthel_score"] = barthel.get("total_score")
        except Exception as e:
            logger.warning("Barthel 评定失败: %s", e)
            result["barthel_error"] = str(e)

        # 功能性移动 (TUG 作为默认)
        try:
            tug = self.assess_functional_mobility(observations, "tug")
            result["tug"] = tug
        except Exception as e:
            logger.warning("TUG 评定失败: %s", e)
            result["tug_error"] = str(e)

        # 平衡 (Berg)
        try:
            balance = self.assess_balance(observations)
            result["balance"] = balance
        except Exception as e:
            logger.warning("Berg 平衡评定失败: %s", e)
            result["balance_error"] = str(e)

        return result

    # ------------------------------------------------------------------ #
    # 便捷适配方法 — 供 web_app 和 rehab_socketio 调用
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        patient_id: str,
        assessment_type: str = "barthel",
        observations: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """适配方法：执行指定类型的 ADL 评估。

        供 web_app.py 的 /api/rehab/adl_assessment 端点和
        rehab_socketio.py 的 rehab_request_adl_assessment 事件调用。

        Args:
            patient_id: 患者 ID
            assessment_type: 评估类型
                - "barthel": Barthel Index 评估
                - "tug": Timed Up and Go 测试
                - "6mwt": 6分钟步行测试
                - "10mwt": 10米步行测试
                - "berg": Berg 平衡量表
                - "full_adl": 完整 ADL 综合评估
            observations: 观测数据字典

        Returns:
            评估结果字典
        """
        observations = observations or {}
        result: Dict[str, Any]

        if assessment_type == "barthel":
            result = self.assess_barthel_index(observations)
        elif assessment_type == "tug":
            result = self.assess_functional_mobility(observations, "tug")
        elif assessment_type == "6mwt":
            result = self.assess_functional_mobility(observations, "6mwt")
        elif assessment_type == "10mwt":
            result = self.assess_functional_mobility(observations, "10mwt")
        elif assessment_type == "berg":
            result = self.assess_balance(observations)
        elif assessment_type == "full_adl":
            result = self.assess_full_adl(patient_id, observations)
        else:
            return {
                "status": "error",
                "message": f"未知评估类型: {assessment_type!r}",
                "available_types": ["barthel", "tug", "6mwt", "10mwt", "berg", "full_adl"],
            }

        result.setdefault("patient_id", patient_id)
        result.setdefault("assessment_type", assessment_type)
        return result

    def save_assessment(
        self,
        patient_id: str,
        assessment_type: str = "barthel",
        score: Optional[float] = None,
        items: Optional[Dict[str, Any]] = None,
        assessor_name: str = "",
    ) -> Dict[str, Any]:
        """将 ADL 评估结果持久化到 MemorySystem。

        供 web_app.py 的 /api/rehab/save_adl 端点调用。

        Args:
            patient_id: 患者 ID
            assessment_type: 评估类型
            score: 总评分
            items: 各项目得分详情
            assessor_name: 评估者姓名

        Returns:
            保存结果字典
        """
        import uuid as _uuid
        from datetime import datetime as _dt, timezone as _tz

        assessment_record = {
            "id": str(_uuid.uuid4()),
            "patient_id": patient_id,
            "assessment_type": assessment_type,
            "score": score,
            "items": items or {},
            "assessor_name": assessor_name,
            "saved_at": _dt.now(_tz.utc).isoformat(),
        }

        saved = False
        if self.memory_system:
            try:
                self.memory_system.save_data(
                    f"adl_assessment:{patient_id}", assessment_record
                )
                saved = True
                logger.info(
                    "ADL 评估已保存: patient=%s, type=%s, score=%s",
                    patient_id, assessment_type, score,
                )
            except Exception as e:
                logger.error("保存 ADL 评估失败: %s", e)

        return {
            "status": "saved" if saved else "not_persisted",
            "assessment_id": assessment_record["id"],
            "patient_id": patient_id,
            "assessment_type": assessment_type,
            "score": score,
        }


# ============================================================================ #
# 便捷函数
# ============================================================================ #

def create_adl_assessor(
    use_exoskeleton_context: bool = True,
) -> ADLAssessor:
    """工厂函数：创建 ADLAssessor 实例。

    Args:
        use_exoskeleton_context: 是否启用外骨骼场景评分。

    Returns:
        配置完成的 ADLAssessor 实例。
    """
    return ADLAssessor(use_exoskeleton_context=use_exoskeleton_context)


def quick_barthel(
    scores: Dict[str, int],
    include_exoskeleton_items: bool = False,
) -> Dict[str, Any]:
    """便捷函数：快速评估 Barthel Index。

    Args:
        scores: 项目评分字典。
        include_exoskeleton_items: 是否包含外骨骼 ADL 项目。

    Returns:
        Barthel 评估结果字典。

    使用示例:
        result = quick_barthel({
            "feeding": 10, "bathing": 5, "grooming": 5,
            "dressing": 10, "transfers": 10, "mobility": 10,
        })
        print(result["barthel_total"], result["barthel_category"])
    """
    assessor = ADLAssessor(use_exoskeleton_context=include_exoskeleton_items)
    return assessor.assess_barthel_index(
        {"barthel_scores": scores},
        include_exoskeleton_items=include_exoskeleton_items,
    )


def quick_exoskeleton_impact(
    scores_without: Dict[str, int],
    scores_with: Dict[str, int],
) -> Dict[str, Any]:
    """便捷函数：快速计算外骨骼 ADL 影响评分。

    Args:
        scores_without: 不佩戴外骨骼时的 Barthel 项目评分。
        scores_with: 佩戴外骨骼时的 Barthel 项目评分。

    Returns:
        影响分析结果字典。

    使用示例:
        impact = quick_exoskeleton_impact(
            {"transfers": 5, "mobility": 5, "toilet_use": 5},
            {"transfers": 10, "mobility": 10, "toilet_use": 10},
        )
        print(impact["overall_impact_score"])
    """
    assessor = ADLAssessor(use_exoskeleton_context=True)
    adl_without = assessor.assess_barthel_index(
        {"barthel_scores": scores_without}, include_exoskeleton_items=False
    )
    adl_with = assessor.assess_barthel_index(
        {"barthel_scores": scores_with}, include_exoskeleton_items=False
    )
    return assessor.compute_exoskeleton_impact_score(adl_with, adl_without)
