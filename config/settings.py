#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
系统配置文件
"""

import os
from pathlib import Path
from typing import Dict, Any
import warnings

class Settings:
    """系统配置类"""

    def __init__(self):
        """初始化配置"""
        # --- 服务器配置 ---
        self.host = os.environ.get("HOSPITAL_HOST", "127.0.0.1") # 默认改为 127.0.0.1，更安全
        self.port = int(os.environ.get("HOSPITAL_PORT", "5000")) # Flask 默认端口 5000
        self.debug_mode = os.environ.get("HOSPITAL_DEBUG", "false").lower() == "true"

        # --- Flask Web 应用配置 ---
        # !!! 警告: 生产环境中必须设置一个强随机的 FLASK_SECRET_KEY 环境变量 !!!
        self.flask_secret_key = os.environ.get("FLASK_SECRET_KEY")
        if not self.flask_secret_key and self.debug_mode:
            warnings.warn("FLASK_SECRET_KEY 未设置，在调试模式下将使用临时密钥。请在生产环境中设置此环境变量！")
            self.flask_secret_key = "temp-debug-secret-key-replace-me" # 仅用于调试
        elif not self.flask_secret_key and not self.debug_mode:
             raise ValueError("错误：生产环境中必须设置 FLASK_SECRET_KEY 环境变量！")

        # --- 项目路径 ---
        self.base_dir = Path(__file__).resolve().parent.parent # 使用 resolve() 更可靠
        self.data_dir = self.base_dir / "data"
        self.log_dir = self.base_dir / "logs" # 建议将日志放在单独目录

        # --- 创建必要的目录 ---
        self._create_directories()

        # --- 日志配置 ---
        self.log_level = os.environ.get("HOSPITAL_LOG_LEVEL", "INFO").upper()
        self.web_log_file = self.log_dir / "hospital_system_web.log"
        self.core_log_file = self.log_dir / "hospital_system_core.log" # 为核心逻辑使用不同日志

        # --- LLM 配置 (支持 Azure OpenAI 和 Ollama 本地模型) ---
        self.llm_provider = os.environ.get("LLM_PROVIDER", "azure_openai").lower().strip()

        if self.llm_provider == "ollama":
            self.llm_config = {
                "provider": "ollama",
                "api_key": "ollama",
                "endpoint": os.environ.get("OLLAMA_ENDPOINT", "http://localhost:11434"),
                "deployment_name": os.environ.get("OLLAMA_MODEL", "qwen2.5"),
                "api_version": "",
            }
        elif self.llm_provider == "moonshot":
            self.llm_config = {
                "provider": "moonshot",
                "api_key": os.environ.get("MOONSHOT_API_KEY", ""),
                "endpoint": "https://api.moonshot.cn/v1",
                "deployment_name": os.environ.get("MOONSHOT_MODEL", "moonshot-v1-8k"),
                "api_version": "",
            }
        elif self.llm_provider == "deepseek":
            self.llm_config = {
                "provider": "deepseek",
                "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
                "endpoint": "https://api.deepseek.com",
                "deployment_name": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
                "api_version": "",
            }
        elif self.llm_provider == "anthropic":
            self.llm_config = {
                "provider": "anthropic",
                "api_key": os.environ.get("ANTHROPIC_API_KEY", ""),
                "endpoint": os.environ.get("ANTHROPIC_ENDPOINT", ""),
                "deployment_name": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
                "api_version": "",
                "thinking": os.environ.get("ANTHROPIC_THINKING", "true").lower() == "true",
                "thinking_budget_tokens": int(os.environ.get("ANTHROPIC_THINKING_BUDGET", "4000")),
            }
        else:
            # 默认 Azure OpenAI
            if self.debug_mode:
                default_api_key = "sk-dev-placeholder"
                default_endpoint = "https://localhost.openai.azure.com"
                default_deployment = "dev-deployment"
            else:
                default_api_key = default_endpoint = default_deployment = ""

            self.llm_config = {
                "provider": "azure_openai",
                "api_key": os.environ.get("AZURE_OPENAI_API_KEY", default_api_key),
                "endpoint": self._ensure_url_protocol(os.environ.get("AZURE_OPENAI_ENDPOINT", default_endpoint)),
                "api_version": os.environ.get("AZURE_OPENAI_API_VERSION", "2024-05-01-preview"),
                "deployment_name": os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME", default_deployment),
            }

        # --- 智能体配置 (可以保持不变) ---
        self.agent_config = {
            "receptionist": {
                "name": os.environ.get("RECEPTIONIST_NAME", "李接待"),
            },
            "doctor": {
                "name": os.environ.get("DOCTOR_NAME", "王医生"),
                "specialty": os.environ.get("DOCTOR_SPECIALTY", "内科"), # 默认改为内科
            },
            "pharmacist": {
                "name": os.environ.get("PHARMACIST_NAME", "张药师"),
            }
        }

        # --- 医疗流程配置 (可以保持不变) ---
        self.medical_workflows = {
            "consultation": [
                "reception",
                "vitals_check", # 这个步骤当前未实现
                "doctor_diagnosis",
                "prescription_review", # 调整流程名称以匹配
                "pharmacy", # 这个步骤当前未实现
                "checkout" # 这个步骤当前未实现
            ]
        }

        # --- 视频问诊配置 ---
        self.video_stun_servers = os.environ.get("VIDEO_STUN_SERVERS", "stun:stun.l.google.com:19302,stun:stun1.l.google.com:19302")
        self.video_turn_servers_raw = os.environ.get("VIDEO_TURN_SERVERS", "")
        self.video_room_timeout = int(os.environ.get("VIDEO_ROOM_TIMEOUT", "1800"))  # 30分钟
        self.video_max_bitrate = int(os.environ.get("VIDEO_MAX_BITRATE", "2000000"))  # 2 Mbps
        self.video_cleanup_interval = int(os.environ.get("VIDEO_CLEANUP_INTERVAL", "300"))  # 5分钟

        # --- 心脏病患者身体跟踪配置 (Subsystem 1) ---
        self.monitor_sampling_rate = float(os.environ.get("MONITOR_SAMPLING_RATE", "1.0"))  # Hz
        self.monitor_data_retention_hours = int(os.environ.get("MONITOR_DATA_RETENTION_HOURS", "72"))
        self.monitor_alert_cooldown = int(os.environ.get("MONITOR_ALERT_COOLDOWN_SECONDS", "30"))
        self.monitor_hr_low = int(os.environ.get("MONITOR_HR_LOW", "50"))  # bpm
        self.monitor_hr_high = int(os.environ.get("MONITOR_HR_HIGH", "120"))  # bpm
        self.monitor_spo2_low = int(os.environ.get("MONITOR_SPO2_LOW", "92"))  # %
        self.monitor_bp_systolic_high = int(os.environ.get("MONITOR_BP_SYSTOLIC_HIGH", "160"))
        self.monitor_bp_systolic_low = int(os.environ.get("MONITOR_BP_SYSTOLIC_LOW", "90"))
        self.monitor_temp_high = float(os.environ.get("MONITOR_TEMP_HIGH", "38.0"))
        self.monitor_vital_data_dir = str(self.data_dir / "vital_signs")

        # --- 设备抽象层配置 ---
        self.device_connection_timeout = float(os.environ.get("DEVICE_CONNECTION_TIMEOUT", "10.0"))  # 秒
        self.device_heartbeat_interval = int(os.environ.get("DEVICE_HEARTBEAT_INTERVAL", "5"))  # 秒
        self.device_max_registered = int(os.environ.get("DEVICE_MAX_REGISTERED", "50"))
        self.device_data_dir = str(self.data_dir / "devices")

        # --- 设备认证配置 ---
        self.device_api_key_prefix = os.environ.get("DEVICE_API_KEY_PREFIX", "dhk_")
        self.device_api_key_length = int(os.environ.get("DEVICE_API_KEY_LENGTH", "32"))  # 随机字节数

        # --- 外部设备心跳监控 ---
        self.device_heartbeat_timeout = int(os.environ.get("DEVICE_HEARTBEAT_TIMEOUT", "30"))  # 秒
        self.device_heartbeat_check_interval = int(os.environ.get("DEVICE_HEARTBEAT_CHECK_INTERVAL", "10"))  # 秒

        # ECG 监护仪默认阈值
        self.ecg_monitor_lead_count = int(os.environ.get("ECG_MONITOR_LEAD_COUNT", "12"))
        self.ecg_monitor_sampling_rate = float(os.environ.get("ECG_MONITOR_SAMPLING_RATE", "500.0"))  # Hz
        self.ecg_monitor_hr_high = int(os.environ.get("ECG_MONITOR_HR_HIGH", "120"))
        self.ecg_monitor_hr_low = int(os.environ.get("ECG_MONITOR_HR_LOW", "50"))
        self.ecg_monitor_st_elevation_mv = float(os.environ.get("ECG_MONITOR_ST_ELEVATION_MV", "0.2"))
        self.ecg_monitor_qtc_max_ms = int(os.environ.get("ECG_MONITOR_QTC_MAX_MS", "450"))

        # --- 残疾患者外骨骼三维评定配置 (Subsystem 2) ---
        self.rehab_data_dir = str(self.data_dir / "rehab_assessments")
        self.rehab_mediapipe_complexity = int(os.environ.get("REHAB_MEDIAPIPE_COMPLEXITY", "2"))
        self.rehab_recording_max_seconds = int(os.environ.get("REHAB_RECORDING_MAX_SECONDS", "120"))
        self.rehab_keypoint_smoothing = float(os.environ.get("REHAB_KEYPOINT_SMOOTHING", "0.7"))

        # --- 外骨骼标定默认值 ---
        self.exoskeleton_torque_hip_max = float(os.environ.get("EXO_TORQUE_HIP_MAX", "60.0"))        # Nm, 髋关节最大扭矩
        self.exoskeleton_torque_knee_max = float(os.environ.get("EXO_TORQUE_KNEE_MAX", "45.0"))      # Nm, 膝关节最大扭矩
        self.exoskeleton_torque_ankle_max = float(os.environ.get("EXO_TORQUE_ANKLE_MAX", "30.0"))    # Nm, 踝关节最大扭矩
        self.exoskeleton_torque_slope_rise = float(os.environ.get("EXO_TORQUE_SLOPE_RISE", "0.15"))  # 扭矩上升斜率 (比例/deg)
        self.exoskeleton_torque_slope_fall = float(os.environ.get("EXO_TORQUE_SLOPE_FALL", "0.10"))  # 扭矩下降斜率 (比例/deg)
        self.exoskeleton_rom_safety_margin = float(os.environ.get("EXO_ROM_SAFETY_MARGIN", "5.0"))   # ROM 安全余量 (deg)
        self.exoskeleton_rom_hip_flexion = float(os.environ.get("EXO_ROM_HIP_FLEXION", "120.0"))      # deg
        self.exoskeleton_rom_hip_extension = float(os.environ.get("EXO_ROM_HIP_EXTENSION", "30.0"))   # deg
        self.exoskeleton_rom_knee_flexion = float(os.environ.get("EXO_ROM_KNEE_FLEXION", "135.0"))    # deg
        self.exoskeleton_rom_ankle_dorsiflexion = float(os.environ.get("EXO_ROM_ANKLE_DORSIFLEXION", "20.0"))  # deg
        self.exoskeleton_rom_ankle_plantarflexion = float(os.environ.get("EXO_ROM_ANKLE_PLANTARFLEXION", "50.0"))  # deg
        self.exoskeleton_calibration_angle_tolerance = float(os.environ.get("EXO_CALIB_ANGLE_TOL", "1.0"))  # deg
        self.exoskeleton_calibration_repetitions = int(os.environ.get("EXO_CALIB_REPS", "3"))             # 标定重复次数

        # --- ADL 评估阈值 ---
        self.adl_assessment_confidence_threshold = float(os.environ.get("ADL_CONFIDENCE_THRESHOLD", "0.70"))  # 判定置信度阈值
        self.adl_independent_min_score = float(os.environ.get("ADL_INDEPENDENT_MIN", "6.0"))   # Barthel: 独立
        self.adl_moderate_min_score = float(os.environ.get("ADL_MODERATE_MIN", "4.0"))          # Barthel: 需协助
        self.adl_dependent_max_score = float(os.environ.get("ADL_DEPENDENT_MAX", "3.0"))        # Barthel: 完全依赖
        self.adl_fim_walk_min = float(os.environ.get("ADL_FIM_WALK_MIN", "5.0"))               # FIM 行走项阈值
        self.adl_fim_transfer_min = float(os.environ.get("ADL_FIM_TRANSFER_MIN", "5.0"))        # FIM 转移项阈值
        self.adl_reassessment_interval_days = int(os.environ.get("ADL_REASSESS_INTERVAL", "7"))  # 重新评估间隔(天)

        # --- 趋势分析参数 ---
        self.trend_prediction_horizon_days = int(os.environ.get("TREND_PREDICTION_HORIZON", "30"))   # 预测时间窗口(天)
        self.trend_min_data_points = int(os.environ.get("TREND_MIN_DATA_POINTS", "3"))               # 最少数据点数
        self.trend_mcid_rom_improvement = float(os.environ.get("TREND_MCID_ROM", "5.0"))             # ROM MCID (deg)
        self.trend_mcid_gait_speed = float(os.environ.get("TREND_MCID_GAIT_SPEED", "0.1"))           # 步速 MCID (m/s)
        self.trend_mcid_womac = float(os.environ.get("TREND_MCID_WOMAC", "9.0"))                     # WOMAC MCID
        self.trend_mcid_barthel = float(os.environ.get("TREND_MCID_BARTHEL", "10.0"))                # Barthel MCID
        self.trend_slope_significance_alpha = float(os.environ.get("TREND_SLOPE_ALPHA", "0.05"))     # 斜率显著性水平
        self.trend_seasonal_period = int(os.environ.get("TREND_SEASONAL_PERIOD", "7"))               # 季节性周期(天)
        self.trend_forecast_confidence = float(os.environ.get("TREND_FORECAST_CONFIDENCE", "0.80"))  # 预测置信区间

        # --- 步态分析设置 ---
        self.gait_heel_strike_threshold = float(os.environ.get("GAIT_HEEL_STRIKE_THRESH", "0.02"))   # 足跟着地检测阈值(m)
        self.gait_toe_off_threshold = float(os.environ.get("GAIT_TOE_OFF_THRESH", "0.015"))          # 足尖离地检测阈值(m)
        self.gait_cadence_normal_range = (
            float(os.environ.get("GAIT_CADENCE_LOW", "90.0")),   # 步频正常下限 (steps/min)
            float(os.environ.get("GAIT_CADENCE_HIGH", "130.0")), # 步频正常上限 (steps/min)
        )
        self.gait_stride_length_normal_range = (
            float(os.environ.get("GAIT_STRIDE_LOW", "1.0")),  # 步长正常下限 (m)
            float(os.environ.get("GAIT_STRIDE_HIGH", "1.8")), # 步长正常上限 (m)
        )
        self.gait_symmetry_tolerance = float(os.environ.get("GAIT_SYMMETRY_TOL", "0.10"))            # 对称性容差 (ratio)
        self.gait_double_support_normal = (
            float(os.environ.get("GAIT_DOUBLE_SUPPORT_LOW", "20.0")),  # 双支撑相下限 (%)
            float(os.environ.get("GAIT_DOUBLE_SUPPORT_HIGH", "30.0")), # 双支撑相上限 (%)
        )
        self.gait_stance_swing_ratio_normal = float(os.environ.get("GAIT_STANCE_SWING_RATIO", "60.0"))  # 支撑/摆动比正常值 (%)
        self.gait_min_steps_for_analysis = int(os.environ.get("GAIT_MIN_STEPS", "20"))               # 最少步数用于分析
        self.gait_event_history_window = int(os.environ.get("GAIT_EVENT_HISTORY", "50"))              # 步态事件历史窗口

        # --- 多摄像头支持 ---
        self.multi_camera_enabled = os.environ.get("MULTI_CAMERA_ENABLED", "false").lower() == "true"
        self.multi_camera_max_streams = int(os.environ.get("MULTI_CAMERA_MAX_STREAMS", "4"))
        self.multi_camera_default_ids = [c.strip() for c in os.environ.get("MULTI_CAMERA_IDS", "0,1").split(",") if c.strip()]
        self.multi_camera_sync_tolerance_ms = int(os.environ.get("MULTI_CAMERA_SYNC_TOLERANCE_MS", "50"))

        # --- 姿态异常检测配置 (Feature 1) ---
        self.posture_shoulder_asymmetry_threshold = float(os.environ.get("POSTURE_SHOULDER_ASYM_THRESHOLD", "0.05"))
        self.posture_hip_asymmetry_threshold = float(os.environ.get("POSTURE_HIP_ASYM_THRESHOLD", "0.05"))
        self.posture_trunk_lean_threshold = float(os.environ.get("POSTURE_TRUNK_LEAN_THRESHOLD", "15.0"))
        self.posture_spine_curvature_threshold = float(os.environ.get("POSTURE_SPINE_CURVATURE_THRESHOLD", "0.04"))
        self.posture_hyperextension_threshold = float(os.environ.get("POSTURE_HYPEREXTENSION_THRESHOLD", "10.0"))
        self.posture_alert_cooldown = int(os.environ.get("POSTURE_ALERT_COOLDOWN_SECONDS", "15"))

        # --- 跌倒检测配置 (Feature 2) ---
        self.fall_head_velocity_threshold = float(os.environ.get("FALL_HEAD_VELOCITY_THRESHOLD", "0.15"))
        self.fall_hip_velocity_threshold = float(os.environ.get("FALL_HIP_VELOCITY_THRESHOLD", "0.10"))
        self.fall_body_angle_threshold = float(os.environ.get("FALL_BODY_ANGLE_THRESHOLD", "30.0"))
        self.fall_confirmation_frames = int(os.environ.get("FALL_CONFIRMATION_FRAMES", "5"))
        self.fall_history_frames = int(os.environ.get("FALL_HISTORY_FRAMES", "15"))
        self.fall_alert_cooldown = int(os.environ.get("FALL_ALERT_COOLDOWN_SECONDS", "60"))

        # --- 运动指导配置 (Feature 3) ---
        self.exercise_rep_completion_threshold = float(os.environ.get("EXERCISE_REP_COMPLETION_THRESHOLD", "0.85"))
        self.exercise_form_score_window = int(os.environ.get("EXERCISE_FORM_SCORE_WINDOW", "10"))

        # --- 系统其他配置 (可以保持不变) ---
        self.max_consultations_per_day = int(os.environ.get("MAX_CONSULTATIONS", "100"))
        self.consultation_timeout = int(os.environ.get("CONSULTATION_TIMEOUT", "1800"))  # 秒

    def _create_directories(self):
        """创建必要的目录"""
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.data_dir / "vital_signs", exist_ok=True)
        os.makedirs(self.data_dir / "devices", exist_ok=True)
        os.makedirs(self.data_dir / "rehab_assessments", exist_ok=True)
        os.makedirs(self.data_dir / "rehab_assessments" / "adl", exist_ok=True)
        os.makedirs(self.data_dir / "rehab_assessments" / "gait", exist_ok=True)
        os.makedirs(self.data_dir / "rehab_assessments" / "trends", exist_ok=True)
        os.makedirs(self.data_dir / "rehab_assessments" / "calibrations", exist_ok=True)
        os.makedirs(self.data_dir / "device_credentials", exist_ok=True)

    def get_agent_config(self, agent_type: str) -> Dict[str, Any]:
        """获取特定智能体的配置"""
        return self.agent_config.get(agent_type, {})

    def validate_llm_config(self) -> bool:
        """验证LLM配置是否有效"""
        # api_version 不是严格必须的，因为库可能有默认值，但推荐配置
        required_fields = ["api_key", "endpoint", "deployment_name"]
        missing = [field for field in required_fields if not self.llm_config.get(field)]
        if missing:
             warnings.warn(f"LLM 配置缺失以下字段: {', '.join(missing)}")
             return False
        return True

    def _ensure_url_protocol(self, url: str) -> str:
        """确保URL包含http/https协议前缀"""
        if not url:
            return ""
        url = url.strip()
        if not url.startswith(("http://", "https://")):
            warnings.warn(f"URL '{url}' 缺少协议前缀，将默认添加 'https://'")
            # 检查常见错误，如多了斜杠
            if url.startswith("//"):
                 url = url[2:]
            return "https://" + url
        return url

    # 添加一个 get 方法以便像字典一样安全地获取配置
    def get(self, key: str, default: Any = None) -> Any:
        """安全地获取配置项"""
        return getattr(self, key, default)

# 创建一个全局的配置实例供其他模块使用
SETTINGS = Settings()
