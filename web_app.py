#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""私人医生系统 Web 应用."""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session as flask_session
from flask_socketio import SocketIO

load_dotenv()

try:
    from agents.doctor import DoctorAgent
    from agents.monitor import MonitorAgent
    from agents.pharmacist import PharmacistAgent
    from agents.receptionist import ReceptionistAgent
    from agents.rehab_assessment import RehabAssessmentAgent
    from agents.lab_analyst import LabAnalystAgent
    from config.settings import SETTINGS
    from config.video_config import VIDEO_CONFIG
    from utils.body_tracker import BodyTracker
    from utils.llm_service import LLMService
    from utils.memory_system import MemorySystem
    from utils.orchestrator import Orchestrator
    from utils.pose_analyzer import PoseAnalyzer

    from utils.his_connector import HISConnector
    from utils.i18n import _, get_language, init_i18n
    from utils.knowledge_base import KnowledgeBase
    from utils.video_room_manager import VideoRoomManager
    from utils.wearable_simulator import WearableSimulator

    try:
        from utils.device_manager import DeviceManager
    except ImportError:
        DeviceManager = None

    try:
        from utils.external_device_proxy import ExternalDeviceProxy
    except ImportError:
        ExternalDeviceProxy = None

    try:
        from utils.device_auth import DeviceAuthManager
    except ImportError:
        DeviceAuthManager = None

    # 康复评定增强组件 (按需导入，不存在时降级)
    try:
        from utils.exoskeleton_calibrator import ExoskeletonCalibrator
    except ImportError:
        ExoskeletonCalibrator = None

    try:
        from utils.gait_analyzer import GaitAnalyzer
    except ImportError:
        GaitAnalyzer = None

    try:
        from utils.trend_analyzer import TrendAnalyzer
    except ImportError:
        TrendAnalyzer = None

    try:
        from utils.adl_assessor import ADLAssessor
    except ImportError:
        ADLAssessor = None
except ImportError as exc:
    logging.critical("Web App 无法导入核心组件: %s", exc, exc_info=True)
    raise SystemExit(f"Web App 启动失败: {exc}") from exc


# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
LOGS_DIR = Path("logs")
FINAL_STATUSES: set[str] = {
    "completed_diagnosis",
    "completed_prescription",
    "completed_no_prescription",
    "error_prescription_rejected",
    "error",
}


# --------------------------------------------------------------------------- #
# 日志
# --------------------------------------------------------------------------- #
def _setup_logging() -> logging.Logger:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        handlers.append(logging.FileHandler("hospital_system_web.log", encoding="utf-8"))
    except OSError as exc:
        logging.warning("无法创建日志文件: %s", exc)

    logging.basicConfig(
        level=logging.DEBUG if SETTINGS.debug_mode else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )
    return logging.getLogger("Hospital-MultiAgent-System-Web")


logger = _setup_logging()


# --------------------------------------------------------------------------- #
# 核心系统
# --------------------------------------------------------------------------- #
class HospitalSystem:
    """封装私人医生服务组件，避免全局裸字典。"""

    __slots__ = ("_ready", "adl_assessor", "ai_assistant", "body_tracker", "device_auth", "device_manager", "doctor", "exercise_guide", "exoskeleton_calibrator", "gait_analyzer", "his_connector", "knowledge_base", "lab_analyst", "llm_service", "memory_system", "monitor_agent", "orchestrator", "pharmacist", "pose_analyzer", "posture_monitor", "receptionist", "rehab_assessment_agent", "speech_processor", "trend_analyzer", "video_room_manager", "wearable_simulator")

    def __init__(self) -> None:
        self._ready = False
        self.ai_assistant = None
        self.body_tracker = None
        self.device_auth = None
        self.device_manager = None
        self.doctor = None
        self.exercise_guide = None
        self.his_connector = None
        self.knowledge_base = None
        self.lab_analyst = None
        self.llm_service = None
        self.memory_system = None
        self.monitor_agent = None
        self.orchestrator = None
        self.pharmacist = None
        self.pose_analyzer = None
        self.posture_monitor = None
        self.receptionist = None
        self.adl_assessor = None
        self.exoskeleton_calibrator = None
        self.gait_analyzer = None
        self.rehab_assessment_agent = None
        self.speech_processor = None
        self.trend_analyzer = None
        self.video_room_manager = None
        self.wearable_simulator = None

    def init(self) -> bool:
        logger.info("开始初始化私人医生核心服务...")
        if not SETTINGS.validate_llm_config():
            logger.warning("LLM 配置不完整，功能可能受限。")

        llm = LLMService(settings=SETTINGS)
        memory = MemorySystem(
            persistence_path=SETTINGS.data_dir / "hospital_memory_web.json",
            llm_service=llm,
        )
        receptionist = ReceptionistAgent(memory_system=memory, llm_service=llm)
        doctor = DoctorAgent(memory_system=memory, llm_service=llm)
        pharmacist = PharmacistAgent(memory_system=memory, llm_service=llm)
        lab_analyst = LabAnalystAgent(memory_system=memory, llm_service=llm)
        # 专科医生
        specialists = {
            "儿科": DoctorAgent(name="刘儿科医生", specialty="pediatrics", memory_system=memory, llm_service=llm),
            "外科": DoctorAgent(name="陈外科医生", specialty="surgery", memory_system=memory, llm_service=llm),
            "皮肤科": DoctorAgent(name="赵皮肤科医生", specialty="dermatology", memory_system=memory, llm_service=llm),
            "神经科": DoctorAgent(name="孙神经科医生", specialty="neurology", memory_system=memory, llm_service=llm),
            "心内科": DoctorAgent(name="周心内科医生", specialty="cardiology", memory_system=memory, llm_service=llm),
            "眼科": DoctorAgent(name="吴眼科医生", specialty="ophthalmology", memory_system=memory, llm_service=llm),
            "妇科": DoctorAgent(name="郑妇科医生", specialty="gynecology", memory_system=memory, llm_service=llm),
        }
        orchestrator = Orchestrator(
            receptionist=receptionist,
            doctor=doctor,
            pharmacist=pharmacist,
            memory_system=memory,
            specialists=specialists,
        )

        # 初始化视频问诊子系统
        video_room_manager = VideoRoomManager(memory_system=memory)

        # 初始化 AI 视频助手（延迟导入避免循环依赖）
        try:
            from utils.ai_assistant_agent import AIAssistantAgent
            ai_assistant = AIAssistantAgent(
                name="AI视频助手",
                memory_system=memory,
                llm_service=llm,
                video_room_manager=video_room_manager,
            )
        except ImportError as e:
            logger.warning("AI 视频助手初始化失败: %s，将在创建模块后可用", e)
            ai_assistant = None

        self.receptionist = receptionist
        self.doctor = doctor
        self.pharmacist = pharmacist
        self.lab_analyst = lab_analyst
        self.his_connector = HISConnector()
        self.knowledge_base = KnowledgeBase()
        self.orchestrator = orchestrator
        self.memory_system = memory
        self.llm_service = llm
        self.video_room_manager = video_room_manager
        self.ai_assistant = ai_assistant
        self.speech_processor = None

        # --- 初始化心脏病患者身体跟踪子系统 ---
        body_tracker = BodyTracker(memory_system=memory)
        wearable_simulator = WearableSimulator(body_tracker=body_tracker)
        monitor_agent = MonitorAgent(
            name="心脏监护智能体",
            memory_system=memory,
            llm_service=llm,
            body_tracker=body_tracker,
        )
        self.body_tracker = body_tracker
        self.wearable_simulator = wearable_simulator
        self.monitor_agent = monitor_agent

        # --- 初始化设备管理层 ---
        if DeviceManager is not None:
            device_manager = DeviceManager(body_tracker=body_tracker)
            # 将 WearableSimulator 注册为 BaseDevice
            device_manager.register_device(wearable_simulator)
            self.device_manager = device_manager
            logger.info("设备管理器初始化完成，WearableSimulator 已自动注册")

            # 可选：自动创建一个演示 ECG 监护仪
            try:
                from utils.ecg_monitor_device import ECGMonitorDevice
                ecg_demo = ECGMonitorDevice(
                    patient_id="",
                    device_name="ECG-1200 演示设备",
                )
                device_manager.register_device(ecg_demo)
                logger.info("演示 ECG 监护仪已自动注册")
            except Exception as e:
                logger.warning("演示 ECG 监护仪创建失败: %s", e)

            # --- 注入设备认证管理器 ---
            if DeviceAuthManager is not None:
                device_auth = DeviceAuthManager()
                self.device_auth = device_auth
                device_manager.set_device_auth(device_auth)
                logger.info("外部设备认证管理器初始化完成")
        else:
            self.device_manager = None
            logger.warning("DeviceManager 不可用，设备抽象层未启用")

        # --- 初始化残疾患者外骨骼三维评定子系统 ---
        pose_analyzer = PoseAnalyzer(memory_system=memory)
        rehab_assessment_agent = RehabAssessmentAgent(
            name="康复评定智能体",
            memory_system=memory,
            llm_service=llm,
            pose_analyzer=pose_analyzer,
        )
        self.pose_analyzer = pose_analyzer
        self.rehab_assessment_agent = rehab_assessment_agent

        # --- 初始化姿态监控器 (Feature 1+2) ---
        from utils.posture_monitor import PostureMonitor
        posture_monitor = PostureMonitor(memory_system=memory)
        self.posture_monitor = posture_monitor

        # --- 初始化运动指导引擎 (Feature 3) ---
        from utils.exercise_guide import ExerciseGuide
        exercise_guide = ExerciseGuide(memory_system=memory, pose_analyzer=pose_analyzer)
        self.exercise_guide = exercise_guide

        # --- 初始化外骨骼标定器 ---
        if ExoskeletonCalibrator is not None:
            try:
                exoskeleton_calibrator = ExoskeletonCalibrator(memory_system=memory, settings=SETTINGS)
                self.exoskeleton_calibrator = exoskeleton_calibrator
                logger.info("外骨骼标定器初始化成功")
            except Exception as exc:
                logger.warning("外骨骼标定器初始化失败: %s", exc)
                self.exoskeleton_calibrator = None
        else:
            self.exoskeleton_calibrator = None

        # --- 初始化步态分析器 ---
        if GaitAnalyzer is not None:
            try:
                gait_analyzer = GaitAnalyzer(memory_system=memory, settings=SETTINGS)
                self.gait_analyzer = gait_analyzer
                logger.info("步态分析器初始化成功")
            except Exception as exc:
                logger.warning("步态分析器初始化失败: %s", exc)
                self.gait_analyzer = None
        else:
            self.gait_analyzer = None

        # --- 初始化趋势分析器 ---
        if TrendAnalyzer is not None:
            try:
                trend_analyzer = TrendAnalyzer(memory_system=memory, settings=SETTINGS)
                self.trend_analyzer = trend_analyzer
                logger.info("趋势分析器初始化成功")
            except Exception as exc:
                logger.warning("趋势分析器初始化失败: %s", exc)
                self.trend_analyzer = None
        else:
            self.trend_analyzer = None

        # --- 初始化 ADL 评估器 ---
        if ADLAssessor is not None:
            try:
                adl_assessor = ADLAssessor(memory_system=memory, settings=SETTINGS)
                self.adl_assessor = adl_assessor
                logger.info("ADL 评估器初始化成功")
            except Exception as exc:
                logger.warning("ADL 评估器初始化失败: %s", exc)
                self.adl_assessor = None
        else:
            self.adl_assessor = None

        self._ready = True

        logger.info("私人医生核心服务初始化成功（含视频问诊子系统）。")
        return True

    @property
    def ready(self) -> bool:
        return self._ready


hospital = HospitalSystem()
try:
    hospital.init()
except Exception as exc:
    logger.critical("初始化私人医生核心服务失败: %s", exc, exc_info=True)


# --------------------------------------------------------------------------- #
# Flask 应用
# --------------------------------------------------------------------------- #

# ★ 修复 Flask-SocketIO 5.x 与 Werkzeug 3.1+ 的兼容性
# Werkzeug 3.1 将 RequestContext.session 改为只读 property (仅 fget, 无 fset),
# 但 Flask-SocketIO 需要 ctx.session = session_obj 以管理 Socket.IO 会话。
import inspect as _inspect
from flask.ctx import RequestContext as _WerkzeugRequestContext
_session_stat = _inspect.getattr_static(_WerkzeugRequestContext, 'session')
if isinstance(_session_stat, property) and _session_stat.fset is None:
    def _session_setter(self, value):
        self._session = value
    _WerkzeugRequestContext.session = _session_stat.setter(_session_setter)

app = Flask(__name__)
app.secret_key = SETTINGS.flask_secret_key if SETTINGS.flask_secret_key else os.urandom(24)
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=2)
app.config["JSON_AS_ASCII"] = False
app.config["JSON_SORT_KEYS"] = False

# 初始化 Flask-SocketIO
socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode="threading",
    logger=SETTINGS.debug_mode,
    engineio_logger=SETTINGS.debug_mode,
)

# 注册视频信令处理器
try:
    from utils.video_signaling import register_socketio_handlers
    register_socketio_handlers(socketio, hospital)
    logger.info("视频信令处理器注册完成")
except ImportError as e:
    logger.warning("视频信令模块未就绪: %s", e)

# 注册监护子系统 Socket.IO 处理器
try:
    from utils.monitor_socketio import register_monitor_socketio_handlers

    # 将 Socket.IO emitter 注入 BodyTracker，使其能推送实时数据
    def _monitor_emit_wrapper(event: str, data, **kwargs):
        socketio.emit(event, data, **kwargs)
    hospital.body_tracker.set_socketio_emitter(_monitor_emit_wrapper)

    # 将 Socket.IO emitter 注入 DeviceManager
    if hospital.device_manager:
        hospital.device_manager.set_socketio_emitter(_monitor_emit_wrapper)

    register_monitor_socketio_handlers(socketio, hospital)
    logger.info("监护子系统 Socket.IO 处理器注册完成")
except ImportError as e:
    logger.warning("监护子系统模块未就绪: %s", e)

# 注册康复评定增强子系统 Socket.IO 处理器 (Features 1+2+3)
try:
    from utils.rehab_socketio import register_rehab_socketio_handlers

    def _rehab_emit_wrapper(event: str, data, **kwargs):
        socketio.emit(event, data, **kwargs)
    if hospital.posture_monitor:
        hospital.posture_monitor.set_socketio_emitter(_rehab_emit_wrapper)
    if hospital.exercise_guide:
        hospital.exercise_guide.set_socketio_emitter(_rehab_emit_wrapper)

    register_rehab_socketio_handlers(socketio, hospital)
    logger.info("康复评定增强子系统 Socket.IO 处理器注册完成")
except ImportError as e:
    logger.warning("康复评定增强子系统模块未就绪: %s", e)

# 初始化 i18n 国际化模块
init_i18n(app)


# --------------------------------------------------------------------------- #
# 辅助函数
# --------------------------------------------------------------------------- #
def _make_content_disposition(filename: str) -> str:
    """构建 ASCII 安全的 Content-Disposition 头值（RFC 5987）。"""
    from urllib.parse import quote
    try:
        filename.encode("latin-1")
        return f"attachment; filename=\"{filename}\""
    except UnicodeEncodeError:
        return f"attachment; filename*=UTF-8''{quote(filename)}"


def _sanitize_header_value(value: str) -> str:
    """确保 HTTP 头值只包含 ASCII/latin-1 可编码字符。

    将非 ASCII 字符替换为 URL 编码形式，防止
    UnicodeEncodeError: 'latin-1' codec can't encode characters
    """
    if not isinstance(value, str):
        value = str(value)
    try:
        value.encode("latin-1")
        return value
    except UnicodeEncodeError:
        from urllib.parse import quote
        encoded_parts = []
        for ch in value:
            try:
                ch.encode("latin-1")
                encoded_parts.append(ch)
            except UnicodeEncodeError:
                encoded_parts.append(quote(ch))
        return "".join(encoded_parts)


def api_success(**kwargs):
    return jsonify({"status": "success", **kwargs})


def api_error(message: str, code: int = 500):
    return jsonify({"status": "error", "message": message}), code


def require_system_ready(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not hospital.ready:
            return api_error(_("system_not_ready"), 503)
        return f(*args, **kwargs)
    return wrapper


def require_device_auth(f):
    """装饰器: 要求外部设备通过 X-Device-API-Key 头进行认证。

    适用于 /api/devices/<device_id>/data 和 /api/devices/<device_id>/heartbeat 端点。
    从 URL 路径提取 device_id，从请求头提取 API Key，交由 DeviceAuthManager 验证。
    """
    @wraps(f)
    def wrapper(*args, **kwargs):
        device_id = kwargs.get("device_id", "")
        api_key = request.headers.get("X-Device-API-Key", "")

        if not api_key:
            return api_error("缺少设备认证头 (X-Device-API-Key)", 401)
        if not device_id:
            return api_error("缺少设备ID", 400)
        if not hospital.device_auth:
            return api_error("设备认证服务不可用", 503)

        if not hospital.device_auth.validate_api_key(device_id, api_key):
            return api_error("设备认证失败: API Key 无效或已吊销", 403)

        return f(*args, **kwargs)
    return wrapper


# 高频/静态资源路径 —— 仅 INFO 级别记录，避免日志洪水
_QUIET_PATH_PREFIXES = ("/static/", "/api/language", "/api/interaction_logs")


def _is_quiet_path(path: str) -> bool:
    """判断路径是否属于高频轮询或静态资源，是否应该降低日志级别。"""
    return any(path.startswith(p) for p in _QUIET_PATH_PREFIXES)


@app.before_request
def _log_request() -> None:
    if _is_quiet_path(request.path):
        logger.log(logging.INFO, "%s %s from %s", request.method, request.path, request.remote_addr)
    else:
        logger.debug("%s %s from %s", request.method, request.path, request.remote_addr)


@app.after_request
def _sanitize_response_headers(response):
    """修复包含非 ASCII 字符的响应头，防止 latin-1 编码错误。"""
    for key, value in list(response.headers):
        try:
            value.encode("latin-1")
        except UnicodeEncodeError:
            safe_value = _sanitize_header_value(value)
            response.headers[key] = safe_value
            logger.debug(
                "响应头 %s 包含非 ASCII 字符，已自动修复: %s -> %s",
                key, repr(value)[:100], repr(safe_value)[:100],
            )
    # 确保 Content-Type 头也包含 charset
    ct = response.headers.get("Content-Type", "")
    if ct and "text/" in ct and "charset" not in ct:
        response.headers["Content-Type"] = f"{ct}; charset=utf-8"
    return response


@app.after_request
def _log_response(response):
    if _is_quiet_path(request.path):
        logger.log(logging.INFO, "%s %s -> %s", request.method, request.path, response.status_code)
    else:
        logger.debug("%s %s -> %s", request.method, request.path, response.status_code)
    return response


# --------------------------------------------------------------------------- #
# 路由
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    """健康检查端点。"""
    return api_success(ready=hospital.ready, timestamp=datetime.now().isoformat())


@app.route("/api/language", methods=["GET", "POST"])
def language_api():
    """获取或设置语言偏好。"""
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        lang = data.get("language", "zh")
        if lang in ("zh", "en"):
            flask_session["language"] = lang
            return api_success(language=lang)
        return api_error("Unsupported language", 400)
    return api_success(language=get_language())


@app.route("/api/start_consultation", methods=["POST"])
@require_system_ready
def start_consultation():
    try:
        data = request.get_json(silent=True) or {}
        mode = data.get("mode", "standard")
        patient_id = str(data.get("patient_id", "")).strip()
        if mode not in ("standard", "fast"):
            mode = "standard"
        if not hospital.memory_system.patient_exists(patient_id, registered_only=True):
            return api_error("开始问诊前必须选择已注册患者", 400)
        consultation_id, initial_message = hospital.orchestrator.start_new_web_consultation(
            mode=mode,
            patient_id=patient_id,
        )

        flask_session["consultation_id"] = consultation_id
        flask_session.permanent = True
        logger.info("为患者 %s 启动咨询，ID: %s, 模式: %s", patient_id, consultation_id, mode)

        return api_success(
            consultation_id=consultation_id,
            initial_message={"agent_type": "receptionist", "message": initial_message},
            mode=mode,
            patient_id=patient_id,
        )
    except ValueError as exc:
        return api_error(str(exc), 400)
    except Exception as exc:
        logger.error("开始 Web 咨询失败: %s", exc, exc_info=True)
        return api_error(_("consult_start_error"), 500)


@app.route("/api/conversation", methods=["POST"])
@require_system_ready
def handle_conversation():
    try:
        data = request.get_json(silent=True) or {}
        user_message = data.get("message", "").strip()
        consultation_id = flask_session.get("consultation_id") or data.get("consultation_id")

        if not consultation_id:
            logger.warning("无法获取 consultation_id，请求来自 %s", request.remote_addr)
            return api_error(_("session_lost"), 400)
        if not user_message:
            return api_error(_("message_empty"), 400)

        response_data = hospital.orchestrator.handle_web_message(consultation_id, user_message)

        if response_data.get("status") == "error":
            return jsonify(response_data), 500

        if response_data.get("status") in FINAL_STATUSES:
            logger.info("Web 咨询 %s 已达到结束状态: %s", consultation_id, response_data.get("status"))
            flask_session.pop("consultation_id", None)

        return jsonify(response_data)
    except Exception as exc:
        logger.error(
            "处理 Web 对话失败 (Session Consult ID: %s): %s",
            flask_session.get("consultation_id"),
            exc,
            exc_info=True,
        )
        return api_error(_("server_internal_error"), 500)


@app.route("/api/interaction_logs", methods=["GET"])
def list_interaction_logs():
    try:
        if not LOGS_DIR.exists():
            return api_success(logs=[])

        log_files = [
            {
                "consultation_id": file_path.stem.replace("interaction_log_", ""),
                "filename": file_path.name,
                "size": file_path.stat().st_size,
                "modified_time": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat(),
            }
            for file_path in LOGS_DIR.glob("interaction_log_*.json")
        ]
        log_files.sort(key=lambda item: item["modified_time"], reverse=True)

        return api_success(logs=log_files)
    except Exception as exc:
        logger.error("获取交互日志列表时出错: %s", exc, exc_info=True)
        return api_error(f"获取日志列表时出错: {exc}", 500)


@app.route("/api/interaction_logs/<consultation_id>", methods=["GET"])
def get_interaction_log(consultation_id):
    try:
        log_path = LOGS_DIR / f"interaction_log_{consultation_id}.json"
        if not log_path.exists():
            return api_error(_("log_not_found"), 404)

        with log_path.open("r", encoding="utf-8") as f:
            log_data = json.load(f)

        return api_success(consultation_id=consultation_id, logs=log_data)
    except Exception as exc:
        logger.error("获取交互日志 %s 时出错: %s", consultation_id, exc, exc_info=True)
        return api_error(f"获取日志内容时出错: {exc}", 500)


@app.route("/logs")
def view_logs():
    return render_template("logs.html")


# --------------------------------------------------------------------------- #
# 患者中心：主动建档、档案选择与报告资料
# --------------------------------------------------------------------------- #
@app.route("/patients")
def patients_page():
    return render_template("patients.html")


@app.route("/patient_materials")
def patient_materials_page():
    return render_template("patient_materials.html")


@app.route("/api/patients", methods=["GET", "POST"])
@require_system_ready
def patients_api():
    """列出正式患者，或主动创建一份正式患者档案。"""
    if request.method == "GET":
        patients = [
            {"patient_id": patient_id, **info}
            for patient_id, info in hospital.memory_system.get_registered_patients().items()
        ]
        patients.sort(key=lambda item: item.get("created_utc", ""), reverse=True)
        return api_success(patients=patients)

    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    if not name:
        return api_error("患者姓名不能为空", 400)

    phone = str(data.get("phone", "")).strip()
    if phone:
        duplicate_id = hospital.memory_system.find_patient_by_phone(phone)
        if duplicate_id and hospital.memory_system.patient_exists(duplicate_id, registered_only=True):
            return api_error("该手机号已关联患者档案", 409)

    birth_date = str(data.get("birth_date", "")).strip()
    age = data.get("age")
    try:
        age = int(age) if age not in ("", None) else None
    except (TypeError, ValueError):
        return api_error("年龄格式不正确", 400)
    if age is not None and not 0 <= age <= 130:
        return api_error("年龄应在 0 到 130 岁之间", 400)

    patient_id = f"PAT-{uuid.uuid4().hex[:8].upper()}"
    now_iso = datetime.now(timezone.utc).isoformat()
    info = {
        "registered": True,
        "name": name,
        "gender": str(data.get("gender", "")).strip(),
        "birth_date": birth_date,
        "age": age,
        "phone": phone,
        "record_number": str(data.get("record_number", "")).strip(),
        "medical_history": str(data.get("medical_history", "")).strip(),
        "allergies": str(data.get("allergies", "")).strip(),
        "emergency_contact": str(data.get("emergency_contact", "")).strip(),
        "created_utc": now_iso,
        "source": "manual_registration",
    }
    if not hospital.memory_system.add_or_update_patient_info(patient_id, info):
        logger.error("患者 %s 已写入内存，但持久化到磁盘失败", patient_id)
        return api_error("患者档案保存失败，请检查数据目录写入权限后重试", 500)
    return api_success(patient={"patient_id": patient_id, **info}, message="患者档案创建成功")


@app.route("/api/patient/<patient_id>", methods=["DELETE"])
@require_system_ready
def delete_patient(patient_id):
    """删除正式患者档案及全部关联健康资料。"""
    _, error = _patient_or_error(patient_id)
    if error:
        return error
    if not hospital.memory_system.delete_patient(patient_id):
        return api_error("患者档案删除失败，请稍后重试", 500)
    return api_success(patient_id=patient_id, message="患者档案及关联资料已删除")


def _patient_or_error(patient_id):
    if not hospital.memory_system.patient_exists(patient_id, registered_only=True):
        return None, api_error("患者档案不存在", 404)
    return hospital.memory_system.get_patient_info(patient_id) or {}, None


def _build_patient_report(patient_id, report_type, days=None):
    """汇总患者已有资料，生成可追溯、可重复查看的结构化报告。"""
    info = hospital.memory_system.get_patient_info(patient_id) or {}
    memories = hospital.memory_system.get_patient_memory(patient_id, time_window="all")
    cutoff = datetime.now(timezone.utc) - timedelta(days=days) if days else None
    if cutoff:
        filtered = []
        for item in memories:
            raw_time = item.get("metadata", {}).get("timestamp_utc", "")
            try:
                item_time = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
            except (TypeError, ValueError):
                continue
            if item_time >= cutoff:
                filtered.append(item)
        memories = filtered

    type_names = {
        "diagnosis": "诊断记录",
        "prescription": "处方记录",
        "monitor_report": "监测报告",
        "rehab_report": "康复报告",
        "comprehensive_report": "综合报告",
        "periodic_assessment": "周期评定",
    }
    counts = {}
    highlights = []
    for item in memories:
        memory_type = item.get("type", "other")
        counts[memory_type] = counts.get(memory_type, 0) + 1
        if memory_type in {"diagnosis", "prescription", "monitor_report", "rehab_report"}:
            highlights.append({
                "type": type_names.get(memory_type, memory_type),
                "time": item.get("metadata", {}).get("timestamp_utc", ""),
                "data": item.get("data"),
            })

    vitals = hospital.memory_system.get_vital_readings(patient_id)[-100:]
    rehab = hospital.memory_system.get_rehab_measurements(patient_id, limit=100)
    title = "综合健康报告" if report_type == "comprehensive_report" else f"{days}天周期健康评定"
    return {
        "report_id": f"RPT-{uuid.uuid4().hex[:10].upper()}",
        "title": title,
        "report_type": report_type,
        "patient_id": patient_id,
        "patient_name": info.get("name", patient_id),
        "period_days": days,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "记录总数": len(memories),
            "问诊诊断数": counts.get("diagnosis", 0),
            "处方数": counts.get("prescription", 0),
            "生命体征读数": len(vitals),
            "康复测量数": len(rehab),
        },
        "highlights": highlights[-12:],
        "conclusion": (
            "已汇总该患者当前全部健康资料，建议结合最近症状和线下检查持续更新档案。"
            if report_type == "comprehensive_report"
            else f"已完成最近 {days} 天资料评定，建议关注连续趋势，并由专业医生结合实际情况解读。"
        ),
        "disclaimer": "本资料由现有档案自动汇总，仅供健康管理参考，不能替代医生诊断。",
    }


@app.route("/api/patient/<patient_id>/reports/comprehensive", methods=["POST"])
@require_system_ready
def create_comprehensive_report(patient_id):
    _, error = _patient_or_error(patient_id)
    if error:
        return error
    report = _build_patient_report(patient_id, "comprehensive_report")
    hospital.memory_system.add_patient_memory(patient_id, "comprehensive_report", report)
    return api_success(report=report, message="综合报告已生成并保存")


@app.route("/api/patient/<patient_id>/reports/periodic", methods=["POST"])
@require_system_ready
def create_periodic_assessment(patient_id):
    _, error = _patient_or_error(patient_id)
    if error:
        return error
    data = request.get_json(silent=True) or {}
    try:
        days = int(data.get("days", 30))
    except (TypeError, ValueError):
        return api_error("周期天数格式不正确", 400)
    if not 1 <= days <= 365:
        return api_error("周期应在 1 到 365 天之间", 400)
    report = _build_patient_report(patient_id, "periodic_assessment", days)
    hospital.memory_system.add_patient_memory(patient_id, "periodic_assessment", report)
    return api_success(report=report, message="周期评定已生成并保存")


@app.route("/api/patient/<patient_id>/materials", methods=["GET"])
@require_system_ready
def get_patient_materials(patient_id):
    info, error = _patient_or_error(patient_id)
    if error:
        return error
    allowed_types = {
        "comprehensive_report", "periodic_assessment",
        "monitor_report", "rehab_report", "diagnosis", "prescription",
    }
    materials = [
        item for item in hospital.memory_system.get_patient_memory(patient_id, time_window="all")
        if item.get("type") in allowed_types
    ]
    materials.reverse()
    return api_success(patient={"patient_id": patient_id, **info}, materials=materials)


@app.route("/api/patient/<patient_id>/materials/<memory_id>", methods=["DELETE"])
@require_system_ready
def delete_patient_material(patient_id, memory_id):
    """删除患者的一份报告或健康资料。"""
    _, error = _patient_or_error(patient_id)
    if error:
        return error
    material = next(
        (
            item for item in hospital.memory_system.get_patient_memory(patient_id, time_window="all")
            if item.get("memory_id") == memory_id
        ),
        None,
    )
    allowed_types = {
        "comprehensive_report", "periodic_assessment",
        "monitor_report", "rehab_report", "diagnosis", "prescription",
    }
    if not material or material.get("type") not in allowed_types:
        return api_error("健康资料不存在", 404)
    if not hospital.memory_system.delete_patient_memory(patient_id, memory_id):
        return api_error("健康资料删除失败，请稍后重试", 500)
    return api_success(memory_id=memory_id, message="健康资料已删除")


# --------------------------------------------------------------------------- #
# 患者端功能 - 个人健康档案
# --------------------------------------------------------------------------- #
@app.route("/api/patient/<patient_id>/profile", methods=["GET"])
@require_system_ready
def get_patient_profile(patient_id):
    """获取患者健康档案。"""
    try:
        info = hospital.memory_system.get_patient_info(patient_id) or {}
        memories = hospital.memory_system.get_patient_memory(patient_id, time_window="all")
        long_term = hospital.memory_system.get_consolidated_long_term_memories(patient_id, limit=5)
        # 提取诊断历史
        diagnoses = [m for m in memories if m.get("type") == "diagnosis"]
        prescriptions = [m for m in memories if m.get("type") == "prescription"]
        return api_success(
            patient_id=patient_id,
            info=info,
            diagnoses=diagnoses,
            prescriptions=prescriptions,
            long_term_summaries=long_term
        )
    except Exception as exc:
        logger.error("获取患者档案失败: %s", exc, exc_info=True)
        return api_error(f"获取档案时出错: {exc}", 500)


@app.route("/profile")
def profile_page():
    patient_id = request.args.get("patient_id", "")
    return render_template("profile.html", patient_id=patient_id)


# --------------------------------------------------------------------------- #
# 阶段 1: 患者端功能 - 用药提醒
# --------------------------------------------------------------------------- #
@app.route("/api/patient/<patient_id>/reminders", methods=["GET"])
@require_system_ready
def get_patient_reminders(patient_id):
    """获取患者今日用药提醒。"""
    try:
        memories = hospital.memory_system.get_patient_memory(patient_id, memory_type="prescription", time_window="all")
        reminders = []
        today = datetime.now().strftime("%Y-%m-%d")
        for mem in memories:
            data = mem.get("data", {})
            meds = data.get("medications", []) if isinstance(data, dict) else []
            if not isinstance(meds, list):
                continue
            for med in meds:
                if not isinstance(med, dict):
                    continue
                freq = med.get("frequency", "")
                times = []
                if "三次" in freq or "3次" in freq:
                    times = ["08:00", "12:00", "18:00"]
                elif "两次" in freq or "2次" in freq:
                    times = ["08:00", "20:00"]
                elif "一次" in freq or "1次" in freq:
                    times = ["08:00"]
                elif "四次" in freq or "4次" in freq:
                    times = ["08:00", "12:00", "16:00", "20:00"]
                else:
                    times = ["08:00"]
                for t in times:
                    reminders.append({
                        "medication_name": med.get("name", "未知药物"),
                        "dosage": med.get("dosage", "遵医嘱"),
                        "time": t,
                        "taken": False,
                        "date": today
                    })
        # 去重
        seen = set()
        unique_reminders = []
        for r in reminders:
            key = (r["medication_name"], r["time"])
            if key not in seen:
                seen.add(key)
                unique_reminders.append(r)
        unique_reminders.sort(key=lambda x: x["time"])
        return api_success(patient_id=patient_id, reminders=unique_reminders, date=today)
    except Exception as exc:
        logger.error("获取用药提醒失败: %s", exc, exc_info=True)
        return api_error(f"获取提醒时出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 阶段 2: 实时患者队列看板
# --------------------------------------------------------------------------- #
@app.route("/api/queue", methods=["GET"])
@require_system_ready
def get_queue():
    """获取实时患者队列。"""
    try:
        queue = hospital.memory_system.get_store_snapshot("waiting_queue", [])
        # 同时返回活跃问诊状态
        active_consultations = hospital.memory_system.get_store_snapshot("active_consultations", {})
        simplified_active = []
        for cid, ctx in active_consultations.items():
            simplified_active.append({
                "consultation_id": cid,
                "patient_id": ctx.get("patient_id", "未知"),
                "stage": ctx.get("stage", "unknown"),
                "last_updated": ctx.get("last_updated_utc", "")
            })
        return api_success(waiting_queue=queue, active_consultations=simplified_active)
    except Exception as exc:
        logger.error("获取队列失败: %s", exc, exc_info=True)
        return api_error(f"获取队列时出错: {exc}", 500)


@app.route("/queue")
def queue_page():
    return render_template("queue.html")


# --------------------------------------------------------------------------- #
# 阶段 3: 检验报告解读
# --------------------------------------------------------------------------- #
@app.route("/api/lab_report", methods=["POST"])
@require_system_ready
def analyze_lab_report():
    """解读检验报告。"""
    try:
        data = request.get_json(silent=True) or {}
        report_type = data.get("report_type", "")
        report_data = data.get("report_data", {})
        if not report_type or not report_data:
            return api_error(_("missing_params"), 400)
        if not hospital.lab_analyst:
            return api_error("检验分析服务不可用", 503)
        msg = {
            "sender_id": "web_app",
            "content": {
                "lab_report_request": {
                    "report_type": report_type,
                    "report_data": report_data
                }
            }
        }
        response = hospital.lab_analyst.receive_message(msg)
        content = response.get("content", {})
        return api_success(
            analysis=content.get("analysis_text", ""),
            structured=content.get("structured_analysis"),
            status=content.get("status")
        )
    except Exception as exc:
        logger.error("检验报告解读失败: %s", exc, exc_info=True)
        return api_error(f"解读时出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 阶段 5: HIS 系统对接
# --------------------------------------------------------------------------- #
@app.route("/api/his/patient/<patient_id>", methods=["GET"])
@require_system_ready
def his_patient_info(patient_id):
    """从 HIS 查询患者信息。"""
    try:
        if not hospital.his_connector:
            return api_error(_("his_unavailable"), 503)
        info = hospital.his_connector.get_patient_info(patient_id)
        if info:
            return api_success(**info)
        return api_error(_("patient_not_found_his"), 404)
    except Exception as exc:
        logger.error("HIS 查询失败: %s", exc, exc_info=True)
        return api_error(f"HIS 查询出错: {exc}", 500)


@app.route("/api/his/patient/<patient_id>/registrations", methods=["GET"])
@require_system_ready
def his_registration_history(patient_id):
    """从 HIS 查询挂号记录。"""
    try:
        if not hospital.his_connector:
            return api_error(_("his_unavailable"), 503)
        records = hospital.his_connector.get_registration_history(patient_id)
        return api_success(patient_id=patient_id, registrations=records)
    except Exception as exc:
        logger.error("HIS 查询失败: %s", exc, exc_info=True)
        return api_error(f"HIS 查询出错: {exc}", 500)


@app.route("/api/his/beds", methods=["GET"])
@require_system_ready
def his_bed_availability():
    """查询床位可用情况。"""
    try:
        if not hospital.his_connector:
            return api_error(_("his_unavailable"), 503)
        dept = request.args.get("department", "")
        result = hospital.his_connector.query_available_beds(dept)
        return api_success(**result)
    except Exception as exc:
        logger.error("HIS 查询失败: %s", exc, exc_info=True)
        return api_error(f"HIS 查询出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 阶段 5: 医学知识库 RAG
# --------------------------------------------------------------------------- #
@app.route("/api/knowledge/query", methods=["POST"])
@require_system_ready
def knowledge_query():
    """知识库查询。"""
    try:
        data = request.get_json(silent=True) or {}
        query_text = data.get("query", "")
        top_k = data.get("top_k", 3)
        if not query_text:
            return api_error(_("knowledge_query_empty"), 400)
        if not hospital.knowledge_base:
            return api_error(_("knowledge_base_unavailable"), 503)
        results = hospital.knowledge_base.query(query_text, top_k=top_k)
        return api_success(query=query_text, results=results)
    except Exception as exc:
        logger.error("知识库查询失败: %s", exc, exc_info=True)
        return api_error(f"查询出错: {exc}", 500)


@app.route("/api/knowledge/context", methods=["POST"])
@require_system_ready
def knowledge_context():
    """获取诊断相关的知识库上下文。"""
    try:
        data = request.get_json(silent=True) or {}
        symptoms = data.get("symptoms", [])
        if not hospital.knowledge_base:
            return api_error(_("knowledge_base_unavailable"), 503)
        context = hospital.knowledge_base.get_context_for_diagnosis(symptoms)
        return api_success(symptoms=symptoms, context=context)
    except Exception as exc:
        logger.error("知识库上下文获取失败: %s", exc, exc_info=True)
        return api_error(f"获取上下文出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 阶段 7: 视频问诊 REST API
# --------------------------------------------------------------------------- #
@app.route("/video_room")
def video_room_page():
    """视频问诊页面。"""
    user_role = flask_session.get("user_role", "guest")
    return render_template(
        "video_room.html",
        user_id=flask_session.get("user_id", ""),
        user_role=user_role,
        user_name=flask_session.get("user_name", "访客"),
    )


@app.route("/doctor/lobby")
def doctor_lobby_page():
    """医生视频问诊大厅 - 查看等待患者并接入。"""
    user_role = flask_session.get("user_role", "guest")
    return render_template(
        "doctor_lobby.html",
        user_id=flask_session.get("user_id", ""),
        user_role=user_role,
        user_name=flask_session.get("user_name", "医生"),
    )


@app.route("/api/video/rooms", methods=["POST"])
@require_system_ready
def create_video_room():
    """创建新的视频问诊房间。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = str(data.get("patient_id", "")).strip()
        department = data.get("department", "")
        initial_symptoms = data.get("symptoms", [])
        consultation_id = data.get("consultation_id", "")

        patient_info, patient_error = _patient_or_error(patient_id)
        if patient_error:
            return api_error("发起视频问诊前必须选择已注册患者", 400)
        patient_name = patient_info.get("name", patient_id)

        if not hospital.video_room_manager:
            return api_error(_("video_unavailable"), 503)

        room = hospital.video_room_manager.create_room(
            patient_id=patient_id,
            patient_name=patient_name,
            department=department if department else None,
            initial_symptoms=initial_symptoms if initial_symptoms else None,
            consultation_id=consultation_id if consultation_id else None,
        )

        # 获取 ICE 服务器配置
        ice_servers = VIDEO_CONFIG.get_ice_servers()

        return api_success(
            room_id=room["room_id"],
            room_status=room["status"],
            ice_servers=ice_servers,
            message="视频问诊房间已创建，等待医生接入...",
        )
    except Exception as exc:
        logger.error("创建视频房间失败: %s", exc, exc_info=True)
        return api_error(f"创建视频房间时出错: {exc}", 500)


@app.route("/api/video/rooms", methods=["GET"])
@require_system_ready
def list_video_rooms():
    """获取视频房间列表（医生视角）。"""
    try:
        if not hospital.video_room_manager:
            return api_error(_("video_unavailable"), 503)

        status_filter = request.args.get("status", "")
        rooms = hospital.video_room_manager.get_all_rooms(
            status_filter=status_filter if status_filter else None
        )

        # 过滤敏感信息，返回简化版本
        simplified = []
        for r in rooms:
            simplified.append({
                "room_id": r.get("room_id"),
                "status": r.get("status"),
                "patient_name": r.get("patient_name"),
                "department": r.get("department"),
                "initial_symptoms": r.get("initial_symptoms", []),
                "created_at": r.get("created_at"),
                "waiting_since_seconds": _get_waiting_seconds(r),
            })

        return api_success(rooms=simplified, total=len(simplified))
    except Exception as exc:
        logger.error("获取视频房间列表失败: %s", exc, exc_info=True)
        return api_error(f"获取房间列表时出错: {exc}", 500)


@app.route("/api/video/rooms/<room_id>", methods=["GET"])
@require_system_ready
def get_video_room_status(room_id):
    """获取视频房间状态。"""
    try:
        if not hospital.video_room_manager:
            return api_error(_("video_unavailable"), 503)

        room = hospital.video_room_manager.get_room(room_id)
        if not room:
            return api_error(_("video_room_not_found"), 404)

        return api_success(
            room_id=room.get("room_id"),
            room_status=room.get("status"),
            patient_name=room.get("patient_name"),
            doctor_name=room.get("doctor_name"),
            department=room.get("department"),
            created_at=room.get("created_at"),
            started_at=room.get("started_at"),
            ended_at=room.get("ended_at"),
            participant_count=room.get("participant_count", 0),
            ice_servers=VIDEO_CONFIG.get_ice_servers(),
        )
    except Exception as exc:
        logger.error("获取视频房间状态失败: %s", exc, exc_info=True)
        return api_error(f"获取房间状态时出错: {exc}", 500)


@app.route("/api/video/rooms/<room_id>/join", methods=["POST"])
@require_system_ready
def join_video_room(room_id):
    """医生加入视频房间。"""
    try:
        data = request.get_json(silent=True) or {}
        doctor_id = data.get("doctor_id", flask_session.get("user_id", "unknown")).strip()
        doctor_name = data.get("doctor_name", flask_session.get("user_name", "医生")).strip()

        if not hospital.video_room_manager:
            return api_error(_("video_unavailable"), 503)

        room = hospital.video_room_manager.join_room(room_id, doctor_id, doctor_name)
        if not room:
            return api_error(_("video_join_failed"), 400)

        return api_success(
            room_id=room["room_id"],
            room_status=room["status"],
            patient_info={
                "patient_id": room.get("patient_id"),
                "patient_name": room.get("patient_name"),
                "department": room.get("department"),
                "initial_symptoms": room.get("initial_symptoms", []),
            },
            ice_servers=VIDEO_CONFIG.get_ice_servers(),
            message="已加入视频问诊房间",
        )
    except Exception as exc:
        logger.error("加入视频房间失败: %s", exc, exc_info=True)
        return api_error(f"加入房间时出错: {exc}", 500)


@app.route("/api/video/rooms/<room_id>/end", methods=["POST"])
@require_system_ready
def end_video_room(room_id):
    """结束视频问诊。"""
    try:
        data = request.get_json(silent=True) or {}
        ended_by = data.get("ended_by", "doctor").strip()

        if not hospital.video_room_manager:
            return api_error(_("video_unavailable"), 503)

        room = hospital.video_room_manager.end_room(room_id, ended_by)
        if not room:
            return api_error(_("video_room_not_found"), 404)

        # 尝试生成 AI 医疗记录
        medical_record = None
        if hospital.ai_assistant:
            try:
                medical_record = hospital.ai_assistant.generate_medical_record(room_id)
                if medical_record:
                    hospital.video_room_manager.finalize_medical_record(
                        room_id, medical_record
                    )
            except Exception as e:
                logger.warning("生成医疗记录失败: %s", e)

        # ★ 通过 Socket.IO 通知房间内所有客户端
        try:
            socketio.emit(
                "room_ended",
                {
                    "reason": f"{ended_by} 结束了视频问诊",
                    "medical_record": medical_record,
                    "transcript": room.get("transcript", []),
                },
                room=room_id,
            )
            logger.info("已通过 Socket.IO 向房间 %s 发送 room_ended 事件", room_id)
        except Exception as e:
            logger.warning("Socket.IO 通知失败（客户端可能已断开）: %s", e)

        return api_success(
            room_id=room_id,
            room_status=room.get("status"),
            medical_record=medical_record,
            message="视频问诊已结束",
        )
    except Exception as exc:
        logger.error("结束视频房间失败: %s", exc, exc_info=True)
        return api_error(f"结束房间时出错: {exc}", 500)


@app.route("/api/video/rooms/<room_id>/transcript", methods=["GET"])
@require_system_ready
def get_video_transcript(room_id):
    """获取视频问诊转录文本。"""
    try:
        if not hospital.video_room_manager:
            return api_error(_("video_unavailable"), 503)

        transcript = hospital.video_room_manager.get_transcript(room_id)
        return api_success(
            room_id=room_id,
            transcript=transcript,
            transcript_count=len(transcript),
        )
    except Exception as exc:
        logger.error("获取转录文本失败: %s", exc, exc_info=True)
        return api_error(f"获取转录文本时出错: {exc}", 500)


@app.route("/api/video/rooms/<room_id>/medical_record", methods=["GET"])
@require_system_ready
def get_video_medical_record(room_id):
    """获取视频问诊自动生成的医疗记录。"""
    try:
        if not hospital.video_room_manager:
            return api_error(_("video_unavailable"), 503)

        room = hospital.video_room_manager.get_room(room_id)
        if not room:
            return api_error(_("video_room_not_found"), 404)

        record = room.get("medical_record_final") or room.get("medical_record_draft")
        if not record:
            return api_success(
                room_id=room_id,
                medical_record=None,
                message="尚未生成医疗记录",
            )

        return api_success(
            room_id=room_id,
            medical_record=record,
            doctor_name=room.get("doctor_name"),
            department=room.get("department"),
        )
    except Exception as exc:
        logger.error("获取医疗记录失败: %s", exc, exc_info=True)
        return api_error(f"获取医疗记录时出错: {exc}", 500)


@app.route("/api/video/rooms/<room_id>/trigger_ai", methods=["POST"])
@require_system_ready
def trigger_video_ai(room_id):
    """手动触发视频问诊 AI 建议。"""
    try:
        if not hospital.ai_assistant or not hospital.video_room_manager:
            return api_error(_("ai_assistant_unavailable"), 503)

        suggestion = hospital.ai_assistant.generate_suggestion(room_id, force=True)
        if suggestion:
            hospital.video_room_manager.add_ai_suggestion(
                room_id,
                suggestion.get("type", "general"),
                suggestion.get("content", ""),
                suggestion.get("confidence", 0.5),
            )
            return api_success(
                room_id=room_id,
                suggestion=suggestion,
            )
        else:
            return api_success(
                room_id=room_id,
                suggestion=None,
                message="当前无新的 AI 建议",
            )
    except Exception as exc:
        logger.error("触发 AI 建议失败: %s", exc, exc_info=True)
        return api_error(f"触发 AI 建议时出错: {exc}", 500)


def _get_waiting_seconds(room: dict) -> int:
    """计算房间等待的秒数。"""
    try:
        created = room.get("created_at", "")
        if created:
            created_dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
            return int((datetime.now(timezone.utc).replace(tzinfo=None) - created_dt.replace(tzinfo=None)).total_seconds())
    except (ValueError, TypeError):
        pass
    return 0


# --------------------------------------------------------------------------- #
# 阶段 2: 病历导出
# --------------------------------------------------------------------------- #
@app.route("/api/patient/<patient_id>/export", methods=["GET"])
@require_system_ready
def export_patient_record(patient_id):
    """导出患者病历。"""
    try:
        format_type = request.args.get("format", "json")
        info = hospital.memory_system.get_patient_info(patient_id) or {}
        memories = hospital.memory_system.get_patient_memory(patient_id, time_window="all")
        history = hospital.memory_system.get_conversation_history(patient_id, limit=100)
        record = {
            "patient_id": patient_id,
            "info": info,
            "memories": memories,
            "conversation_history": history,
            "exported_at": datetime.now().isoformat()
        }
        if format_type == "txt":
            lines = [
                f"患者病历导出",
                f"==============",
                f"患者ID: {patient_id}",
                f"导出时间: {record['exported_at']}",
                f"",
                f"基本信息:",
                f"  姓名: {info.get('name', '未知')}",
                f"  年龄: {info.get('age', '未知')}",
                f"  电话: {info.get('phone', '未知')}",
                f"",
                f"医疗记录:",
            ]
            for m in memories:
                lines.append(f"  [{m.get('type', 'unknown')}] {m.get('metadata', {}).get('timestamp_utc', '')}")
                lines.append(f"    {json.dumps(m.get('data', {}), ensure_ascii=False, indent=2)}")
            text = "\n".join(lines)
            from flask import Response
            return Response(text, mimetype="text/plain; charset=utf-8",
                            headers={"Content-Disposition": _make_content_disposition(f"patient_{patient_id}_record.txt")})
        return api_success(record=record)
    except Exception as exc:
        logger.error("导出病历失败: %s", exc, exc_info=True)
        return api_error(f"导出病历时出错: {exc}", 500)


@app.route("/api/consultation/<consultation_id>/export", methods=["GET"])
@require_system_ready
def export_consultation(consultation_id):
    """导出单次问诊记录。"""
    try:
        format_type = request.args.get("format", "json")
        log_path = LOGS_DIR / f"interaction_log_{consultation_id}.json"
        if not log_path.exists():
            return api_error(_("log_not_found"), 404)
        with log_path.open("r", encoding="utf-8") as f:
            log_data = json.load(f)
        if format_type == "txt":
            lines = [f"问诊记录导出", f"==============", f"问诊ID: {consultation_id}", f""]
            for entry in log_data:
                ts = entry.get("timestamp", "")
                hr = entry.get("human_readable", "")
                lines.append(f"[{ts}] {hr}")
            text = "\n".join(lines)
            from flask import Response
            return Response(text, mimetype="text/plain; charset=utf-8",
                            headers={"Content-Disposition": _make_content_disposition(f"consultation_{consultation_id}.txt")})
        return api_success(consultation_id=consultation_id, logs=log_data)
    except Exception as exc:
        logger.error("导出问诊记录失败: %s", exc, exc_info=True)
        return api_error(f"导出时出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 子系统1: 心脏病患者身体跟踪 (Heart Monitor) REST API
# --------------------------------------------------------------------------- #

@app.route("/body_monitor")
def body_monitor_page():
    """心脏监护页面。"""
    return render_template("body_monitor.html")


@app.route("/api/monitor/patients", methods=["GET"])
@require_system_ready
def get_monitor_patients():
    """获取可监护的患者列表及模拟状态。"""
    try:
        all_patients = hospital.memory_system.get_registered_patients()
        active_ids = {p["patient_id"] for p in hospital.wearable_simulator.get_active_patients()}
        patient_list = []
        for pid, info in all_patients.items():
            patient_list.append({
                "patient_id": pid,
                "name": info.get("name", "未知"),
                "age": info.get("age", "未知"),
                "phone": info.get("phone", ""),
                "is_monitored": pid in active_ids,
            })
        return api_success(patients=patient_list, active_count=len(active_ids))
    except Exception as exc:
        logger.error("获取监护患者列表失败: %s", exc, exc_info=True)
        return api_error(f"获取患者列表时出错: {exc}", 500)


@app.route("/api/monitor/start", methods=["POST"])
@require_system_ready
def monitor_start():
    """启动患者生命体征监护（模拟）。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        condition = data.get("condition", "normal").strip()
        if not patient_id:
            return api_error(_("missing_params"), 400)
        if not hospital.wearable_simulator:
            return api_error(_("monitor_unavailable"), 503)
        result = hospital.wearable_simulator.start_simulation(patient_id, condition=condition)
        return api_success(**result, message=f"已启动患者 {patient_id} 的生命体征监护")
    except Exception as exc:
        logger.error("启动监护失败: %s", exc, exc_info=True)
        return api_error(f"启动监护时出错: {exc}", 500)


@app.route("/api/monitor/stop", methods=["POST"])
@require_system_ready
def monitor_stop():
    """停止患者生命体征监护（模拟）。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        if not patient_id:
            return api_error(_("missing_params"), 400)
        if not hospital.wearable_simulator:
            return api_error(_("monitor_unavailable"), 503)
        stopped = hospital.wearable_simulator.stop_simulation(patient_id)
        return api_success(patient_id=patient_id, stopped=stopped,
                           message=f"已停止患者 {patient_id} 的监护" if stopped else "该患者未被监护")
    except Exception as exc:
        logger.error("停止监护失败: %s", exc, exc_info=True)
        return api_error(f"停止监护时出错: {exc}", 500)


@app.route("/api/monitor/set_condition", methods=["POST"])
@require_system_ready
def monitor_set_condition():
    """切换模拟病情。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        condition = data.get("condition", "normal").strip()
        if not patient_id:
            return api_error(_("missing_params"), 400)
        if not hospital.wearable_simulator:
            return api_error(_("monitor_unavailable"), 503)
        result = hospital.wearable_simulator.set_condition(patient_id, condition)
        if result:
            return api_success(**result)
        return api_error(f"无效的病情: {condition}", 400)
    except Exception as exc:
        logger.error("设置模拟病情失败: %s", exc, exc_info=True)
        return api_error(f"设置病情时出错: {exc}", 500)


@app.route("/api/monitor/conditions", methods=["GET"])
@require_system_ready
def monitor_get_conditions():
    """获取可用的模拟病情列表。"""
    try:
        if not hospital.wearable_simulator:
            return api_error(_("monitor_unavailable"), 503)
        conditions = hospital.wearable_simulator.get_available_conditions()
        return api_success(conditions=conditions)
    except Exception as exc:
        logger.error("获取病情列表失败: %s", exc, exc_info=True)
        return api_error(f"获取病情列表时出错: {exc}", 500)


@app.route("/api/monitor/vitals/<patient_id>", methods=["GET"])
@require_system_ready
def monitor_get_vitals(patient_id):
    """获取患者的近期生命体征数据窗口。"""
    try:
        try:
            seconds = int(request.args.get("seconds", 60))
        except (ValueError, TypeError):
            seconds = 60
        if not hospital.body_tracker:
            return api_error(_("body_tracker_unavailable"), 503)
        vitals = hospital.body_tracker.get_vital_window(patient_id, seconds=seconds)
        return api_success(patient_id=patient_id, seconds=seconds, readings=vitals, count=len(vitals))
    except Exception as exc:
        logger.error("获取体征数据失败: %s", exc, exc_info=True)
        return api_error(f"获取体征数据时出错: {exc}", 500)


@app.route("/api/monitor/alerts/<patient_id>", methods=["GET"])
@require_system_ready
def monitor_get_alerts(patient_id):
    """获取患者的告警历史。"""
    try:
        try:
            limit = int(request.args.get("limit", 50))
        except (ValueError, TypeError):
            limit = 50
        if not hospital.body_tracker:
            return api_error(_("body_tracker_unavailable"), 503)
        alerts = hospital.body_tracker.get_alerts(patient_id, limit=limit)
        return api_success(patient_id=patient_id, alerts=alerts, count=len(alerts))
    except Exception as exc:
        logger.error("获取告警历史失败: %s", exc, exc_info=True)
        return api_error(f"获取告警历史时出错: {exc}", 500)


@app.route("/api/monitor/analyze_trends", methods=["POST"])
@require_system_ready
def monitor_analyze_trends():
    """触发 MonitorAgent LLM 趋势分析。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        time_window = data.get("time_window_seconds", 300)
        if not patient_id:
            return api_error(_("missing_params"), 400)
        if not hospital.monitor_agent:
            return api_error(_("monitor_agent_unavailable"), 503)
        msg = {
            "sender_id": "web_app",
            "content": {
                "analyze_trends_request": {
                    "patient_id": patient_id,
                    "time_window_seconds": time_window,
                }
            },
        }
        response = hospital.monitor_agent.receive_message(msg)
        content = response.get("content", {})
        return api_success(
            patient_id=patient_id,
            trend_analysis=content.get("trend_analysis"),
            vital_signs_summary=content.get("vital_signs_summary"),
            recent_alerts=content.get("recent_alerts"),
            patient_info=content.get("patient_info"),
        )
    except Exception as exc:
        logger.error("趋势分析失败: %s", exc, exc_info=True)
        return api_error(f"趋势分析时出错: {exc}", 500)


@app.route("/api/monitor/generate_report", methods=["POST"])
@require_system_ready
def monitor_generate_report():
    """触发 MonitorAgent 生成综合监护报告。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        if not patient_id:
            return api_error(_("missing_params"), 400)
        if not hospital.monitor_agent:
            return api_error(_("monitor_agent_unavailable"), 503)
        msg = {
            "sender_id": "web_app",
            "content": {
                "generate_report_request": {
                    "patient_id": patient_id,
                }
            },
        }
        response = hospital.monitor_agent.receive_message(msg)
        content = response.get("content", {})
        return api_success(
            patient_id=patient_id,
            monitor_report=content.get("monitor_report"),
            vital_summary=content.get("vital_summary"),
            alert_count=content.get("alert_count"),
            patient_info=content.get("patient_info"),
            generated_at=content.get("generated_at"),
        )
    except Exception as exc:
        logger.error("生成监护报告失败: %s", exc, exc_info=True)
        return api_error(f"生成报告时出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 设备抽象层 REST API — /api/devices/*
# --------------------------------------------------------------------------- #

@app.route("/api/devices", methods=["GET"])
@require_system_ready
def list_devices():
    """列出所有注册的设备。可选筛选: ?patient_id=xxx&type=ecg_monitor"""
    try:
        patient_id = request.args.get("patient_id", "").strip() or None
        type_filter = request.args.get("type", "").strip() or None
        device_type = None
        if type_filter:
            try:
                from utils.device_interface import DeviceType
                device_type = DeviceType(type_filter)
            except ValueError:
                pass
        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)
        devices = hospital.device_manager.list_devices(
            device_type=device_type, patient_id=patient_id,
        )
        return api_success(devices=devices, count=len(devices))
    except Exception as exc:
        logger.error("列出设备失败: %s", exc, exc_info=True)
        return api_error(f"列出设备时出错: {exc}", 500)


@app.route("/api/devices/register", methods=["POST"])
@require_system_ready
def register_device():
    """注册一个新设备。

    Body: {
        "device_type": "ecg_monitor",
        "patient_id": "PAT-XXXXXXXX",
        "device_name": "我的ECG",
        "config": {"sampling_rate": 500, "lead_count": 12}
    }
    """
    try:
        data = request.get_json(silent=True) or {}
        device_type_str = data.get("device_type", "").strip()
        patient_id = data.get("patient_id", "").strip()
        device_name = (
            data.get("device_name", "").strip()
            or f"{device_type_str}-{datetime.now().strftime('%H%M%S')}"
        )

        if not device_type_str:
            return api_error("缺少 device_type", 400)

        from utils.device_interface import DeviceType
        try:
            device_type = DeviceType(device_type_str)
        except ValueError:
            valid_types = [t.value for t in DeviceType]
            return api_error(
                f"不支持的设备类型: {device_type_str}。支持: {valid_types}", 400,
            )

        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)

        # 根据类型创建设备
        config = data.get("config", {})
        device = None

        if device_type == DeviceType.WEARABLE:
            if not hospital.wearable_simulator:
                return api_error("可穿戴模拟器不可用", 503)
            device = hospital.wearable_simulator
            device.patient_id = patient_id or device.patient_id
            device.device_name = device_name

        elif device_type == DeviceType.ECG_MONITOR:
            from utils.ecg_monitor_device import ECGMonitorDevice
            device = ECGMonitorDevice(
                patient_id=patient_id,
                device_name=device_name,
                sampling_rate=float(config.get("sampling_rate", 500.0)),
                lead_count=int(config.get("lead_count", 12)),
                manufacturer=str(config.get("manufacturer", "迈瑞医疗")),
                model=str(config.get("model", "BeneHeart R12")),
            )

        elif device_type in (DeviceType.BP_MONITOR, DeviceType.PULSE_OXIMETER, DeviceType.THERMOMETER):
            # 这些设备类型没有内置模拟器，通过 ExternalDeviceProxy 注册为外部设备
            if ExternalDeviceProxy is None:
                return api_error("外部设备代理模块不可用", 503)
            import uuid
            device_id = str(uuid.uuid4())[:8]
            device = ExternalDeviceProxy(
                device_type=device_type,
                device_name=device_name,
                patient_id=patient_id,
                manufacturer=str(config.get("manufacturer", "未知厂商")),
                model=str(config.get("model", "未知型号")),
                connection_type="rest",
                remote_address=request.remote_addr or "",
            )
            device.device_id = device_id
            if config:
                device.configure(config)
            logger.info(
                "通过 register 端点创建外部设备代理: %s (%s)", device_id, device_type_str,
            )

        if device is None:
            return api_error("无法创建设备实例", 500)

        result = hospital.device_manager.register_device(device)

        # 如果是外部设备代理，生成 API Key
        extra = {}
        if hasattr(device, "push_reading"):
            if hospital.device_auth:
                key_id, api_key = hospital.device_auth.generate_api_key(
                    result["device_id"], device_type_str,
                )
                extra["api_key"] = api_key
                extra["key_id"] = key_id
            device.connect()
            extra["connection_type"] = device.connection_type

        return api_success(
            device=result,
            message=f"设备 {result['device_id']} ({result['device_type_label']}) 注册成功",
            **extra,
        )
    except ValueError as e:
        return api_error(str(e), 409)
    except RuntimeError as e:
        return api_error(str(e), 429)
    except Exception as exc:
        logger.error("注册设备失败: %s", exc, exc_info=True)
        return api_error(f"注册设备时出错: {exc}", 500)


@app.route("/api/devices/<device_id>", methods=["GET"])
@require_system_ready
def get_device(device_id):
    """获取设备详情和状态。"""
    try:
        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)
        device = hospital.device_manager.get_device(device_id)
        if device is None:
            return api_error(f"设备 {device_id} 不存在", 404)
        return api_success(device=device.get_status())
    except Exception as exc:
        logger.error("获取设备状态失败: %s", exc, exc_info=True)
        return api_error(f"获取设备状态时出错: {exc}", 500)


@app.route("/api/devices/<device_id>", methods=["DELETE"])
@require_system_ready
def unregister_device(device_id):
    """注销一个设备。"""
    try:
        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)
        ok = hospital.device_manager.unregister_device(device_id)
        if not ok:
            return api_error(f"设备 {device_id} 不存在", 404)
        return api_success(device_id=device_id, message=f"设备 {device_id} 已注销")
    except Exception as exc:
        logger.error("注销设备失败: %s", exc, exc_info=True)
        return api_error(f"注销设备时出错: {exc}", 500)


@app.route("/api/devices/<device_id>/connect", methods=["POST"])
@require_system_ready
def device_connect(device_id):
    """连接设备。"""
    try:
        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)
        device = hospital.device_manager.get_device(device_id)
        if device is None:
            return api_error(f"设备 {device_id} 不存在", 404)
        ok = device.connect()
        return api_success(
            device_id=device_id, connected=ok,
            device_status=device.status.value if hasattr(device, 'status') else "unknown",
            device=device.to_dict(),
        )
    except Exception as exc:
        logger.error("设备连接失败: %s", exc, exc_info=True)
        return api_error(f"设备连接时出错: {exc}", 500)


@app.route("/api/devices/<device_id>/disconnect", methods=["POST"])
@require_system_ready
def device_disconnect(device_id):
    """断开设备连接。"""
    try:
        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)
        device = hospital.device_manager.get_device(device_id)
        if device is None:
            return api_error(f"设备 {device_id} 不存在", 404)
        ok = device.disconnect()
        return api_success(
            device_id=device_id, disconnected=ok,
            device=device.to_dict(),
        )
    except Exception as exc:
        logger.error("设备断开失败: %s", exc, exc_info=True)
        return api_error(f"设备断开时出错: {exc}", 500)


@app.route("/api/devices/<device_id>/start", methods=["POST"])
@require_system_ready
def device_start_streaming(device_id):
    """启动设备数据流。

    Body: {"patient_id": "...", "condition": "normal"} (可选，传递到 start_streaming)
    """
    try:
        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)
        device = hospital.device_manager.get_device(device_id)
        if device is None:
            return api_error(f"设备 {device_id} 不存在", 404)
        kwargs = request.get_json(silent=True) or {}
        ok = device.start_streaming(**kwargs)
        return api_success(
            device_id=device_id, streaming=ok,
            device=device.to_dict(),
        )
    except Exception as exc:
        logger.error("启动设备数据流失败: %s", exc, exc_info=True)
        return api_error(f"启动设备数据流时出错: {exc}", 500)


@app.route("/api/devices/<device_id>/stop", methods=["POST"])
@require_system_ready
def device_stop_streaming(device_id):
    """停止设备数据流。"""
    try:
        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)
        device = hospital.device_manager.get_device(device_id)
        if device is None:
            return api_error(f"设备 {device_id} 不存在", 404)
        ok = device.stop_streaming()
        return api_success(
            device_id=device_id, stopped=ok,
            device=device.to_dict(),
        )
    except Exception as exc:
        logger.error("停止设备数据流失败: %s", exc, exc_info=True)
        return api_error(f"停止设备数据流时出错: {exc}", 500)


@app.route("/api/devices/<device_id>/configure", methods=["POST"])
@require_system_ready
def device_configure(device_id):
    """配置设备参数。

    Body: {"config": {"hr_base": 80, "st_elevation": 0.1, ...}}
    """
    try:
        data = request.get_json(silent=True) or {}
        config = data.get("config", {})
        if not config:
            return api_error("缺少配置参数 config", 400)
        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)
        device = hospital.device_manager.get_device(device_id)
        if device is None:
            return api_error(f"设备 {device_id} 不存在", 404)
        ok = device.configure(config)
        return api_success(
            device_id=device_id, configured=ok,
            device=device.to_dict(),
        )
    except Exception as exc:
        logger.error("设备配置失败: %s", exc, exc_info=True)
        return api_error(f"设备配置时出错: {exc}", 500)


@app.route("/api/devices/<device_id>/reading", methods=["GET"])
@require_system_ready
def device_get_reading(device_id):
    """获取设备最新一次即时读数。"""
    try:
        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)
        device = hospital.device_manager.get_device(device_id)
        if device is None:
            return api_error(f"设备 {device_id} 不存在", 404)
        reading = device.get_reading()
        if reading is None:
            return api_success(
                device_id=device_id, reading=None,
                message="设备当前无可用的读数数据",
            )
        return api_success(device_id=device_id, reading=reading)
    except Exception as exc:
        logger.error("获取设备读数失败: %s", exc, exc_info=True)
        return api_error(f"获取设备读数时出错: {exc}", 500)


@app.route("/api/devices/types", methods=["GET"])
def device_get_types():
    """列出所有支持的设备类型。"""
    try:
        from utils.device_interface import DeviceType
        types = [
            {
                "type": t.value,
                "label": DeviceType.get_label(t),
                "description": {
                    "wearable": "可穿戴手环/手表 — 心率、血氧、血压、体温",
                    "ecg_monitor": "12导联心电监护仪 — 多导联ECG波形、ST段、QTc",
                    "bp_monitor": "血压监护仪 — 自动血压测量（通过外部设备接入）",
                    "pulse_oximeter": "脉搏血氧仪 — 连续SpO₂监测（通过外部设备接入）",
                    "thermometer": "体温计 — 连续体温监测（通过外部设备接入）",
                }.get(t.value, ""),
            }
            for t in DeviceType
        ]
        return api_success(device_types=types)
    except Exception as exc:
        logger.error("获取设备类型失败: %s", exc, exc_info=True)
        return api_error(f"获取设备类型时出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 外部设备接入 (REST 通道) — 注册、数据推送、心跳
# --------------------------------------------------------------------------- #


@app.route("/api/devices/register-external", methods=["POST"])
@require_system_ready
def register_external_device():
    """注册一个外部真实医疗设备，返回 device_id 和 API Key。

    Body: {
        "device_type": "ecg_monitor" | "bp_monitor" | "pulse_oximeter" | "thermometer" | "wearable",
        "device_name": "迈瑞 BeneHeart R12 - 3楼ICU",
        "patient_id": "PAT-XXXXXXXX",              // 可选
        "manufacturer": "迈瑞医疗",                 // 可选
        "model": "BeneHeart R12",                  // 可选
        "config": {"sampling_rate": 500},           // 可选
        "connection_type": "rest"                   // 可选, 默认 "rest"
    }

    Response: {
        "status": "success",
        "device_id": "abc12345",
        "api_key": "dhk_a1b2c3d4...",
        "device": {...},
        "message": "外部设备注册成功。请保存 api_key，它在后续请求中不可恢复。"
    }
    """
    try:
        data = request.get_json(silent=True) or {}
        device_type_str = data.get("device_type", "").strip()
        device_name = data.get("device_name", "").strip()
        patient_id = data.get("patient_id", "").strip()
        manufacturer = data.get("manufacturer", "未知厂商").strip()
        model = data.get("model", "未知型号").strip()
        config = data.get("config", {}) or {}
        connection_type = data.get("connection_type", "rest").strip()

        if not device_type_str:
            return api_error("缺少 device_type", 400)
        if not device_name:
            return api_error("缺少 device_name", 400)

        from utils.device_interface import DeviceType
        try:
            device_type = DeviceType(device_type_str)
        except ValueError:
            valid_types = [t.value for t in DeviceType]
            return api_error(
                f"不支持的设备类型: {device_type_str}。支持: {valid_types}", 400,
            )

        if connection_type not in ("rest", "socketio"):
            return api_error("connection_type 必须是 rest 或 socketio", 400)

        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)
        if not hospital.device_auth:
            return api_error("设备认证服务不可用", 503)
        if ExternalDeviceProxy is None:
            return api_error("外部设备代理模块不可用", 503)

        # 生成 device_id 并创建 ExternalDeviceProxy
        import uuid
        device_id = str(uuid.uuid4())[:8]
        remote_address = request.remote_addr or ""

        proxy = ExternalDeviceProxy(
            device_type=device_type,
            device_name=device_name,
            patient_id=patient_id,
            manufacturer=manufacturer,
            model=model,
            connection_type=connection_type,
            remote_address=remote_address,
        )
        # 覆盖自动生成的 device_id
        proxy.device_id = device_id

        # 配置
        if config:
            proxy.configure(config)

        # 生成 API Key
        key_id, api_key = hospital.device_auth.generate_api_key(
            device_id, device_type_str,
        )

        # 注册到管理器（自动注入回调、启动心跳监控）
        device_info = hospital.device_manager.register_device(proxy)

        # 标记为在线
        proxy.connect()

        logger.info(
            "外部设备注册成功: %s (%s), key_id=%s, 来源=%s",
            device_id, device_name, key_id, remote_address,
        )

        return api_success(
            device_id=device_id,
            api_key=api_key,
            key_id=key_id,
            device=device_info,
            message="外部设备注册成功。请立即保存 api_key — 关闭此响应后将无法再次获取原始密钥。",
        )
    except RuntimeError as e:
        return api_error(str(e), 429)
    except ValueError as e:
        return api_error(str(e), 409)
    except Exception as exc:
        logger.error("注册外部设备失败: %s", exc, exc_info=True)
        return api_error(f"注册外部设备时出错: {exc}", 500)


@app.route("/api/devices/<device_id>/data", methods=["POST"])
@require_system_ready
@require_device_auth
def device_push_data(device_id):
    """外部设备推送读数数据。

    Headers:
        X-Device-API-Key: dhk_...

    Body: {
        "readings": [
            {
                "heart_rate": 78.5,
                "spo2": 97.2,
                "bp_systolic": 125,
                "bp_diastolic": 82,
                "temperature": 36.8,
                "timestamp_utc": "2026-07-12T10:30:00Z"
            }
        ]
    }

    Response: {
        "status": "success",
        "accepted": 1,
        "alerts": [],
        "message": "已接收 1 条读数"
    }
    """
    try:
        data = request.get_json(silent=True) or {}
        readings = data.get("readings", [])

        if not readings:
            return api_error("缺少 readings 字段", 400)

        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)

        device = hospital.device_manager.get_device(device_id)
        if device is None:
            return api_error(f"设备 {device_id} 不存在", 404)
        if not hasattr(device, "push_reading"):
            return api_error(f"设备 {device_id} 不是外部设备，不支持数据推送", 400)

        # 支持单条读数或批量读数
        if isinstance(readings, dict):
            readings = [readings]
        if not isinstance(readings, list):
            return api_error("readings 必须是对象或数组", 400)

        all_alerts = []
        for reading in readings:
            if not isinstance(reading, dict):
                continue
            # push_reading → _emit_reading → DeviceManager → BodyTracker
            device.push_reading(reading)

        # 更新心跳时间戳
        if hasattr(device, "heartbeat"):
            device.heartbeat()

        accepted = len(readings)
        logger.info(
            "外部设备 %s 推送 %d 条读数 (来源=%s)",
            device_id, accepted, request.remote_addr,
        )

        return api_success(
            device_id=device_id,
            accepted=accepted,
            alerts=all_alerts,
            message=f"已接收 {accepted} 条读数",
        )
    except Exception as exc:
        logger.error("设备数据推送失败 %s: %s", device_id, exc, exc_info=True)
        return api_error(f"推送数据时出错: {exc}", 500)


@app.route("/api/devices/<device_id>/heartbeat", methods=["POST"])
@require_system_ready
@require_device_auth
def device_heartbeat(device_id):
    """外部设备心跳端点 — 维持在线状态。

    Headers:
        X-Device-API-Key: dhk_...

    Response: {
        "status": "success",
        "device_id": "...",
        "device_status": "streaming",
        "server_time_utc": "...",
        "message": "心跳已接收"
    }
    """
    try:
        if not hospital.device_manager:
            return api_error("设备管理器不可用", 503)

        device = hospital.device_manager.get_device(device_id)
        if device is None:
            return api_error(f"设备 {device_id} 不存在", 404)
        if not hasattr(device, "heartbeat"):
            return api_error(f"设备 {device_id} 不是外部设备", 400)

        device.heartbeat()
        device_status = device.status.value if device.status else "unknown"

        return api_success(
            device_id=device_id,
            device_status=device_status,
            server_time_utc=datetime.now(timezone.utc).isoformat(),
            message="心跳已接收",
        )
    except Exception as exc:
        logger.error("设备心跳失败 %s: %s", device_id, exc, exc_info=True)
        return api_error(f"心跳处理时出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 子系统2: 残疾患者外骨骼三维评定 (Rehab Assessment) REST API
# --------------------------------------------------------------------------- #

@app.route("/rehab_assessment")
def rehab_assessment_page():
    """康复评定页面。"""
    return render_template("rehab_assessment.html")


@app.route("/api/rehab/save_measurement", methods=["POST"])
@require_system_ready
def rehab_save_measurement():
    """保存一次关节测量。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        joint_name = data.get("joint_name", "")
        angle = data.get("angle")
        plane = data.get("plane", "sagittal")
        side = data.get("side", "right")
        if not patient_id or not joint_name or angle is None:
            return api_error(_("missing_params"), 400)
        if not hospital.pose_analyzer:
            return api_error(_("pose_analyzer_unavailable"), 503)
        measurement = {
            "patient_id": patient_id,
            "joint_name": joint_name,
            "angle": float(angle),
            "plane": plane,
            "side": side,
            "session_id": data.get("session_id", ""),
            "notes": data.get("notes", ""),
        }
        hospital.pose_analyzer.save_measurement(patient_id, measurement)
        return api_success(measurement=measurement, message="测量已保存")
    except Exception as exc:
        logger.error("保存测量失败: %s", exc, exc_info=True)
        return api_error(f"保存测量时出错: {exc}", 500)


@app.route("/api/rehab/save_batch_measurements", methods=["POST"])
@require_system_ready
def rehab_save_batch_measurements():
    """批量保存关节测量。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        measurements = data.get("measurements", [])
        if not patient_id or not measurements:
            return api_error(_("missing_params"), 400)
        if not hospital.pose_analyzer:
            return api_error(_("pose_analyzer_unavailable"), 503)
        saved = 0
        for m in measurements:
            if m.get("joint_name") and m.get("angle") is not None:
                hospital.pose_analyzer.save_measurement(patient_id, {
                    "patient_id": patient_id,
                    "joint_name": m["joint_name"],
                    "angle": float(m["angle"]),
                    "plane": m.get("plane", "sagittal"),
                    "side": m.get("side", "right"),
                    "session_id": data.get("session_id", ""),
                    "notes": m.get("notes", ""),
                })
                saved += 1
        return api_success(saved_count=saved, message=f"已保存 {saved} 条测量")
    except Exception as exc:
        logger.error("批量保存测量失败: %s", exc, exc_info=True)
        return api_error(f"批量保存时出错: {exc}", 500)


@app.route("/api/rehab/measurements/<patient_id>", methods=["GET"])
@require_system_ready
def rehab_get_measurements(patient_id):
    """获取患者关节测量历史。"""
    try:
        joint_name = request.args.get("joint")
        limit = request.args.get("limit")
        if limit:
            limit = int(limit)
        if not hospital.pose_analyzer:
            return api_error(_("pose_analyzer_unavailable"), 503)
        measurements = hospital.pose_analyzer.get_measurement_history(
            patient_id, joint_name=joint_name, limit=limit
        )
        return api_success(patient_id=patient_id, measurements=measurements, count=len(measurements))
    except Exception as exc:
        logger.error("获取测量历史失败: %s", exc, exc_info=True)
        return api_error(f"获取测量时出错: {exc}", 500)


@app.route("/api/rehab/assess_rom", methods=["POST"])
@require_system_ready
def rehab_assess_rom():
    """触发 RehabAssessmentAgent ROM 评定。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        joint_name = data.get("joint_name", "")
        rom_data = data.get("rom_data", {})
        if not patient_id or not joint_name:
            return api_error(_("missing_params"), 400)
        if not hospital.rehab_assessment_agent:
            return api_error(_("rehab_agent_unavailable"), 503)
        msg = {
            "sender_id": "web_app",
            "content": {
                "assess_rom_request": {
                    "patient_id": patient_id,
                    "joint_name": joint_name,
                    "rom_data": rom_data,
                }
            },
        }
        response = hospital.rehab_assessment_agent.receive_message(msg)
        content = response.get("content", {})
        return api_success(
            patient_id=patient_id,
            rom_assessment=content.get("rom_assessment"),
        )
    except Exception as exc:
        logger.error("ROM 评定失败: %s", exc, exc_info=True)
        return api_error(f"ROM 评定时出错: {exc}", 500)


@app.route("/api/rehab/assess_gait", methods=["POST"])
@require_system_ready
def rehab_assess_gait():
    """触发 RehabAssessmentAgent 步态评定。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        gait_params = data.get("gait_parameters", {})
        if not patient_id:
            return api_error(_("missing_params"), 400)
        if not hospital.rehab_assessment_agent:
            return api_error(_("rehab_agent_unavailable"), 503)
        msg = {
            "sender_id": "web_app",
            "content": {
                "assess_gait_request": {
                    "patient_id": patient_id,
                    "gait_parameters": gait_params,
                }
            },
        }
        response = hospital.rehab_assessment_agent.receive_message(msg)
        content = response.get("content", {})
        return api_success(
            patient_id=patient_id,
            gait_assessment=content.get("gait_assessment"),
        )
    except Exception as exc:
        logger.error("步态评定失败: %s", exc, exc_info=True)
        return api_error(f"步态评定时出错: {exc}", 500)


@app.route("/api/rehab/generate_report", methods=["POST"])
@require_system_ready
def rehab_generate_report():
    """触发 RehabAssessmentAgent 生成康复进展报告。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        current_data = data.get("current_data", {})
        if not patient_id:
            return api_error(_("missing_params"), 400)
        if not hospital.rehab_assessment_agent:
            return api_error(_("rehab_agent_unavailable"), 503)
        msg = {
            "sender_id": "web_app",
            "content": {
                "generate_progress_report": {
                    "patient_id": patient_id,
                    "current_data": current_data,
                }
            },
        }
        response = hospital.rehab_assessment_agent.receive_message(msg)
        content = response.get("content", {})
        return api_success(
            patient_id=patient_id,
            progress_report=content.get("progress_report"),
            generated_at=content.get("generated_at"),
        )
    except Exception as exc:
        logger.error("生成康复报告失败: %s", exc, exc_info=True)
        return api_error(f"生成报告时出错: {exc}", 500)


@app.route("/api/rehab/save_baseline", methods=["POST"])
@require_system_ready
def rehab_save_baseline():
    """保存患者康复基线数据。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        measurements = data.get("measurements", {})
        gait_params = data.get("gait_parameters")
        if not patient_id or not measurements:
            return api_error(_("missing_params"), 400)
        if not hospital.pose_analyzer:
            return api_error(_("pose_analyzer_unavailable"), 503)
        baseline = {"measurements": measurements}
        if gait_params:
            baseline["gait_parameters"] = gait_params
        hospital.pose_analyzer.save_baseline(patient_id, baseline)
        return api_success(patient_id=patient_id, message="基线已保存")
    except Exception as exc:
        logger.error("保存基线失败: %s", exc, exc_info=True)
        return api_error(f"保存基线时出错: {exc}", 500)


@app.route("/api/rehab/baseline/<patient_id>", methods=["GET"])
@require_system_ready
def rehab_get_baseline(patient_id):
    """获取患者康复基线数据。"""
    try:
        if not hospital.pose_analyzer:
            return api_error(_("pose_analyzer_unavailable"), 503)
        baseline = hospital.pose_analyzer.get_baseline(patient_id)
        if baseline:
            return api_success(patient_id=patient_id, baseline=baseline)
        return api_success(patient_id=patient_id, baseline=None, message="该患者尚未设置基线")
    except Exception as exc:
        logger.error("获取基线失败: %s", exc, exc_info=True)
        return api_error(f"获取基线时出错: {exc}", 500)


@app.route("/api/rehab/compare", methods=["POST"])
@require_system_ready
def rehab_compare_baseline():
    """对比当前测量与基线。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        if not patient_id:
            return api_error(_("missing_params"), 400)
        if not hospital.rehab_assessment_agent:
            return api_error(_("rehab_agent_unavailable"), 503)
        msg = {
            "sender_id": "web_app",
            "content": {
                "compare_baseline_request": {
                    "patient_id": patient_id,
                }
            },
        }
        response = hospital.rehab_assessment_agent.receive_message(msg)
        content = response.get("content", {})
        return api_success(
            patient_id=patient_id,
            comparison=content.get("comparison"),
        )
    except Exception as exc:
        logger.error("基线对比失败: %s", exc, exc_info=True)
        return api_error(f"基线对比时出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 子系统2 增强: 姿态告警与跌倒检测 (Features 1+2) REST API
# --------------------------------------------------------------------------- #

@app.route("/api/rehab/posture_alerts/<patient_id>", methods=["GET"])
@require_system_ready
def rehab_get_posture_alerts(patient_id):
    """获取姿态异常告警历史。"""
    try:
        try:
            limit = int(request.args.get("limit", 50))
        except (ValueError, TypeError):
            limit = 50
        if not hospital.posture_monitor:
            return api_error(_("posture_monitor_unavailable"), 503)
        alerts = hospital.posture_monitor.get_posture_alerts(patient_id, limit=limit)
        return api_success(patient_id=patient_id, alerts=alerts, count=len(alerts))
    except Exception as exc:
        logger.error("获取姿态告警失败: %s", exc, exc_info=True)
        return api_error(f"获取姿态告警时出错: {exc}", 500)


@app.route("/api/rehab/fall_events/<patient_id>", methods=["GET"])
@require_system_ready
def rehab_get_fall_events(patient_id):
    """获取跌倒事件历史。"""
    try:
        try:
            limit = int(request.args.get("limit", 50))
        except (ValueError, TypeError):
            limit = 50
        if not hospital.posture_monitor:
            return api_error(_("posture_monitor_unavailable"), 503)
        events = hospital.posture_monitor.get_fall_events(patient_id, limit=limit)
        return api_success(patient_id=patient_id, events=events, count=len(events))
    except Exception as exc:
        logger.error("获取跌倒事件失败: %s", exc, exc_info=True)
        return api_error(f"获取跌倒事件时出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 子系统2 增强: 运动指导 (Feature 3) REST API
# --------------------------------------------------------------------------- #

@app.route("/api/rehab/exercise_templates", methods=["GET"])
@require_system_ready
def rehab_get_exercise_templates():
    """获取可用的康复训练模板。"""
    try:
        if not hospital.exercise_guide:
            return api_error(_("exercise_guide_unavailable"), 503)
        templates = hospital.exercise_guide.get_available_templates()
        return api_success(templates=templates)
    except Exception as exc:
        logger.error("获取训练模板失败: %s", exc, exc_info=True)
        return api_error(f"获取训练模板时出错: {exc}", 500)


@app.route("/api/rehab/exercise_sessions/<patient_id>", methods=["GET"])
@require_system_ready
def rehab_get_exercise_sessions(patient_id):
    """获取患者的训练会话历史。"""
    try:
        try:
            limit = int(request.args.get("limit", 20))
        except (ValueError, TypeError):
            limit = 20
        if not hospital.exercise_guide:
            return api_error(_("exercise_guide_unavailable"), 503)
        sessions = hospital.exercise_guide.get_exercise_sessions(patient_id, limit=limit)
        return api_success(patient_id=patient_id, sessions=sessions, count=len(sessions))
    except Exception as exc:
        logger.error("获取训练会话失败: %s", exc, exc_info=True)
        return api_error(f"获取训练会话时出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 外骨骼标定与康复评定增强 REST API
# --------------------------------------------------------------------------- #

@app.route("/api/rehab/calibrate_exoskeleton", methods=["POST"])
@require_system_ready
def rehab_calibrate_exoskeleton():
    """生成外骨骼个性化标定档案。

    根据患者 ROM 基线、关节角度测量及运动能力等级，
    计算适配的安全扭矩限值和角度目标。
    """
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        exo_model = data.get("exo_model", "default")
        joint_filter = data.get("joints")  # 可选

        if not patient_id:
            return api_error(_("missing_params"), 400)

        if not hospital.exoskeleton_calibrator:
            # 降级: 使用 pose_analyzer + settings 回退
            if not hospital.pose_analyzer:
                return api_error(_("exoskeleton_calibrator_unavailable"), 503)
            try:
                from config.settings import SETTINGS
                baseline = hospital.pose_analyzer.get_baseline(patient_id)
                measurements = hospital.pose_analyzer.get_measurement_history(patient_id) or []
                profile = {
                    "patient_id": patient_id,
                    "exo_model": exo_model,
                    "generated_at": datetime.now().isoformat(),
                    "calibration_params": {
                        "torque_limits": {
                            "hip": {
                                "flexion_max": SETTINGS.exoskeleton_torque_hip_max,
                                "extension_max": SETTINGS.exoskeleton_torque_hip_max * 0.7,
                            },
                            "knee": {
                                "flexion_max": SETTINGS.exoskeleton_torque_knee_max,
                                "extension_max": SETTINGS.exoskeleton_torque_knee_max * 0.8,
                            },
                            "ankle": {
                                "dorsiflexion_max": SETTINGS.exoskeleton_torque_ankle_max * 0.5,
                                "plantarflexion_max": SETTINGS.exoskeleton_torque_ankle_max,
                            },
                        },
                        "rom_targets": {
                            "hip_flexion": SETTINGS.exoskeleton_rom_hip_flexion - SETTINGS.exoskeleton_rom_safety_margin,
                            "hip_extension": SETTINGS.exoskeleton_rom_hip_extension - SETTINGS.exoskeleton_rom_safety_margin,
                            "knee_flexion": SETTINGS.exoskeleton_rom_knee_flexion - SETTINGS.exoskeleton_rom_safety_margin,
                            "ankle_dorsiflexion": SETTINGS.exoskeleton_rom_ankle_dorsiflexion - SETTINGS.exoskeleton_rom_safety_margin,
                            "ankle_plantarflexion": SETTINGS.exoskeleton_rom_ankle_plantarflexion - SETTINGS.exoskeleton_rom_safety_margin,
                        },
                        "safety_margins": {
                            "rom_margin_deg": SETTINGS.exoskeleton_rom_safety_margin,
                            "angle_tolerance_deg": SETTINGS.exoskeleton_calibration_angle_tolerance,
                        },
                        "slopes": {
                            "torque_rise": SETTINGS.exoskeleton_torque_slope_rise,
                            "torque_fall": SETTINGS.exoskeleton_torque_slope_fall,
                        },
                    },
                    "baseline_reference": baseline,
                    "recent_measurements_count": len(measurements),
                    "calibration_mode": "fallback",
                }
                return api_success(calibration_profile=profile)
            except Exception as fb_exc:
                logger.error("标定降级方案失败: %s", fb_exc)
                return api_error(f"标定服务不可用: {fb_exc}", 503)

        profile = hospital.exoskeleton_calibrator.generate_calibration_profile(
            patient_id, joint_filter=joint_filter, exo_model=exo_model
        )
        return api_success(calibration_profile=profile)
    except Exception as exc:
        logger.error("外骨骼标定失败: %s", exc, exc_info=True)
        return api_error(f"外骨骼标定时出错: {exc}", 500)


@app.route("/api/rehab/adl_assessment", methods=["POST"])
@require_system_ready
def rehab_adl_assessment():
    """执行 ADL (日常生活活动能力) 评估。

    支持 Barthel Index 和 FIM 两种量表。
    请求体需包含患者 ID、评估类型及观测条目。
    """
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        assessment_type = data.get("assessment_type", "barthel").lower()
        observations = data.get("observations", {})

        if not patient_id:
            return api_error(_("missing_params"), 400)
        if assessment_type not in ("barthel", "fim"):
            return api_error("不支持评估类型，请使用 barthel 或 fim", 400)

        if hospital.adl_assessor:
            result = hospital.adl_assessor.evaluate(
                patient_id, assessment_type=assessment_type, observations=observations
            )
        else:
            # 降级: 使用 rehab_assessment_agent 处理
            if not hospital.rehab_assessment_agent:
                return api_error("ADL 评估服务不可用", 503)
            msg = {
                "sender_id": "web_app",
                "content": {
                    "adl_assessment_request": {
                        "patient_id": patient_id,
                        "assessment_type": assessment_type,
                        "observations": observations,
                    }
                },
            }
            response = hospital.rehab_assessment_agent.receive_message(msg)
            content = response.get("content", {})
            result = content.get("adl_assessment", {})

        return api_success(
            patient_id=patient_id,
            assessment_type=assessment_type,
            adl_result=result,
            generated_at=datetime.now().isoformat(),
        )
    except Exception as exc:
        logger.error("ADL 评估失败: %s", exc, exc_info=True)
        return api_error(f"ADL 评估时出错: {exc}", 500)


@app.route("/api/rehab/save_adl", methods=["POST"])
@require_system_ready
def rehab_save_adl():
    """保存 ADL 评估结果到患者档案。"""
    try:
        data = request.get_json(silent=True) or {}
        patient_id = data.get("patient_id", "").strip()
        assessment_type = data.get("assessment_type", "barthel").lower()
        score = data.get("score")
        items = data.get("items", {})  # 各条目分项得分
        assessor_name = data.get("assessor_name", "")

        if not patient_id or score is None:
            return api_error(_("missing_params"), 400)
        if assessment_type not in ("barthel", "fim"):
            return api_error("不支持评估类型", 400)

        if hospital.adl_assessor:
            result = hospital.adl_assessor.save_assessment(
                patient_id,
                assessment_type=assessment_type,
                score=float(score),
                items=items,
                assessor_name=assessor_name,
            )
        else:
            # 降级: 直接存入 memory
            key = f"adl_{assessment_type}_assessments"
            entry = {
                "assessment_type": assessment_type,
                "score": float(score),
                "items": items,
                "assessor_name": assessor_name,
                "saved_at": datetime.now().isoformat(),
            }
            hospital.memory_system.append_grouped_entry(key, patient_id, entry)
            result = {"saved": True, "entry": entry}

        return api_success(patient_id=patient_id, saved=result)
    except Exception as exc:
        logger.error("保存 ADL 评估失败: %s", exc, exc_info=True)
        return api_error(f"保存 ADL 时出错: {exc}", 500)


@app.route("/api/rehab/trend_analysis/<patient_id>", methods=["GET"])
@require_system_ready
def rehab_trend_analysis(patient_id):
    """获取康复趋势分析。

    分析患者 ROM / 步速 / 功能量表等时序数据趋势方向，
    预测未来值，并判断是否达到 MCID 显著性阈值。
    """
    try:
        metric = request.args.get("metric", "rom")
        try:
            time_range_days = int(request.args.get("time_range_days", 30))
        except (ValueError, TypeError):
            time_range_days = 30

        if hospital.trend_analyzer:
            analysis = hospital.trend_analyzer.analyze(
                patient_id, metric=metric, time_range_days=time_range_days
            )
        else:
            # 降级: 基于测量历史做简单统计
            if not hospital.pose_analyzer:
                return api_error("趋势分析服务不可用", 503)
            from config.settings import SETTINGS
            measurements = hospital.pose_analyzer.get_measurement_history(patient_id) or []
            analysis = {
                "patient_id": patient_id,
                "metric": metric,
                "data_points": len(measurements),
                "trend_direction": "insufficient_data" if len(measurements) < SETTINGS.trend_min_data_points else "stable",
                "predicted_value": None,
                "mcid_exceeded": False,
                "generated_at": datetime.now().isoformat(),
                "mode": "fallback",
            }

        return api_success(patient_id=patient_id, trend_analysis=analysis)
    except Exception as exc:
        logger.error("趋势分析失败: %s", exc, exc_info=True)
        return api_error(f"趋势分析时出错: {exc}", 500)


@app.route("/api/rehab/export_report/<patient_id>", methods=["GET"])
@require_system_ready
def rehab_export_report(patient_id):
    """导出康复综合报告。

    支持的格式: pdf, csv, json (默认 json)。
    可选参数 include_sections 指定要包含的报告章节。
    """
    try:
        report_format = request.args.get("format", "json").lower()
        include_sections_raw = request.args.get("include_sections", "")
        include_sections = [s.strip() for s in include_sections_raw.split(",") if s.strip()]

        if report_format not in ("pdf", "csv", "json"):
            return api_error("不支持的报告格式，请使用 pdf、csv 或 json", 400)

        if not hospital.rehab_assessment_agent:
            return api_error(_("rehab_agent_unavailable"), 503)

        msg = {
            "sender_id": "web_app",
            "content": {
                "generate_progress_report": {
                    "patient_id": patient_id,
                    "format": report_format,
                    "include_sections": include_sections,
                }
            },
        }
        response = hospital.rehab_assessment_agent.receive_message(msg)
        content = response.get("content", {})
        report = content.get("progress_report", {})

        # 如果请求 json 格式，直接返回
        if report_format == "json":
            return api_success(
                patient_id=patient_id,
                format=report_format,
                report=report,
                generated_at=datetime.now().isoformat(),
            )

        # CSV 格式: 按行构建
        if report_format == "csv":
            import csv
            from io import StringIO
            output = StringIO()
            writer = csv.writer(output)
            writer.writerow(["section", "metric", "value", "unit", "timestamp"])
            for section, entries in report.items() if isinstance(report, dict) else [("report", report)]:
                if isinstance(entries, list):
                    for entry in entries:
                        if isinstance(entry, dict):
                            writer.writerow([
                                section,
                                entry.get("metric", ""),
                                entry.get("value", ""),
                                entry.get("unit", ""),
                                entry.get("timestamp", ""),
                            ])
                elif isinstance(entries, dict):
                    for k, v in entries.items():
                        writer.writerow([section, k, v, "", ""])
            csv_content = output.getvalue()
            from flask import Response
            return Response(
                csv_content,
                mimetype="text/csv; charset=utf-8",
                headers={"Content-Disposition": f"attachment; filename=rehab_report_{patient_id}.csv"},
            )

        # PDF 格式
        from flask import Response
        return api_success(
            patient_id=patient_id,
            format=report_format,
            message="PDF 生成需要渲染引擎支持，当前返回结构化数据",
            report=report,
            generated_at=datetime.now().isoformat(),
        )
    except Exception as exc:
        logger.error("导出康复报告失败: %s", exc, exc_info=True)
        return api_error(f"导出报告时出错: {exc}", 500)


@app.route("/api/rehab/gait_analysis/<patient_id>", methods=["GET"])
@require_system_ready
def rehab_gait_analysis(patient_id):
    """获取详细步态分析报告。

    返回步态周期参数、时空参数、对称性分析、事件检测结果等。
    """
    try:
        include_events = request.args.get("include_events", "true").lower() == "true"
        include_trends = request.args.get("include_trends", "false").lower() == "true"

        if hospital.gait_analyzer:
            analysis = hospital.gait_analyzer.get_detailed_analysis(
                patient_id, include_events=include_events
            )
            if include_trends:
                trends = hospital.gait_analyzer.get_gait_trends(patient_id)
                analysis["trends"] = trends
        else:
            # 降级: 使用 rehab_assessment_agent
            if not hospital.rehab_assessment_agent:
                return api_error("步态分析服务不可用", 503)
            msg = {
                "sender_id": "web_app",
                "content": {
                    "assess_gait_request": {
                        "patient_id": patient_id,
                        "include_events": include_events,
                        "include_trends": include_trends,
                    }
                },
            }
            response = hospital.rehab_assessment_agent.receive_message(msg)
            content = response.get("content", {})
            analysis = content.get("gait_assessment", {})

        return api_success(
            patient_id=patient_id,
            gait_analysis=analysis,
            generated_at=datetime.now().isoformat(),
        )
    except Exception as exc:
        logger.error("步态分析失败: %s", exc, exc_info=True)
        return api_error(f"步态分析时出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 监测与康复子系统统计 API
# --------------------------------------------------------------------------- #

@app.route("/api/monitor/stats", methods=["GET"])
@require_system_ready
def monitor_stats():
    """获取监护子系统统计数据。"""
    try:
        monitored_ids = hospital.memory_system.get_monitored_patient_ids()
        active_count = len(hospital.wearable_simulator.get_active_patients()) if hospital.wearable_simulator else 0
        total_alerts = 0
        for pid in monitored_ids:
            alerts = hospital.memory_system.get_alerts(pid, limit=1000)
            total_alerts += len(alerts)
        return api_success(
            monitored_patients_count=active_count,
            total_patients_with_data=len(monitored_ids),
            total_alerts=total_alerts,
        )
    except Exception as exc:
        logger.error("获取监护统计失败: %s", exc, exc_info=True)
        return api_error(f"获取统计时出错: {exc}", 500)


@app.route("/api/rehab/stats", methods=["GET"])
@require_system_ready
def rehab_stats():
    """获取康复评定子系统统计数据。"""
    try:
        all_measurements = hospital.memory_system.get_store_snapshot("rehab_measurements", {})
        total_measurements = sum(len(v) for v in all_measurements.values())
        patient_count = len(all_measurements)
        all_reports = hospital.memory_system.get_store_snapshot("rehab_progress_reports", {})
        total_reports = sum(len(v) for v in all_reports.values())
        return api_success(
            total_assessments=total_measurements,
            total_patients_with_rehab=patient_count,
            total_progress_reports=total_reports,
        )
    except Exception as exc:
        logger.error("获取康复统计失败: %s", exc, exc_info=True)
        return api_error(f"获取统计时出错: {exc}", 500)


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    host = SETTINGS.host
    port = SETTINGS.port
    debug_mode = SETTINGS.debug_mode
    logger.info("启动 Flask-SocketIO 应用，地址: http://%s:%s，调试模式: %s", host, port, debug_mode)
    # JSON 患者档案只允许由一个服务进程持有，避免调试重载器启动双进程后互相覆盖。
    socketio.run(
        app,
        host=host,
        port=port,
        debug=debug_mode,
        use_reloader=False,
        allow_unsafe_werkzeug=True,
    )
