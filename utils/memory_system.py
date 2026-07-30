# utils/memory_system.py

#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
记忆系统，负责存储、检索和管理智能体的记忆（包括短期和长期）
"""

import os
import json
import logging
import uuid
import re
import threading
from copy import deepcopy
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta, timezone

try:
    from utils.llm_service import LLMService
    from utils.json_utils import extract_json_object
except ImportError:
    LLMService = None # type: ignore
    extract_json_object = None

logger = logging.getLogger("Hospital-MultiAgent-System")

DEFAULT_MEMORY_PATH = "data/hospital_memory_web.json" # Using separate file for web
SHORT_TERM_HOURS = 24

class MemorySystem:
    """记忆系统，管理患者信息、问诊记录、对话历史等"""

    def __init__(self, persistence_path: Optional[str] = DEFAULT_MEMORY_PATH, llm_service: Optional[LLMService] = None):
        self.persistence_path = persistence_path
        self.llm_service = llm_service
        self._lock = threading.RLock()
        self._dirty = False
        self._memory = self._load_memory()
        self._memory.setdefault("patients", {})
        self._memory.setdefault("global_events", [])
        self._memory.setdefault("active_consultations", {})
        self._memory.setdefault("vital_signs", {})
        self._memory.setdefault("monitor_alerts", {})
        self._memory.setdefault("rehab_measurements", {})
        self._memory.setdefault("rehab_baselines", {})
        self._memory.setdefault("rehab_progress_reports", {})
        self._memory.setdefault("posture_alerts", {})
        self._memory.setdefault("fall_events", {})
        self._memory.setdefault("exercise_sessions", {})
        logger.info(f"记忆系统初始化完成。持久化路径: {persistence_path or '无'}")
        if not llm_service:
             logger.warning("LLM 服务未提供给 MemorySystem，记忆归纳功能将不可用。")

    def _now_utc(self) -> datetime:
        return datetime.now(timezone.utc)

    def _is_short_term(self, timestamp_str: str) -> bool:
        try:
            timestamp_str = timestamp_str.replace('Z', '+00:00')
            entry_time = datetime.fromisoformat(timestamp_str)
            if entry_time.tzinfo is None: entry_time = entry_time.replace(tzinfo=timezone.utc)
            else: entry_time = entry_time.astimezone(timezone.utc)
            cutoff_time = self._now_utc() - timedelta(hours=SHORT_TERM_HOURS)
            return entry_time >= cutoff_time
        except (ValueError, TypeError):
            logger.warning(f"无法解析时间戳 '{timestamp_str}' 进行短期/长期判断，默认为长期。")
            return False

    def _load_memory(self) -> Dict[str, Any]:
        if self.persistence_path and os.path.exists(self.persistence_path):
            try:
                with open(self.persistence_path, 'r', encoding='utf-8') as f:
                    logger.info(f"从 {self.persistence_path} 加载记忆...")
                    loaded_data = json.load(f)
                    loaded_data.setdefault("patients", {})
                    loaded_data.setdefault("global_events", [])
                    loaded_data.setdefault("active_consultations", {})
                    loaded_data.setdefault("vital_signs", {})
                    loaded_data.setdefault("monitor_alerts", {})
                    loaded_data.setdefault("rehab_measurements", {})
                    loaded_data.setdefault("rehab_baselines", {})
                    loaded_data.setdefault("rehab_progress_reports", {})
                    loaded_data.setdefault("posture_alerts", {})
                    loaded_data.setdefault("fall_events", {})
                    loaded_data.setdefault("exercise_sessions", {})
                    return loaded_data
            except (json.JSONDecodeError, IOError) as e:
                logger.error(f"加载记忆文件 '{self.persistence_path}' 失败: {e}，将使用空记忆。")
        return {"patients": {}, "global_events": [], "active_consultations": {}}

    def _save_memory(self, force: bool = False) -> bool:
        """将内存原子写入磁盘，并明确返回是否成功。"""
        with self._lock:
            if not self.persistence_path:
                return True
            if not force and not self._dirty:
                return True
            try:
                os.makedirs(os.path.dirname(self.persistence_path), exist_ok=True)
                # 原子写入：先写临时文件，成功后再 rename，避免进程崩溃导致文件损坏
                tmp_path = self.persistence_path + ".tmp"
                with open(tmp_path, 'w', encoding='utf-8') as f:
                    json.dump(self._memory, f, indent=2, ensure_ascii=False, default=str)
                os.replace(tmp_path, self.persistence_path)  # Windows/Linux 原子操作
                self._dirty = False
                logger.debug(f"记忆已保存到 {self.persistence_path}")
                return True
            except IOError as e:
                logger.error(f"保存记忆文件 '{self.persistence_path}' 失败: {e}")
                return False
            except TypeError as e:
                logger.error(f"序列化记忆时失败: {e}", exc_info=True)
                return False

    def flush(self) -> bool:
        """强制将当前内存状态持久化到磁盘。适合在关键操作后调用。"""
        return self._save_memory(force=True)

    def _mark_dirty(self):
        """标记内存状态为已修改，下次保存时写入磁盘。"""
        self._dirty = True

    def _get_patient_data(self, patient_id: str, create_if_not_exists: bool = True) -> Optional[Dict[str, Any]]:
        with self._lock:
            patients = self._memory.setdefault("patients", {})
            if patient_id not in patients:
                if create_if_not_exists:
                    logger.info(f"患者 {patient_id} 不存在，创建新的记忆记录。")
                    patients[patient_id] = {"info": {},"memories": [],"consolidated_long_term": [],"conversation_history": [],"last_updated": self._now_utc().isoformat()}
                    self._mark_dirty()
                else: return None
            # Ensure essential keys exist
            patients[patient_id].setdefault("info", {})
            patients[patient_id].setdefault("memories", [])
            patients[patient_id].setdefault("consolidated_long_term", [])
            patients[patient_id].setdefault("conversation_history", [])
            patients[patient_id].setdefault("last_updated", self._now_utc().isoformat())
            return patients[patient_id]

    def add_or_update_patient_info(self, patient_id: str, info: Dict[str, Any]) -> bool:
        """更新患者信息；只有成功写入持久化文件时才返回 True。"""
        logger.info(f"更新患者 {patient_id} 的基本信息: {info}")
        with self._lock:
            patient_data = self._get_patient_data(patient_id, create_if_not_exists=True)
            if patient_data:
                patient_data.setdefault("info", {}).update(info)
                patient_data["last_updated"] = self._now_utc().isoformat()
                self._mark_dirty()
        return self._save_memory()

    def get_patient_info(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            patient_data = self._get_patient_data(patient_id, create_if_not_exists=False)
            return deepcopy(patient_data.get("info")) if patient_data else None

    def get_all_patients(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return deepcopy({
                pid: data.get("info", {})
                for pid, data in self._memory.get("patients", {}).items()
            })

    def get_all_patient_ids(self) -> List[str]:
        with self._lock:
            return list(self._memory.get("patients", {}).keys())

    def patient_exists(self, patient_id: str, registered_only: bool = False) -> bool:
        """检查患者是否存在；可限制为主动注册的正式档案。"""
        with self._lock:
            patient = self._memory.get("patients", {}).get(patient_id)
            if not patient:
                return False
            if registered_only:
                return bool(patient.get("info", {}).get("registered"))
            return True

    def get_registered_patients(self) -> Dict[str, Dict[str, Any]]:
        """获取全部主动注册患者，返回与内部存储隔离的快照。"""
        with self._lock:
            return deepcopy({
                patient_id: patient.get("info", {})
                for patient_id, patient in self._memory.get("patients", {}).items()
                if patient.get("info", {}).get("registered")
            })

    def delete_patient(self, patient_id: str) -> bool:
        """删除患者档案及所有按患者分组的关联资料。"""
        with self._lock:
            patients = self._memory.setdefault("patients", {})
            if patient_id not in patients:
                return False
            del patients[patient_id]

            patient_stores = (
                "vital_signs", "monitor_alerts", "rehab_measurements",
                "rehab_baselines", "rehab_progress_reports", "posture_alerts",
                "fall_events", "exercise_sessions",
            )
            for store_name in patient_stores:
                store = self._memory.get(store_name)
                if isinstance(store, dict):
                    store.pop(patient_id, None)

            active = self._memory.get("active_consultations", {})
            if isinstance(active, dict):
                self._memory["active_consultations"] = {
                    key: value for key, value in active.items()
                    if not isinstance(value, dict) or value.get("patient_id") != patient_id
                }
            queue = self._memory.get("waiting_queue", [])
            if isinstance(queue, list):
                self._memory["waiting_queue"] = [
                    item for item in queue
                    if not isinstance(item, dict) or item.get("patient_id") != patient_id
                ]

            self._mark_dirty()
        return self._save_memory()

    def delete_patient_memory(self, patient_id: str, memory_id: str) -> bool:
        """删除患者的一条指定资料记录。"""
        with self._lock:
            patient = self._get_patient_data(patient_id, create_if_not_exists=False)
            if not patient:
                return False
            memories = patient.get("memories", [])
            remaining = [item for item in memories if item.get("memory_id") != memory_id]
            if len(remaining) == len(memories):
                return False
            patient["memories"] = remaining
            patient["last_updated"] = self._now_utc().isoformat()
            self._mark_dirty()
        return self._save_memory()

    def find_patients_by_attribute(self, attribute: str, value: Any) -> List[str]:
        with self._lock:
            matches = []
            for patient_id, data in self._memory.get("patients", {}).items():
                info = data.get("info", {})
                if info.get(attribute) == value: matches.append(patient_id)
            return matches

    def find_patient_by_phone(self, phone_number: str) -> Optional[str]:
        if not phone_number or not isinstance(phone_number, str): return None
        normalized_phone = "".join(filter(str.isdigit, phone_number))
        if not normalized_phone: logger.debug("Phone number became empty after normalization."); return None

        logger.debug(f"Searching for patient with normalized phone: {normalized_phone}")
        with self._lock:
            patients = self._memory.get("patients", {})
            for patient_id, data in patients.items():
                info = data.get("info", {})
                stored_phone_raw = info.get("phone")
                if stored_phone_raw:
                     normalized_stored_phone = "".join(filter(str.isdigit, str(stored_phone_raw)))
                     if normalized_phone == normalized_stored_phone:
                         logger.info(f"Found patient {patient_id} matching phone number.")
                         return patient_id
        logger.debug(f"No patient found matching phone number: {normalized_phone}")
        return None

    def add_patient_memory(self, patient_id: str, memory_type: str, data: Any, metadata: Optional[Dict[str, Any]] = None):
        with self._lock:
            patient_data = self._get_patient_data(patient_id, create_if_not_exists=True)
            if not patient_data: return
            now_iso = self._now_utc().isoformat()
            if not metadata: metadata = {}
            metadata["timestamp_utc"] = now_iso
            memory_entry = {"memory_id": str(uuid.uuid4()),"type": memory_type, "data": data, "metadata": metadata, "consolidated": False}
            patient_data.setdefault("memories", []).append(memory_entry)
            patient_data["last_updated"] = now_iso
            logger.debug(f"为患者 {patient_id} 添加记忆 ({memory_type}): ID {memory_entry['memory_id']}")
            self._mark_dirty()
        self._save_memory()

    def get_patient_memory(self, patient_id: str, memory_type: Optional[str] = None, time_window: Optional[str] = "all") -> List[Dict[str, Any]]:
        with self._lock:
            patient_data = self._get_patient_data(patient_id, create_if_not_exists=False)
            if not patient_data: return []
            all_memories = patient_data.get("memories", [])
            results = []
            for entry in all_memories:
                type_match = (memory_type is None or entry.get("type") == memory_type)
                if not type_match: continue
                timestamp_str = entry.get("metadata", {}).get("timestamp_utc", "")
                is_short = self._is_short_term(timestamp_str) if timestamp_str else False
                time_match = False
                if time_window == "all": time_match = True
                elif time_window == "short_term" and is_short: time_match = True
                elif time_window == "long_term_unconsolidated" and not is_short and not entry.get("consolidated", False): time_match = True
                if time_match: results.append(entry)
            results.sort(key=lambda x: x.get("metadata", {}).get("timestamp_utc", "1970-01-01T00:00:00+00:00"))
            return deepcopy(results)

    def mark_memories_consolidated(self, patient_id: str, memory_ids: List[str]):
        with self._lock:
            patient_data = self._get_patient_data(patient_id, create_if_not_exists=False)
            if not patient_data or not memory_ids: return
            count = 0
            memories = patient_data.get("memories", [])
            for entry in memories:
                if entry.get("memory_id") in memory_ids:
                    entry["consolidated"] = True
                    count += 1
            if count > 0:
                 patient_data["last_updated"] = self._now_utc().isoformat()
                 self._mark_dirty()
        if count > 0:
             self._save_memory()
             logger.info(f"已将患者 {patient_id} 的 {count} 条记忆标记为已归纳。")

    def add_conversation_entry(self, patient_id: str, role: str, content: Any, metadata: Optional[Dict[str, Any]] = None):
        with self._lock:
            patient_data = self._get_patient_data(patient_id, create_if_not_exists=True)
            if not patient_data: return
            now_iso = self._now_utc().isoformat()
            if not metadata: metadata = {}
            metadata["timestamp_utc"] = now_iso
            entry = {"entry_id": str(uuid.uuid4()),"role": role,"content": content,"metadata": metadata}
            patient_data.setdefault("conversation_history", []).append(entry)
            patient_data["last_updated"] = now_iso
            logger.debug(f"为患者 {patient_id} 添加对话 (角色: {role}): ID {entry['entry_id']}")
            self._mark_dirty()
        self._save_memory()

    def get_conversation_history(self, patient_id: str, limit: Optional[int] = None, roles: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        with self._lock:
            patient_data = self._get_patient_data(patient_id, create_if_not_exists=False)
            if not patient_data: return []
            history = patient_data.get("conversation_history", [])
            if roles: history = [entry for entry in history if entry.get("role") in roles]
            history.sort(key=lambda x: x.get("metadata", {}).get("timestamp_utc", "1970-01-01T00:00:00+00:00"))
            result = history[-limit:] if limit is not None else history
            return deepcopy(result)

    def save_consultation_context(self, context_id: str, context: Dict[str, Any]):
        if not context_id: logger.error("尝试保存上下文失败：未提供 context_id"); return
        with self._lock:
            active_consultations = self._memory.setdefault("active_consultations", {})
            context["last_updated_utc"] = self._now_utc().isoformat()
            active_consultations[context_id] = context
            logger.info(f"保存问诊上下文: {context_id} (Patient: {context.get('patient_id', 'N/A')})")
            self._mark_dirty()
        self._save_memory()

    def get_consultation_context(self, context_id: str) -> Optional[Dict[str, Any]]:
        if not context_id: return None
        with self._lock:
            context = self._memory.get("active_consultations", {}).get(context_id)
            context_copy = deepcopy(context) if context else None
        if context_copy: logger.debug(f"成功获取问诊上下文: {context_id}"); return context_copy
        else: return None

    def update_consultation_context(self, context_id: str, updates: Dict[str, Any]):
        if not context_id: return
        with self._lock:
            active_contexts = self._memory.get("active_consultations", {})
            if context_id in active_contexts:
                active_contexts[context_id].update(updates)
                active_contexts[context_id]["last_updated_utc"] = self._now_utc().isoformat()
                logger.debug(f"更新问诊上下文: {context_id}")
                self._mark_dirty()
            else:
                logger.error(f"尝试更新不存在的问诊上下文: {context_id}")
                return
        self._save_memory()

    def delete_consultation_context(self, context_id: str):
        if not context_id: return
        with self._lock:
            active_consultations = self._memory.setdefault("active_consultations", {})
            deleted_context = active_consultations.pop(context_id, None)
            if deleted_context:
                logger.info(f"删除问诊上下文: {context_id} (Patient: {deleted_context.get('patient_id', 'N/A')})")
                self._mark_dirty()
        self._save_memory()

    def get_store_snapshot(self, key: str, default: Any = None) -> Any:
        """线程安全地获取顶层存储快照，避免调用方直接操作内部字典。"""
        with self._lock:
            return deepcopy(self._memory.get(key, default))

    def append_grouped_entry(self, key: str, group_id: str, entry: Dict[str, Any]) -> None:
        """向顶层分组列表追加数据并持久化。"""
        if not key or not group_id:
            raise ValueError("key 和 group_id 不能为空")
        with self._lock:
            grouped = self._memory.setdefault(key, {})
            grouped.setdefault(group_id, []).append(deepcopy(entry))
            self._mark_dirty()
        self._save_memory()

    def update_waiting_queue(
        self,
        consultation_id: str,
        stage: str,
        patient_id: Optional[str] = None,
        max_entries: int = 50,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """线程安全地新增或更新等待队列记录。"""
        if not consultation_id:
            raise ValueError("consultation_id 不能为空")
        now = self._now_utc().isoformat()
        with self._lock:
            queue = self._memory.setdefault("waiting_queue", [])
            for item in queue:
                if item.get("consultation_id") == consultation_id:
                    item["stage"] = stage
                    if patient_id:
                        item["patient_id"] = patient_id
                    if metadata:
                        item.update(deepcopy(metadata))
                    item["updated_at"] = now
                    break
            else:
                new_item = {
                    "consultation_id": consultation_id,
                    "patient_id": patient_id,
                    "stage": stage,
                    "joined_at": now,
                    "updated_at": now,
                }
                if metadata:
                    new_item.update(deepcopy(metadata))
                queue.append(new_item)

            terminal_stages = {
                "completed_prescription",
                "completed_no_prescription",
                "error_prescription_rejected",
                "error",
            }
            filtered = [
                item for item in queue
                if item.get("stage") not in terminal_stages
                or item.get("consultation_id") == consultation_id
            ]
            self._memory["waiting_queue"] = filtered[-max_entries:]
            self._mark_dirty()
        self._save_memory()

    # ------------------------------------------------------------------ #
    # 视频问诊房间存储辅助方法
    # ------------------------------------------------------------------ #

    def save_video_room(self, room_id: str, room_data: Dict[str, Any]) -> None:
        """保存视频问诊房间状态到内存存储"""
        if not room_id:
            logger.error("尝试保存视频房间失败：未提供 room_id")
            return
        with self._lock:
            video_rooms = self._memory.setdefault("video_rooms", {})
            room_data["_last_updated_utc"] = self._now_utc().isoformat()
            video_rooms[room_id] = room_data
            self._mark_dirty()
        self._save_memory()

    def get_video_room(self, room_id: str) -> Optional[Dict[str, Any]]:
        """从内存存储获取视频问诊房间"""
        if not room_id:
            return None
        with self._lock:
            return deepcopy(self._memory.get("video_rooms", {}).get(room_id))

    def get_all_video_rooms(self) -> Dict[str, Dict[str, Any]]:
        """获取所有视频问诊房间"""
        with self._lock:
            return deepcopy(self._memory.get("video_rooms", {}))

    def consolidate_short_term_memory(self, patient_id: str) -> bool:
        logger.info(f"开始为患者 {patient_id} 尝试归纳短期记忆...")
        if not self.llm_service: logger.error(f"无法归纳记忆 (Patient: {patient_id})：LLM服务未初始化"); return False
        patient_data = self._get_patient_data(patient_id, create_if_not_exists=False)
        if not patient_data: logger.warning(f"患者 {patient_id} 不存在，无法归纳。"); return False

        memories_to_consolidate = []
        memory_ids_to_mark = []
        for entry in patient_data.get("memories", []):
            if not entry.get("consolidated", False):
                 timestamp_str = entry.get("metadata", {}).get("timestamp_utc", "")
                 try:
                     if not self._is_short_term(timestamp_str):
                          memories_to_consolidate.append(entry)
                          memory_ids_to_mark.append(entry.get("memory_id"))
                 except Exception: logger.warning(f"跳过无法解析时间戳的记忆条目 {entry.get('memory_id')} for consolidation"); continue

        if not memories_to_consolidate: logger.info(f"患者 {patient_id} 没有需要归纳的过期短期记忆。"); return False

        logger.info(f"找到 {len(memories_to_consolidate)} 条需要归纳的记忆给患者 {patient_id}。")
        memories_to_consolidate.sort(key=lambda x: x.get("metadata", {}).get("timestamp_utc", ""))

        formatted_memories = []
        start_date, end_date = None, None
        for entry in memories_to_consolidate:
             ts_str = entry.get("metadata", {}).get("timestamp_utc", "未知时间")
             m_type = entry.get("type", "未知类型")
             try: m_data_str = (json.dumps(entry.get("data", {}), ensure_ascii=False, default=str, indent=1)[:200] + '...')
             except TypeError: m_data_str = str(entry.get("data", {}))[:200] + '...'
             formatted_memories.append(f"- 时间: {ts_str}, 类型: {m_type}, 内容: {m_data_str}")
             if ts_str != "未知时间":
                 try:
                     current_date_str = ts_str.split("T")[0]
                     if start_date is None or current_date_str < start_date: start_date = current_date_str
                     if end_date is None or current_date_str > end_date: end_date = current_date_str
                 except: pass
        memory_text = "\n".join(formatted_memories)
        memory_text = (memory_text[:3000] + "\n...") if len(memory_text) > 3000 else memory_text
        patient_info_str = json.dumps(patient_data.get("info", {}), ensure_ascii=False, default=str)
        period_covered = [start_date or "未知", end_date or "未知"]

        prompt = f"""请根据以下患者信息和近期（已超过{SHORT_TERM_HOURS}小时）的医疗记录，生成一份简洁的长期记忆摘要。

患者基本信息: {patient_info_str}

近期医疗记录:
{memory_text}

请分析这些记录，并以 JSON 格式总结以下关键信息:
{{
  "summary_date_utc": "{self._now_utc().isoformat()}",
  "period_covered": {json.dumps(period_covered)},
  "key_diagnoses": ["主要诊断列表，简洁"],
  "significant_symptoms": ["重要症状列表，简洁"],
  "treatments_procedures": ["主要治疗或操作列表"],
  "medication_summary": "用药情况总结，简洁",
  "overall_status_trend": "患者状态总体趋势描述",
  "follow_up_recommendations": ["后续重要建议列表"]
}}

请确保JSON格式正确，内容简洁且准确反映记录。如果记录不足以判断某项内容，请使用空列表[]或空字符串""。
"""
        try:
            response = self.llm_service.generate_response(prompt=prompt, system_message="你是一个专业的医疗记录摘要助手。请仔细分析提供的记录并生成准确、简洁的JSON格式摘要。", temperature=0.1, max_tokens=800)
            logger.debug(f"患者 {patient_id} 的记忆归纳LLM响应: {response}")

            summary_data = extract_json_object(response) if extract_json_object else None
            if not summary_data:
                raise ValueError("LLM response did not contain a valid JSON object structure.")
            if not all(k in summary_data for k in ["key_diagnoses", "significant_symptoms", "medication_summary"]):
                raise ValueError("LLM summary missing required fields.")

            summary_metadata = {"consolidation_id": str(uuid.uuid4()),"consolidation_time_utc": self._now_utc().isoformat(),"consolidated_memory_ids": memory_ids_to_mark,"llm_model_used": getattr(self.llm_service.llm_config, 'get', lambda k, d=None: d)("deployment_name", "unknown")}
            with self._lock:
                patient_data.setdefault("consolidated_long_term", []).append({"summary": summary_data, "metadata": summary_metadata})
                self._mark_dirty()
            self.mark_memories_consolidated(patient_id, memory_ids_to_mark)
            logger.info(f"成功为患者 {patient_id} 生成并存储了长期记忆摘要。")
            return True
        except (json.JSONDecodeError, ValueError, Exception) as e:
            logger.error(f"处理记忆归纳LLM响应时出错: {e}. Raw Response: {response if 'response' in locals() else 'N/A'}", exc_info=True)
            return False

    def get_consolidated_long_term_memories(self, patient_id: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._lock:
            patient_data = self._get_patient_data(patient_id, create_if_not_exists=False)
            if not patient_data: return []
            consolidated = patient_data.get("consolidated_long_term", [])
            consolidated.sort(key=lambda x: x.get("metadata", {}).get("consolidation_time_utc", "1970-01-01T00:00:00+00:00"), reverse=True)
            return consolidated[:limit] if limit is not None else consolidated

    def get_all_memory_categories(self, patient_id: str) -> Dict[str, Any]:
        stats = {"short_term_unconsolidated_count": 0,"long_term_unconsolidated_count": 0,"consolidated_short_term_count": 0,"long_term_summary_count": 0,"conversation_history_count": 0,"memory_types_distribution": {}}
        with self._lock:
            patient_data = self._get_patient_data(patient_id, create_if_not_exists=False)
            if not patient_data: return stats
            type_dist = {}
            for entry in patient_data.get("memories", []):
                m_type = entry.get("type", "unknown"); type_dist[m_type] = type_dist.get(m_type, 0) + 1
                is_consolidated = entry.get("consolidated", False)
                timestamp_str = entry.get("metadata", {}).get("timestamp_utc", "")
                is_short = self._is_short_term(timestamp_str) if timestamp_str else False
                if is_consolidated: stats["consolidated_short_term_count"] += 1
                elif is_short: stats["short_term_unconsolidated_count"] += 1
                else: stats["long_term_unconsolidated_count"] += 1
            stats["long_term_summary_count"] = len(patient_data.get("consolidated_long_term", []))
            stats["conversation_history_count"] = len(patient_data.get("conversation_history", []))
            stats["memory_types_distribution"] = type_dist
            return stats

    # ------------------------------------------------------------------ #
    # 心脏病患者身体跟踪 - 生命体征与告警存储
    # ------------------------------------------------------------------ #

    def save_vital_reading(self, patient_id: str, reading: Dict[str, Any]) -> None:
        """存储一条生命体征读数。reading 应包含 timestamp_utc 等字段。"""
        if not patient_id:
            return
        with self._lock:
            vital_data = self._memory.setdefault("vital_signs", {}).setdefault(patient_id, [])
            reading.setdefault("timestamp_utc", self._now_utc().isoformat())
            vital_data.append(reading)
            # 限制内存中的条目数
            try:
                from config.settings import SETTINGS
                max_entries = int(SETTINGS.monitor_sampling_rate * 3600 * SETTINGS.monitor_data_retention_hours)
            except Exception:
                max_entries = 5000
            if len(vital_data) > max_entries:
                self._memory["vital_signs"][patient_id] = vital_data[-max_entries:]
            self._mark_dirty()

    def get_vital_readings(self, patient_id: str, since_seconds: Optional[int] = None) -> List[Dict[str, Any]]:
        """获取患者的生命体征读数，可选时间窗口过滤。"""
        with self._lock:
            readings = list(self._memory.get("vital_signs", {}).get(patient_id, []))
        if since_seconds is not None and readings:
            cutoff = self._now_utc() - timedelta(seconds=since_seconds)
            filtered = []
            for r in readings:
                ts_str = r.get("timestamp_utc", "")
                try:
                    ts_str_clean = ts_str.replace('Z', '+00:00')
                    ts = datetime.fromisoformat(ts_str_clean)
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                    if ts >= cutoff:
                        filtered.append(r)
                except (ValueError, TypeError):
                    filtered.append(r)
            return filtered
        return readings

    def save_alert(self, patient_id: str, alert: Dict[str, Any]) -> None:
        """保存一条监护告警记录。"""
        if not patient_id:
            return
        with self._lock:
            alerts = self._memory.setdefault("monitor_alerts", {}).setdefault(patient_id, [])
            alert.setdefault("alert_id", str(uuid.uuid4()))
            alert.setdefault("timestamp_utc", self._now_utc().isoformat())
            alerts.append(alert)
            self._memory["monitor_alerts"][patient_id] = alerts[-200:]
            self._mark_dirty()

    def get_alerts(self, patient_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """获取患者的监护告警历史。"""
        with self._lock:
            alerts = list(self._memory.get("monitor_alerts", {}).get(patient_id, []))
        return alerts[-limit:]

    def get_monitored_patient_ids(self) -> List[str]:
        """获取所有有体征数据的患者ID。"""
        with self._lock:
            return list(self._memory.get("vital_signs", {}).keys())

    # ------------------------------------------------------------------ #
    # 残疾患者外骨骼三维评定 - 测量与基线存储
    # ------------------------------------------------------------------ #

    def save_rehab_measurement(self, patient_id: str, measurement: Dict[str, Any]) -> None:
        """保存一次康复关节测量。"""
        if not patient_id:
            return
        with self._lock:
            measurements = self._memory.setdefault("rehab_measurements", {}).setdefault(patient_id, [])
            measurement.setdefault("measurement_id", str(uuid.uuid4()))
            measurement.setdefault("timestamp_utc", self._now_utc().isoformat())
            measurements.append(measurement)
            self._mark_dirty()

    def get_rehab_measurements(self, patient_id: str, joint_name: Optional[str] = None,
                               limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """获取患者的康复测量历史，可按关节筛选。"""
        with self._lock:
            all_meas = list(self._memory.get("rehab_measurements", {}).get(patient_id, []))
        if joint_name:
            all_meas = [m for m in all_meas if m.get("joint_name") == joint_name]
        all_meas.sort(key=lambda x: x.get("timestamp_utc", ""))
        return all_meas[-limit:] if limit is not None else all_meas

    def save_rehab_baseline(self, patient_id: str, baseline: Dict[str, Any]) -> None:
        """保存患者的康复基线数据（正常参考或初始评估）。"""
        if not patient_id:
            return
        with self._lock:
            baselines = self._memory.setdefault("rehab_baselines", {})
            baseline.setdefault("created_utc", self._now_utc().isoformat())
            baseline.setdefault("updated_utc", self._now_utc().isoformat())
            baselines[patient_id] = baseline
            self._mark_dirty()

    def get_rehab_baseline(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """获取患者的康复基线数据。"""
        with self._lock:
            return self._memory.get("rehab_baselines", {}).get(patient_id)

    def save_rehab_progress_report(self, patient_id: str, report: Dict[str, Any]) -> None:
        """保存一份康复进展评定报告。"""
        if not patient_id:
            return
        with self._lock:
            reports = self._memory.setdefault("rehab_progress_reports", {}).setdefault(patient_id, [])
            report.setdefault("report_id", str(uuid.uuid4()))
            report.setdefault("timestamp_utc", self._now_utc().isoformat())
            reports.append(report)
            self._mark_dirty()

    def get_rehab_progress_reports(self, patient_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """获取患者的康复进展报告历史。"""
        with self._lock:
            reports = list(self._memory.get("rehab_progress_reports", {}).get(patient_id, []))
        return reports[-limit:]

    # ------------------------------------------------------------------ #
    # 姿态告警 (Feature 1)
    # ------------------------------------------------------------------ #

    def save_posture_alert(self, patient_id: str, alert: Dict[str, Any]) -> None:
        """保存一条姿态异常告警。"""
        with self._lock:
            self._memory.setdefault("posture_alerts", {}).setdefault(patient_id, []).append(alert)
            self._mark_dirty()

    def get_posture_alerts(self, patient_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """获取患者的姿态异常告警历史。"""
        with self._lock:
            alerts = list(self._memory.get("posture_alerts", {}).get(patient_id, []))
        return alerts[-limit:]

    # ------------------------------------------------------------------ #
    # 跌倒事件 (Feature 2)
    # ------------------------------------------------------------------ #

    def save_fall_event(self, patient_id: str, event: Dict[str, Any]) -> None:
        """保存一条跌倒事件。"""
        with self._lock:
            self._memory.setdefault("fall_events", {}).setdefault(patient_id, []).append(event)
            self._mark_dirty()

    def get_fall_events(self, patient_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """获取患者的跌倒事件历史。"""
        with self._lock:
            events = list(self._memory.get("fall_events", {}).get(patient_id, []))
        return events[-limit:]

    # ------------------------------------------------------------------ #
    # 运动训练会话 (Feature 3)
    # ------------------------------------------------------------------ #

    def save_exercise_session(self, patient_id: str, session: Dict[str, Any]) -> None:
        """保存一条运动训练会话记录。"""
        with self._lock:
            self._memory.setdefault("exercise_sessions", {}).setdefault(patient_id, []).append(session)
            self._mark_dirty()

    def get_exercise_sessions(self, patient_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """获取患者的运动训练会话历史。"""
        with self._lock:
            sessions = list(self._memory.get("exercise_sessions", {}).get(patient_id, []))
        return sessions[-limit:]
