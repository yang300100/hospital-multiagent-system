#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
医生智能体，负责诊断患者并开具处方 (状态管理依赖MemorySystem)
"""

import logging
import json
from typing import Dict, List, Any, Optional
from .base_agent import BaseAgent
try:
    from utils.llm_service import LLMService
    from utils.memory_system import MemorySystem
    from utils.json_utils import extract_json_object
except ImportError as e:
     logging.error(f"导入依赖失败: {e}")
     LLMService = None
     MemorySystem = None
     extract_json_object = None

logger = logging.getLogger("Hospital-MultiAgent-System")

class DoctorAgent(BaseAgent):
    """医生智能体"""

    def __init__(self, name: str = "主治医生", specialty: str = "general", memory_system: Optional[MemorySystem] = None, llm_service: Optional[LLMService] = None):
        super().__init__(name=name, role="doctor", memory_system=memory_system)
        self.specialty = specialty
        self.llm_service = llm_service
        if not self.llm_service: logger.error(f"医生 {name}: LLM 服务未提供。")
        if not self.memory_system: logger.error(f"医生 {name}: MemorySystem 未提供。")
        logger.info(f"医生智能体 {name} ({specialty}) 初始化完成")

    def _process_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """处理接收到的消息（通常来自Orchestrator）"""
        content = message.get("content", {})
        sender_id = message.get("sender_id", "unknown")

        if not self.llm_service or not self.memory_system:
             logger.error(f"医生 {self.name} 无法处理请求，缺少 LLM 或 MemorySystem。")
             return self.send_message(sender_id, {"status": "error", "message": "内部服务错误，无法处理诊断请求。"})

        if "diagnose_request" in content:
            return self._handle_diagnosis_request(message)
        elif "patient_response" in content:
            return self._handle_patient_response(message)
        elif "prescription_request" in content:
             logger.info(f"医生 {self.name} 收到独立的处方请求。")
             return self._handle_prescription_request(message)
        else:
            logger.warning(f"医生 {self.name} 收到未知类型的消息: {list(content.keys())}")
            return self.send_message(sender_id, {"status": "unhandled", "message": f"医生无法处理此请求类型。"})

    # --- 内部处理方法 ---

    def _handle_diagnosis_request(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """处理诊断请求，启动交互式问诊"""
        content = message.get("content", {})
        request = content.get("diagnose_request", {})
        patient_id = request.get("patient_id")
        # --- 关键修改：获取 consultation_id ---
        consultation_id = request.get("consultation_id")
        # ------------------------------------
        sender_id = message.get("sender_id", "unknown")

        if not patient_id or not consultation_id: # 确保两个ID都存在
            logger.error("诊断请求缺少 patient_id 或 consultation_id")
            return self.send_message(sender_id, {"status": "error", "message": "诊断请求缺少必要ID"})

        symptoms = request.get("symptoms", [])
        medical_history = request.get("medical_history", [])
        department = request.get("department", self.specialty)
        is_return_visit = request.get("is_return_visit", False)
        previous_diagnosis = request.get("previous_diagnosis")
        reception_notes = request.get("reception_notes", "") # 获取接待员备注

        logger.info(f"医生 {self.name} 开始处理患者 {patient_id} 的诊断请求 (Consultation: {consultation_id})。复诊: {is_return_visit}")

        initial_context = {
            "patient_id": patient_id,
            "consultation_id": consultation_id, # 在上下文中也存一份
            "initial_symptoms": symptoms.copy(),
            "medical_history": medical_history.copy(),
            "department": department,
            "current_symptoms": symptoms.copy(),
            "questions_asked": [],
            "patient_responses": [],
            "confidence": 0.45,  # 分诊已收集基本信息，适当提高初始置信度
            "stage": "information_gathering", # 设置医生的阶段
            "is_return_visit": is_return_visit,
            "previous_diagnosis": previous_diagnosis,
            "reception_notes": reception_notes # 保存接待员备注
        }

        mode = request.get("mode", "standard")

        try:
            if mode == "fast":
                logger.info(f"医生 {self.name} 执行快速模式诊断 (Consultation: {consultation_id})，直接生成诊断结果。")
                final_diagnosis = self._generate_diagnosis_with_llm(
                    initial_context["current_symptoms"],
                    initial_context["medical_history"],
                    initial_context["department"]
                )
                initial_context["diagnosis"] = final_diagnosis
                initial_context["stage"] = "diagnosis_complete"
                initial_context["questions_asked"] = []

                self.memory_system.save_consultation_context(consultation_id, initial_context)

                response_content = {
                    "status": "diagnosis_complete",
                    "context_id": consultation_id,
                    "patient_id": patient_id,
                    "diagnosis_result": {
                        "status": "success",
                        "diagnosis": final_diagnosis,
                        "message": "快速诊断完成。请注意，这是基于您提供症状的初步判断，仅供参考，如有严重不适请及时就医。",
                        "explanation": final_diagnosis.get("explanation", ""),
                        "recommendations": final_diagnosis.get("recommendations", []),
                        "prescription": final_diagnosis.get("medications", []),
                        "follow_up": final_diagnosis.get("follow_up", "建议后续定期复查")
                    }
                }
                self.memory_system.add_patient_memory(patient_id, "diagnosis", final_diagnosis,
                                                      metadata={"agent_id": self.id, "consultation_id": consultation_id, "mode": "fast"})
                # 上下文生命周期由 Orchestrator 统一管理，此处不再删除
                return self.send_message(sender_id, response_content)

            first_question = self._generate_next_question(initial_context)
            initial_context["questions_asked"].append(first_question)

            # --- 关键修改：使用 consultation_id 作为 key 保存上下文 ---
            self.memory_system.save_consultation_context(consultation_id, initial_context)
            # -----------------------------------------------

            response_content = {
                "status": "in_consultation",
                "requires_patient_input": True,
                "question": first_question,
                # --- 关键修改：传递正确的 consultation_id 作为 context_id ---
                "context_id": consultation_id,
                # ----------------------------------------------------
                "patient_id": patient_id
            }
            # 记录到患者记忆和对话历史
            self.memory_system.add_patient_memory(patient_id, "consultation_started_by_doctor",
                                                  {"context_id": consultation_id, "symptoms": symptoms, "department": department},
                                                  metadata={"agent_id": self.id})
            self.memory_system.add_conversation_entry(patient_id, self.role, first_question,
                                                       metadata={"agent_id": self.id, "consultation_id": consultation_id}) # 使用 consultation_id

            return self.send_message(sender_id, response_content)

        except Exception as e:
            logger.error(f"为患者 {patient_id} 生成首个问题时出错 (Consultation: {consultation_id}): {e}", exc_info=True)
            return self.send_message(sender_id, {"status": "error", "message": f"开始问诊时出错: {e}"})


    def _handle_patient_response(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """处理患者的回答，推进问诊流程"""
        content = message.get("content", {})
        response_data = content.get("patient_response", {})
        patient_id = response_data.get("patient_id")
        answer = response_data.get("answer", "")
        # --- 关键修改：使用 context_id (它现在等于 consultation_id) ---
        context_id = response_data.get("context_id")
        # ----------------------------------------------------
        sender_id = message.get("sender_id", "unknown")

        if not context_id or not patient_id:
            logger.error("患者回复消息缺少 context_id 或 patient_id")
            return self.send_message(sender_id, {"status": "error", "message": "患者回复缺少必要ID"})
        if not answer:
             logger.warning(f"收到来自 patient {patient_id} 的空回复 (Context: {context_id})")
             # 可以选择追问或忽略，这里简单返回错误提示
             return self.send_message(sender_id, {"status": "error", "message": "收到的回复内容为空，请重新输入。"})

        current_context = self.memory_system.get_consultation_context(context_id)
        if not current_context:
            logger.error(f"处理患者回复失败：找不到或问诊已过期 (context_id: {context_id})")
            return self.send_message(sender_id, {"status": "error", "message": f"会话已过期或无效 (ID: {context_id})"})

        logger.info(f"医生 {self.name} 收到患者 {patient_id} 对问题 (Context: {context_id}) 的回答: '{answer[:50]}...'")
        self.memory_system.add_conversation_entry(patient_id, "patient", answer, metadata={"consultation_id": context_id})

        try:
            current_context.setdefault("patient_responses", []).append(answer) # 确保列表存在
            last_question = current_context.get("questions_asked", [])[-1] if current_context.get("questions_asked") else "无先前问题"
            analysis_result = self._analyze_patient_response(last_question, answer)

            new_symptoms = analysis_result.get("new_symptoms", [])
            if new_symptoms:
                current_symptoms_set = set(current_context.get("current_symptoms", []))
                current_symptoms_set.update(new_symptoms)
                current_context["current_symptoms"] = list(current_symptoms_set) # 更新症状列表

            current_context["confidence"] = min(1.0, current_context.get("confidence", 0.3) + analysis_result.get("confidence_delta", 0.0))
            # 可以存储 symptom_details 和 related_info
            current_context.setdefault("symptom_details", {}).update(analysis_result.get("symptom_details", {}))
            current_context.setdefault("related_info", {}).update(analysis_result.get("related_info", {}))


            logger.info(f"患者 {patient_id} 回答分析完成。当前症状: {current_context['current_symptoms']}. 置信度: {current_context['confidence']:.2f}")

            can_diagnose = self._can_make_diagnosis(current_context)

            if can_diagnose:
                 logger.info(f"医生 {self.name} 可以为患者 {patient_id} (Context: {context_id}) 做出诊断。")
                 final_diagnosis = self._generate_diagnosis_with_llm(
                     current_context["current_symptoms"],
                     current_context["medical_history"],
                     current_context["department"]
                 )
                 current_context["diagnosis"] = final_diagnosis
                 current_context["stage"] = "diagnosis_complete" # 更新阶段

                 response_content = {
                     "status": "diagnosis_complete",
                     "context_id": context_id,
                     "patient_id": patient_id,
                     "diagnosis_result": {
                         "status": "success",
                         "diagnosis": final_diagnosis,
                         "message": "感谢您的配合。根据您提供的信息，我已完成初步诊断。",
                         "explanation": final_diagnosis.get("explanation", ""),
                         "recommendations": final_diagnosis.get("recommendations", []),
                         "prescription": final_diagnosis.get("medications", []),
                         "follow_up": final_diagnosis.get("follow_up", "建议后续定期复查")
                     }
                 }
                 self.memory_system.add_patient_memory(patient_id, "diagnosis", final_diagnosis,
                                                       metadata={"agent_id": self.id, "consultation_id": context_id})
                 # 上下文生命周期由 Orchestrator 统一管理，此处不再删除
                 return self.send_message(sender_id, response_content)

            else:
                 logger.info(f"医生 {self.name} 需要向患者 {patient_id} (Context: {context_id}) 提出下一个问题。")
                 next_question = self._generate_next_question(current_context)
                 current_context.setdefault("questions_asked", []).append(next_question) # 确保列表存在

                 self.memory_system.update_consultation_context(context_id, current_context) # 更新上下文
                 self.memory_system.add_conversation_entry(patient_id, self.role, next_question,
                                                          metadata={"agent_id": self.id, "consultation_id": context_id})

                 response_content = {
                     "status": "in_consultation",
                     "requires_patient_input": True,
                     "question": next_question,
                     "context_id": context_id, # 继续传递
                     "patient_id": patient_id
                 }
                 return self.send_message(sender_id, response_content)

        except Exception as e:
             logger.error(f"处理患者 {patient_id} 回答 (Context: {context_id}) 时出错: {e}", exc_info=True)
             # 上下文生命周期由 Orchestrator 统一管理，此处不再删除
             return self.send_message(sender_id, {"status": "error", "message": f"处理您的回答时发生内部错误。"})


    def _handle_prescription_request(self, message: Dict[str, Any]) -> Dict[str, Any]:
         """处理独立的开处方请求"""
         content = message.get("content", {})
         request = content.get("prescription_request", {})
         patient_id = request.get("patient_id")
         diagnosis = request.get("diagnosis", {})
         # --- 获取 consultation_id (如果存在) ---
         consultation_id = request.get("consultation_id")
         # --------------------------------------
         sender_id = message.get("sender_id", "unknown")

         if not patient_id or not diagnosis:
              return self.send_message(sender_id, {"status": "error", "message": "处方请求缺少 patient_id 或 diagnosis 信息"})

         logger.info(f"医生 {self.name} 收到为患者 {patient_id} 基于提供诊断开具处方的请求 (Consultation: {consultation_id or 'N/A'})")

         suggested_medications = diagnosis.get("medications", [])
         instructions = diagnosis.get("recommendations", ["遵医嘱"])
         follow_up = diagnosis.get("follow_up", "如有不适请复诊")
         diagnosis_condition = diagnosis.get("condition", "未在诊断中指定")

         prescription = {
             "diagnosis": diagnosis_condition,
             "medications": suggested_medications,
             "instructions": " ".join(instructions) if isinstance(instructions, list) else instructions,
             "notes": follow_up
         }

         # 记录处方信息，关联 consultation_id
         metadata_for_memory = {"agent_id": self.id, "based_on_diagnosis": diagnosis_condition}
         if consultation_id: metadata_for_memory["consultation_id"] = consultation_id
         self.memory_system.add_patient_memory(patient_id, "prescription_generated", prescription, metadata=metadata_for_memory)

         response_content = {
             "status": "prescription_ready",
             "prescription": prescription,
             "patient_id": patient_id,
             "consultation_id": consultation_id # 将 ID 传回
         }
         return self.send_message(sender_id, response_content)


    # --- LLM 调用和判断逻辑 (保持不变，因为它们接收 context) ---
    # 通用追问库，当 LLM 重复或失败时循环使用
    _FALLBACK_QUESTIONS = [
        "这个症状大概是什么时候开始的？持续多久了？",
        "症状是逐渐加重还是突然出现的？有没有明显的诱因？",
        "除了刚才提到的症状，有没有伴随发热、咳嗽、乏力或食欲减退？",
        "最近有没有受凉、过度劳累，或者接触过生病的人？",
        "以前有没有出现过类似的情况？当时是怎么缓解的？",
        "目前有没有在服用什么药物？对药物或食物有过敏史吗？"
    ]

    def _is_question_duplicate(self, new_q: str, asked_questions: List[str]) -> bool:
        """简单判断新问题是否与已问问题重复（基于核心关键词）"""
        if not asked_questions:
            return False
        new_q_clean = new_q.strip().lower().replace("？", "").replace("?", "").replace("最", "")
        # 提取关键词（去除常见虚词）
        stop_words = {"一下", "什么", "有没有", "还是", "或者", "的", "了", "吗", "呢", "能", "请", "您"}
        new_keywords = {w for w in new_q_clean.split() if w not in stop_words and len(w) > 1}
        for old_q in asked_questions:
            old_q_clean = old_q.strip().lower().replace("？", "").replace("?", "").replace("最", "")
            # 如果两句话高度相似，或核心问题相同，则判定为重复
            if new_q_clean == old_q_clean:
                return True
            # 如果新问题只是旧问题的子集（比如 "还有其他症状吗？" 重复出现）
            if len(new_q_clean) < 15 and new_q_clean in old_q_clean:
                return True
            old_keywords = {w for w in old_q_clean.split() if w not in stop_words and len(w) > 1}
            if new_keywords and len(new_keywords & old_keywords) / len(new_keywords) >= 0.7:
                return True
        return False

    def _generate_next_question(self, context: Dict[str, Any]) -> str:
        questions_asked = context.get('questions_asked', [])
        patient_responses = context.get('patient_responses', [])
        current_symptoms = context.get('current_symptoms', [])

        # 构建更严格的 prompt，要求 LLM 基于已知症状做针对性追问，严禁重复
        prompt = f"""你是一位专业医生，正在进行交互式问诊。请根据以下上下文生成**下一个**追问问题。

【已知的患者信息】
- 初始症状: {', '.join(context.get('initial_symptoms', []))}
- 当前已确认症状: {', '.join(current_symptoms)}
- 病史: {', '.join(context.get('medical_history', []))}
- 科室: {context.get('department', '未知')}
- 是否复诊: {'是' if context.get('is_return_visit', False) else '否'}
{f"- 上次诊断: {json.dumps(context.get('previous_diagnosis'), ensure_ascii=False)}" if context.get('is_return_visit') and context.get('previous_diagnosis') else ''}
{f"- 接待员备注: {context.get('reception_notes', '')}" if context.get('reception_notes') else ''}

【对话历史】
- 你已问过的问题（绝对禁止重复以下内容）: {json.dumps(questions_asked, ensure_ascii=False)}
- 患者的回答: {json.dumps(patient_responses, ensure_ascii=False)}

【要求】
1. **严禁重复**已问过的问题，即使措辞略有不同也不行。
2. 如果患者已提供症状（如嗓子痛、低烧），请针对该症状的细节追问（如持续时间、程度、伴随表现），而不是再次询问"哪里不舒服"。
3. 如果信息不足，可以询问发病时间、诱因、既往史、用药史或过敏史。
4. 问题必须简洁，不超过30个字。
5. 只返回问题文本，不要解释，不要加引号。
"""
        try:
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是一位严谨的医生。问诊时绝不重复提问，而是基于已有信息深入挖掘细节。",
                temperature=0.4
            ).strip()

            # 清理常见包装字符
            response = response.strip('"\'""').replace("问题：", "").replace("Q:", "").strip()

            # 去重检查：若与已问问题重复，则使用 fallback 库
            if self._is_question_duplicate(response, questions_asked):
                logger.warning(f"LLM 生成了重复问题: '{response}'，将使用 fallback 问题库。")
                fallback_idx = len(questions_asked) % len(self._FALLBACK_QUESTIONS)
                response = self._FALLBACK_QUESTIONS[fallback_idx]

            return response
        except Exception as e:
            logger.error(f"生成下一个问诊问题时出错 (Patient: {context.get('patient_id')}): {str(e)}")
            fallback_idx = len(questions_asked) % len(self._FALLBACK_QUESTIONS)
            return self._FALLBACK_QUESTIONS[fallback_idx]

    def _analyze_patient_response(self, question: str, answer: str) -> Dict[str, Any]:
        # ... (代码不变)
        prompt = f"""作为专业医疗信息分析员，请分析患者对以下问题的回答，并提取关键信息:

医生的问题: "{question}"
患者的回答: "{answer}"

请严格以JSON格式返回分析结果，包含以下字段:
- "new_symptoms": 从回答中提取出的新症状列表 (List[str])。
- "symptom_details": 对已有症状的详细描述或确认 (Dict[str, str])。
- "negated_symptoms": 患者明确否认的症状列表 (List[str])。
- "related_info": 其他可能相关的非症状信息 (Dict[str, str])。
- "confidence_delta": 基于这个回答对诊断把握度的提升预估值 (float, 范围 0.0 到 0.2)。

如果无法提取某项信息，请使用空列表[]或空字典{{}}。确保JSON格式正确。
"""
        try:
            response = self.llm_service.generate_response(prompt=prompt, system_message="你是一个医疗信息提取和分析助手。请仔细分析医患对话并按要求输出JSON。", temperature=0.1, max_tokens=300)
            analysis = extract_json_object(response) if extract_json_object else None
            if not analysis:
                logger.error(f"分析患者回答时无法提取JSON. Raw Response: {response[:200]}...")
                return {"new_symptoms": [], "symptom_details": {}, "negated_symptoms": [], "related_info": {}, "confidence_delta": 0.0}
            analysis["new_symptoms"] = analysis.get("new_symptoms", [])
            analysis["symptom_details"] = analysis.get("symptom_details", {})
            analysis["negated_symptoms"] = analysis.get("negated_symptoms", [])
            analysis["related_info"] = analysis.get("related_info", {})
            analysis["confidence_delta"] = float(analysis.get("confidence_delta", 0.0))
            return analysis
        except Exception as e:
            logger.error(f"分析患者回答时出错: {str(e)}. Raw Response: {response if 'response' in locals() else 'N/A'}")
            return {"new_symptoms": [], "symptom_details": {}, "negated_symptoms": [], "related_info": {}, "confidence_delta": 0.0}


    def _can_make_diagnosis(self, context: Dict[str, Any]) -> bool:
        # ... (代码不变)
        mode = context.get("mode", "standard")
        confidence = context.get("confidence", 0.3)
        questions_asked_count = len(context.get("questions_asked", []))

        if mode == "fast":
            min_confidence = 0.5
            max_questions = 1
            min_questions_force_diag = 1
        else:
            min_confidence = 0.75
            max_questions = 5
            min_questions_force_diag = 4

        if confidence >= min_confidence:
            logger.info(f"可以诊断：置信度 {confidence:.2f} >= {min_confidence} (mode={mode})")
            return True
        if questions_asked_count >= max_questions:
            logger.info(f"可以诊断：已达到最大问题数 {max_questions} (mode={mode})")
            return True
        if questions_asked_count >= min_questions_force_diag and confidence > 0.4:
            logger.info(f"可以诊断：问题数 {questions_asked_count} >= {min_questions_force_diag} 且置信度 {confidence:.2f} > 0.4 (mode={mode})")
            return True
        logger.debug(f"不能诊断：置信度 {confidence:.2f}, 问题数 {questions_asked_count}, mode={mode}")
        return False


    def _generate_diagnosis_with_llm(self, symptoms: List[str], medical_history: List[str], department: str) -> Dict[str, Any]:
        """使用LLM生成详细的诊断报告"""
        prompt = f"""作为一位资深临床医生，请根据以下信息生成一份**详细的结构化诊断报告**。

【患者信息】
- 主诉症状: {', '.join(symptoms) if symptoms else '未提供'}
- 既往病史: {', '.join(medical_history) if medical_history else '无'}
- 就诊科室: {department}

【要求】请以JSON格式返回以下完整内容（每个字段都要填写，不要省略）:

{{
  "condition": "初步诊断的病名（中西医结合，如：急性上呼吸道感染（风热感冒））",
  "explanation": "详细的病情分析，包括：症状如何对应诊断、可能的病因、病理机制简述。150-300字。",
  "severity": "严重程度分级（轻度/中度/重度/危重），并简要说明分级依据",
  "symptom_analysis": "逐条解读患者的每个症状，说明每个症状的临床意义（格式：[{{\\"symptom\\": \\"症状名\\", \\"meaning\\": \\"该症状说明...\\", \\"concern_level\\": \\"高/中/低\\"}}]）",
  "differential_diagnosis": ["需要鉴别的其他可能疾病列表，每项包含病名和排除/考虑原因，如：支气管炎：患者无典型湿性咳嗽，可能性较低"],
  "diagnostic_tests": ["建议做的检查项目列表，每项包含检查名称和检查目的，如：血常规：评估感染指标及贫血情况"],
  "treatment_plan": {{
    "immediate_actions": ["需要立即采取的措施"],
    "medications": [{{"name": "药物通用名", "dosage": "用法用量", "frequency": "用药频次", "duration": "疗程", "purpose": "用药目的及注意事项"}}],
    "procedures": ["可能需要的手术或治疗操作（如无则填空数组）"]
  }},
  "lifestyle_advice": {{
    "diet": ["饮食建议，如：清淡饮食，多饮温水，避免辛辣刺激食物"],
    "exercise": ["运动建议，如：近期避免剧烈运动，可适当散步"],
    "rest": ["作息建议，如：保证充足睡眠，每日至少7-8小时"],
    "monitoring": ["需要自我监测的指标，如：每日早晚测量体温，观察咳嗽频率变化"]
  }},
  "warning_signs": ["需要立即就医的危险信号列表，如：持续高热超过3天不退、呼吸困难加重、意识模糊"],
  "expected_recovery": "预期的恢复时间线和病程发展（如：一般3-5天症状缓解，1-2周完全恢复）",
  "follow_up": "详细的随访建议（包括何时复诊、复查什么项目）",
  "prevention": ["预防复发或加重的建议"],
  "references": ["本诊断参考的临床指南或医学知识（简要说明即可）"]
}}

请确保JSON格式完整且可解析。每个字段都必须填写，即使没有相关信息也要用空字符串或空数组占位。药物名称请使用通用名，剂量明确。
"""
        try:
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是一位拥有20年临床经验的资深主任医师。请给出专业、详尽、结构化的诊断报告。你出具的每一份报告都应当达到三甲医院门诊病历的标准，内容充实，有理有据。",
                temperature=0.3,
                max_tokens=3000
            )

            # 提取JSON部分
            diagnosis = extract_json_object(response) if extract_json_object else None
            if not diagnosis:
                logger.error("JSON解析失败，尝试修复...")
                json_part = response.strip()
                logger.warning(f"诊断JSON解析失败，原始响应前300字: {json_part[:300]}")
                # 构建简化版结果
                simple_diagnosis = {
                    "condition": self._extract_field(json_part, "condition") or "需进一步检查确认",
                    "explanation": self._extract_field(json_part, "explanation") or "根据当前症状和病史综合判断。",
                    "severity": self._extract_field(json_part, "severity") or "待评估",
                    "symptom_analysis": [],
                    "differential_diagnosis": self._extract_list(json_part, "differential_diagnosis") or [],
                    "diagnostic_tests": self._extract_list(json_part, "diagnostic_tests") or ["建议进行相关检查确认诊断"],
                    "treatment_plan": {"immediate_actions": [], "medications": [], "procedures": []},
                    "lifestyle_advice": {"diet": [], "exercise": [], "rest": [], "monitoring": []},
                    "warning_signs": [],
                    "expected_recovery": "请遵医嘱，观察病情变化",
                    "follow_up": "请在获得完整检查结果后再次就诊",
                    "prevention": [],
                    "references": []
                }
                diagnosis = simple_diagnosis
                logger.info("成功创建简化版诊断结果")

            # --- 确保所有顶层字段存在 ---
            diagnosis["condition"] = diagnosis.get("condition", "无法明确诊断")
            diagnosis["explanation"] = diagnosis.get("explanation", "未能生成完整解释。")
            diagnosis["severity"] = diagnosis.get("severity", "未知")
            diagnosis["symptom_analysis"] = diagnosis.get("symptom_analysis", [])
            diagnosis["differential_diagnosis"] = diagnosis.get("differential_diagnosis", [])
            diagnosis["diagnostic_tests"] = diagnosis.get("diagnostic_tests", [])
            diagnosis["warning_signs"] = diagnosis.get("warning_signs", [])
            diagnosis["expected_recovery"] = diagnosis.get("expected_recovery", "请遵医嘱，观察病情变化")
            diagnosis["follow_up"] = diagnosis.get("follow_up", "请遵医嘱，如有不适及时复诊。")
            diagnosis["prevention"] = diagnosis.get("prevention", [])
            diagnosis["references"] = diagnosis.get("references", [])

            # --- 确保 treatment_plan 结构完整 ---
            treatment_plan = diagnosis.get("treatment_plan", {})
            if not isinstance(treatment_plan, dict):
                treatment_plan = {}
            treatment_plan.setdefault("immediate_actions", [])
            treatment_plan.setdefault("medications", [])
            treatment_plan.setdefault("procedures", [])
            diagnosis["treatment_plan"] = treatment_plan

            # --- 确保 lifestyle_advice 结构完整 ---
            lifestyle = diagnosis.get("lifestyle_advice", {})
            if not isinstance(lifestyle, dict):
                lifestyle = {}
            lifestyle.setdefault("diet", [])
            lifestyle.setdefault("exercise", [])
            lifestyle.setdefault("rest", [])
            lifestyle.setdefault("monitoring", [])
            diagnosis["lifestyle_advice"] = lifestyle

            # --- 向后兼容: recommendations 和 medications ---
            diagnosis["recommendations"] = (
                treatment_plan.get("immediate_actions", []) +
                lifestyle.get("monitoring", [])
            )
            diagnosis["medications"] = treatment_plan.get("medications", [])

            # --- 确保所有列表字段确实是列表类型 ---
            list_fields = [
                "symptom_analysis", "differential_diagnosis", "diagnostic_tests",
                "warning_signs", "prevention", "references",
                "recommendations", "medications"
            ]
            for list_field in list_fields:
                if not isinstance(diagnosis.get(list_field), list):
                    diagnosis[list_field] = [str(diagnosis.get(list_field))] if diagnosis.get(list_field) else []

            # --- 确保子列表 ---
            for sub_field in ["immediate_actions", "medications", "procedures"]:
                if not isinstance(treatment_plan.get(sub_field), list):
                    treatment_plan[sub_field] = [str(treatment_plan[sub_field])] if treatment_plan.get(sub_field) else []

            for sub_field in ["diet", "exercise", "rest", "monitoring"]:
                if not isinstance(lifestyle.get(sub_field), list):
                    lifestyle[sub_field] = [str(lifestyle[sub_field])] if lifestyle.get(sub_field) else []

            logger.info(f"为症状 '{', '.join(symptoms)}' 生成详细诊断报告：{diagnosis.get('condition')}")
            return diagnosis

        except (json.JSONDecodeError, Exception) as e:
            logger.error(f"生成诊断结果时出错: {str(e)}. Raw Response: {response if 'response' in locals() else 'N/A'}")
            return {
                "condition": "诊断生成失败",
                "explanation": f"系统错误: {str(e)}",
                "severity": "未知",
                "symptom_analysis": [],
                "differential_diagnosis": [],
                "diagnostic_tests": [],
                "treatment_plan": {"immediate_actions": [], "medications": [], "procedures": []},
                "lifestyle_advice": {"diet": [], "exercise": [], "rest": [], "monitoring": []},
                "warning_signs": [],
                "expected_recovery": "请遵医嘱",
                "follow_up": "请立即联系医生。",
                "prevention": [],
                "references": [],
                "recommendations": ["请咨询人类医生。"],
                "medications": []
            }
    
    def _extract_field(self, json_text: str, field_name: str) -> str:
        """从部分JSON文本中提取单个字段的值"""
        try:
            import re
            pattern = f'"{field_name}"\\s*:\\s*"([^"]*)"'
            match = re.search(pattern, json_text)
            if match:
                return match.group(1)
            return None
        except Exception as e:
            logger.error(f"提取字段 {field_name} 时出错: {e}")
            return None
    
    def _extract_list(self, json_text: str, field_name: str) -> List[str]:
        """从部分JSON文本中提取列表字段的值"""
        try:
            import re
            # 尝试匹配字段名后面的数组部分
            pattern = f'"{field_name}"\\s*:\\s*\\[(.*?)\\]'
            match = re.search(pattern, json_text, re.DOTALL)
            if not match:
                return None
                
            items_text = match.group(1).strip()
            if not items_text:
                return []
                
            # 提取数组中的所有字符串项
            items = []
            for item_match in re.finditer('"([^"]*)"', items_text):
                items.append(item_match.group(1))
            return items
        except Exception as e:
            logger.error(f"提取列表 {field_name} 时出错: {e}")
            return None