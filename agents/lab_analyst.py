#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
检验报告解读智能体
"""

import logging
from typing import Dict, List, Any, Optional
from .base_agent import BaseAgent

try:
    from utils.llm_service import LLMService
    from utils.memory_system import MemorySystem
    from utils.json_utils import extract_json_object
except ImportError:
    LLMService = None
    MemorySystem = None
    extract_json_object = None

logger = logging.getLogger("Hospital-MultiAgent-System")


class LabAnalystAgent(BaseAgent):
    """检验报告解读智能体，负责解读常见检验指标"""

    def __init__(self, name: str = "检验分析师", memory_system: Optional[MemorySystem] = None, llm_service: Optional[LLMService] = None):
        super().__init__(name=name, role="lab_analyst", memory_system=memory_system)
        self.llm_service = llm_service

    def _process_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        content = message.get("content", {})
        sender_id = message.get("sender_id", "unknown")

        if "lab_report_request" in content:
            return self._handle_lab_report(message)
        else:
            return self.send_message(sender_id, {
                "status": "unhandled",
                "message": "检验分析师无法处理此请求类型。"
            })

    def _handle_lab_report(self, message: Dict[str, Any]) -> Dict[str, Any]:
        request = message.get("content", {}).get("lab_report_request", {})
        report_type = request.get("report_type", "")
        report_data = request.get("report_data", {})
        sender_id = message.get("sender_id", "unknown")

        if not self.llm_service:
            return self.send_message(sender_id, {
                "status": "error",
                "message": "LLM 服务不可用，无法解读检验报告。"
            })

        try:
            prompt = self._build_analysis_prompt(report_type, report_data)
            response = self.llm_service.generate_response(
                prompt=prompt,
                system_message="你是一位经验丰富的医学检验分析师，擅长解读各类检验报告。请用通俗易懂的语言向患者解释检验结果，指出异常指标及其可能的意义，但强调最终诊断需由医生做出。",
                temperature=0.3,
                max_tokens=1000
            )

            # 尝试解析结构化输出
            structured = None
            if extract_json_object:
                structured = extract_json_object(response)

            return self.send_message(sender_id, {
                "status": "analysis_complete",
                "report_type": report_type,
                "analysis_text": response,
                "structured_analysis": structured,
                "message": "检验报告解读已完成，请查看分析结果。"
            })
        except Exception as e:
            logger.error(f"检验报告解读失败: {e}", exc_info=True)
            return self.send_message(sender_id, {
                "status": "error",
                "message": f"解读检验报告时出错: {str(e)}"
            })

    def _build_analysis_prompt(self, report_type: str, report_data: Dict[str, Any]) -> str:
        prompt = f"""请解读以下检验报告，并以 JSON 格式返回分析结果。

报告类型: {report_type}

检验数据:
"""
        for key, value in report_data.items():
            prompt += f"  {key}: {value}\n"

        prompt += """
请返回以下 JSON 格式:
{
  "summary": "检验结果总体概述",
  "abnormal_items": [
    {"item": "指标名称", "value": "检测值", "reference": "参考范围", "meaning": "可能的临床意义"}
  ],
  "normal_items": ["正常指标列表"],
  "recommendations": ["建议事项"],
  "notes": "注意事项"
}

如果信息不足，请尽量根据已有数据给出分析。"""
        return prompt
