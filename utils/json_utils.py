#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
统一 JSON 提取和解析工具，用于从 LLM 响应中提取结构化数据。
消除各模块中重复的 JSON 解析逻辑。
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger("Hospital-MultiAgent-System")


def _strip_markdown_code_blocks(text: str) -> str:
    """去除 markdown 代码块标记。"""
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """
    从文本中提取 JSON 对象（字典）。

    采用多层策略，尽可能提高提取成功率：
    1. 去除 markdown 代码块后直接解析。
    2. 使用非贪婪正则逐步尝试匹配有效的 JSON 对象。
    3. 尝试修复常见的尾部逗号问题后再次解析。

    Args:
        text: 可能包含 JSON 的原始文本。

    Returns:
        解析后的字典，如果失败则返回 None。
    """
    if not text or not isinstance(text, str):
        return None

    # 策略 1: 去除 markdown 代码块后尝试直接解析
    cleaned = _strip_markdown_code_blocks(text)
    try:
        result = json.loads(cleaned)
        if isinstance(result, dict):
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    # 策略 2: 从文本中逐步提取被 {} 包裹的内容（非贪婪 -> 贪婪）
    # 先尝试非贪婪匹配，找到第一个独立的 JSON 对象
    for pattern in (r"\{.*?\}", r"\{.*\}"):
        for match in re.finditer(pattern, cleaned, re.DOTALL):
            candidate = match.group(0)
            try:
                result = json.loads(candidate)
                if isinstance(result, dict):
                    return result
            except (json.JSONDecodeError, ValueError):
                continue

    # 策略 3: 尝试修复 JSON 中常见的尾部多余逗号（如 `,}` 或 `,]`）
    try:
        # 修复对象中的尾部逗号
        fixed = re.sub(r",(\s*[}\]])", r"\1", cleaned)
        result = json.loads(fixed)
        if isinstance(result, dict):
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    logger.debug(f"extract_json_object: 所有策略均失败。原文前300字符: {cleaned[:300]}...")
    return None


def extract_json_list(text: str) -> Optional[List[Any]]:
    """
    从文本中提取 JSON 列表（数组）。

    处理流程与 extract_json_object 类似，但匹配最外层被 [] 包裹的内容。

    Args:
        text: 可能包含 JSON 数组的原始文本。

    Returns:
        解析后的列表，如果失败则返回 None。
    """
    if not text or not isinstance(text, str):
        return None

    cleaned = _strip_markdown_code_blocks(text)

    # 策略 1: 直接解析
    try:
        result = json.loads(cleaned)
        if isinstance(result, list):
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    # 策略 2: 非贪婪 -> 贪婪匹配
    for pattern in (r"\[.*?\]", r"\[.*\]"):
        for match in re.finditer(pattern, cleaned, re.DOTALL):
            candidate = match.group(0)
            try:
                result = json.loads(candidate)
                if isinstance(result, list):
                    return result
            except (json.JSONDecodeError, ValueError):
                continue

    # 策略 3: 修复尾部逗号
    try:
        fixed = re.sub(r",(\s*[}\]])", r"\1", cleaned)
        result = json.loads(fixed)
        if isinstance(result, list):
            return result
    except (json.JSONDecodeError, ValueError):
        pass

    # 裸 [] 直接返回
    if cleaned.strip() == "[]":
        return []

    logger.debug(f"extract_json_list: 所有策略均失败。原文前300字符: {cleaned[:300]}...")
    return None


def safe_json_loads(text: str, default: Any = None) -> Any:
    """
    安全地尝试 json.loads，失败时返回 default 而不抛出异常。

    Args:
        text: JSON 字符串。
        default: 解析失败时的返回值。

    Returns:
        解析结果或 default。
    """
    if not text or not isinstance(text, str):
        return default
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return default
