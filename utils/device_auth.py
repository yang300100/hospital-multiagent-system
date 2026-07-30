#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
设备认证管理器 — 为外部设备提供 API Key 生成、验证和生命周期管理

提供:
    - generate_api_key()  — 生成设备 API Key（prefix + 随机hex）
    - validate_api_key()  — 验证 API Key 是否匹配
    - revoke_api_key()    — 吊销设备凭证
    - rotate_api_key()    — 轮换密钥

存储方式:
    - data/device_credentials.json，以 device_id 为 key
    - 仅存储 SHA256 哈希，不存明文密钥
    - 返回给设备的是原始密钥（仅注册时展示一次）
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

logger = logging.getLogger("Hospital-MultiAgent-System")


class DeviceAuthManager:
    """管理外部设备的 API Key 生命周期。

    使用方式:
        auth = DeviceAuthManager(credentials_path="data/device_credentials.json")
        key_id, raw_key = auth.generate_api_key("device_abc", "ecg_monitor")
        is_valid = auth.validate_api_key("device_abc", raw_key)
    """

    def __init__(self, credentials_path: Optional[str] = None) -> None:
        from config.settings import SETTINGS

        self._prefix = SETTINGS.device_api_key_prefix
        self._key_bytes = SETTINGS.device_api_key_length
        self._credentials_path = Path(
            credentials_path or (SETTINGS.data_dir / "device_credentials" / "device_credentials.json")
        )
        self._lock = threading.Lock()

        # 确保目录存在
        os.makedirs(self._credentials_path.parent, exist_ok=True)

        # 加载已有凭证
        self._credentials: Dict[str, Dict[str, str]] = self._load()
        logger.info(
            "DeviceAuthManager 初始化完成 (凭证文件=%s, 已有设备=%d)",
            self._credentials_path,
            len(self._credentials),
        )

    # ------------------------------------------------------------------ #
    # API Key 生命周期
    # ------------------------------------------------------------------ #

    def generate_api_key(self, device_id: str, device_type: str = "") -> Tuple[str, str]:
        """为设备生成新的 API Key。

        Args:
            device_id: 设备唯一 ID
            device_type: 设备类型 (用于审计日志)

        Returns:
            (key_id, raw_key) 元组
                - key_id: 密钥标识符 (如 "dhk_20260712_a1b2c3d4")
                - raw_key: 原始密钥字符串 (如 "dhk_e4f5a6b7c8d9...")

        注意: raw_key 仅在生成时返回一次，调用方需立即展示给设备操作者。
        后续验证使用 raw_key 的哈希值。
        """
        with self._lock:
            # 如果设备已有凭证，先吊销旧的
            if device_id in self._credentials:
                logger.info("设备 %s 已有凭证，生成新密钥将覆盖旧密钥", device_id)

            # 生成随机密钥
            random_hex = secrets.token_hex(self._key_bytes)
            raw_key = f"{self._prefix}{random_hex}"

            # 存储 SHA256 哈希
            api_key_hash = self._hash_key(raw_key)
            now = datetime.now(timezone.utc)
            key_id = f"{self._prefix}{now.strftime('%Y%m%d')}_{random_hex[:8]}"

            self._credentials[device_id] = {
                "key_id": key_id,
                "api_key_hash": api_key_hash,
                "device_type": device_type,
                "created_at": now.isoformat(),
                "last_used": None,
            }
            self._save()

            logger.info(
                "已为设备 %s 生成 API Key (key_id=%s, type=%s)",
                device_id, key_id, device_type,
            )
            return key_id, raw_key

    def validate_api_key(self, device_id: str, raw_key: str) -> bool:
        """验证设备 API Key 是否有效。

        Args:
            device_id: 设备唯一 ID
            raw_key: 设备在请求中携带的原始 API Key

        Returns:
            True 表示验证通过
        """
        if not raw_key or not device_id:
            return False

        with self._lock:
            record = self._credentials.get(device_id)
            if record is None:
                return False

            expected_hash = record.get("api_key_hash", "")
            actual_hash = self._hash_key(raw_key)

            valid = secrets.compare_digest(expected_hash, actual_hash)
            if valid:
                # 更新最后使用时间（不频繁保存以减小 I/O）
                record["last_used"] = datetime.now(timezone.utc).isoformat()
                # 仅标记脏，不立即保存（减少磁盘写入）
                self._dirty = True

            return valid

    def revoke_api_key(self, device_id: str) -> bool:
        """吊销设备 API Key。

        Returns:
            True 表示成功吊销，False 表示设备无凭证记录。
        """
        with self._lock:
            if device_id not in self._credentials:
                return False
            del self._credentials[device_id]
            self._save()
            logger.info("设备 %s 的 API Key 已吊销", device_id)
            return True

    def rotate_api_key(self, device_id: str, device_type: str = "") -> Optional[str]:
        """轮换设备 API Key — 生成新密钥并吊销旧密钥。

        Returns:
            新的 raw_key，如果设备无凭证记录则返回 None。
        """
        with self._lock:
            if device_id not in self._credentials:
                return None
            old_key_id = self._credentials[device_id].get("key_id")
            new_key_id, new_raw_key = self.generate_api_key(device_id, device_type)
            logger.info(
                "设备 %s API Key 已轮换 (旧=%s → 新=%s)",
                device_id, old_key_id, new_key_id,
            )
            return new_raw_key

    def has_credentials(self, device_id: str) -> bool:
        """检查设备是否已有 API Key 凭证。"""
        with self._lock:
            return device_id in self._credentials

    def get_key_id(self, device_id: str) -> Optional[str]:
        """获取设备的 key_id（不暴露原始密钥）。"""
        with self._lock:
            record = self._credentials.get(device_id)
            return record["key_id"] if record else None

    # ------------------------------------------------------------------ #
    # 持久化
    # ------------------------------------------------------------------ #

    def _load(self) -> Dict[str, Dict[str, str]]:
        """从磁盘加载设备凭证。"""
        if not self._credentials_path.exists():
            return {}
        try:
            with open(self._credentials_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.error("加载设备凭证文件失败: %s", e)
            return {}

    def _save(self) -> None:
        """将设备凭证写入磁盘（原子写入防止损坏）。"""
        try:
            tmp_path = self._credentials_path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._credentials, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self._credentials_path)
        except OSError as e:
            logger.error("保存设备凭证文件失败: %s", e)

    def flush(self) -> None:
        """强制刷新到磁盘（在应用关闭时调用）。"""
        with self._lock:
            self._save()
            logger.debug("设备凭证已刷新到磁盘")

    # ------------------------------------------------------------------ #
    # 工具方法
    # ------------------------------------------------------------------ #

    @staticmethod
    def _hash_key(raw_key: str) -> str:
        """对 API Key 做 SHA256 哈希。"""
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
