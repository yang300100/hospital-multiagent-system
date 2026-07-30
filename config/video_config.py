#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
视频问诊系统配置
"""

import os
from typing import List, Dict, Any


class VideoConfig:
    """视频问诊配置类"""

    def __init__(self):
        """初始化视频问诊配置，所有值可从环境变量覆盖"""

        # --- ICE 服务器配置 (STUN/TURN) ---
        # STUN 服务器列表，逗号分隔，默认使用 Google 公共 STUN
        stun_env = os.environ.get("VIDEO_STUN_SERVERS", "stun:stun.l.google.com:19302")
        self.stun_servers: List[str] = [s.strip() for s in stun_env.split(",") if s.strip()]

        # TURN 服务器列表，格式: "turn:host:port?transport=udp|username|credential"
        turn_env = os.environ.get("VIDEO_TURN_SERVERS", "")
        self.turn_servers: List[Dict[str, Any]] = []
        if turn_env:
            for entry in turn_env.split(","):
                parts = entry.strip().split("|")
                if len(parts) >= 3:
                    self.turn_servers.append({
                        "urls": parts[0].strip(),
                        "username": parts[1].strip(),
                        "credential": parts[2].strip(),
                    })

        # --- 房间配置 ---
        # 房间超时时间（秒），默认 30 分钟
        self.room_timeout: int = int(os.environ.get("VIDEO_ROOM_TIMEOUT", "1800"))
        # 清理间隔（秒），默认 5 分钟
        self.cleanup_interval: int = int(os.environ.get("VIDEO_CLEANUP_INTERVAL", "300"))
        # 最大活跃房间数
        self.max_active_rooms: int = int(os.environ.get("VIDEO_MAX_ACTIVE_ROOMS", "50"))

        # --- 视频编码配置 ---
        # 最大码率 (bps)，默认 2 Mbps
        self.max_bitrate: int = int(os.environ.get("VIDEO_MAX_BITRATE", "2000000"))
        # 默认分辨率宽度
        self.default_width: int = int(os.environ.get("VIDEO_DEFAULT_WIDTH", "1280"))
        # 默认分辨率高度
        self.default_height: int = int(os.environ.get("VIDEO_DEFAULT_HEIGHT", "720"))
        # 默认帧率
        self.default_fps: int = int(os.environ.get("VIDEO_DEFAULT_FPS", "30"))

        # --- 转录配置 ---
        # 转录块间隔（秒），累积多少秒的转录文本后触发 AI 分析
        self.transcription_chunk_interval: int = int(
            os.environ.get("VIDEO_TRANSCRIPTION_CHUNK_INTERVAL", "20")
        )
        # AI 建议最小间隔（秒），避免 AI 建议刷屏
        self.ai_suggestion_min_interval: int = int(
            os.environ.get("VIDEO_AI_SUGGESTION_MIN_INTERVAL", "30")
        )

        # --- 存储配置 ---
        # 视频房间数据持久化路径
        self.rooms_data_path: str = os.environ.get(
            "VIDEO_ROOMS_DATA_PATH", "data/video_rooms.json"
        )
        # 已完成问诊归档目录
        self.archive_dir: str = os.environ.get(
            "VIDEO_ARCHIVE_DIR", "data/video_archives"
        )

    def get_ice_servers(self) -> List[Dict[str, Any]]:
        """获取 RTCIceServer 配置列表，供前端 PeerConnection 使用"""
        servers: List[Dict[str, Any]] = []
        for url in self.stun_servers:
            servers.append({"urls": url})
        for turn in self.turn_servers:
            servers.append({
                "urls": turn["urls"],
                "username": turn["username"],
                "credential": turn["credential"],
            })
        return servers

    def get_video_constraints(self) -> Dict[str, Any]:
        """获取 getUserMedia 视频约束"""
        return {
            "width": {"ideal": self.default_width},
            "height": {"ideal": self.default_height},
            "frameRate": {"ideal": self.default_fps},
        }


# 全局单例
VIDEO_CONFIG = VideoConfig()
