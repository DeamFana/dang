"""
统一的环境变量与 .env 加载。

所有 Agent 文件都从这里 import load_api_key，避免 _load_api_key 在多处重复。
.env 约定放在项目根目录（langgraph-assistant/ 的父目录），跟 agent.py 原始约定一致。
"""
from __future__ import annotations

import os
from pathlib import Path


def _env_path() -> Path:
    """返回项目根目录下的 .env 文件路径。"""
    return Path(__file__).resolve().parent.parent / ".env"


def load_api_key() -> str:
    """按顺序查找 OPENAI_API_KEY：
    1) 项目根 .env 文件（手动解析，避免引入 python-dotenv）
    2) 进程环境变量
    两处都拿不到就抛错，避免裸跑时线上密钥为空。
    """
    env_path = _env_path()
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            # 跳过空行、注释、无效行
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "OPENAI_API_KEY":
                # 去掉可能包裹的引号
                return v.strip().strip('"').strip("'")
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "未找到 OPENAI_API_KEY：请在项目根目录的 .env 中设置，"
            "或导出环境变量 OPENAI_API_KEY。"
        )
    return key