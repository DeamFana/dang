"""
可参数化的 ChatModel 工厂。

每个子 Agent 可以传自己的 model / temperature / base_url，覆盖环境变量。
"""
from __future__ import annotations

import os

from langchain_openai import ChatOpenAI

from env import load_api_key


def build_llm(
    *,
    model: str | None = None,
    temperature: float | None = None,
    **overrides,
) -> ChatOpenAI:
    """构造 ChatOpenAI。

    优先级：函数参数 > 环境变量 > 默认值。
    例如 build_llm(model="deepseek-chat", temperature=0.0) 就把当前 Agent 切到 DeepSeek。
    """
    params = {
        "base_url": overrides.pop(
            "base_url", os.getenv("OPENAI_BASE_URL", "https://api.minimaxi.com/v1")
        ),
        "model": model or os.getenv("OPENAI_MODEL", "MiniMax-M3"),
        "api_key": overrides.pop("api_key", load_api_key()),
        "temperature": temperature if temperature is not None else 0.2,
        **overrides,
    }
    return ChatOpenAI(**params)