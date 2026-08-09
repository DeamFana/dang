"""子 Agent 集合。

从外面 import 的方式：
    from agents import build_researcher, build_coder
"""
from .coder import build_coder
from .researcher import build_researcher

__all__ = ["build_researcher", "build_coder"]