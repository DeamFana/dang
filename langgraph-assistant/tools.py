"""
所有可用工具的集中地。

子 Agent 从这里 import 需要的工具。@tool 的 docstring 是中文，是为了让
LLM 决定是否调用时看到清晰的功能描述（OpenAI/MiniMax 工具调用风格）。

新增工具时：写好 docstring → 加到 ALL_TOOLS 注册表 → 在子 Agent 里 bind_tools。
"""
from __future__ import annotations

import ast
import operator
import re
from datetime import datetime

from langchain_core.tools import tool


# ============ 时间类 ============


@tool
def get_time() -> str:
    """返回当前时间，格式：YYYY-MM-DD HH:MM:SS。仅在用户问到时间时调用。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ============ 统计类（researcher 用） ============


@tool
def get_word_count(text: str) -> str:
    """统计文本中的中英文单词数（中文按字符计），返回形如 '共 N 个词'。

    用于研究员 Agent：当用户要求"这段话有多少字"或"统计词数"时调用。
    """
    chinese = len(re.findall(r"[一-鿿]", text))
    english = len(re.findall(r"[A-Za-z]+", text))
    return f"共 {chinese + english} 个词（中文字符 {chinese}，英文单词 {english}）"


# ============ 检索类（researcher 用，离线版） ============


@tool
def web_search_stub(query: str) -> str:
    """离线版"搜索"：返回预设的简短答案，不联网。

    真实接入时换成 Tavily / SerpAPI / Bing Search。当前用固定数据方便演示。
    """
    fake_db = {
        "python": "Python 是一种广泛使用的高级编程语言，由 Guido van Rossum 创建。",
        "langgraph": "LangGraph 是 LangChain 团队推出的有状态多 Agent 编排框架。",
        "plan-and-execute": "Plan-and-Execute 是一种 Agent 模式：先规划步骤，再逐个执行。",
    }
    for key, val in fake_db.items():
        if key in query.lower():
            return val
    return f"[离线模式] 未命中本地知识库：{query}"


# ============ 计算类（coder 用） ============

# 允许的 AST 节点白名单（calculator 的安全网）
_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}
_ALLOWED_NAMES = {"pi": 3.14159265358979, "e": 2.71828182845905}


def _safe_eval(expr: str) -> str:
    """受限 AST 求值：只允许常量、四则运算、括号、pi/e。

    不允许：import、函数调用、属性访问、变量名访问（除 pi/e）。
    """
    tree = ast.parse(expr, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in _ALLOWED_NAMES:
            return _ALLOWED_NAMES[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
            return _ALLOWED_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
            return _ALLOWED_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"不支持的表达式片段: {ast.dump(node)}")

    return str(_eval(tree))


@tool
def calculator(expression: str) -> str:
    """用受限 AST 求值计算数学表达式，例如 '2 * (3 + 4)' 或 '2 ** 10'。

    安全约束：不允许 import / 函数调用 / 属性访问，只支持数字、四则、幂、pi、e。
    """
    try:
        return _safe_eval(expression)
    except Exception as exc:
        return f"计算失败：{exc}"


# ============ 字符串类（coder 用） ============


@tool
def reverse_string(text: str) -> str:
    """把字符串反转。"""
    return text[::-1]


# ============ 注册表 ============

ALL_TOOLS = {
    "get_time": get_time,
    "get_word_count": get_word_count,
    "web_search_stub": web_search_stub,
    "calculator": calculator,
    "reverse_string": reverse_string,
}