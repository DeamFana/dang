"""
程序员子 Agent：计算、字符串处理。

工具集：calculator + reverse_string
"""
from __future__ import annotations

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from llm import build_llm
from state import AgentState
from tools import calculator, reverse_string


# 系统提示：身份 + 可用工具 + 越界时的处理
CODER_SYSTEM = (
    "你是一个程序员 Agent，专门处理计算和字符串操作。\n"
    "可用工具：calculator（安全算术，支持 + - * / ** 括号 pi e）、reverse_string（反转字符串）。\n"
    "如果用户的问题更适合研究员（事实/检索），礼貌地说明并给出最直接的答案。"
)


def _chatbot(state: AgentState) -> dict:
    """chatbot 节点：调绑定工具的 LLM。"""
    llm = build_llm(temperature=0.0).bind_tools([calculator, reverse_string])

    msgs = list(state["messages"])
    if not msgs or not isinstance(msgs[0], SystemMessage):
        msgs = [SystemMessage(content=CODER_SYSTEM)] + msgs
    return {"messages": [llm.invoke(msgs)]}


def build_coder():
    """构建并编译程序员子图。"""
    builder = StateGraph(AgentState)
    builder.add_node("chatbot", _chatbot)
    builder.add_node("tools", ToolNode([calculator, reverse_string]))

    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")
    builder.add_edge("chatbot", END)

    return builder.compile(name="coder")