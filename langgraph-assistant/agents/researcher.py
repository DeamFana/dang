"""
研究员子 Agent：专注于信息查询、统计、外部知识。

工具集：get_time + get_word_count + web_search_stub
"""
from __future__ import annotations

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from llm import build_llm
from state import AgentState
from tools import get_time, get_word_count, web_search_stub


# 系统提示：身份 + 可用工具 + 回答风格
RESEARCHER_SYSTEM = (
    "你是一个研究员 Agent，负责回答事实类、检索类、统计类问题。\n"
    "可用工具：get_time（当前时间）、get_word_count（字数统计）、web_search_stub（离线检索）。\n"
    "回答务必简洁，给出最终结论，不要复述思考过程。"
)


def _chatbot(state: AgentState) -> dict:
    """chatbot 节点：调绑定工具的 LLM。

    第一次进入时把 SystemMessage 插到队首；后续轮次 messages 里已经有它，跳过。
    这样既保证了系统提示的稳定性，又不会重复追加。
    """
    llm = build_llm(temperature=0.1).bind_tools(
        [get_time, get_word_count, web_search_stub]
    )

    msgs = list(state["messages"])
    if not msgs or not isinstance(msgs[0], SystemMessage):
        msgs = [SystemMessage(content=RESEARCHER_SYSTEM)] + msgs
    return {"messages": [llm.invoke(msgs)]}


def build_researcher():
    """构建并编译研究员子图。

    结构与 agent.py 同构：chatbot <-> tools 循环，由 tools_condition 自动路由。
    返回的是编译后的图，可直接 invoke / stream，也可作为节点嵌入父图。
    """
    builder = StateGraph(AgentState)
    builder.add_node("chatbot", _chatbot)
    builder.add_node("tools", ToolNode([get_time, get_word_count, web_search_stub]))

    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")
    builder.add_edge("chatbot", END)

    return builder.compile(name="researcher")