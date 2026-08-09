"""
进阶示例：加入工具调用（Tool Calling）
====================================
在 agent.py 的基础上：
- 注册一个工具 get_current_time
- LLM 决定何时调用工具
- 用 LangGraph 内置的 ToolNode + tools_condition 串起「chatbot <-> tools」循环

运行：
    python example_with_tools.py
"""
from __future__ import annotations

from datetime import datetime

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

# 共享模块：ChatModel 工厂 + 统一 State
from llm import build_llm
from state import AgentState as State


@tool
def get_current_time() -> str:
    """返回当前时间，格式：YYYY-MM-DD HH:MM:SS。仅在用户问到时间时调用。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_graph_with_tools():
    # 用共享的 build_llm()，密钥/BaseURL/Model 全走环境变量
    llm = build_llm().bind_tools([get_current_time])

    def chatbot(state: State) -> dict:
        return {"messages": [llm.invoke(state["messages"])]}

    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot)
    builder.add_node("tools", ToolNode([get_current_time]))

    builder.add_edge(START, "chatbot")
    # 关键：条件边。如果 LLM 要调用工具 -> 走 tools；否则 END
    builder.add_conditional_edges("chatbot", tools_condition)
    # 工具执行完后回到 chatbot，让 LLM 总结结果
    builder.add_edge("tools", "chatbot")

    return builder.compile(checkpointer=InMemorySaver())


def main() -> None:
    g = build_graph_with_tools()
    config = {"configurable": {"thread_id": "tools-demo"}}

    # 第一次问：会触发工具
    q1 = "现在几点了？"
    print(f"你: {q1}")
    out = g.invoke({"messages": [HumanMessage(content=q1)]}, config=config)
    print(f"助手: {out['messages'][-1].content}\n")

    # 第二次问：模型会记得上一轮
    q2 = "我刚问了你什么问题？"
    print(f"你: {q2}")
    out = g.invoke({"messages": [HumanMessage(content=q2)]}, config=config)
    print(f"助手: {out['messages'][-1].content}\n")


if __name__ == "__main__":
    main()
