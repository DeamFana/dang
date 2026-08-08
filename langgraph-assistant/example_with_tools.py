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

import os
from datetime import datetime
from pathlib import Path
from typing import Annotated

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict


class State(TypedDict):
    messages: Annotated[list, add_messages]


@tool
def get_current_time() -> str:
    """返回当前时间，格式：YYYY-MM-DD HH:MM:SS。仅在用户问到时间时调用。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _load_api_key() -> str:
    """先从项目根 .env 读，再回退到环境变量；都拿不到就抛错，避免裸跑。"""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "OPENAI_API_KEY":
                return v.strip().strip('"').strip("'")
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "未找到 OPENAI_API_KEY：请在项目根目录的 .env 中设置，"
            "或导出环境变量 OPENAI_API_KEY。"
        )
    return key


def build_graph_with_tools():
    llm = ChatOpenAI(
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.minimaxi.com/v1"),
        model=os.getenv("OPENAI_MODEL", "MiniMax-M3"),
        api_key=_load_api_key(),
    ).bind_tools([get_current_time])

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
