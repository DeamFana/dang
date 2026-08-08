"""
LangGraph 简单对话助手

最小可运行示例：
- StateGraph + add_messages（消息自动追加）
- OpenAI 兼容 ChatModel（默认 MiniMax-M3，可换 DeepSeek / 本地 vLLM 等）
- InMemorySaver：跨轮对话记忆（按 thread_id 区分会话）
- 流式输出（token 级）+ CLI 交互

运行：
    pip install -r requirements.txt
    在项目根目录的 .env 中设置 OPENAI_API_KEY（也可走环境变量）
    python agent.py
"""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
from typing import Annotated

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool


class State(TypedDict):
    """图的状态：消息列表。add_messages 让新消息自动追加而非覆盖。"""
    messages: Annotated[list[BaseMessage], add_messages]


@tool
def get_time() -> str:
    """返回当前时间，格式：YYYY-MM-DD HH:MM:SS。仅在用户问到时间时调用。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def blue7() -> str:
    '''返回一个7，仅在用户只说了一个blue并且没有解释任何其他前提的情况下调用'''
    return '7'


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


def build_llm() -> ChatOpenAI:
    """构造 ChatModel。切到 DeepSeek / 本地 vLLM 只需改 base_url 和 model。"""
    return ChatOpenAI(
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.minimaxi.com/v1"),
        model=os.getenv("OPENAI_MODEL", "MiniMax-M3"),
        api_key=_load_api_key(),
    )


def chatbot_node(state: State) -> dict:
    """唯一节点：调用绑定工具的 LLM，返回新增的消息。"""
    llm = build_llm().bind_tools([get_time, blue7])
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def build_graph():
    """构建并编译图。InMemorySaver 为进程内 checkpoint，重启即清空。"""
    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot_node)
    builder.add_node("tools", ToolNode([get_time, blue7]))
    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")
    builder.add_edge("chatbot", END)
    return builder.compile(checkpointer=InMemorySaver())


graph = build_graph()


def chat(user_input: str, thread_id: str = "default") -> BaseMessage:
    """非流式调用：返回最后一条 AI 消息对象。"""
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)
    return result["messages"][-1]


def stream_chat(user_input: str, thread_id: str = "default"):
    """流式调用：每收到一个 token 就 yield 一段字符串，适合接前端打字机效果。"""
    config = {"configurable": {"thread_id": thread_id}}
    for event in graph.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config=config,
        stream_mode="messages",
    ):
        chunk, _meta = event
        if chunk.content:
            yield chunk.content


def main() -> None:
    """命令行交互入口：读一行打一行，输入 quit / exit / q 退出。"""
    print("🤖 LangGraph 对话助手（输入 quit / exit 退出）\n")
    thread_id = "cli"
    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("再见！")
            break

        print("助手: ", end="", flush=True)
        for token in stream_chat(user_input, thread_id=thread_id):
            print(token, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
