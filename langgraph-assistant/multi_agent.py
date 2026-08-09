"""
Plan-and-Execute 多 Agent 顶层图。

数据流：
    user_query ─► planner ─► dispatch ─► (researcher | coder) ─► dispatch ─► ... ─► aggregator ─► END
                                  ▲                       │
                                  └─────── 还有步骤 ──────┘

可观测：每个节点跑完打印一行日志，告诉用户现在轮到谁、产出了什么。

运行：
    python multi_agent.py
"""
from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agents import build_coder, build_researcher
from llm import build_llm
from state import AgentState, Step


# ============================================================
# Planner：把用户问题拆成 JSON 步骤列表
# ============================================================

PLANNER_SYSTEM = (
    "你是一个任务规划器。把用户问题拆成 1-4 个原子步骤。\n"
    "严格用 JSON 输出，结构：{\"steps\": [{\"agent\": \"researcher\"|\"coder\", \"task\": \"...\"}]}\n"
    "- 事实 / 检索 / 字数 / 时间 → researcher\n"
    "- 计算 / 字符串处理 → coder\n"
    "不要解释、不要 Markdown，只要 JSON。"
)


def _extract_json(raw: str) -> dict:
    """从 LLM 输出里抽 JSON。优先剥 ```json``` 围栏，失败则用正则兜底。"""
    text = raw.strip()
    if text.startswith("```"):
        # 形如 ```json ... ``` 或 ``` ... ```
        parts = text.split("```", 2)
        if len(parts) >= 2:
            text = parts[1].lstrip("json").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def planner_node(state: AgentState) -> dict:
    """读最新的用户问题，让 LLM 产出 plan。

    只看最近一条 HumanMessage，避免历史 user 输入干扰当前规划。
    """
    user_msg = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    user_text = user_msg.content if user_msg else ""

    llm = build_llm(temperature=0.0)
    raw = llm.invoke(
        [
            SystemMessage(content=PLANNER_SYSTEM),
            HumanMessage(content=user_text or "（无内容）"),
        ]
    ).content

    parsed = _extract_json(raw)
    plan: list[Step] = parsed["steps"]

    # 把 plan 也作为一条 AI 消息记进 messages，CLI 流式时能直接看到计划
    summary = "计划:\n" + "\n".join(
        f"  {i + 1}. [{s['agent']}] {s['task']}" for i, s in enumerate(plan)
    )

    return {
        "plan": plan,
        "current_step": 0,
        "step_results": [],
        "messages": [AIMessage(content=summary, name="planner")],
    }


# ============================================================
# Dispatch + Workers：按 plan 顺序分发任务给对应 worker
# ============================================================

# 子图只编译一次，复用避免每次 invoke 都重建
_researcher = build_researcher()
_coder = build_coder()
_WORKERS = {"researcher": _researcher, "coder": _coder}


def _dispatch_node(state: AgentState) -> dict:
    """读 steps[current_step]，把任务包装成 HumanMessage 让对应 worker 跑。

    喂给 worker 的输入只包含「当前任务 + 前面 worker 的产出」作为上下文，
    而不是整个 plan —— 这样 worker 只需关心自己这一步要做什么。
    """
    idx = state["current_step"]
    step = state["plan"][idx]
    worker_name = step["agent"]
    task_text = step["task"]

    prior = state.get("step_results", [])
    context = ""
    if prior:
        context = "前面步骤的结果：\n" + "\n".join(f"- {r}" for r in prior) + "\n\n你的任务：\n"
    input_msg = HumanMessage(content=context + task_text)

    worker_graph = _WORKERS[worker_name]
    result = worker_graph.invoke({"messages": [input_msg]})
    final = result["messages"][-1]
    final_text = final.content if isinstance(final.content, str) else str(final.content)

    # 把结果落进 step_results，按索引对齐 plan
    new_results = list(state.get("step_results", []))
    while len(new_results) <= idx:
        new_results.append("")
    new_results[idx] = final_text

    return {
        "current_step": idx + 1,
        "step_results": new_results,
        "messages": [AIMessage(content=final_text, name=worker_name)],
    }


def _route_after_dispatch(state: AgentState) -> str:
    """current_step 走完所有步骤就进 aggregator，否则回到 dispatch 继续。

    注意：这里返回的是节点名字符串，与下面的 add_conditional_edges 的 path_map 对应。
    """
    return "aggregator" if state["current_step"] >= len(state["plan"]) else "dispatch"


# ============================================================
# Aggregator：把所有 step_results 串成一段中文总结
# ============================================================


def aggregator_node(state: AgentState) -> dict:
    """把所有 worker 产出整理成一段连贯的中文回答。

    prompt 里强调「严格基于 bullet 内容」，避免 LLM 自由发挥编造事实。
    """
    bullets = "\n".join(
        f"- [{state['plan'][i]['agent']}] {state['plan'][i]['task']} → {r}"
        for i, r in enumerate(state["step_results"])
    )

    llm = build_llm(temperature=0.3)
    final = llm.invoke(
        [
            SystemMessage(
                content=(
                    "你是总结员。把下面各 Agent 的产出整理成一段连贯的中文回答给用户。\n"
                    "**严格基于下面 bullet 里的内容**，不要补充你不知道的信息，"
                    "不要复述步骤编号。"
                )
            ),
            HumanMessage(content=bullets or "（没有步骤结果）"),
        ]
    )

    return {
        "messages": [final],
        # 复位 plan / current_step / step_results，让下一轮用户输入干净起步
        "current_step": 0,
        "step_results": [],
        "plan": [],
    }


# ============================================================
# 顶层图
# ============================================================


def build_graph():
    """构建并编译 Plan-and-Execute 顶层图。

    节点：planner / dispatch / aggregator
    边：
        START          → planner
        planner        → dispatch           （planner 一定只跑一次）
        dispatch       → dispatch | aggregator  （条件路由：还有步骤 vs 全部完成）
        aggregator     → END
    """
    builder = StateGraph(AgentState)
    builder.add_node("planner", planner_node)
    builder.add_node("dispatch", _dispatch_node)
    builder.add_node("aggregator", aggregator_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "dispatch")
    builder.add_conditional_edges(
        "dispatch",
        _route_after_dispatch,
        {
            "dispatch": "dispatch",  # 自环：还有步骤就再跑一次
            "aggregator": "aggregator",  # 全部完成就汇总
        },
    )
    builder.add_edge("aggregator", END)

    return builder.compile(checkpointer=InMemorySaver())


graph = build_graph()


# ============================================================
# Python API：与 agent.py 风格对齐
# ============================================================


def chat(user_input: str, thread_id: str = "default") -> AIMessage:
    """非流式调用：返回最终 AI 消息。"""
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"messages": [HumanMessage(content=user_input)]}, config=config
    )
    return result["messages"][-1]


def stream_chat(user_input: str, thread_id: str = "default"):
    """流式调用：先 yield 节点日志，最后 yield 最终回答全文。

    用 stream_mode="updates" 而不是 "messages"：
    "messages" 模式只看到 token 流，看不到当前是哪个节点在跑；
    "updates" 模式每个节点跑完返回一次 delta，正好适合做「可观测」。
    token 粒度的实时输出本场景不强求，节点级反馈反而更重要。
    """
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [HumanMessage(content=user_input)]}

    for event in graph.stream(inputs, config=config, stream_mode="updates"):
        for node_name, delta in event.items():
            msgs = delta.get("messages", []) if isinstance(delta, dict) else []
            if not msgs:
                continue
            content = getattr(msgs[-1], "content", "") or ""
            preview = content[:80].replace("\n", " ")
            yield f"\n[node:{node_name}] {preview}"

    # 取最终状态，把最后一条 AI 消息作为回答 yield 出去
    final_state = graph.get_state(config)
    last_msg = final_state.values["messages"][-1]
    yield "\n\n" + (last_msg.content if isinstance(last_msg.content, str) else str(last_msg.content))


# ============================================================
# CLI 入口
# ============================================================


def main() -> None:
    """命令行交互：读一行 → 流式输出（带节点日志）→ 退出。"""
    print("🤖 Plan-and-Execute 多 Agent 助手（输入 quit / exit / q 退出）")
    print("提示: 试试 '现在几点？'、'计算 (3+4)*5'、'反转 hello'、'这段话有多少字：今天天气真不错'")
    print()

    thread_id = "multi-cli"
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
        for chunk in stream_chat(user_input, thread_id=thread_id):
            print(chunk, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    main()