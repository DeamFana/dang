"""
Plan-and-Execute 顶层状态定义。

所有节点（planner / dispatch / aggregator）以及子 Agent 都共享这套 state。
"""
from __future__ import annotations

from typing import Annotated, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

# 路由目标的字面量集合；新增子 Agent 时改这里 + planner prompt + agents 包
AgentName = Literal["researcher", "coder"]


class Step(TypedDict):
    """Planner 产出的一个原子步骤。agent 决定路由到哪个 worker，task 是给 worker 的指令。"""

    agent: AgentName
    task: str


class AgentState(TypedDict, total=False):
    """Plan-and-Execute 顶层状态。

    total=False：节点只需返回它修改过的字段，其余由 LangGraph 自动保留。
    这样的好处是节点函数可以只关心自己负责的那部分字段。
    """

    # 完整对话历史（含 planner 内部推理、worker 工具调用痕迹）
    messages: Annotated[list[BaseMessage], add_messages]

    # Planner 一次性产出的步骤列表（不含 FINISH）
    plan: list[Step]

    # 下一个要执行的步骤索引；dispatch 每完成一步 +1
    current_step: int

    # 各 worker 的最终输出文本，按索引对齐 plan
    step_results: list[str]


# 向后兼容：旧代码用 State 也能工作
State = AgentState