# LangGraph 简单对话助手

最小可运行的 LangGraph 对话 Agent，包含**流式输出**和**跨轮记忆**。

## 1. 安装

```bash
pip install -r requirements.txt
```

## 2. 配置 API Key

任选其一：

```bash
# OpenAI
$env:OPENAI_API_KEY = "sk-..."

# 或 DeepSeek（OpenAI 兼容）
$env:OPENAI_API_KEY = "sk-..."
$env:OPENAI_BASE_URL = "https://api.deepseek.com/v1"
$env:OPENAI_MODEL = "deepseek-chat"

# 或本地 vLLM
# $env:OPENAI_BASE_URL = "http://localhost:8000/v1"
# $env:OPENAI_MODEL = "Qwen2.5-7B-Instruct"
# $env:OPENAI_API_KEY = "EMPTY"
```

## 3. 运行

```bash
# 基础对话
python agent.py

# 带工具调用（示范 get_current_time）
python example_with_tools.py
```

## 4. 代码结构（agent.py）

```
StateGraph
├── START
├── chatbot  -> 调 LLM
└── END
```

- `State` 只包含 `messages: Annotated[list, add_messages]`
- `add_messages` 让我们只需要返回新消息，旧消息由 LangGraph 自动保留
- `InMemorySaver` 负责按 `thread_id` 保存历史；想持久化换成 `SqliteSaver` / `PostgresSaver`

## 5. 多 Agent 模式（Plan-and-Execute）

把"拆任务"和"执行任务"拆给不同角色——`multi_agent.py` 是 Plan-and-Execute 实现。

```
        ┌────────────┐
        │  planner   │  ← 一次 LLM 调用，输出 JSON 步骤列表
        └─────┬──────┘
              ▼
        ┌────────────┐    current_step < len(plan)
        │  dispatch  │ ──────────────────────────┐
        └─────┬──────┘                           │
              │  step.agent ∈ {researcher, coder} │
              ▼                                   │
      ┌───────┴────────┐                          │
      ▼                ▼                          ▼
 ┌──────────┐    ┌──────────┐              (回到 dispatch)
 │researcher│    │  coder   │
 │ get_time │    │calculator│
 │get_words │    │ reverse  │
 │web_stub  │    └─────┬────┘
 └────┬─────┘          │
      └────────┬───────┘
               ▼
        ┌────────────┐
        │ aggregator │  ← 把 step_results 整理成最终回答
        └─────┬──────┘
              ▼
             END
```

### 运行

```bash
python multi_agent.py
```

CLI 会按节点打印日志，例如：

```
你: 现在几点？然后计算 (3+4)*5
助手:
[node:planner] 计划:
  1. [researcher] 查现在时间
  2. [coder] 计算 (3+4)*5

[node:dispatch] 1. [researcher] 查现在时间
[node:researcher] 现在是 2026-08-09 14:23:51
[node:dispatch] 2. [coder] 计算 (3+4)*5
[node:coder] 35
[node:aggregator] 现在是 14:23:51，(3+4)*5 等于 35。
```

### 文件职责

| 文件 | 作用 |
|---|---|
| `env.py` | 统一 `.env` 解析，所有文件共用 `load_api_key()` |
| `llm.py` | `build_llm(model=, temperature=, ...)`，每个 Agent 可换模型 |
| `state.py` | 顶层 `AgentState`：messages / plan / current_step / step_results |
| `tools.py` | 5 个 `@tool` 注册表：`get_time` / `get_word_count` / `web_search_stub` / `calculator` / `reverse_string` |
| `agents/researcher.py` | 研究员子图（事实/检索/字数/时间） |
| `agents/coder.py` | 程序员子图（计算/字符串） |
| `multi_agent.py` | 顶层图 + CLI + `chat()` / `stream_chat()` |
| `agent.py`、`example_with_tools.py` | 也已迁移到 `from env / llm / state import ...`，与 multi-agent 共享同一套模块 |

### 可观测

`stream_chat` 用 `stream_mode="updates"`：每个节点跑完 yield 一行 `[node:<名字>] <消息预览>`。这样比 token 级的 `messages` 模式更适合多 Agent 演示——你能看到「planner 拆完任务、dispatch 把它交给 coder、coder 调了 calculator」。

### Python API

```python
from multi_agent import chat, stream_chat

print(chat("计算 2**10").content)

for chunk in stream_chat("反转 hello world"):
    print(chunk, end="", flush=True)
```

### 进阶（路线第 7 项已完成）

- v2：把 `dispatch` 自环换成 `Send`，实现步骤级并行 fan-out
- 加 `memory` 节点做长期记忆 / 跨 thread 持久化
- 子 Agent 改用 `langgraph.prebuilt.create_react_agent` 减少 boilerplate

## 6. 进阶路线

- [ ] 1. Planning（Multi-step reasoning）
    - 引入 planner 节点拆解任务（Plan-and-Execute / ReAct），状态里加 `steps` 字段逐步执行
- [ ] 2. Prompt Engineering
    - 用 SystemMessage / `ChatPromptTemplate` 统一管理系统提示词与 few-shot 示例
- [x] 3. Tool use（已完成）
    - 参见 `example_with_tools.py` 的写法
- [ ] 4. Memory Management
    - 短期用 messages 历史，长期接 `BaseStore`（InMemoryStore / Postgres），注意裁剪上下文长度
- [ ] 5. RAG
    - 文档切块 + embedding 入向量库，用 `create_retriever_tool` 包成工具供 Agent 检索
- [ ] 6. AI-System Design
    - 整体工程化：评估集、护栏(guardrails)、限流、错误重试、降级与可观测的统筹设计
- [x] 7. Multi-Agent（已完成）
    - Plan-and-Execute：planner 拆任务 → dispatch 路由 → workers（researcher/coder）执行 → aggregator 汇总。参见 `multi_agent.py`
- [ ] 8. MCP
    - 用 MCP（Model Context Protocol）统一对接外部工具 / 数据源
- [ ] 9. 多模型兼容
    - `build_llm()` 里换 `ChatOpenAI` 参数，或换成 `ChatAnthropic` / `ChatDeepSeek`
- [ ] 10. 持久化记忆
    - `InMemorySaver` 换成 `SqliteSaver.from_conn_string("checkpoints.db")`
- [ ] 11. LangSmith
    - 接 LangSmith 做可观测：`$env:LANGCHAIN_TRACING_V2 = "true"`
- [ ] 12. CI/CD
    - GitHub Actions：lint（ruff）+ 单测（pytest）+ 类型检查（mypy）+ Docker 构建，按 PR 触发；密钥走 `secrets.OPENAI_API_KEY`