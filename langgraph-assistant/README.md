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

## 5. 进阶路线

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
- [ ] 7. Multi-Agent
    - 改用 `langgraph.prebuilt.create_react_agent`，或自己接多个 node + supervisor 路由
- [ ] 8. MCP
    - 用 MCP（Model Context Protocol）统一对接外部工具 / 数据源
- [ ] 9. 多模型兼容
    - `build_llm()` 里换 `ChatOpenAI` 参数，或换成 `ChatAnthropic` / `ChatDeepSeek`
- [ ] 10. 持久化记忆
    - `InMemorySaver` 换成 `SqliteSaver.from_conn_string("checkpoints.db")`
- [ ] 11. LangSmith
    - 接 LangSmith 做可观测：`$env:LANGCHAIN_TRACING_V2 = "true"`
- [ ] 12. CI/CD
    - GitHub Actions：lint（ruff）+ 单测（pytest）+ 类型检查（mypy）+ Docker 构建，按 PR 触发；密钥走 secrets.OPENAI_API_KEY
- [ ] 13. 错误自处理