# Vibe coding笔试题目提交

[架构设计题 · 模块四第 1 题：异步工具执行与完成通知](./架构设计题_模块4/README.md)

## 最小可用 Agent

用 Python 标准库实现模型决策、工具调度和会话管理。运行环境为 Python 3.10+，本次验证使用 Python 3.14.7。无需安装第三方包。

## 运行与验收

在项目根目录执行以下命令。默认离线运行，无需密钥。

```powershell
python sessions.py --user A --window 1 --trace
```

在首次启动的空数据库中逐行输入以下内容。

```text
查一下广州明天天气，如果下雨提醒我带伞
/switch 2
帮我记录写周报
查看待办
/switch 1
查看待办
我叫小明
我叫什么？
7 × 6
再加 10
/quit
```

窗口 2 只显示写周报，窗口 1 只显示明天带伞。追问应得到小明和 52。重复运行会保留原有数据。可在两个终端用不同的 --window 同时启动，使用同一个数据库路径。临时演示可指定 `--db :memory:`，关闭后丢弃数据。

```powershell
python -B -m unittest discover -v
python agent.py --demo "7 × 6" "查看待办"
```

第二条命令用于单独观察基础循环，进程内共享待办。跨问题对话请使用 sessions.py。

## 接入真实模型

通过操作系统或密钥管理器为进程注入 OPENAI_API_KEY，可选 OPENAI_MODEL。程序不自动加载 .env。不要把密钥写进代码、命令历史、截图或提交文件。

```powershell
python sessions.py --live --user A --window live --trace
```

真实模式将当前问题、选中的历史和工具反馈发往 OpenAI，可能产生费用。离线 demo_model 只识别示例句式，适合确定性回归测试。real_model 将工具定义放在系统提示中，由模型选择工具和参数。两种模式共用运行循环。测试用模拟 HTTP 响应验证协议，未实测在线模型。

## 系统设计

- sessions.py 的 Sessions.ask 加载窗口快照，恢复 TodoStore，构建注册表，调用 run_agent，保存新快照。SQLite 联合主键为 (user_id, window_id)。版本检查防止同一窗口并发覆盖，冲突时提示重试。
- agent.py 的 Tool 将 name、description、parameters 提供给模型，execute 只在本地执行。calculator 支持四则运算，search 使用本地样例，todo 按 action 分派 add、list、delete。添加待办不触发定时通知。
- 每轮模型返回一个 JSON 对象。parse_decision 提取 tool_call 或 final，可带一条公开的决策说明 reason。工具调用示例如下。

```json
{"type":"tool_call","name":"search","arguments":{"query":"广州明天天气"},"reason":"核对是否满足带伞条件"}
```

- run_agent 按名称查找工具，执行参数检查和业务逻辑，把请求及结果依次追加到本轮消息，再调用模型。真实接口适配器将本地 tool 消息转换为带“工具结果”前缀的文本反馈。final 返回 answer。默认每次提问最多调用模型 5 次，最后一次仅接受最终回答。
- 未知工具、常见参数错误和除零通过 ok=false 反馈。参数约束由函数签名和业务检查执行，未引入完整 Schema 校验器。无效决策或步数用尽会返回错误文本，先前成功的操作仍会保存。模型请求抛出异常时不提交本轮快照。
- --trace 输出步骤、工具名、参数、结果及可选的 reason。日志可能含私人信息，请避免公开原始日志。

## Memory 召回和压缩

每次提问前按用户和窗口读取 SQLite 快照。模型输入顺序为系统提示与工具定义、最近完整问答、当前用户输入、本轮追加的工具请求与结果。旧工具记录和决策说明不进入长期聊天历史，避免重复执行旧指令。涉及当前待办时通过 todo.list 获取最新数据。

compact 从最新问答向前保留连续的完整问答对，默认历史正文共 4000 字符，读写时均裁剪。较早信息会遗忘，单对超出预算时也会丢弃。这是字符预算，不限制当前问题和单次工具输出。待办与递增编号单独保存，不受历史裁剪影响。

数据库默认位于当前目录的 sessions.sqlite3，内容明文保存在本地。用户标识仅用于数据分区，未实现身份认证。请勿提交数据库、自定义数据库文件或环境配置。

## 测试与开发记录

test_agent.py 覆盖工具、连续调用、异常参数、步数上限和模拟模型接口。test_sessions.py 覆盖窗口与用户隔离、重启恢复、两类追问、历史裁剪、并发冲突和异常。开发过程见 [AI Prompt 与问题解决记录](AI_PROMPTS.md)。
