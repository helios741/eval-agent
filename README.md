# eval-agent

基于 **Langfuse Datasets** 的 LLM Agent 评测最小可复现模板。

完整演示了**四条独立评分通道 + 两个评分粒度**的评测闭环：

```
   Dataset (固定题库)            Agent (被测对象)            评分通道 (4 路并存)
   ──────────────────            ──────────────              ─────────────────────
   CSV → Langfuse Dataset → 多步骤 Pipeline 跑              ① 规则评分            (5 个分)
                            (validate→recall→draft           ② 手写 LLM-as-judge   (3 个分)
                             →review→refine)                 ③ DeepEval-as-judge   (4~5 个分, 带 reason)
                                                             ④ 人工标注            (2 个分)
                                       ↓
                                Langfuse UI Run 对比表

   多轮对话场景额外支持 Session 级评分:
   ──────────────────────────────────────
   chat_session.py  →  N 轮对话 = N 条 trace 共享同一 session_id
                       结束后对【整段会话】打 csat / goal_achieved 分
```

## 仓库内容

| 文件 | 作用 |
|---|---|
| `agent.py` | **多步骤** LLM 管线 —— 校验任务 → 召回最佳实践 → 起草 → 自审 → 条件优化。每一步都是 trace 里的一个 span。同时写入 5 个规则 score。**实际使用时替换为你自己的 Agent**。 |
| `run_dataset.py` | 遍历 Langfuse Dataset，按确定性 `SESSION_ID` 派发 `agent.py`，把每条 trace 关联到 `DatasetRun`。 |
| `run_judge.py` | 离线 LLM-as-judge：对一次 dataset run 的所有 trace 调用裁判模型，写入 `judge_completeness` / `judge_accuracy` / `judge_structure` 三个 score（带 comment）。 |
| `run_judge_deepeval.py` | **DeepEval 版** LLM-as-judge：用社区维护的 metric（GEval / AnswerRelevancy / JsonCorrectness）替换手写 prompt，写入 `deepeval_*` 系列 score。和 `run_judge.py` 共存，可在同一 trace 上**同时**得到两组分数互相校验。详见下文 "DeepEval 集成"。 |
| `annotate.py` | 人工标注：自动建 score config（`human_completeness` BOOLEAN、`human_niubi` 1~100），然后逐条 trace 让标注员打分 + 写评语。带 `--auto` 演示模式。 |
| `chat_session.py` | **多轮对话 + session 级评分**演示：一个 session 跨 N 条 trace，对话结束后给整段会话打分。支持 **3 种评分通道**：人工交互 / `--auto-score` 占位 / `--judge` 让 gpt-5.4 自动评（4 个 LLM session score）。 |
| `datasets/sop-design-regression.csv` | 样例 dataset：11 道软件设计题，附参考骨架。 |

## 为什么要这套模式

1. **可复现的 Agent 回归测试**。固定输入集（Dataset），只动一个变量（prompt / 模型 / 温度），在 Langfuse UI 直接横向对比多次 run。
2. **四层评测，逐级互补**（成本由低到高）：
   - 5 个**规则 score**（免费、确定）：`task_success`、`output_length`、`token_cost`、`latency_seconds`、`has_required_sections`
   - 3 个**手写 LLM-judge score**（每条几分钱、主观但批量）：`judge_completeness`、`judge_accuracy`、`judge_structure`
   - 4~5 个 **DeepEval LLM-judge score**（每条几分钱、社区 prompt、自带 reason）：`deepeval_completeness`、`deepeval_accuracy`、`deepeval_structure`、`deepeval_relevancy`、`deepeval_json_review`
   - 2+ 个 **人工标注 score**（最贵、最权威）：`human_completeness`、`human_niubi`、…
3. **确定性 `trace_id`**。`trace_id = sha256(SESSION_ID)[:16].hex()` —— `run_dataset.py` 在 Agent 还没跑完时就能知道 trace_id，**先行**把 trace 关联到 dataset run，不用解析 Agent 输出。
4. **裁判与生成模型隔离**。`JUDGE_*` 环境变量与 `AGENT_*` 完全独立，强制使用更强或不同的模型作裁判，避免"自己评自己"的偏差。
5. **丰富的 span 树**。Agent 管线产生 5 个 span（1 个确定性工具 + 3 个 LLM 步骤 + 1 个条件优化），UI 里能逐步追溯 Agent 推理过程。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 填入：
#   LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_BASE_URL
#   AGENT_MODEL  / AGENT_API_BASE  / AGENT_API_KEY        (被测模型)
#   JUDGE_MODEL  / JUDGE_API_BASE  / JUDGE_API_KEY        (裁判模型)
```

### 3. 上传 dataset 到 Langfuse

在 Langfuse UI 操作：
1. **Datasets → New dataset** → 命名 `sop-design-regression`
2. 进 dataset → **Upload CSV** → 选 `datasets/sop-design-regression.csv`
3. 字段映射：
   - `task` → **Input**
   - `expected_output` → **Expected output**
   - `difficulty`、`category` → **Metadata**

### 4. 验证 Agent 是否能跑通

```bash
SESSION_ID=smoke_test_001 python3 agent.py "为短链服务设计技术方案"
```

→ Langfuse 里应该出现一条名为 `agent-run-smoke_test_001` 的 trace，点开能看到 5 步骤 span 树（validate / recall / draft / self_review / refine?）。

### 5. 跑完整评测闭环

```bash
# Step A: 生成（视 dataset 大小 5~20 分钟）
python3 run_dataset.py --dataset sop-design-regression --run-name v1

# Step B: LLM-as-judge 离线打分（约 1 分钟）
python3 run_judge.py --dataset sop-design-regression --dataset-run v1

# Step B': DeepEval 版 judge（可选，可与 Step B 同时跑，写入 deepeval_* 前缀）
python3 run_judge_deepeval.py --dataset sop-design-regression --dataset-run v1

# Step C（可选）: 人工标注
# 第一次跑：自动在 Langfuse 项目里建 score config
python3 annotate.py --setup-only
# 然后选交互模式（推荐用于真实场景）……
python3 annotate.py --dataset sop-design-regression --dataset-run v1
# ……或者批量演示模式（生成随机合理分数，用来验证链路）
python3 annotate.py --dataset sop-design-regression --dataset-run v1 --auto
```

### 6. 在 UI 查看结果

打开 Langfuse → **Datasets → sop-design-regression → Runs → v1**。

会看到一张表：每行一条 dataset item，每列一个 score。点开任意一条 item 能看到 input / expected / actual / 完整 span 树 / 全部 score。

进 trace 详情后切到 **Scores** 标签，`Source` 列可筛选评分来源：
- `API` —— SDK 调用写入的（规则分、judge 分、`annotate.py` 写的）
- `EVAL` —— Langfuse 内置 Evaluator 自动打的
- `ANNOTATION` —— UI 上点 Annotate 按钮人工写的

## Agent 管线架构（agent.py）

```
agent-run-<session_id>                                            ← root span
│
├─ tool: validate_task                  (确定性, 不调 LLM)         ← span
│   └─ output: { has_qps_target, has_latency_target, warnings }
│
├─ skill: recall_best_practices         (LLM)                     ← generation
│   └─ output: 该领域 3 条最佳实践要点
│
├─ generation: draft                    (主生成 LLM 调用)          ← generation
│   └─ output: 设计文档 v1
│
├─ tool: self_review                    (LLM 自审)                ← span
│   └─ output: { needs_refine: bool, reasons: [...], focus: "..." }
│
└─ generation: refine                   (条件触发 LLM)             ← generation
    └─ output: 设计文档 v2（仅当 needs_refine=true 时调用）
```

**多步骤管线对追踪的价值** —— 单次 LLM 调用看不到推理过程；拆成 5 个 span 后能回答：
- Agent 是否正确识别了领域？→ 看 `recall_best_practices` 的 detected_domain
- 该 refine 时跳过了吗？→ 看 `self_review` 的 output JSON
- 哪一步消耗了最多 token？→ 对比 draft 与 refine 的 usage
- 自审说要改但 refine 没真改？→ 对比 draft / refine 两次输出

## 人工标注流程（annotate.py）

`annotate.py` 做两件事：

1. **幂等创建 score config**。调用 `score_configs.create()` 创建以下两个 config（已存在则跳过）：
   ```
   human_completeness   BOOLEAN          (是 / 否)
   human_niubi          NUMERIC 1~100    (综合牛逼度)
   ```
2. **遍历 dataset run 的每条 trace**，对每条二选一：
   - 提示标注员输入（`y/n`、`1~100`、评语）—— 交互模式
   - 自动生成合理的随机分数 —— `--auto` 演示模式

完成后通过 `client.create_score()` 把 score 推到 Langfuse，`comment` 字段一并写入。

```bash
# 只建 score config（每个项目一次性）
python3 annotate.py --setup-only

# 交互模式：每条 trace 提示输入
python3 annotate.py --dataset sop-design-regression --dataset-run v1
# 已存在
python3 annotate.py --dataset sop-design-regression --dataset-run validate_1140
# 中断后续跑：跳过已标注过的 trace
python3 annotate.py --dataset sop-design-regression --dataset-run v1 --skip-scored

# 演示模式：随机生成分数
python3 annotate.py --dataset sop-design-regression --dataset-run v1 --auto
```

### `Source` 字段的小坑

通过 `client.create_score()` 推的 score，**`Source` 一律是 `API`**，不会变成 `ANNOTATION`，无论是谁触发的。要让 `Source` 真的显示 `ANNOTATION`，必须从 Langfuse UI 里点 **Annotate** 按钮，或者走 **Annotation Queue** 功能。

实际项目建议：
- `annotate.py` 用作 **批量种子标注**（比如资深工程师一次性审过 100 条作 ground truth）
- UI Annotate / Annotation Queue 用于 **持续运营评审**，需要保留"谁在什么时间打了什么分"审计轨迹的场景

## DeepEval 集成（run_judge_deepeval.py）

`run_judge.py` 是手写 prompt 的 judge —— 它能跑、但 prompt 是自己拍脑袋写的、score 不带解释、维度固定 3 个。`run_judge_deepeval.py` 用 [DeepEval](https://github.com/confident-ai/deepeval) 提供的开源 metric 库做同样的事，**关键差异**：

| 维度 | `run_judge.py` | `run_judge_deepeval.py` |
|---|---|---|
| Judge prompt | 仓库里手写一份 | DeepEval 维护，跟随研究迭代 |
| 评分维度 | 固定 3 个 | 5 个，可通过 `--metrics` 子集化 |
| 是否带 reason | ❌ 只有数值 + 简短 comment | ✅ 每条 score 自带 `reason`，写入 Langfuse comment |
| 用了 expected_output | ❌ 不读，纯靠模型自己推 | ✅ 拉 dataset_item 的 expected_output 作参照 |
| Score 命名前缀 | `judge_*` | `deepeval_*`（互不冲突，可同 trace 共存） |

### 5 个 metric 一览

| Score 名 | 来源 metric | 评什么 |
|---|---|---|
| `deepeval_completeness` | `GEval(criteria="覆盖六章节")` | 覆盖度 |
| `deepeval_accuracy` | `GEval(criteria="技术合理性")` | 技术选型对错 |
| `deepeval_structure` | `GEval(criteria="Markdown 结构")` | 章节组织、可读性 |
| `deepeval_relevancy` | `AnswerRelevancyMetric` | **是否切题**（手写版没有的维度） |
| `deepeval_json_review` | `JsonCorrectnessMetric(SelfReviewSchema)` | self_review span 输出的 JSON 形状（仅当 `trace.metadata.review` 存在时打分，否则跳过） |

### 用法

```bash
# 装依赖（首次）
pip install -r requirements.txt   # 已加 deepeval>=2.0.0

# dry-run（强烈推荐第一次跑）—— 只评测不写回 Langfuse
python3 run_judge_deepeval.py --dataset sop-design-regression --dataset-run v1 --dry-run

# 实际跑（写入 deepeval_* 系列 score）
python3 run_judge_deepeval.py --dataset sop-design-regression --dataset-run v1

# 只跑某几个 metric
python3 run_judge_deepeval.py --dataset sop-design-regression --dataset-run v1 \
    --metrics relevancy,json_review

# 重打分（默认会跳过已经有 deepeval_* score 的 trace）
python3 run_judge_deepeval.py --dataset sop-design-regression --dataset-run v1 --force
```

### 横向对比手写 judge vs DeepEval

跑完后，UI 上同一条 trace 会同时有 `judge_*` 和 `deepeval_*` 两组分数。**这两组的 gap 本身就是观察 judge 能力的最好信号**：
- 两边都给高分 → 文档真的不错
- 手写 judge 给高分但 DeepEval 给低分 → 手写 prompt 太宽松，需要紧一紧
- DeepEval 给高分但手写 judge 给低分 → 手写 prompt 卡得太死，可能是过于死板的 keyword 检查
- DeepEval `relevancy` 低但其他都高 → 文档跑题了，但章节齐全（这种 case 手写 judge 抓不到）

### 关键技术点

1. **自定义 LLM 适配器** —— DeepEval 默认用官方 OpenAI SDK + `OPENAI_API_KEY`，本仓库实现了一个 `JudgeLLM(DeepEvalBaseLLM)` 子类直接复用 `JUDGE_API_BASE` / `JUDGE_API_KEY` / `JUDGE_MODEL` 环境变量，所以你之前给 `run_judge.py` 配的网关（Qwen / Azure / 自建）能直接用。
2. **不走 langfuse SDK** —— 由于 langfuse SDK 内部的 httpx 客户端在某些自托管实例上会持续返回 502（`requests` 同 URL 返回 200），脚本里所有 Langfuse 调用直接打 REST API，**绕开 SDK**。这点和 `run_judge.py` 不同，但对外 CLI 和 score 命名完全一致。
3. **trust_env=False** —— 脚本对 `JUDGE_API_*` 网关和 Langfuse 都禁用系统代理，避免 macOS 上 ClashX/VPN 拦截本地 / 内网请求。
4. **TaskCompletionMetric 暂未集成** —— 它需要 DeepEval 自己的 trace 对象（与 Langfuse trace 是两套），接进来需要在 `agent.py` 上插入 DeepEval 的 `@observe` 装饰器再插桩一遍。作为后续工作，单独 issue。

### 已知坑点

- **Reasoning model（gpt-5.x、o1 系列）不要做 judge** —— 它们不支持 `max_tokens` 参数，DeepEval 默认 prompt 模板会被网关 502/400。建议 `JUDGE_MODEL=gpt-4o`。
- 脚本默认对**所有 trace** 跑**所有 metric**——一条 trace 大约要 4~7 次 LLM 调用。dataset 较大时建议先 `--metrics relevancy` 单跑试。

## 多轮对话与 session 级评分（chat_session.py）

前面所有 score 都挂在【单条 trace】上 —— 适合"一问一答"式任务的评分。
但对**多轮对话**型 Agent，单轮分往往看不出整体效果（"第 2 轮答跑题，但整体方案合格"），这时需要 **session 级 score**。

### 三种评分通道（任意组合）

```bash
# ① 纯人工评分（默认）—— 跑完 3 轮对话, 交互式让你打分
python3 chat_session.py

# ② 纯 LLM 评分（推荐用于自动化评测） —— gpt-5.4 自动给 4 个 session 级 score
python3 chat_session.py --judge --no-human

# ③ 人机双评（推荐用于校准 LLM judge）—— 既要人工分也要 LLM 分, 直接看分歧
python3 chat_session.py --auto-score 3 --auto-comment "测试人机对比" --judge

# 切换另一组对话脚本
python3 chat_session.py --turns demo2 --judge --no-human
```

参数语义：
| 参数 | 行为 |
|---|---|
| 默认 (无参数) | 跑完后交互问你 csat / goal / comment, 写 2 个人工 score + 2 个规则 score |
| `--auto-score N` | 跳过交互, 直接用 N 当人工分（演示/测试时占位用） |
| `--judge` | 额外调 JUDGE_MODEL（gpt-5.4）评 4 个 LLM session 级 score |
| `--no-human` | 跳过人工评分通道（常配合 `--judge` 用） |

### Langfuse 里看到的结构（开启 `--judge` 后）

```
Session: chat_20260604_xxxxxx                        总耗时 X 分钟
─────────────────────────────────────────────────────
🏷️ Session 级 Scores (整段会话的评价, 不挂在任何 trace 上)

  ── 人工通道 (2 个) ──
  • session_csat = 3                  💬 第 2 轮答跑题，但整体方案合格
  • goal_achieved = True              💬 同上

  ── 规则通道 (2 个, 自动写入) ──
  • total_turns = 3
  • session_total_tokens = 5685

  ── LLM judge 通道 (4 个, --judge 触发) ──
  • judge_session_goal_achievement = 0.95   💬 方案完整，逐步回答容量、碰撞与降级问题
  • judge_session_coherence = 0.97          💬 同上
  • judge_session_helpfulness = 0.94        💬 同上
  • judge_session_csat = 5                  💬 同上 (LLM 觉得 5 星, 但人工只打了 3)

📋 Traces in this session (3 条独立 trace)
  ├─ turn-1   "我要做一个短链服务..."       1.2k tokens
  │   └─ trace 级 score: turn_latency_seconds, turn_token_cost
  ├─ turn-2   "短码碰撞怎么避免..."         2.1k tokens
  └─ turn-3   "Redis 挂了怎么降级..."       3.1k tokens
```

> 💡 **人机分歧本身就是有价值的信号** —— 上面这次 LLM 觉得 5 星，人工给了 3 分。要么 judge prompt 太宽松了，要么标注员太严，**这种 gap 就是后续校准的依据**。

UI 路径：**左侧 Sessions → 点 chat_xxx**（不是从 Tracing 入口进）。

### 关键技术点

#### 1. 每轮独立 `trace_id`，避免 span 合并

`agent.py` 用 `trace_id = sha256(SESSION_ID)[:16]` 派生 trace_id 是为了"runner 提前知道 trace_id"。
但**多轮对话不能再这么干** —— 同一个 session_id 会算出同一个 trace_id，所有轮次的 span 会被塞进同一条 trace。

`chat_session.py` 的派生公式改成：
```python
trace_id = sha256(f"{session_id}#turn{idx}")[:16].hex()
```
每轮独立，但都通过 `update_trace(session_id=...)` 归到同一 session 下。

#### 2. 历史对话向后传

每轮调 LLM 时把前面所有 `(user, assistant)` 拼到 messages 里 —— Agent 才"记得上下文"。

#### 3. Session 级 score 用 `session_id` 而非 `trace_id`

```python
lf.create_score(
    session_id=session_id,        # ← 注意是 session_id 不是 trace_id
    name="session_csat",
    value=3,
    data_type="NUMERIC",
    comment="整体一般",
)
```

UI 里这条 score 不会出现在任何 trace 详情页，**只在 Session 视图顶部显示**。

### LLM-as-judge 怎么评 session 的（`--judge`）

裁判模型用的环境变量与 `run_judge.py` 一致：`JUDGE_MODEL` / `JUDGE_API_BASE` / `JUDGE_API_KEY`（默认 gpt-4，本仓库配的 gpt-5.4）。

**关键**：把整段对话拼成 transcript 一次性喂给裁判，不是逐轮评。Prompt 大致：

```
[system] 你是资深对话评测员。下面是一段用户与 AI 助手的多轮对话，
         请综合整段对话给出评分（不要只看单轮）。
         评分维度：goal_achievement / coherence / helpfulness / csat_5star
[user]   --- 第 1 轮 ---
         用户: 我要做一个短链服务...
         助手: 1. 总体架构...
         --- 第 2 轮 ---
         用户: 短码碰撞怎么避免...
         助手: 1. 6 位 Base62 容量...
         --- 第 3 轮 ---
         ...

[output] {"goal_achievement": 0.95, "coherence": 0.97, "helpfulness": 0.94,
          "csat_5star": 5, "comment": "方案完整..."}
```

**为什么必须整段一起评，不能逐轮单评**：
- 单轮 LLM judge 只能判断"这一轮回答得好不好"
- 但 **session 级关心的是"3 轮加起来用户问题有没有解决"** —— 第 1 轮泛泛而谈、第 2 轮聚焦细节、第 3 轮兜底降级，**单看任意一轮可能都不完美但整体很好**。
- `coherence`（上下文一致性）这种维度根本不可能单轮评 —— 必须横跨多轮才能判断"Agent 是否记得前面提到过的约束"。

### Trace 级 vs Session 级 score 怎么选

| 想评的东西 | 用什么 |
|---|---|
| 单轮答得对不对 | trace_id 评分（`judge_*`、`turn_*`） |
| **整段对话用户满不满意** | **session_id 评分（`session_csat`、`goal_achieved`）** |
| 用户最终目标是否达成（用一轮看不出来） | session_id |
| 累计成本 / 总轮数 / 是否转人工 | session_id |

## 横向对比 v1 vs v2

```bash
# 调完 prompt / 模型 / 参数后：
python3 run_dataset.py --dataset sop-design-regression --run-name v2
python3 run_judge.py    --dataset sop-design-regression --dataset-run v2
```

在 UI 的 Runs 标签里 v1 / v2 并列显示 —— 按 `judge_accuracy` 升序排序，最先看到退化的 case。如果你也做了人工标注，可以把 `judge_*` 和 `human_*` 列对比着看，**判断 LLM judge 是否还跟得上人工评判**（这是一个需要每隔几个月复测的关键完整性检查）。

## `trace_id` 派生原理

`run_dataset.py` 和 `agent.py` 共用同一公式：

```python
trace_id = sha256(session_id.encode()).digest()[:16].hex()
```

（与 `Langfuse.create_trace_id(seed=session_id)` 行为一致。）

因为 runner 在 Agent 还没启动时就能预先算出 trace_id，所以可以**先调** `dataset_run_items.create(...)` 把 trace 关联到 dataset run —— 即使 Agent 进程中途崩溃，关联也已经写入。

**副作用**：用同一 `SESSION_ID` 重跑会把新的 span 累加到同一个 trace 上（而不是创建新 trace）。重试场景很方便，偶尔会让人意外。

## 替换为你自己的 Agent

只要遵守三条契约：

1. **读取 `SESSION_ID` 环境变量**，用它当 trace_id 的 seed（调 `Langfuse.create_trace_id(seed=session_id)` 或自己算 `sha256(session_id)[:16].hex()`）
2. **写入 `trace.input` 和 `trace.output`**（用 `root.update_trace(input=..., output=...)`），后续 judge 才能读到
3. **（可选）写入规则 score**：`Langfuse.create_score(trace_id=..., name=..., value=...)`

其他全都自由 —— 框架（CrewAI / LangChain / 原生 OpenAI）、工具、沙盒、多 Agent 编排都你自己定。任意位置可用 `start_as_current_span` 和 `start_as_current_generation` 加 span 来增强可观测性。

## 已知坑点

- `Langfuse.get_dataset()` 在 SDK 3.15.0 上有 bug，本仓库改用 `lf.api.dataset_items.list()`
- `Langfuse.create_dataset_run_item()` 在 3.15.0 不存在，改用 `lf.api.dataset_run_items.create(request=CreateDatasetRunItemRequest(...))`
- 某些 OpenAI 兼容网关在 `response_format: json_object` 下会把 JSON 输出两次（粘连），`run_judge.py` 用 `JSONDecoder.raw_decode()` 容错
- `has_required_sections` 这个规则故意写得很严格（基于正则），会经常和 `judge_completeness` 不一致。这个 gap 本身就是有用信号：如果规则=0 但 judge=0.9，说明 Agent 用的是同义章节名（"业务背景"而非"背景"），需要放宽正则或修 prompt
- SDK 推送的 score `Source` 一律是 `API`，不是 `ANNOTATION`。需要真 `ANNOTATION` 来源时见上文人工标注章节
- Langfuse Python SDK 在某些自托管实例上会出现 SDK 调用必 502 但同 URL 用 `requests` 直打 200 的现象（推测是 httpx 客户端与 nodejs 服务的兼容问题）。`run_judge_deepeval.py` 因此直接走 REST API 绕过 SDK
- macOS 系统代理（ClashX / 抓包工具）会被 Python `requests` / `httpx` 默认读取 → 本地 Langfuse / 内网网关被错误转发出去导致超时。`run_judge_deepeval.py` 主动 `trust_env=False` 屏蔽这个

