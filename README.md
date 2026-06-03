# eval-agent

基于 **Langfuse Datasets** 的 LLM Agent 评测最小可复现模板。

完整演示了**三条独立评分通道**并存的评测闭环：

```
   Dataset (固定题库)            Agent (被测对象)            评分通道 (3 路并存)
   ──────────────────            ──────────────              ─────────────────────
   CSV → Langfuse Dataset → 多步骤 Pipeline 跑              ① 规则评分     (5 个分)
                            (validate→recall→draft           ② LLM-as-judge (3 个分)
                             →review→refine)                 ③ 人工标注     (2 个分)
                                       ↓
                                Langfuse UI Run 对比表
```

## 仓库内容

| 文件 | 作用 |
|---|---|
| `agent.py` | **多步骤** LLM 管线 —— 校验任务 → 召回最佳实践 → 起草 → 自审 → 条件优化。每一步都是 trace 里的一个 span。同时写入 5 个规则 score。**实际使用时替换为你自己的 Agent**。 |
| `run_dataset.py` | 遍历 Langfuse Dataset，按确定性 `SESSION_ID` 派发 `agent.py`，把每条 trace 关联到 `DatasetRun`。 |
| `run_judge.py` | 离线 LLM-as-judge：对一次 dataset run 的所有 trace 调用裁判模型，写入 `judge_completeness` / `judge_accuracy` / `judge_structure` 三个 score（带 comment）。 |
| `annotate.py` | 人工标注：自动建 score config（`human_completeness` BOOLEAN、`human_niubi` 1~100），然后逐条 trace 让标注员打分 + 写评语。带 `--auto` 演示模式。 |
| `datasets/sop-design-regression.csv` | 样例 dataset：11 道软件设计题，附参考骨架。 |

## 为什么要这套模式

1. **可复现的 Agent 回归测试**。固定输入集（Dataset），只动一个变量（prompt / 模型 / 温度），在 Langfuse UI 直接横向对比多次 run。
2. **三层评测，逐级互补**（成本由低到高）：
   - 5 个**规则 score**（免费、确定）：`task_success`、`output_length`、`token_cost`、`latency_seconds`、`has_required_sections`
   - 3 个 **LLM-judge score**（每条几分钱、主观但批量）：`judge_completeness`、`judge_accuracy`、`judge_structure`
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

# 中断后续跑：跳过已标注过的 trace
python3 annotate.py --dataset sop-design-regression --dataset-run v1 --skip-scored

# 演示模式：随机生成分数（演示链路给同事看时用）
python3 annotate.py --dataset sop-design-regression --dataset-run v1 --auto
```

### `Source` 字段的小坑

通过 `client.create_score()` 推的 score，**`Source` 一律是 `API`**，不会变成 `ANNOTATION`，无论是谁触发的。要让 `Source` 真的显示 `ANNOTATION`，必须从 Langfuse UI 里点 **Annotate** 按钮，或者走 **Annotation Queue** 功能。

实际项目建议：
- `annotate.py` 用作 **批量种子标注**（比如资深工程师一次性审过 100 条作 ground truth）
- UI Annotate / Annotation Queue 用于 **持续运营评审**，需要保留"谁在什么时间打了什么分"审计轨迹的场景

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

## License

MIT（发布前自行选定）
