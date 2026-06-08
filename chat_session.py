"""多轮对话演示：一个 session 包含多条 trace + session 级人工打分。

演示要点：
  - 一个 session_id 跨越 N 条 trace（每轮一条）
  - 每轮 trace_id 由 (session_id + turn_idx) 派生，避免 span 合并
  - 每轮把历史对话往后传，让 Agent 真的"记得上下文"
  - 对话结束后，让用户对【整段会话】打分（1~5 星 + 评语）
    —— 这是 session 级别的 score，与单轮 trace 级 score 互不影响

用法:
    python3 chat_session.py                          # 跑预设的 3 轮对话, 末尾交互打分
    python3 chat_session.py --auto-score 3 --auto-comment "整体一般"  # 一条龙不交互
    python3 chat_session.py --turns demo2            # 跑另一组预设对话

Langfuse 里看到的结构:
    Sessions → chat_<id>
        ├─ Trace: turn-1   (input=用户问1, output=Agent答1)
        ├─ Trace: turn-2   (input=用户问2, output=Agent答2)
        └─ Trace: turn-3   (input=用户问3, output=Agent答3)
        + session 级 score: session_csat / goal_achieved / total_turns / session_total_tokens
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from dotenv import load_dotenv
    load_dotenv(_HERE / ".env", override=True)
except ImportError:
    pass

from langfuse import Langfuse
from openai import OpenAI


SYSTEM_PROMPT = (
    "你是资深技术架构师，正在和工程师讨论系统设计。"
    "回答简洁专业，每次回答 200~400 字，分点列出关键内容。"
)

# 预设对话脚本，方便复现
CONVERSATION_SCRIPTS = {
    "demo1": [
        "我要做一个短链服务，支持 1w QPS，先给我一个总体方案",
        "短码碰撞怎么避免？6 位 Base62 够吗？",
        "Redis 挂了怎么降级？整体兜底策略是什么？",
    ],
    "demo2": [
        "想做一个 RAG 客服 bot，先聊聊整体架构",
        "向量库选 Milvus 还是 PGVector？",
        "怎么评估 RAG 召回质量？",
    ],
}


def derive_turn_trace_id(session_id: str, turn_idx: int) -> str:
    """每轮独立的 trace_id：在 session_id 后面拼 turn 号再哈希，
    避免不同轮次共用同一个 trace_id 导致 span 全部合并。"""
    seed = f"{session_id}#turn{turn_idx}"
    return hashlib.sha256(seed.encode()).digest()[:16].hex()


def build_llm_client():
    api_key = os.environ.get("AGENT_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("AGENT_API_BASE") or os.environ.get("OPENAI_API_BASE")
    model = os.environ.get("AGENT_MODEL", "qwen-plus")
    if not api_key:
        raise RuntimeError("环境变量缺失：AGENT_API_KEY 或 OPENAI_API_KEY 未设置")
    return OpenAI(api_key=api_key, base_url=base_url), model


def run_one_turn(
    lf: Langfuse,
    client: OpenAI,
    model: str,
    session_id: str,
    turn_idx: int,
    user_msg: str,
    history: list[dict],
) -> tuple[str, dict]:
    """跑一轮对话：作为一条独立 trace，但通过 session_id 归到同一 session 下。"""
    trace_id = derive_turn_trace_id(session_id, turn_idx)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history,
                {"role": "user", "content": user_msg}]

    with lf.start_as_current_span(
        name=f"turn-{turn_idx}",
        trace_context={"trace_id": trace_id},
        input={"user": user_msg, "history_turns": len(history) // 2},
    ) as root:
        # 把这条 trace 绑到 session 上
        root.update_trace(
            session_id=session_id,
            user_id=os.environ.get("USER", "anon"),
            metadata={"turn": turn_idx},
            input={"user": user_msg},
        )

        start = time.monotonic()
        with lf.start_as_current_generation(
            name="llm-reply",
            model=model,
            input=messages,
        ) as gen:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.6,
            )
            assistant = resp.choices[0].message.content or ""
            usage = {
                "input": resp.usage.prompt_tokens,
                "output": resp.usage.completion_tokens,
                "total": resp.usage.total_tokens,
            }
            gen.update(output=assistant, usage_details=usage)
        latency = time.monotonic() - start

        root.update(output=assistant)
        root.update_trace(output=assistant)

        # 单轮 trace 级 score（每轮各一份）
        lf.create_score(trace_id=trace_id, name="turn_latency_seconds",
                        value=float(latency), data_type="NUMERIC")
        lf.create_score(trace_id=trace_id, name="turn_token_cost",
                        value=float(usage["total"]), data_type="NUMERIC")

    return assistant, usage


def push_session_scores(lf: Langfuse, session_id: str,
                        csat: int, goal_achieved: bool,
                        total_turns: int, total_tokens: int,
                        comment: str | None) -> None:
    """写 4 个 session 级 score（不挂在任何 trace 上）。"""
    lf.create_score(
        session_id=session_id,
        name="session_csat",
        value=float(csat),
        data_type="NUMERIC",                 # 1~5 星
        comment=comment or None,
    )
    lf.create_score(
        session_id=session_id,
        name="goal_achieved",
        value=1.0 if goal_achieved else 0.0,
        data_type="BOOLEAN",
        comment=comment or None,
    )
    lf.create_score(
        session_id=session_id,
        name="total_turns",
        value=float(total_turns),
        data_type="NUMERIC",
    )
    lf.create_score(
        session_id=session_id,
        name="session_total_tokens",
        value=float(total_tokens),
        data_type="NUMERIC",
    )


SESSION_JUDGE_PROMPT = """你是资深对话评测员。下面是一段用户与 AI 助手的多轮对话，请综合整段对话给出评分（不要只看单轮）。

评分维度（每项取值 [0.0, 1.0]）：
- goal_achievement: 用户的最终目标是否达成（信息是否得到、问题是否解决）
- coherence:        Agent 是否记得前面轮次的上下文，回答是否前后一致
- helpfulness:      整段对话整体是否有用，是否高效推进用户目标
- csat_5star:       综合满意度 1~5 (用整数)，反映"如果你是用户的整体感受"

输出严格 JSON，禁止任何额外文本：
{"goal_achievement": <float>, "coherence": <float>, "helpfulness": <float>, "csat_5star": <int>, "comment": "<≤80字总评>"}
"""


def _parse_judge_json(text: str) -> dict | None:
    """容忍 JSON 重复 / code fence / 多余空白。"""
    import json as _json
    if not isinstance(text, str):
        return None
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:].lstrip()
    try:
        data, _ = _json.JSONDecoder().raw_decode(s)
    except (ValueError, AttributeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def judge_session_with_llm(session_id: str, history: list[dict]) -> dict | None:
    """用裁判模型给整段会话打分。返回 None 表示评分失败。

    使用 JUDGE_MODEL / JUDGE_API_BASE / JUDGE_API_KEY (独立于 AGENT_*)，
    避免"自评偏差"。
    """
    api_key = os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("JUDGE_API_BASE") or os.environ.get("OPENAI_API_BASE")
    model = os.environ.get("JUDGE_MODEL", "gpt-4")
    if "/" in model:
        model = model.split("/", 1)[1]
    if not api_key:
        print("  ⚠️  JUDGE_API_KEY 未配置，跳过 LLM 评分")
        return None

    judge_client = OpenAI(api_key=api_key, base_url=base_url)

    # 把整段对话拼成纯文本喂给裁判
    transcript_lines = []
    for i in range(0, len(history), 2):
        turn = i // 2 + 1
        u = history[i]["content"] if i < len(history) else ""
        a = history[i + 1]["content"] if i + 1 < len(history) else ""
        transcript_lines.append(f"--- 第 {turn} 轮 ---\n用户：{u}\n助手：{a}\n")
    transcript = "\n".join(transcript_lines)

    messages = [
        {"role": "system", "content": SESSION_JUDGE_PROMPT},
        {"role": "user", "content": f"会话 ID：{session_id}\n\n对话记录：\n{transcript}"},
    ]

    for attempt in range(3):
        try:
            resp = judge_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            raw = resp.choices[0].message.content or ""
            parsed = _parse_judge_json(raw)
            # 校验必填字段
            if parsed and all(k in parsed for k in ("goal_achievement", "coherence", "helpfulness", "csat_5star")):
                return parsed
            print(f"  ⚠️  judge 返回不规范 (attempt {attempt + 1})")
        except Exception as e:
            print(f"  ⚠️  judge 调用失败 (attempt {attempt + 1}): {e}")
        time.sleep(0.5 * (attempt + 1))
    return None


def push_session_judge_scores(lf: Langfuse, session_id: str, judge_result: dict) -> None:
    """把 LLM 评分写为 session 级 score，名字加 judge_session_ 前缀避免冲突。"""
    comment = judge_result.get("comment") or None
    lf.create_score(session_id=session_id, name="judge_session_goal_achievement",
                    value=float(judge_result["goal_achievement"]),
                    data_type="NUMERIC", comment=comment)
    lf.create_score(session_id=session_id, name="judge_session_coherence",
                    value=float(judge_result["coherence"]),
                    data_type="NUMERIC", comment=comment)
    lf.create_score(session_id=session_id, name="judge_session_helpfulness",
                    value=float(judge_result["helpfulness"]),
                    data_type="NUMERIC", comment=comment)
    lf.create_score(session_id=session_id, name="judge_session_csat",
                    value=float(judge_result["csat_5star"]),
                    data_type="NUMERIC", comment=comment)


def ask_session_score() -> tuple[int, bool, str]:
    """对话结束后让用户对整段会话打分。"""
    print("\n" + "═" * 60)
    print("  对整段会话打分")
    print("═" * 60)
    while True:
        raw = input("  session_csat — 整体满意度 (1~5 星): ").strip()
        try:
            csat = int(raw)
            if 1 <= csat <= 5:
                break
        except ValueError:
            pass
        print("    ↑ 请输入 1~5")
    while True:
        ans = input("  goal_achieved — 用户目标是否达成? [y/n]: ").strip().lower()
        if ans in {"y", "n"}:
            goal = (ans == "y")
            break
        print("    ↑ 请输入 y / n")
    comment = input("  comment (整段会话评语, 可选): ").strip()
    return csat, goal, comment


def ensure_session_score_configs(lf: Langfuse) -> None:
    """幂等创建 4 个 session 级 score config（已存在则跳过）。"""
    from langfuse.api.resources.score_configs.types.create_score_config_request import (
        CreateScoreConfigRequest,
    )
    existing = {c.name for c in lf.api.score_configs.get(limit=100).data}
    configs = [
        ("session_csat",                    "NUMERIC", 1.0, 5.0,    "整段会话满意度 1~5 星 (人工)"),
        ("goal_achieved",                   "BOOLEAN", None, None,  "用户的目标是否达成 (人工)"),
        ("total_turns",                     "NUMERIC", 0.0, 100.0,  "整段会话总轮数"),
        ("session_total_tokens",            "NUMERIC", 0.0, 1e7,    "整段会话累计 token 消耗"),
        ("judge_session_goal_achievement",  "NUMERIC", 0.0, 1.0,    "LLM 评: 整段会话目标达成度"),
        ("judge_session_coherence",         "NUMERIC", 0.0, 1.0,    "LLM 评: 上下文一致性 (Agent 是否记得前轮)"),
        ("judge_session_helpfulness",       "NUMERIC", 0.0, 1.0,    "LLM 评: 整体有用性"),
        ("judge_session_csat",              "NUMERIC", 1.0, 5.0,    "LLM 评: 综合满意度 1~5"),
    ]
    for name, dtype, vmin, vmax, desc in configs:
        if name in existing:
            continue
        kwargs = {"name": name, "dataType": dtype, "description": desc}
        if dtype == "NUMERIC":
            kwargs["minValue"] = vmin
            kwargs["maxValue"] = vmax
        try:
            lf.api.score_configs.create(request=CreateScoreConfigRequest(**kwargs))
            print(f"  + 已创建 score config: {name}")
        except Exception as e:
            print(f"  ✗ 创建失败 {name}: {e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--turns", default="demo1", choices=list(CONVERSATION_SCRIPTS.keys()),
                   help="选哪一组预设对话")
    p.add_argument("--session-id", default=None,
                   help="自定义 session_id (默认按时间生成)")
    p.add_argument("--auto-score", type=int, default=None,
                   help="跳过人工交互, 直接用这个分数 (1~5) 写人工 score")
    p.add_argument("--auto-comment", default="(auto) 整体可用，部分细节可优化",
                   help="--auto-score 模式下的 comment")
    p.add_argument("--judge", action="store_true",
                   help="对话结束后, 用 JUDGE_MODEL 自动给整段会话打 4 个 session 级 score")
    p.add_argument("--no-human", action="store_true",
                   help="不让人打分 (常配合 --judge 使用, 跑 LLM 自动评测时用)")
    args = p.parse_args()

    lf = Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
        host=os.environ.get("LANGFUSE_BASE_URL", "http://localhost:3000"),
    )

    print("► 确保 session 级 score config 存在…")
    ensure_session_score_configs(lf)

    session_id = args.session_id or (
        f"chat_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    print(f"\n🆔 session_id = {session_id}")
    print(f"📜 对话脚本 = {args.turns}")

    client, model = build_llm_client()
    history: list[dict] = []
    total_tokens = 0
    user_msgs = CONVERSATION_SCRIPTS[args.turns]

    for idx, user_msg in enumerate(user_msgs, 1):
        print(f"\n──── 第 {idx}/{len(user_msgs)} 轮 ────")
        print(f"👤 用户: {user_msg}")
        assistant, usage = run_one_turn(lf, client, model, session_id, idx, user_msg, history)
        total_tokens += usage["total"]
        # 控制台输出截断, 方便阅读
        snippet = assistant[:200].replace("\n", " ⏎ ")
        print(f"🤖 助手: {snippet}{'...' if len(assistant) > 200 else ''}")
        # 把本轮对话加入 history, 下一轮带上下文
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": assistant})

    # ─── 人工评分通道 ─────────────────────────────────────────────
    if args.no_human:
        print("\n[--no-human] 跳过人工评分")
    else:
        if args.auto_score is not None:
            csat, goal, comment = args.auto_score, True, args.auto_comment
            print(f"\n[auto-score] csat={csat} goal=True comment={comment!r}")
        else:
            csat, goal, comment = ask_session_score()
        push_session_scores(
            lf, session_id,
            csat=csat,
            goal_achieved=goal,
            total_turns=len(user_msgs),
            total_tokens=total_tokens,
            comment=comment or None,
        )

    # 不论人工是否评，规则类 session score (turns / tokens) 总是写一份
    if args.no_human:
        lf.create_score(session_id=session_id, name="total_turns",
                        value=float(len(user_msgs)), data_type="NUMERIC")
        lf.create_score(session_id=session_id, name="session_total_tokens",
                        value=float(total_tokens), data_type="NUMERIC")

    # ─── LLM-judge 通道 ───────────────────────────────────────────
    if args.judge:
        print("\n► 调 JUDGE_MODEL 给整段会话打分…")
        result = judge_session_with_llm(session_id, history)
        if result:
            push_session_judge_scores(lf, session_id, result)
            print(f"  ✓ judge_session_goal_achievement = {result['goal_achievement']:.2f}")
            print(f"  ✓ judge_session_coherence        = {result['coherence']:.2f}")
            print(f"  ✓ judge_session_helpfulness      = {result['helpfulness']:.2f}")
            print(f"  ✓ judge_session_csat             = {result['csat_5star']}")
            if result.get("comment"):
                print(f"  💬 {result['comment']}")
        else:
            print("  ✗ LLM 评分失败")

    lf.flush()

    base = os.environ.get("LANGFUSE_BASE_URL", "http://localhost:3000")
    print()
    print("═" * 60)
    print(f"  ✅ 完成: {len(user_msgs)} 条 trace, {total_tokens} tokens, csat={csat}")
    print(f"  🔗 {base}/sessions/{session_id}")
    print("═" * 60)


if __name__ == "__main__":
    main()
