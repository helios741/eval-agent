"""Multi-step design-doc-writing agent for Langfuse Dataset evaluation demo.

Pipeline (each step becomes a span in the trace):

    agent-run
    ├─ tool: validate_task              (rule-based span, no LLM)
    ├─ skill: recall_best_practices     (LLM span)
    ├─ generation: draft                (LLM span)
    ├─ tool: self_review                (LLM span — uses model to critique itself)
    └─ generation: refine               (LLM span — conditional on review)

Trace_id is derived from SESSION_ID (env var) so run_dataset.py can pre-compute
it and link the trace to a dataset run BEFORE the agent finishes.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
except ImportError:
    pass

from langfuse import Langfuse
from openai import OpenAI


SYSTEM_PROMPT = """你是资深技术架构师。根据用户给出的需求，输出一份结构化的技术设计文档。

文档必须包含以下章节，使用 Markdown 二级标题：
1. ## 背景与目标
2. ## 总体方案
3. ## 接口设计
4. ## 数据模型
5. ## 关键流程
6. ## 风险与权衡
7. ## 待确认事项

要求：
- 每个技术选型给出 1~2 句理由
- 涉及性能/容量的地方给出量级估算
- 风险章节至少列 3 条
- 直接输出 Markdown，不要用代码块包裹整个文档
"""

REQUIRED_SECTIONS = ("背景", "方案", "接口", "数据", "风险")
DOMAIN_KEYWORDS = {
    "高并发": ["缓存", "限流", "降级", "异步消息"],
    "支付": ["幂等", "对账", "ACID", "审计日志"],
    "鉴权": ["JWT", "OAuth", "短期 token", "Refresh token"],
    "搜索": ["倒排索引", "向量召回", "相关性排序"],
    "存储": ["分库分表", "读写分离", "冷热数据分离"],
}


# ─── Tool 1: validate_task (deterministic, no LLM) ───────────────────────────

def tool_validate_task(lf: Langfuse, task: str) -> dict:
    """Check whether the task description has the must-have signals.
    Recorded as a span (no LLM cost)."""
    with lf.start_as_current_span(
        name="tool:validate_task",
        input={"task": task},
    ) as span:
        signals = {
            "has_qps_target": bool(re.search(r"\d+[wkm]?\s*qps", task, re.I)),
            "has_latency_target": bool(re.search(r"(latency|延迟|p99|p95)", task, re.I)),
            "has_scale_hint": bool(re.search(r"(峰值|高并发|大流量|百万|千万)", task)),
            "task_length": len(task),
        }
        warnings = []
        if not any([signals["has_qps_target"], signals["has_latency_target"], signals["has_scale_hint"]]):
            warnings.append("missing performance target")
        signals["warnings"] = warnings
        span.update(output=signals)
        return signals


# ─── Tool 2: recall_best_practices (LLM-backed skill) ─────────────────────────

def tool_recall_best_practices(lf: Langfuse, client: OpenAI, model: str, task: str) -> str:
    """Identify the relevant domain and pull a few best-practice bullets.
    Recorded as a Generation span (counts in token cost)."""
    domain = next(
        (k for k in DOMAIN_KEYWORDS if k in task or any(w in task for w in DOMAIN_KEYWORDS[k])),
        "通用",
    )
    hints = DOMAIN_KEYWORDS.get(domain, ["缓存", "限流", "可观测性"])
    messages = [
        {"role": "system", "content": "你是技术顾问。基于给定的领域，列 3 条该类系统的最佳实践要点（每条 1 句话）。"},
        {"role": "user", "content": f"领域：{domain}\n关键技术：{', '.join(hints)}\n\n请输出 3 条最佳实践，编号 1./2./3.\n仅输出列表，不要解释。"},
    ]
    with lf.start_as_current_generation(
        name="skill:recall_best_practices",
        model=model,
        input=messages,
        metadata={"detected_domain": domain},
    ) as gen:
        resp = client.chat.completions.create(model=model, messages=messages, temperature=0.3)
        out = resp.choices[0].message.content or ""
        gen.update(
            output=out,
            usage_details={
                "input": resp.usage.prompt_tokens,
                "output": resp.usage.completion_tokens,
                "total": resp.usage.total_tokens,
            },
        )
        return out


# ─── Step 3: draft (main LLM generation) ──────────────────────────────────────

def step_draft(lf: Langfuse, client: OpenAI, model: str, task: str, hints: str) -> tuple[str, dict]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"任务：{task}\n\n请参考以下最佳实践：\n{hints}"},
    ]
    with lf.start_as_current_generation(
        name="generation:draft",
        model=model,
        input=messages,
    ) as gen:
        resp = client.chat.completions.create(model=model, messages=messages, temperature=0.6)
        out = resp.choices[0].message.content or ""
        usage = {
            "input": resp.usage.prompt_tokens,
            "output": resp.usage.completion_tokens,
            "total": resp.usage.total_tokens,
        }
        gen.update(output=out, usage_details=usage)
        return out, usage


# ─── Tool 4: self_review (LLM judges its own draft) ───────────────────────────

def tool_self_review(lf: Langfuse, client: OpenAI, model: str, task: str, draft: str) -> dict:
    """Decide whether the draft is good enough or needs refining."""
    messages = [
        {"role": "system", "content": "你是文档审阅者。仅输出 JSON: "
                                       "{\"needs_refine\": <bool>, \"reasons\": [<str>], \"focus\": <str>}"},
        {"role": "user", "content": f"任务：{task}\n\n草稿：\n{draft}\n\n如果草稿明显遗漏关键章节或技术细节存在错误，"
                                     "needs_refine=true 并在 reasons 中列出（≤3 条），focus 字段 ≤30 字描述要补什么。"
                                     "否则 needs_refine=false。"},
    ]
    with lf.start_as_current_span(
        name="tool:self_review",
        input={"task": task, "draft_preview": draft[:200]},
    ) as span:
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or "{}"
        try:
            data, _ = json.JSONDecoder().raw_decode(raw.strip())
        except (ValueError, AttributeError):
            data = {"needs_refine": False, "reasons": ["parse failed"], "focus": ""}
        span.update(output=data, metadata={"raw": raw[:300]})
        return data


# ─── Step 5: refine (conditional LLM call) ────────────────────────────────────

def step_refine(lf: Langfuse, client: OpenAI, model: str, task: str, draft: str, focus: str) -> tuple[str, dict]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"任务：{task}\n\n这是一份草稿，请基于以下重点改进它：\n重点：{focus}\n\n草稿：\n{draft}"},
    ]
    with lf.start_as_current_generation(
        name="generation:refine",
        model=model,
        input=messages,
        metadata={"refine_focus": focus},
    ) as gen:
        resp = client.chat.completions.create(model=model, messages=messages, temperature=0.5)
        out = resp.choices[0].message.content or ""
        usage = {
            "input": resp.usage.prompt_tokens,
            "output": resp.usage.completion_tokens,
            "total": resp.usage.total_tokens,
        }
        gen.update(output=out, usage_details=usage)
        return out, usage


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _required_sections_score(text: str) -> float:
    if not text:
        return 0.0
    hits = sum(1 for kw in REQUIRED_SECTIONS if re.search(rf"#{{1,3}}.*{kw}", text))
    return hits / len(REQUIRED_SECTIONS)


def _build_llm_client() -> tuple[OpenAI, str]:
    api_key = os.environ.get("AGENT_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("AGENT_API_BASE") or os.environ.get("OPENAI_API_BASE")
    model = os.environ.get("AGENT_MODEL", "qwen-plus")
    if not api_key:
        raise RuntimeError("AGENT_API_KEY (or OPENAI_API_KEY) not set in env")
    return OpenAI(api_key=api_key, base_url=base_url), model


# ─── Main pipeline ────────────────────────────────────────────────────────────

def run(task: str, session_id: str) -> dict:
    lf = Langfuse()
    trace_id = lf.create_trace_id(seed=session_id)
    client, model = _build_llm_client()

    total_tokens = 0
    refined = False

    with lf.start_as_current_span(
        name=f"agent-run-{session_id}",
        trace_context={"trace_id": trace_id},
        input={"task": task},
    ) as root:
        root.update_trace(
            session_id=session_id,
            user_id=os.environ.get("USER", "anon"),
            metadata={"source": "eval-agent-demo", "model": model, "pipeline": "validate→recall→draft→review→refine"},
            input={"task": task},
        )

        start = time.monotonic()

        # Step 1: validate task (deterministic)
        validation = tool_validate_task(lf, task)

        # Step 2: recall best practices (LLM)
        hints = tool_recall_best_practices(lf, client, model, task)

        # Step 3: draft
        draft, draft_usage = step_draft(lf, client, model, task, hints)
        total_tokens += draft_usage["total"]

        # Step 4: self-review
        review = tool_self_review(lf, client, model, task, draft)

        # Step 5: refine (conditional)
        if review.get("needs_refine"):
            refined = True
            output, refine_usage = step_refine(lf, client, model, task, draft, review.get("focus", ""))
            total_tokens += refine_usage["total"]
        else:
            output = draft

        latency = time.monotonic() - start
        root.update(output=output, metadata={"refined": refined, "validation": validation, "review": review})
        root.update_trace(output=output)

    scores = {
        "task_success": 1.0 if output.strip() else 0.0,
        "output_length": float(len(output)),
        "token_cost": float(total_tokens),
        "latency_seconds": float(latency),
        "has_required_sections": _required_sections_score(output),
    }
    for name, value in scores.items():
        lf.create_score(trace_id=trace_id, name=name, value=value, data_type="NUMERIC")

    lf.flush()
    return {"trace_id": trace_id, "output": output, "scores": scores, "refined": refined}


def main():
    task = " ".join(sys.argv[1:]).strip()
    if not task:
        print("usage: agent.py <task description>", file=sys.stderr)
        sys.exit(2)
    session_id = os.environ.get("SESSION_ID") or (
        f"sess_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    print(f"🔗 session={session_id}", file=sys.stderr)
    result = run(task, session_id)
    print(f"📊 scores={result['scores']} refined={result['refined']}", file=sys.stderr)
    print(f"🆔 trace_id={result['trace_id']}", file=sys.stderr)
    print(result["output"])


if __name__ == "__main__":
    main()
