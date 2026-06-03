"""Offline LLM-as-a-Judge for Langfuse traces.

Posts back 3 NUMERIC scores per trace:
  judge_completeness / judge_accuracy / judge_structure

Designed to run AFTER run_dataset.py finishes — pulls all traces in a
dataset run by name, judges each, writes scores back.

Usage:
    python3 run_judge.py --dataset sop-design-regression --dataset-run v1
    python3 run_judge.py --dataset sop-design-regression --dataset-run v1 --force
    python3 run_judge.py --dataset sop-design-regression --dataset-run v1 --dry-run

Env (preferred over OPENAI_*; lets you use a stronger judge model than agent):
    JUDGE_MODEL       (default: gpt-4)
    JUDGE_API_BASE    (default: falls back to OPENAI_API_BASE)
    JUDGE_API_KEY     (default: falls back to OPENAI_API_KEY)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from dotenv import load_dotenv
    load_dotenv(_HERE / ".env", override=True)
except ImportError:
    pass

logger = logging.getLogger("run_judge")


JUDGE_SYSTEM_PROMPT = """你是资深技术设计文档评审员。仅输出严格 JSON，禁止任何额外文本。

评分维度（每项取值 [0.0, 1.0]）：
- completeness: 是否覆盖背景/目标/方案/接口/数据/风险
- accuracy: 技术选型与逻辑是否合理、有无明显错误
- structure: 章节组织、可读性、Markdown 规范

输出 JSON 格式：
{"completeness": <float>, "accuracy": <float>, "structure": <float>, "comment": "<不超过 80 字的评语>"}
"""


def build_judge_prompt(task_desc: str, design_doc: str) -> list[dict]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"任务描述：{task_desc}\n\n设计文档：\n{design_doc}",
        },
    ]


def _get_openai_client():
    from openai import OpenAI
    api_key = (
        os.environ.get("JUDGE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    base_url = (
        os.environ.get("JUDGE_API_BASE")
        or os.environ.get("OPENAI_API_BASE")
    )
    if not api_key:
        raise RuntimeError("JUDGE_API_KEY (or OPENAI_API_KEY) not set in env")
    return OpenAI(api_key=api_key, base_url=base_url)


def _normalize_model(name: str) -> str:
    """Strip litellm provider prefix (e.g. 'openai/gpt-4') for raw OpenAI SDK."""
    return name.split("/", 1)[1] if "/" in name else name


def _parse_judge_json(text: str) -> dict | None:
    """Tolerant parser. Handles whitespace, code fences, and duplicated JSON."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:].lstrip()
    try:
        # raw_decode reads the FIRST valid JSON object and ignores trailing data
        # (some upstream gateways concatenate the response twice).
        data, _ = json.JSONDecoder().raw_decode(s)
    except (ValueError, AttributeError):
        return None
    if not isinstance(data, dict):
        return None
    required = ("completeness", "accuracy", "structure")
    if not all(k in data for k in required):
        return None
    try:
        for k in required:
            data[k] = float(data[k])
            if not (0.0 <= data[k] <= 1.0):
                return None
    except (TypeError, ValueError):
        return None
    data.setdefault("comment", "")
    return data


def call_judge(task_desc: str, design_doc: str, max_retries: int = 3) -> dict | None:
    client = _get_openai_client()
    model = _normalize_model(os.environ.get("JUDGE_MODEL", "gpt-4"))
    messages = build_judge_prompt(task_desc, design_doc)

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            content = resp.choices[0].message.content or ""
            parsed = _parse_judge_json(content)
            if parsed:
                return parsed
            logger.warning("non-conforming JSON (attempt %d)", attempt + 1)
        except Exception as e:
            logger.warning("judge error attempt %d: %s", attempt + 1, e)
        time.sleep(0.5 * (attempt + 1))
    return None


def _get_langfuse_client():
    from langfuse import Langfuse
    return Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
        host=os.environ.get("LANGFUSE_BASE_URL", "http://localhost:3000"),
    )


def _has_judge_scores(client, trace_id: str) -> bool:
    try:
        resp = client.api.score_v_2.get(trace_id=trace_id, name="judge_completeness", limit=1)
        return bool(resp.data)
    except Exception as e:
        logger.warning("score lookup failed for trace=%s: %s", trace_id, e)
        return False


def _post_scores(client, trace_id: str, scores: dict) -> None:
    comment = scores.get("comment", "")
    for dim in ("completeness", "accuracy", "structure"):
        client.create_score(
            trace_id=trace_id,
            name=f"judge_{dim}",
            value=scores[dim],
            data_type="NUMERIC",
            comment=comment,
        )


def _list_traces_for_dataset_run(client, dataset: str, dataset_run: str) -> list:
    run = client.api.datasets.get_run(dataset_name=dataset, run_name=dataset_run)
    trace_ids = [it.trace_id for it in run.dataset_run_items if it.trace_id]
    result = []
    for tid in trace_ids:
        try:
            result.append(client.api.trace.get(tid))
        except Exception as e:
            logger.warning("trace fetch failed: %s (%s)", tid, e)
    return result


def run(dataset: str, dataset_run: str, force: bool, dry_run: bool) -> int:
    client = _get_langfuse_client()
    try:
        traces = _list_traces_for_dataset_run(client, dataset, dataset_run)
        if not traces:
            print(f"No traces found in dataset={dataset} run={dataset_run}")
            return 0

        judged, skipped, failed = 0, 0, 0
        for i, trace in enumerate(traces, 1):
            if not force and _has_judge_scores(client, trace.id):
                print(f"[{i}/{len(traces)}] skip (already judged): {trace.id}")
                skipped += 1
                continue

            task_desc = trace.input or ""
            if isinstance(task_desc, dict):
                task_desc = task_desc.get("task") or json.dumps(task_desc, ensure_ascii=False)
            design_doc = trace.output or ""
            if not design_doc:
                print(f"[{i}/{len(traces)}] skip (empty output): {trace.id}")
                skipped += 1
                continue

            scores = call_judge(task_desc, design_doc)
            if scores is None:
                print(f"[{i}/{len(traces)}] FAIL (judge could not parse): {trace.id}")
                failed += 1
                continue

            line = (f"[{i}/{len(traces)}] trace={trace.id} "
                    f"completeness={scores['completeness']:.2f} "
                    f"accuracy={scores['accuracy']:.2f} "
                    f"structure={scores['structure']:.2f}")
            if dry_run:
                print(f"{line} (dry-run, not posted)")
            else:
                _post_scores(client, trace.id, scores)
                print(f"{line} OK")
            judged += 1

        print(f"\nSummary: judged={judged} skipped={skipped} failed={failed}")
        return 0 if failed == 0 else 1
    finally:
        try:
            client.flush()
        except Exception:
            pass


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description="LLM-as-a-Judge for Langfuse dataset runs")
    p.add_argument("--dataset", required=True)
    p.add_argument("--dataset-run", required=True)
    p.add_argument("--force", action="store_true", help="Re-judge already-scored traces")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    sys.exit(run(args.dataset, args.dataset_run, args.force, args.dry_run))


if __name__ == "__main__":
    main()
