"""Interactive human annotation for Langfuse traces.

Two responsibilities:
  1. Ensure the project's score configs exist (idempotent).
     - human_completeness   BOOLEAN          (yes / no)
     - human_niubi          NUMERIC 1~100    (overall awesomeness 牛逼度)
  2. For each trace in a dataset run, prompt the operator for scores + comment,
     then push to Langfuse.

Usage:
    python3 annotate.py --dataset sop-design-regression --dataset-run validate_1140
    python3 annotate.py --dataset sop-design-regression --dataset-run validate_1140 --skip-scored
    python3 annotate.py --setup-only           # only create/check score configs
    python3 annotate.py --dataset xxx --dataset-run yyy --auto   # demo mode: random scores

The annotation target schema:
    score: human_completeness   data_type=BOOLEAN  value=1.0/0.0
    score: human_niubi          data_type=NUMERIC  value=int in [1,100]
    score: human_overall_comment (carried as `comment` field on the above scores)
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from dotenv import load_dotenv
    load_dotenv(_HERE / ".env", override=True)
except ImportError:
    pass

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("annotate")


SCORE_CONFIGS = [
    {
        "name": "human_completeness",
        "data_type": "BOOLEAN",
        "description": "人工判断: 设计文档是否覆盖必要章节 (背景/方案/接口/数据/风险)",
    },
    {
        "name": "human_niubi",
        "data_type": "NUMERIC",
        "min_value": 1.0,
        "max_value": 100.0,
        "description": "人工综合评分 (牛逼度): 1=完全不能用, 100=可直接落地的金标准",
    },
]


def get_client():
    from langfuse import Langfuse
    return Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
        host=os.environ.get("LANGFUSE_BASE_URL", "http://localhost:3000"),
    )


# ─── Score config setup ──────────────────────────────────────────────────────

def ensure_score_configs(client) -> None:
    """Create score configs if they don't exist (idempotent)."""
    from langfuse.api.resources.score_configs.types.create_score_config_request import (
        CreateScoreConfigRequest,
    )

    existing = {c.name: c for c in client.api.score_configs.get(limit=100).data}

    for cfg in SCORE_CONFIGS:
        name = cfg["name"]
        if name in existing:
            logger.info(f"  ✓ score config exists: {name} ({existing[name].data_type})")
            continue

        kwargs = {"name": name, "dataType": cfg["data_type"], "description": cfg.get("description", "")}
        if cfg["data_type"] == "NUMERIC":
            kwargs["minValue"] = cfg.get("min_value", 0.0)
            kwargs["maxValue"] = cfg.get("max_value", 1.0)
        try:
            res = client.api.score_configs.create(request=CreateScoreConfigRequest(**kwargs))
            logger.info(f"  + created score config: {res.name} ({res.data_type})")
        except Exception as e:
            logger.error(f"  ✗ failed to create {name}: {e}")


# ─── Trace fetching ──────────────────────────────────────────────────────────

def list_traces_in_run(client, dataset: str, dataset_run: str):
    run = client.api.datasets.get_run(dataset_name=dataset, run_name=dataset_run)
    trace_ids = [it.trace_id for it in run.dataset_run_items if it.trace_id]
    traces = []
    for tid in trace_ids:
        try:
            traces.append(client.api.trace.get(tid))
        except Exception as e:
            logger.warning(f"  ! trace fetch failed: {tid[:8]}... ({e})")
    return traces


def has_human_scores(client, trace_id: str) -> bool:
    try:
        res = client.api.score_v_2.get(trace_id=trace_id, name="human_niubi", limit=1)
        return bool(res.data)
    except Exception:
        return False


# ─── Interactive prompt ──────────────────────────────────────────────────────

def _truncate(s: str | None, n: int = 100) -> str:
    if not s:
        return "<empty>"
    s = s.replace("\n", " ⏎ ")
    return s if len(s) <= n else s[:n] + "..."


def ask_human(trace, idx: int, total: int) -> dict | None:
    """Prompt human for scores. Returns dict or None to skip."""
    print()
    print("─" * 72)
    print(f"[{idx}/{total}]  trace_id={trace.id[:16]}...   name={trace.name}")
    print(f"  task    : {_truncate(trace.input, 100)}")
    print(f"  output  : {_truncate(trace.output, 100)}")
    print(f"  url     : {os.environ.get('LANGFUSE_BASE_URL','')}/trace/{trace.id}")
    print("─" * 72)

    while True:
        ans = input("  human_completeness — 章节是否齐全? [y/n/s=skip/q=quit]: ").strip().lower()
        if ans in {"y", "n"}:
            completeness = (ans == "y")
            break
        if ans == "s":
            return None
        if ans == "q":
            raise KeyboardInterrupt
        print("    ↑ 请输入 y / n / s / q")

    while True:
        raw = input("  human_niubi — 综合牛逼度 (1~100): ").strip()
        try:
            niubi = int(raw)
            if 1 <= niubi <= 100:
                break
        except ValueError:
            pass
        print("    ↑ 请输入 1~100 的整数")

    comment = input("  comment (可选, 回车跳过): ").strip()
    return {"completeness": completeness, "niubi": niubi, "comment": comment}


def auto_annotate(trace) -> dict:
    """Demo mode: generate plausible random annotations."""
    return {
        "completeness": random.random() > 0.2,
        "niubi": random.randint(40, 95),
        "comment": random.choice([
            "结构清晰，技术选型合理",
            "覆盖度尚可，但缺少容量估算",
            "整体可用，部分章节略浅",
            "亮点: 风险章节列得很全",
            "需要补充: 灰度/回滚策略",
            "",
        ]),
    }


# ─── Push scores ──────────────────────────────────────────────────────────────

def push_annotation(client, trace_id: str, ann: dict) -> None:
    comment = ann.get("comment") or None

    # human_completeness: BOOLEAN — pass value as 1.0/0.0
    client.create_score(
        trace_id=trace_id,
        name="human_completeness",
        value=1.0 if ann["completeness"] else 0.0,
        data_type="BOOLEAN",
        comment=comment,
    )

    # human_niubi: NUMERIC 1~100
    client.create_score(
        trace_id=trace_id,
        name="human_niubi",
        value=float(ann["niubi"]),
        data_type="NUMERIC",
        comment=comment,
    )


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", help="Dataset name")
    p.add_argument("--dataset-run", help="Dataset run name to annotate")
    p.add_argument("--skip-scored", action="store_true",
                   help="Skip traces that already have human_niubi scored")
    p.add_argument("--auto", action="store_true",
                   help="Demo mode: fill random plausible annotations without prompting")
    p.add_argument("--setup-only", action="store_true",
                   help="Only create/verify score configs and exit")
    args = p.parse_args()

    client = get_client()

    print("► Ensuring score configs exist…")
    ensure_score_configs(client)

    if args.setup_only:
        return 0
    if not args.dataset or not args.dataset_run:
        p.error("--dataset and --dataset-run required (unless --setup-only)")

    print(f"\n► Fetching traces from dataset={args.dataset} run={args.dataset_run}")
    traces = list_traces_in_run(client, args.dataset, args.dataset_run)
    print(f"  found {len(traces)} traces\n")

    annotated, skipped = 0, 0
    try:
        for i, t in enumerate(traces, 1):
            if args.skip_scored and has_human_scores(client, t.id):
                print(f"[{i}/{len(traces)}] skip (already annotated): {t.id[:16]}...")
                skipped += 1
                continue
            ann = auto_annotate(t) if args.auto else ask_human(t, i, len(traces))
            if ann is None:
                skipped += 1
                continue
            push_annotation(client, t.id, ann)
            annotated += 1
            print(f"  ✓ pushed: completeness={ann['completeness']} niubi={ann['niubi']} "
                  f"comment={_truncate(ann['comment'], 50)}")
    except KeyboardInterrupt:
        print("\n  (interrupted)")
    finally:
        try:
            client.flush()
        except Exception:
            pass

    print(f"\n✅ done: annotated={annotated} skipped={skipped}")


if __name__ == "__main__":
    sys.exit(main() or 0)
