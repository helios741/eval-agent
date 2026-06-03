"""Run a Langfuse Dataset against agent.py and link traces to a dataset run.

Workflow:
  1. Fetch dataset items from Langfuse.
  2. For each item: derive a deterministic session_id -> trace_id,
     spawn `python3 agent.py "<task>"` with SESSION_ID env injected.
  3. After the run, create a DatasetRunItem linking trace_id to the item
     under run_name (so the UI shows side-by-side comparisons).

Usage:
    python3 run_dataset.py --dataset sop-design-regression --run-name v1
    python3 run_dataset.py --dataset sop-design-regression --run-name v1 --limit 3
    python3 run_dataset.py --dataset sop-design-regression --run-name v1 --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import subprocess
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_dataset")


def derive_trace_id(session_id: str) -> str:
    """Mirror Langfuse SDK: trace_id = sha256(session_id)[:16].hex()."""
    return hashlib.sha256(session_id.encode("utf-8")).digest()[:16].hex()


def make_session_id(run_name: str, idx: int) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_run = run_name.replace("/", "_")[:40]
    return f"ds_{safe_run}_{idx:03d}_{ts}"


def run_agent(task_desc: str, session_id: str, timeout: int) -> int:
    env = os.environ.copy()
    env["SESSION_ID"] = session_id
    cmd = [sys.executable, str(_HERE / "agent.py"), task_desc]
    logger.info("→ agent.py session=%s task=%s", session_id, task_desc[:60])
    try:
        proc = subprocess.run(cmd, env=env, cwd=str(_HERE), timeout=timeout, check=False)
        return proc.returncode
    except subprocess.TimeoutExpired:
        logger.error("agent.py timeout (%ds) for session=%s", timeout, session_id)
        return -1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--run-description", default="")
    parser.add_argument("--limit", type=int, default=0, help="Only run first N items (0=all)")
    parser.add_argument("--start", type=int, default=0, help="Skip first N items")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--sleep", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from langfuse import Langfuse
    from langfuse.api.resources.dataset_run_items.types.create_dataset_run_item_request import (
        CreateDatasetRunItemRequest,
    )

    lf = Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
        host=os.environ.get("LANGFUSE_BASE_URL", "http://localhost:3000"),
    )

    # SDK 3.15 has a buggy get_dataset(); use api.dataset_items.list() directly.
    page, all_items = 1, []
    while True:
        res = lf.api.dataset_items.list(dataset_name=args.dataset, page=page, limit=50)
        all_items.extend(res.data)
        if len(res.data) < 50:
            break
        page += 1

    items = all_items
    if args.start:
        items = items[args.start:]
    if args.limit:
        items = items[: args.limit]
    logger.info("dataset=%s items=%d run_name=%s", args.dataset, len(items), args.run_name)

    succeeded, failed, linked = 0, 0, 0
    for idx, item in enumerate(items):
        task_desc = ""
        if isinstance(item.input, dict):
            task_desc = item.input.get("task") or item.input.get("input") or ""
        elif isinstance(item.input, str):
            task_desc = item.input.strip().strip('"')
        if not task_desc:
            logger.warning("[%d] item=%s has empty input, skip", idx, item.id)
            continue

        session_id = make_session_id(args.run_name, idx)
        trace_id = derive_trace_id(session_id)
        logger.info(
            "[%d/%d] item=%s session=%s trace=%s",
            idx + 1, len(items), item.id, session_id, trace_id[:8],
        )

        if args.dry_run:
            logger.info("    DRY-RUN task=%s", task_desc[:80])
            continue

        rc = run_agent(task_desc, session_id, args.timeout)
        if rc == 0:
            succeeded += 1
        else:
            failed += 1
            logger.warning("    agent exit=%d, still linking trace", rc)

        try:
            req = CreateDatasetRunItemRequest(
                runName=args.run_name,
                datasetItemId=item.id,
                traceId=trace_id,
                runDescription=args.run_description or None,
            )
            lf.api.dataset_run_items.create(request=req)
            linked += 1
        except Exception as e:
            logger.error("    link failed: %s", e)

        if args.sleep and idx < len(items) - 1:
            time.sleep(args.sleep)

    logger.info("DONE  succeeded=%d failed=%d linked=%d/%d",
                succeeded, failed, linked, len(items))
    base = os.environ.get("LANGFUSE_BASE_URL", "http://localhost:3000")
    print(f"\n🔗 Open: {base}  →  Datasets → {args.dataset} → Runs → {args.run_name}")


if __name__ == "__main__":
    main()
