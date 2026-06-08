"""DeepEval-powered LLM-as-a-Judge for Langfuse traces.

Replaces the hand-written judge in `run_judge.py` with DeepEval metrics.
Each metric writes back to Langfuse as a NUMERIC score with the metric's
reason as the score comment.

Score names written to Langfuse (NUMERIC, 0.0-1.0 unless noted):

    deepeval_completeness   GEval                 — coverage of required sections
    deepeval_accuracy       GEval                 — technical correctness
    deepeval_structure      GEval                 — markdown / readability
    deepeval_relevancy      AnswerRelevancyMetric — does it answer the task
    deepeval_json_review    JsonCorrectnessMetric — self_review span JSON shape
                                                    (only emitted if metadata.review present)

Usage:
    python3 run_judge_deepeval.py --dataset sop-design-regression --dataset-run v1
    python3 run_judge_deepeval.py --dataset sop-design-regression --dataset-run v1 --force
    python3 run_judge_deepeval.py --dataset sop-design-regression --dataset-run v1 --dry-run
    python3 run_judge_deepeval.py --dataset sop-design-regression --dataset-run v1 \
        --metrics completeness,accuracy,relevancy

Env (same as run_judge.py — judge model can differ from agent model):
    JUDGE_MODEL       (default: gpt-4)
    JUDGE_API_BASE    (falls back to OPENAI_API_BASE)
    JUDGE_API_KEY     (falls back to OPENAI_API_KEY)

Notes:
- TaskCompletionMetric is intentionally NOT included here. It requires DeepEval's
  own trace object (separate from Langfuse traces). Adding it means re-instrumenting
  agent.py with @observe decorators — left as a follow-up.
- All metrics use the same custom LLM adapter, so JUDGE_API_BASE works regardless
  of whether your gateway is OpenAI / Azure / Qwen-compatible.
- Langfuse calls use `requests` directly against the public REST API instead of
  the official SDK. The SDK's httpx client returns 502 against some self-hosted
  Langfuse instances while plain `requests` works fine — using `requests` here
  sidesteps that.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

try:
    from dotenv import load_dotenv
    load_dotenv(_HERE / ".env", override=True)
except ImportError:
    pass

from pydantic import BaseModel

logger = logging.getLogger("run_judge_deepeval")


# ─── Custom LLM adapter — wraps JUDGE_* env vars for DeepEval ────────────────
#
# DeepEval's default model uses the official OpenAI SDK with OPENAI_API_KEY.
# To reuse the existing JUDGE_API_BASE / JUDGE_API_KEY / JUDGE_MODEL gateway
# config (compatible with Qwen, Azure, self-hosted, etc.), we implement
# DeepEvalBaseLLM and pass it explicitly to every metric.

def _normalize_model(name: str) -> str:
    """Strip litellm-style provider prefix (e.g. 'openai/gpt-4' -> 'gpt-4')."""
    return name.split("/", 1)[1] if "/" in name else name


class JudgeLLM:
    """Lazy-initialized DeepEvalBaseLLM subclass.

    Defined as a factory because importing deepeval at module import time
    is slow and we want `python3 run_judge_deepeval.py --help` to be snappy.
    """

    _cls = None

    @classmethod
    def get(cls):
        if cls._cls is not None:
            return cls._cls()

        import httpx
        from deepeval.models import DeepEvalBaseLLM
        from openai import AsyncOpenAI, OpenAI

        class _JudgeLLM(DeepEvalBaseLLM):
            def __init__(self):
                self.model_name = _normalize_model(
                    os.environ.get("JUDGE_MODEL", "gpt-4")
                )
                api_key = (
                    os.environ.get("JUDGE_API_KEY")
                    or os.environ.get("OPENAI_API_KEY")
                )
                base_url = (
                    os.environ.get("JUDGE_API_BASE")
                    or os.environ.get("OPENAI_API_BASE")
                )
                if not api_key:
                    raise RuntimeError(
                        "JUDGE_API_KEY (or OPENAI_API_KEY) not set in env"
                    )
                # trust_env=False — ignore HTTP(S)_PROXY env + macOS system proxy.
                # Without this, requests get intercepted by ClashX/VPN proxies on
                # 127.0.0.1 even when the gateway is directly reachable.
                self._sync = OpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    http_client=httpx.Client(trust_env=False, timeout=60),
                )
                self._async = AsyncOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    http_client=httpx.AsyncClient(trust_env=False, timeout=60),
                )
                # Skip DeepEvalBaseLLM.__init__ (it calls load_model with no args)
                self.name = self.model_name
                self.model = None

            def load_model(self, *args, **kwargs):
                return None

            def get_model_name(self) -> str:
                return self.model_name

            def generate(
                self, prompt: str, schema: type[BaseModel] | None = None
            ) -> Any:
                resp = self._sync.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    response_format={"type": "json_object"} if schema else None,
                )
                content = resp.choices[0].message.content or ""
                if schema is None:
                    return content
                return _coerce_to_schema(content, schema)

            async def a_generate(
                self, prompt: str, schema: type[BaseModel] | None = None
            ) -> Any:
                resp = await self._async.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    response_format={"type": "json_object"} if schema else None,
                )
                content = resp.choices[0].message.content or ""
                if schema is None:
                    return content
                return _coerce_to_schema(content, schema)

        cls._cls = _JudgeLLM
        return _JudgeLLM()


def _coerce_to_schema(text: str, schema: type[BaseModel]) -> BaseModel:
    """Tolerant JSON parser — strips code fences and handles duplicated JSON
    (some gateways concatenate the response twice in json_object mode)."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:].lstrip()
    try:
        data, _ = json.JSONDecoder().raw_decode(s)
    except (ValueError, AttributeError):
        # Last resort: let pydantic raise a useful error.
        return schema.model_validate_json(s)
    return schema.model_validate(data)


# ─── Schema for self_review span output (used by JsonCorrectnessMetric) ──────

class SelfReviewSchema(BaseModel):
    needs_refine: bool
    reasons: list[str]
    focus: str


# ─── Metric registry ─────────────────────────────────────────────────────────
#
# Each metric is built lazily so we don't import deepeval at module load.
# Adding a new metric:
#   1. Add a builder under METRIC_BUILDERS keyed by short name
#   2. Optionally extend extract_actual_output() if it needs special trace data
#
# The score name written to Langfuse is `deepeval_<short_name>`.

def _build_geval(name: str, criteria: str):
    from deepeval.metrics import GEval
    from deepeval.test_case import SingleTurnParams

    return GEval(
        name=name,
        criteria=criteria,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=JudgeLLM.get(),
    )


def _build_completeness():
    return _build_geval(
        "Completeness",
        "判断 actual_output 是否覆盖了背景与目标、总体方案、接口设计、"
        "数据模型、关键流程、风险与权衡这几个章节。参考 expected_output "
        "提到的关键点，但不要求逐字一致 —— 只看是否实质上覆盖到。",
    )


def _build_accuracy():
    return _build_geval(
        "Accuracy",
        "评估 actual_output 中的技术选型是否合理、有无明显错误或矛盾。"
        "对照 expected_output 中的关键技术决策，给出 0~1 之间的分数。",
    )


def _build_structure():
    return _build_geval(
        "Structure",
        "评估 actual_output 的章节组织、Markdown 规范性、可读性。"
        "expected_output 仅作为 reference 参考结构层次，不要求一字不差。",
    )


def _build_relevancy():
    from deepeval.metrics import AnswerRelevancyMetric

    return AnswerRelevancyMetric(
        threshold=0.7,
        model=JudgeLLM.get(),
        include_reason=True,
    )


def _build_json_review():
    from deepeval.metrics import JsonCorrectnessMetric

    return JsonCorrectnessMetric(
        expected_schema=SelfReviewSchema,
        model=JudgeLLM.get(),
        include_reason=True,
        strict_mode=False,
    )


METRIC_BUILDERS = {
    "completeness": _build_completeness,
    "accuracy": _build_accuracy,
    "structure": _build_structure,
    "relevancy": _build_relevancy,
    "json_review": _build_json_review,
}

DEFAULT_METRICS = ["completeness", "accuracy", "structure", "relevancy", "json_review"]


# ─── Langfuse REST client ────────────────────────────────────────────────────
#
# We deliberately bypass the langfuse SDK here — its bundled httpx client
# returns 502 against some self-hosted Langfuse instances (the same URL works
# fine with plain `requests`). All endpoints below match Langfuse Public API.

class _Trace:
    """Duck-typed wrapper around the trace JSON, mimicking SDK attributes."""

    __slots__ = ("id", "input", "output", "metadata")

    def __init__(self, raw: dict):
        self.id = raw.get("id", "")
        self.input = raw.get("input")
        self.output = raw.get("output")
        self.metadata = raw.get("metadata") or {}


class LangfuseRest:
    def __init__(self):
        import requests as _requests

        self.base = os.environ.get("LANGFUSE_BASE_URL", "http://localhost:3000").rstrip("/")
        self._auth = (
            os.environ["LANGFUSE_PUBLIC_KEY"],
            os.environ["LANGFUSE_SECRET_KEY"],
        )
        self._session = _requests.Session()
        self._session.auth = self._auth
        # Ignore HTTP(S)_PROXY env + macOS system proxy — Langfuse is local
        # and we don't want ClashX/VPN proxies intercepting these calls.
        self._session.trust_env = False

    def _get(self, path: str, params: dict | None = None) -> dict:
        r = self._session.get(self.base + path, params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    def get_dataset_run(self, dataset: str, run: str) -> dict:
        return self._get(f"/api/public/datasets/{dataset}/runs/{run}")

    def list_dataset_items(self, dataset: str) -> list[dict]:
        items, page = [], 1
        while True:
            res = self._get(
                "/api/public/dataset-items",
                params={"datasetName": dataset, "page": page, "limit": 50},
            )
            data = res.get("data", [])
            items.extend(data)
            if len(data) < 50:
                break
            page += 1
        return items

    def get_trace(self, trace_id: str) -> _Trace:
        return _Trace(self._get(f"/api/public/traces/{trace_id}"))

    def has_score(self, trace_id: str, name: str) -> bool:
        try:
            res = self._get(
                "/api/public/scores",
                params={"traceId": trace_id, "name": name, "limit": 1},
            )
            return bool(res.get("data"))
        except Exception as e:
            logger.warning("score lookup failed for trace=%s name=%s: %s", trace_id, name, e)
            return False

    def create_score(
        self,
        trace_id: str,
        name: str,
        value: float,
        data_type: str = "NUMERIC",
        comment: str = "",
    ) -> None:
        body = {
            "traceId": trace_id,
            "name": name,
            "value": float(value),
            "dataType": data_type,
        }
        if comment:
            body["comment"] = comment[:1000]
        r = self._session.post(
            self.base + "/api/public/scores", json=body, timeout=30
        )
        if not r.ok:
            raise RuntimeError(
                f"create_score failed: {r.status_code} {r.text[:300]}"
            )

    def flush(self):
        # No-op for the requests session; method exists so the main loop
        # can stay agnostic.
        pass


def _fetch_dataset_run(client: "LangfuseRest", dataset: str, dataset_run: str) -> list[tuple[_Trace, str]]:
    """Returns list of (trace, expected_output)."""
    run = client.get_dataset_run(dataset, dataset_run)
    items = client.list_dataset_items(dataset)
    item_expected = {}
    for it in items:
        eo = it.get("expectedOutput") or it.get("expected_output")
        if isinstance(eo, dict):
            eo = eo.get("expected_output") or json.dumps(eo, ensure_ascii=False)
        item_expected[it["id"]] = eo or ""

    out: list[tuple[_Trace, str]] = []
    for ri in run.get("datasetRunItems", []):
        tid = ri.get("traceId")
        if not tid:
            continue
        try:
            tr = client.get_trace(tid)
            out.append((tr, item_expected.get(ri.get("datasetItemId"), "")))
        except Exception as e:
            logger.warning("trace fetch failed: %s (%s)", tid, e)
    return out


# ─── Trace-to-test-case extraction ───────────────────────────────────────────

def _extract_input(trace) -> str:
    raw = trace.input or ""
    if isinstance(raw, dict):
        return raw.get("task") or json.dumps(raw, ensure_ascii=False)
    return str(raw)


def _extract_self_review_output(trace) -> str | None:
    """Pull the self_review span's JSON output from trace.metadata.review.
    agent.py writes this on the root span via root.update(metadata={'review': ...})."""
    md = trace.metadata or {}
    if not isinstance(md, dict):
        return None
    review = md.get("review")
    if not review:
        return None
    if isinstance(review, str):
        return review
    return json.dumps(review, ensure_ascii=False)


def _build_test_case(trace, expected_output: str, metric_name: str):
    from deepeval.test_case import LLMTestCase

    if metric_name == "json_review":
        actual = _extract_self_review_output(trace)
        if not actual:
            return None
        return LLMTestCase(
            input=f"Self-review of design draft. Expected schema: {SelfReviewSchema.__name__}",
            actual_output=actual,
        )

    return LLMTestCase(
        input=_extract_input(trace),
        actual_output=trace.output or "",
        expected_output=expected_output,
    )


# ─── Score posting ───────────────────────────────────────────────────────────

def _post_score(client: "LangfuseRest", trace_id: str, name: str, value: float, comment: str) -> None:
    client.create_score(
        trace_id=trace_id,
        name=f"deepeval_{name}",
        value=float(value),
        data_type="NUMERIC",
        comment=comment or "",
    )


async def _measure_metric_async(metric, test_case) -> tuple[float | None, str]:
    """Run a single metric. Prefer async; fall back to sync if a_measure isn't available."""
    if hasattr(metric, "a_measure"):
        try:
            await metric.a_measure(test_case, _show_indicator=False)
        except Exception as e:
            return None, f"metric error: {e}"
    else:
        try:
            metric.measure(test_case, _show_indicator=False)
        except Exception as e:
            return None, f"metric error: {e}"
    score = getattr(metric, "score", None)
    reason = getattr(metric, "reason", "") or ""
    return score, reason


# ─── Main loop ───────────────────────────────────────────────────────────────

async def _run_async(
    dataset: str,
    dataset_run: str,
    metric_names: list[str],
    force: bool,
    dry_run: bool,
) -> int:
    client = LangfuseRest()
    try:
        traces = _fetch_dataset_run(client, dataset, dataset_run)
        if not traces:
            print(f"No traces in dataset={dataset} run={dataset_run}")
            return 0

        # Build metrics once and reuse — internal state is reset per measure().
        metrics = {n: METRIC_BUILDERS[n]() for n in metric_names}

        judged, skipped, failed = 0, 0, 0
        for i, (trace, expected) in enumerate(traces, 1):
            tag = f"[{i}/{len(traces)}] trace={trace.id[:8]}"

            # All-metrics force gate: if every target score already exists,
            # we can skip the trace entirely.
            if not force:
                already = all(
                    client.has_score(trace.id, f"deepeval_{n}") for n in metric_names
                )
                if already:
                    print(f"{tag} skip (already scored)")
                    skipped += 1
                    continue

            line_parts: list[str] = []
            any_failed = False
            for name in metric_names:
                test_case = _build_test_case(trace, expected, name)
                if test_case is None:
                    line_parts.append(f"{name}=N/A")
                    continue

                if not force and client.has_score(trace.id, f"deepeval_{name}"):
                    line_parts.append(f"{name}=skip")
                    continue

                metric = metrics[name]
                score, reason = await _measure_metric_async(metric, test_case)
                if score is None:
                    line_parts.append(f"{name}=FAIL")
                    any_failed = True
                    continue

                if dry_run:
                    line_parts.append(f"{name}={score:.2f}*")
                else:
                    _post_score(client, trace.id, name, score, reason)
                    line_parts.append(f"{name}={score:.2f}")

            print(f"{tag} {' '.join(line_parts)}")
            if any_failed:
                failed += 1
            else:
                judged += 1

        print(f"\nSummary: judged={judged} skipped={skipped} failed={failed} (dry_run={dry_run})")
        return 0 if failed == 0 else 1
    finally:
        client.flush()


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(
        description="DeepEval-powered judge for Langfuse dataset runs",
    )
    p.add_argument("--dataset", required=True)
    p.add_argument("--dataset-run", required=True)
    p.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help=f"Comma-separated subset of: {','.join(DEFAULT_METRICS)} "
             f"(default: all)",
    )
    p.add_argument("--force", action="store_true",
                   help="Re-score traces that already have these deepeval_* scores")
    p.add_argument("--dry-run", action="store_true",
                   help="Compute scores but don't post to Langfuse")
    args = p.parse_args()

    requested = [m.strip() for m in args.metrics.split(",") if m.strip()]
    unknown = [m for m in requested if m not in METRIC_BUILDERS]
    if unknown:
        print(f"Unknown metrics: {unknown}. Available: {list(METRIC_BUILDERS)}",
              file=sys.stderr)
        sys.exit(2)

    rc = asyncio.run(_run_async(
        args.dataset, args.dataset_run, requested, args.force, args.dry_run,
    ))
    sys.exit(rc)


if __name__ == "__main__":
    main()
