"""Evaluation runner orchestrating deterministic gates, optional LLM judge, and Pareto scoring."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fde_harness.checks import LlmJudge, run_deterministic_checks
from fde_harness.models import (
    CandidateSummary,
    EvalCase,
    EvalResult,
    ModelConfig,
    ParetoPoint,
)
from fde_harness.pareto import compute_pareto_frontier
from fde_harness.providers import ProviderError, build_provider


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Load evaluation cases from a JSONL file."""
    cases: list[EvalCase] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            cases.append(EvalCase.from_dict(data))
    if not cases:
        raise ValueError(f"Dataset {path} contains no evaluation cases.")
    return cases


def load_models(path: str | Path) -> list[ModelConfig]:
    """Load model candidate configurations from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "models" in raw:
        items = raw["models"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Model config {path} must be a JSON list or an object with a 'models' key.")
    configs = [ModelConfig.from_dict(item) for item in items]
    if not configs:
        raise ValueError(f"Model config {path} contains no candidates.")
    return configs


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (0 to 100) for non-empty numeric lists."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def compute_call_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    config: ModelConfig,
) -> float:
    return (
        prompt_tokens * config.input_cost_per_1m_usd
        + completion_tokens * config.output_cost_per_1m_usd
    ) / 1_000_000.0


def run_eval(
    cases: list[EvalCase],
    models: list[ModelConfig],
    judge_config: ModelConfig | None = None,
    judge_threshold: float = 0.8,
) -> dict[str, Any]:
    """Run all model candidates against all evaluation cases and compute 3D Pareto frontier."""
    judge: LlmJudge | None = None
    if judge_config is not None:
        judge = LlmJudge(build_provider(judge_config), pass_threshold=judge_threshold)

    all_results: list[EvalResult] = []
    summaries: list[CandidateSummary] = []

    for model_cfg in models:
        provider = build_provider(model_cfg)
        candidate_results: list[EvalResult] = []

        for case in cases:
            try:
                resp = provider.complete(
                    prompt=case.prompt,
                    system_prompt=case.system_prompt or model_cfg.system_prompt,
                    case_id=case.id,
                )
                checks = run_deterministic_checks(case, resp.text, resp.latency_ms)
                total_weight = sum(c.weight for c in checks)
                passed_weight = sum(c.weight for c in checks if c.passed)
                det_score = (passed_weight / total_weight) if total_weight > 0 else 1.0
                det_passed = all(c.passed for c in checks)

                judge_score: float | None = None
                judge_rationale: str | None = None
                judge_passed = True
                if judge is not None:
                    judge_score, judge_passed, judge_rationale = judge.evaluate(case, resp.text)

                overall_passed = det_passed and judge_passed
                overall_score = (
                    (0.7 * det_score + 0.3 * judge_score)
                    if judge_score is not None
                    else det_score
                )
                cost_usd = compute_call_cost_usd(
                    resp.prompt_tokens, resp.completion_tokens, model_cfg
                )

                result = EvalResult(
                    case_id=case.id,
                    category=case.category,
                    candidate_name=model_cfg.name,
                    passed=overall_passed,
                    score=overall_score,
                    deterministic_passed=det_passed,
                    judge_score=judge_score,
                    judge_rationale=judge_rationale,
                    latency_ms=resp.latency_ms,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    cost_usd=cost_usd,
                    checks=checks,
                    response_text=resp.text,
                    error=None,
                )
            except ProviderError as exc:
                result = EvalResult(
                    case_id=case.id,
                    category=case.category,
                    candidate_name=model_cfg.name,
                    passed=False,
                    score=0.0,
                    deterministic_passed=False,
                    judge_score=None,
                    judge_rationale=None,
                    latency_ms=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    cost_usd=0.0,
                    checks=[],
                    response_text="",
                    error=str(exc),
                )

            candidate_results.append(result)
            all_results.append(result)

        latencies = [r.latency_ms for r in candidate_results if r.error is None]
        total_cases = len(candidate_results)
        passed_cases = sum(1 for r in candidate_results if r.passed)
        total_cost = sum(r.cost_usd for r in candidate_results)
        judge_scores = [r.judge_score for r in candidate_results if r.judge_score is not None]

        cat_totals: dict[str, int] = defaultdict(int)
        cat_passed: dict[str, int] = defaultdict(int)
        for r in candidate_results:
            cat_totals[r.category] += 1
            if r.passed:
                cat_passed[r.category] += 1
        category_accuracy = {
            cat: cat_passed[cat] / count for cat, count in sorted(cat_totals.items())
        }

        summary = CandidateSummary(
            name=model_cfg.name,
            provider=model_cfg.provider,
            model_id=model_cfg.model_id,
            total_cases=total_cases,
            passed_cases=passed_cases,
            accuracy=(passed_cases / total_cases) if total_cases else 0.0,
            mean_score=(
                sum(r.score for r in candidate_results) / total_cases if total_cases else 0.0
            ),
            mean_judge_score=(
                sum(judge_scores) / len(judge_scores) if judge_scores else None
            ),
            p50_latency_ms=percentile(latencies, 50.0) if latencies else None,
            p95_latency_ms=percentile(latencies, 95.0) if latencies else None,
            mean_latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
            total_prompt_tokens=sum(r.prompt_tokens for r in candidate_results),
            total_completion_tokens=sum(r.completion_tokens for r in candidate_results),
            cost_per_1k_usd=(total_cost / total_cases) * 1000.0 if total_cases else 0.0,
            error_count=sum(1 for r in candidate_results if r.error is not None),
            category_accuracy=category_accuracy,
        )
        summaries.append(summary)

    pareto_points: list[ParetoPoint] = compute_pareto_frontier(summaries)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(cases),
        "synthetic": any(m.provider.lower().strip() == "replay" for m in models)
        or any(bool(c.metadata.get("synthetic")) for c in cases),
        "judge_model": judge_config.name if judge_config is not None else None,
        "summaries": [s.to_dict() for s in summaries],
        "pareto_frontier": [p.to_dict() for p in pareto_points],
        "results": [r.to_dict() for r in all_results],
    }
