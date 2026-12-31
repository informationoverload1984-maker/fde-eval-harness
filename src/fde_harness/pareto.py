"""Exact 3D Pareto frontier dominance scorer across accuracy, p95 latency, and cost."""

from __future__ import annotations

import math
from typing import Any

from fde_harness.models import CandidateSummary, ParetoPoint


def exclusion_reason(candidate: CandidateSummary) -> str | None:
    """Return why a candidate is ineligible for the Pareto frontier, if applicable."""
    all_errors = candidate.total_cases > 0 and candidate.error_count >= candidate.total_cases
    if candidate.accuracy <= 0.0 or all_errors:
        return "Excluded (0% accuracy / provider errors)"
    if candidate.p95_latency_ms is None:
        return "Excluded (latency unavailable)"
    return None


def normalise_pareto(eval_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply eligibility rules to saved results, including files from earlier versions."""
    summaries = {s["name"]: s for s in eval_data.get("summaries", [])}
    result: list[dict[str, Any]] = []
    for original in eval_data.get("pareto_frontier", []):
        p = dict(original)
        summary = summaries.get(p["candidate_name"], {})
        reason = p.get("excluded_reason")
        total = int(summary.get("total_cases", 0))
        errors = int(summary.get("provider_error_count", summary.get("error_count", 0)))
        all_errors = total > 0 and errors >= total
        if all_errors:
            p["p95_latency_ms"] = None
        if not reason:
            if float(p["accuracy"]) <= 0.0 or all_errors:
                reason = "Excluded (0% accuracy / provider errors)"
            elif p.get("p95_latency_ms") is None:
                reason = "Excluded (latency unavailable)"
        p["excluded_reason"] = reason
        if reason:
            p["is_frontier"] = False
            p["dominated_by"] = []
        result.append(p)

    excluded = {p["candidate_name"] for p in result if p["excluded_reason"]}
    for p in result:
        old = list(p.get("dominated_by", []))
        new = [name for name in old if name not in excluded]
        p["dominated_by"] = new
        if old and not new and not p["excluded_reason"]:
            p["is_frontier"] = True
    return result


def point_from_dict(p: dict[str, Any]) -> ParetoPoint:
    latency = p.get("p95_latency_ms")
    return ParetoPoint(
        candidate_name=p["candidate_name"],
        accuracy=float(p["accuracy"]),
        p95_latency_ms=float(latency) if latency is not None else None,
        cost_per_1k_usd=float(p["cost_per_1k_usd"]),
        is_frontier=bool(p["is_frontier"]) and not p.get("excluded_reason"),
        dominated_by=list(p.get("dominated_by", [])),
        excluded_reason=p.get("excluded_reason"),
    )


def _dominates(a: CandidateSummary, b: CandidateSummary, eps: float = 1e-9) -> bool:
    """Return True iff candidate A Pareto-dominates candidate B.

    Objectives:
    - accuracy: maximise
    - p95_latency_ms: minimise
    - cost_per_1k_usd: minimise
    """
    if exclusion_reason(a) or exclusion_reason(b):
        return False
    if a.p95_latency_ms is None or b.p95_latency_ms is None:
        return False
    no_worse = (
        a.accuracy >= b.accuracy - eps
        and a.p95_latency_ms <= b.p95_latency_ms + eps
        and a.cost_per_1k_usd <= b.cost_per_1k_usd + eps
    )
    strictly_better = (
        a.accuracy > b.accuracy + eps
        or a.p95_latency_ms < b.p95_latency_ms - eps
        or a.cost_per_1k_usd < b.cost_per_1k_usd - eps
    )
    return no_worse and strictly_better


def compute_pareto_frontier(summaries: list[CandidateSummary]) -> list[ParetoPoint]:
    """Classify each candidate as on the 3D Pareto frontier or dominated."""
    points: list[ParetoPoint] = []
    for candidate in summaries:
        reason = exclusion_reason(candidate)
        dominators = [] if reason else [
            other.name
            for other in summaries
            if other.name != candidate.name and _dominates(other, candidate)
        ]
        points.append(
            ParetoPoint(
                candidate_name=candidate.name,
                accuracy=candidate.accuracy,
                p95_latency_ms=candidate.p95_latency_ms,
                cost_per_1k_usd=candidate.cost_per_1k_usd,
                is_frontier=reason is None and len(dominators) == 0,
                dominated_by=sorted(dominators),
                excluded_reason=reason,
            )
        )

    points.sort(
        key=lambda p: (
            not p.is_frontier,
            p.excluded_reason is not None,
            -p.accuracy,
            p.cost_per_1k_usd,
            p.p95_latency_ms if p.p95_latency_ms is not None else math.inf,
            p.candidate_name,
        )
    )
    return points


def format_pareto_markdown(points: list[ParetoPoint]) -> str:
    """Render a clean Markdown table of 3D Pareto frontier results."""
    lines = [
        "| Candidate | Accuracy | p95 Latency (ms) | Cost / 1k Tasks (USD) | Status | Dominated By |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for p in points:
        status = p.excluded_reason or ("FRONTIER" if p.is_frontier else "Dominated")
        dom = ", ".join(p.dominated_by) if p.dominated_by else "None"
        latency = f"{p.p95_latency_ms:.1f}" if p.p95_latency_ms is not None else "N/A"
        lines.append(
            f"| `{p.candidate_name}` | {p.accuracy * 100:.1f}% | "
            f"{latency} | ${p.cost_per_1k_usd:.3f} | {status} | {dom} |"
        )
    return "\n".join(lines)


def format_pareto_ascii(points: list[ParetoPoint]) -> str:
    """Render a compact terminal-friendly ASCII summary table."""
    header = f"{'Candidate':<24} {'Acc':>7} {'p95 ms':>9} {'$/1k':>9} {'Status':<11} {'Dominated By'}"
    sep = "-" * len(header)
    rows = [header, sep]
    for p in points:
        status = "excluded" if p.excluded_reason else ("FRONTIER" if p.is_frontier else "dominated")
        dom = p.excluded_reason or (", ".join(p.dominated_by) if p.dominated_by else "-")
        latency = f"{p.p95_latency_ms:.1f}" if p.p95_latency_ms is not None else "N/A"
        rows.append(
            f"{p.candidate_name:<24} {p.accuracy * 100:>6.1f}% {latency:>9} "
            f"{p.cost_per_1k_usd:>9.3f} {status:<11} {dom}"
        )
    return "\n".join(rows)
