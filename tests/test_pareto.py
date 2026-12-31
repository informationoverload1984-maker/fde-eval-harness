"""Tests for 3D Pareto frontier dominance edge cases."""

from __future__ import annotations

from fde_harness.models import CandidateSummary
from fde_harness.pareto import compute_pareto_frontier, format_pareto_ascii, format_pareto_markdown


def _summary(name: str, acc: float, p95: float, cost: float) -> CandidateSummary:
    return CandidateSummary(
        name=name,
        provider="replay",
        model_id=name,
        total_cases=10,
        passed_cases=int(acc * 10),
        accuracy=acc,
        mean_score=acc,
        mean_judge_score=None,
        p50_latency_ms=p95 * 0.8,
        p95_latency_ms=p95,
        mean_latency_ms=p95 * 0.85,
        total_prompt_tokens=1000,
        total_completion_tokens=200,
        cost_per_1k_usd=cost,
        error_count=0,
    )


def test_pareto_identifies_frontier_and_dominated_points() -> None:
    summaries = [
        _summary("fast-cheap", 0.75, 180.0, 0.08),
        _summary("balanced", 0.92, 500.0, 0.30),
        _summary("dominated-mid", 0.85, 1200.0, 0.45),
        _summary("max-acc", 1.00, 1400.0, 2.10),
    ]
    points = compute_pareto_frontier(summaries)
    by_name = {p.candidate_name: p for p in points}
    assert by_name["fast-cheap"].is_frontier is True
    assert by_name["balanced"].is_frontier is True
    assert by_name["max-acc"].is_frontier is True
    assert by_name["dominated-mid"].is_frontier is False
    assert by_name["dominated-mid"].dominated_by == ["balanced"]


def test_pareto_exact_ties_do_not_dominate_each_other() -> None:
    summaries = [
        _summary("twin-a", 0.90, 400.0, 0.25),
        _summary("twin-b", 0.90, 400.0, 0.25),
    ]
    points = compute_pareto_frontier(summaries)
    assert all(p.is_frontier for p in points)
    assert all(p.dominated_by == [] for p in points)


def test_pareto_equal_on_two_better_on_one_dominates() -> None:
    summaries = [
        _summary("better-cost", 0.90, 400.0, 0.20),
        _summary("worse-cost", 0.90, 400.0, 0.25),
    ]
    points = compute_pareto_frontier(summaries)
    by_name = {p.candidate_name: p for p in points}
    assert by_name["better-cost"].is_frontier is True
    assert by_name["worse-cost"].is_frontier is False
    assert by_name["worse-cost"].dominated_by == ["better-cost"]


def test_pareto_formatters_render_tables() -> None:
    points = compute_pareto_frontier([_summary("solo", 0.95, 320.0, 0.50)])
    md = format_pareto_markdown(points)
    asc = format_pareto_ascii(points)
    assert "FRONTIER" in md and "| `solo` |" in md
    assert "FRONTIER" in asc and "solo" in asc
