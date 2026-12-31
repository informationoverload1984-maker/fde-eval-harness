"""Tests for CFO ROI, payback period, break-even volume, and 3x3 sensitivity maths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fde_harness.models import RoiInputs
from fde_harness.roi import compute_roi, load_roi_inputs, render_roi_markdown


def _base_inputs(**overrides: object) -> RoiInputs:
    data = {
        "organisation_name": "Test Logistics UK",
        "currency": "GBP",
        "currency_symbol": "£",
        "fx_usd_to_currency": 0.80,
        "monthly_task_volume": 10000,
        "baseline_fte_hours_per_month": 1000.0,
        "loaded_hourly_rate": 30.0,
        "baseline_error_rate": 0.05,
        "avg_rework_cost_per_error": 20.0,
        "agent_accuracy": 0.90,
        "automation_rate": 0.80,
        "hitl_review_minutes_per_escalated_task": 6.0,
        "inference_cost_per_1k_usd": 0.50,
        "platform_monthly_cost": 1000.0,
        "fde_deployment_cost": 24000.0,
        "monthly_maintenance_cost": 500.0,
        "candidate_name": "grok-fast-api",
    }
    data.update(overrides)
    return RoiInputs.from_dict(data)


def test_roi_exact_hand_verified_maths() -> None:
    rep = compute_roi(_base_inputs())
    # Baseline: labour 1000*30=30,000; rework 10000*0.05*20=10,000 -> total 40,000/mo
    assert rep.baseline_labour_monthly == pytest.approx(30000.0)
    assert rep.baseline_rework_monthly == pytest.approx(10000.0)
    assert rep.baseline_total_monthly == pytest.approx(40000.0)

    # Post: automated=8000, manual=2000, escalated=800
    # manual labour=6000; hitl=800*6/60*30=2400; rework=(2000+800)*0.05*20=2800
    # inference=(8000/1000)*0.50*0.80=3.20; fixed=1500 -> total=12703.20/mo
    assert rep.post_manual_labour_monthly == pytest.approx(6000.0)
    assert rep.post_hitl_labour_monthly == pytest.approx(2400.0)
    assert rep.post_rework_monthly == pytest.approx(2800.0)
    assert rep.post_inference_monthly == pytest.approx(3.20)
    assert rep.post_fixed_ops_monthly == pytest.approx(1500.0)
    assert rep.post_total_monthly == pytest.approx(12703.20)

    expected_monthly_savings = 40000.0 - 12703.20
    assert rep.monthly_net_savings == pytest.approx(expected_monthly_savings)
    assert rep.payback_months == pytest.approx(24000.0 / expected_monthly_savings)
    assert len(rep.sensitivity_matrix) == 9
    assert rep.break_even_monthly_volume is not None and rep.break_even_monthly_volume > 0


def test_roi_zero_automation_matches_baseline_plus_fixed_ops() -> None:
    rep = compute_roi(_base_inputs(automation_rate=0.0, platform_monthly_cost=0.0, monthly_maintenance_cost=0.0))
    assert rep.post_total_monthly == pytest.approx(rep.baseline_total_monthly)
    assert rep.monthly_net_savings == pytest.approx(0.0)
    assert rep.payback_months is None
    assert rep.break_even_monthly_volume is None


def test_roi_negative_savings_returns_no_payback() -> None:
    rep = compute_roi(_base_inputs(platform_monthly_cost=50000.0))
    assert rep.monthly_net_savings < 0
    assert rep.payback_months is None
    md = render_roi_markdown(rep)
    assert "No payback" in md


def test_roi_validates_bounds() -> None:
    with pytest.raises(ValueError):
        compute_roi(_base_inputs(monthly_task_volume=0))
    with pytest.raises(ValueError):
        compute_roi(_base_inputs(agent_accuracy=1.2))


def test_load_roi_inputs_overrides_from_eval_results(tmp_path: Path) -> None:
    cfg_path = tmp_path / 'roi.json'
    eval_path = tmp_path / 'eval.json'
    cfg_path.write_text(json.dumps(_base_inputs().to_dict()), encoding='utf-8')
    eval_payload = {
        "summaries": [{"name": "cand-x", "accuracy": 0.95, "cost_per_1k_usd": 0.42}],
        "pareto_frontier": [{"candidate_name": "cand-x", "is_frontier": True}],
    }
    eval_path.write_text(json.dumps(eval_payload), encoding='utf-8')
    loaded = load_roi_inputs(cfg_path, eval_results_path=eval_path, candidate_name="cand-x")
    assert loaded.candidate_name == "cand-x"
    assert loaded.agent_accuracy == pytest.approx(0.95)
    assert loaded.inference_cost_per_1k_usd == pytest.approx(0.42)
