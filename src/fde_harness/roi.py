"""Enterprise CFO ROI, payback period, break-even volume, and 3x3 sensitivity model."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

from fde_harness.models import RoiInputs, RoiReport, SensitivityCell
from fde_harness.pareto import normalise_pareto


SYNTHETIC_BANNER = "Synthetic demonstration data: illustrative figures only, not measured production results."


def synthetic_banner(inputs: dict[str, Any], eval_data: dict[str, Any] | None = None) -> str | None:
    """Return the demonstration notice for explicitly or automatically detected sample data."""
    configured = inputs.get("synthetic")
    if configured is not None:
        return SYNTHETIC_BANNER if configured else None
    evaluation = eval_data or {}
    detected = (
        inputs.get("organisation_name") == "Thames Valley Retail Logistics Ltd"
        or bool(evaluation.get("synthetic"))
        or any(s.get("provider") == "replay" for s in evaluation.get("summaries", []))
    )
    return SYNTHETIC_BANNER if detected else None


def _validate_inputs(inputs: RoiInputs) -> None:
    if inputs.monthly_task_volume <= 0:
        raise ValueError("monthly_task_volume must be positive.")
    if inputs.baseline_fte_hours_per_month < 0:
        raise ValueError("baseline_fte_hours_per_month cannot be negative.")
    if inputs.loaded_hourly_rate < 0:
        raise ValueError("loaded_hourly_rate cannot be negative.")
    if not (0.0 <= inputs.baseline_error_rate <= 1.0):
        raise ValueError("baseline_error_rate must be between 0.0 and 1.0.")
    if not (0.0 <= inputs.agent_accuracy <= 1.0):
        raise ValueError("agent_accuracy must be between 0.0 and 1.0.")
    if not (0.0 <= inputs.automation_rate <= 1.0):
        raise ValueError("automation_rate must be between 0.0 and 1.0.")
    if inputs.fx_usd_to_currency <= 0:
        raise ValueError("fx_usd_to_currency must be positive.")


def _compute_core(inputs: RoiInputs) -> dict[str, Any]:
    baseline_labour_monthly = inputs.baseline_fte_hours_per_month * inputs.loaded_hourly_rate
    baseline_errors_monthly = inputs.monthly_task_volume * inputs.baseline_error_rate
    baseline_rework_monthly = baseline_errors_monthly * inputs.avg_rework_cost_per_error
    baseline_total_monthly = baseline_labour_monthly + baseline_rework_monthly

    automated_tasks = inputs.monthly_task_volume * inputs.automation_rate
    manual_tasks = inputs.monthly_task_volume - automated_tasks
    escalated_tasks = automated_tasks * (1.0 - inputs.agent_accuracy)

    post_manual_labour_monthly = baseline_labour_monthly * (1.0 - inputs.automation_rate)
    hitl_hours = (escalated_tasks * inputs.hitl_review_minutes_per_escalated_task) / 60.0
    post_hitl_labour_monthly = hitl_hours * inputs.loaded_hourly_rate

    post_errors_monthly = (manual_tasks + escalated_tasks) * inputs.baseline_error_rate
    post_rework_monthly = post_errors_monthly * inputs.avg_rework_cost_per_error

    post_inference_monthly = (
        (automated_tasks / 1000.0) * inputs.inference_cost_per_1k_usd * inputs.fx_usd_to_currency
    )
    post_fixed_ops_monthly = inputs.platform_monthly_cost + inputs.monthly_maintenance_cost
    post_total_monthly = (
        post_manual_labour_monthly
        + post_hitl_labour_monthly
        + post_rework_monthly
        + post_inference_monthly
        + post_fixed_ops_monthly
    )

    monthly_net_savings = baseline_total_monthly - post_total_monthly
    gross_annual_savings = (
        baseline_total_monthly
        - (post_manual_labour_monthly + post_hitl_labour_monthly + post_rework_monthly)
    ) * 12.0
    steady_state_annual_net_savings = monthly_net_savings * 12.0
    year1_net_savings = steady_state_annual_net_savings - inputs.fde_deployment_cost
    total_year1_investment = (
        inputs.fde_deployment_cost + (post_inference_monthly + post_fixed_ops_monthly) * 12.0
    )

    payback_months: float | None = None
    if monthly_net_savings > 0:
        payback_months = inputs.fde_deployment_cost / monthly_net_savings

    roi_12m_pct = (
        (year1_net_savings / total_year1_investment) * 100.0
        if total_year1_investment > 0
        else 0.0
    )

    per_task_baseline = baseline_total_monthly / inputs.monthly_task_volume
    per_task_variable_post = (
        post_manual_labour_monthly
        + post_hitl_labour_monthly
        + post_rework_monthly
        + post_inference_monthly
    ) / inputs.monthly_task_volume
    unit_savings = per_task_baseline - per_task_variable_post

    break_even_monthly_volume: int | None = None
    if unit_savings > 0:
        break_even_monthly_volume = (
            0 if post_fixed_ops_monthly == 0 else math.ceil(post_fixed_ops_monthly / unit_savings)
        )

    return {
        "baseline_labour_monthly": baseline_labour_monthly,
        "baseline_rework_monthly": baseline_rework_monthly,
        "baseline_total_monthly": baseline_total_monthly,
        "baseline_total_annual": baseline_total_monthly * 12.0,
        "post_manual_labour_monthly": post_manual_labour_monthly,
        "post_hitl_labour_monthly": post_hitl_labour_monthly,
        "post_rework_monthly": post_rework_monthly,
        "post_inference_monthly": post_inference_monthly,
        "post_fixed_ops_monthly": post_fixed_ops_monthly,
        "post_total_monthly": post_total_monthly,
        "post_total_annual": post_total_monthly * 12.0,
        "monthly_net_savings": monthly_net_savings,
        "gross_annual_savings": gross_annual_savings,
        "steady_state_annual_net_savings": steady_state_annual_net_savings,
        "year1_net_savings": year1_net_savings,
        "total_year1_investment": total_year1_investment,
        "payback_months": payback_months,
        "roi_12m_pct": roi_12m_pct,
        "break_even_monthly_volume": break_even_monthly_volume,
    }


def compute_roi(inputs: RoiInputs) -> RoiReport:
    """Compute baseline vs post-deployment costs, payback, break-even, and 3x3 sensitivity."""
    _validate_inputs(inputs)
    core = _compute_core(inputs)

    acc_levels = [
        round(max(0.50, inputs.agent_accuracy - 0.10), 4),
        inputs.agent_accuracy,
        round(min(0.99, inputs.agent_accuracy + 0.05), 4),
    ]
    adopt_levels = [
        round(max(0.10, inputs.automation_rate - 0.20), 4),
        inputs.automation_rate,
        round(min(0.98, inputs.automation_rate + 0.10), 4),
    ]

    sensitivity: list[SensitivityCell] = []
    for acc in acc_levels:
        for adopt in adopt_levels:
            scenario = replace(inputs, agent_accuracy=acc, automation_rate=adopt)
            sc = _compute_core(scenario)
            sensitivity.append(
                SensitivityCell(
                    accuracy=acc,
                    adoption=adopt,
                    year1_net_savings=sc["year1_net_savings"],
                    steady_state_annual_net_savings=sc["steady_state_annual_net_savings"],
                    payback_months=sc["payback_months"],
                    roi_12m_pct=sc["roi_12m_pct"],
                )
            )

    return RoiReport(
        inputs=inputs,
        sensitivity_matrix=sensitivity,
        **core,
    )


def load_roi_inputs(
    config_path: str | Path,
    eval_results_path: str | Path | None = None,
    candidate_name: str | None = None,
) -> RoiInputs:
    """Load CFO ROI config JSON, optionally overriding accuracy and cost from eval results."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if eval_results_path is not None:
        eval_data = json.loads(Path(eval_results_path).read_text(encoding="utf-8"))
        summaries = eval_data.get("summaries", [])
        if not summaries:
            raise ValueError(f"No candidate summaries found in {eval_results_path}.")
        chosen: dict[str, Any] | None = None
        if candidate_name:
            for item in summaries:
                if item.get("name") == candidate_name:
                    chosen = item
                    break
            if chosen is None:
                available = [s.get("name") for s in summaries]
                raise ValueError(f"Candidate {candidate_name!r} not found in eval results. Available: {available}")
        else:
            normalised = normalise_pareto(eval_data)
            frontier = [p["candidate_name"] for p in normalised if p.get("is_frontier")]
            if normalised and not frontier:
                raise ValueError("No eligible Pareto frontier candidate found in eval results.")
            if frontier:
                chosen = next((s for s in summaries if s.get("name") == frontier[0]), summaries[0])
            else:
                chosen = summaries[0]
        raw["agent_accuracy"] = float(chosen["accuracy"])
        raw["inference_cost_per_1k_usd"] = float(chosen["cost_per_1k_usd"])
        raw["candidate_name"] = str(chosen["name"])
        if raw.get("synthetic") is None and synthetic_banner({}, eval_data):
            raw["synthetic"] = True
    return RoiInputs.from_dict(raw)


def _fmt_money(amount: float, symbol: str) -> str:
    sign = "-" if amount < 0 else ""
    return f"{sign}{symbol}{abs(amount):,.2f}"


def render_roi_markdown(report: RoiReport) -> str:
    """Render a concise, CFO-ready Markdown report from a RoiReport."""
    inp = report.inputs
    sym = inp.currency_symbol
    payback_str = (
        f"{report.payback_months:.2f} months"
        if report.payback_months is not None
        else "No payback (negative monthly savings)"
    )
    breakeven_str = (
        f"{report.break_even_monthly_volume:,} tasks / month"
        if report.break_even_monthly_volume is not None
        else "Not achievable at current unit economics"
    )

    lines = [
        f"# CFO ROI and Payback Analysis: {inp.organisation_name}",
        "",
        *([f"**{banner}**", ""] if (banner := synthetic_banner(inp.to_dict())) else []),
        f"**Candidate Evaluated:** `{inp.candidate_name}`  ",
        f"**Currency:** {inp.currency} (FX: 1 USD = {inp.fx_usd_to_currency:.4f} {inp.currency})  ",
        f"**Monthly Volume:** {inp.monthly_task_volume:,} tasks  ",
        f"**Agent Accuracy:** {inp.agent_accuracy * 100:.1f}% | **Automation Rate:** {inp.automation_rate * 100:.1f}%",
        "",
        "## Executive Financial Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Baseline Annual Cost | {_fmt_money(report.baseline_total_annual, sym)} |",
        f"| Post-Deployment Annual Run-Rate Cost | {_fmt_money(report.post_total_annual, sym)} |",
        f"| Gross Annual Operational Savings (Labour + Rework) | {_fmt_money(report.gross_annual_savings, sym)} |",
        f"| Steady-State Annual Net Savings | {_fmt_money(report.steady_state_annual_net_savings, sym)} |",
        f"| One-Off FDE Integration and Deployment Cost | {_fmt_money(inp.fde_deployment_cost, sym)} |",
        f"| Year 1 Net Savings (after FDE Deployment) | {_fmt_money(report.year1_net_savings, sym)} |",
        f"| Payback Period | {payback_str} |",
        f"| 12-Month ROI | {report.roi_12m_pct:.1f}% |",
        f"| Steady-State Break-Even Volume | {breakeven_str} |",
        "",
        "## Monthly Cost Breakdown",
        "",
        "| Cost Line | Baseline (Monthly) | Post-Deployment (Monthly) |",
        "| --- | ---: | ---: |",
        f"| Manual Operations Labour | {_fmt_money(report.baseline_labour_monthly, sym)} | {_fmt_money(report.post_manual_labour_monthly, sym)} |",
        f"| Human-in-the-Loop Escalation Review | {_fmt_money(0.0, sym)} | {_fmt_money(report.post_hitl_labour_monthly, sym)} |",
        f"| Error Rework Cost | {_fmt_money(report.baseline_rework_monthly, sym)} | {_fmt_money(report.post_rework_monthly, sym)} |",
        f"| Model Inference Cost | {_fmt_money(0.0, sym)} | {_fmt_money(report.post_inference_monthly, sym)} |",
        f"| Platform and Maintenance Fixed Ops | {_fmt_money(0.0, sym)} | {_fmt_money(report.post_fixed_ops_monthly, sym)} |",
        f"| **Total Monthly Cost** | **{_fmt_money(report.baseline_total_monthly, sym)}** | **{_fmt_money(report.post_total_monthly, sym)}** |",
        "",
        "## 3x3 Sensitivity Matrix (Accuracy vs Adoption)",
        "",
        "| Agent Accuracy | Adoption Rate | Year 1 Net Savings | Payback (Months) | 12-Month ROI |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in report.sensitivity_matrix:
        pb = f"{cell.payback_months:.2f}" if cell.payback_months is not None else "N/A"
        lines.append(
            f"| {cell.accuracy * 100:.1f}% | {cell.adoption * 100:.1f}% | "
            f"{_fmt_money(cell.year1_net_savings, sym)} | {pb} | {cell.roi_12m_pct:.1f}% |"
        )

    return "\n".join(lines) + "\n"
