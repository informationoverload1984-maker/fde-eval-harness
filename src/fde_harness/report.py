"""Board-ready executive report combining evaluation, 3D Pareto frontier, and CFO ROI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fde_harness.html_report import render_executive_html
from fde_harness.pareto import format_pareto_markdown, normalise_pareto, point_from_dict
from fde_harness.roi import synthetic_banner


def _fmt_money(amount: float, symbol: str) -> str:
    sign = "-" if amount < 0 else ""
    return f"{sign}{symbol}{abs(amount):,.2f}"


def build_executive_report(
    eval_data: dict[str, Any],
    roi_data: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Combine evaluation JSON and CFO ROI JSON into Markdown and consolidated JSON."""
    pareto_points = [point_from_dict(p) for p in normalise_pareto(eval_data)]
    frontier_names = [p.candidate_name for p in pareto_points if p.is_frontier]
    dominated_names = [p.candidate_name for p in pareto_points if not p.is_frontier and not p.excluded_reason]
    excluded_names = [p.candidate_name for p in pareto_points if p.excluded_reason]

    roi_inputs = roi_data["inputs"]
    roi_base = roi_data["baseline"]
    roi_post = roi_data["post_deployment"]
    roi_sum = roi_data["summary"]
    sym = roi_inputs.get("currency_symbol", "£")
    org = roi_inputs.get("organisation_name", "Enterprise Operations")
    chosen_candidate = roi_inputs.get("candidate_name", "selected-candidate")
    total_cases = eval_data.get("total_cases", 0)
    agent_acc_pct = float(roi_inputs["agent_accuracy"]) * 100.0
    inf_cost_1k = float(roi_inputs["inference_cost_per_1k_usd"])
    yr1_net = float(roi_sum["year1_net_savings"])
    fde_dep = float(roi_inputs["fde_deployment_cost"])
    roi_pct = float(roi_sum["roi_12m_pct"])
    steady_net = float(roi_sum["steady_state_annual_net_savings"])

    payback = roi_sum.get("payback_months")
    payback_str = f"{payback:.2f} months" if payback is not None else "No payback"
    breakeven = roi_sum.get("break_even_monthly_volume")
    breakeven_str = f"{breakeven:,} tasks/month" if breakeven is not None else "N/A"

    summaries = eval_data.get("summaries", [])
    categories: list[str] = sorted(
        {cat for s in summaries for cat in s.get("category_accuracy", {}).keys()}
    )
    chosen_point = next((p for p in pareto_points if p.candidate_name == chosen_candidate), None)
    selection_label = (
        "Selected Candidate (not on Pareto frontier)"
        if chosen_point is not None and not chosen_point.is_frontier
        else "Recommended Deployment Candidate"
    )
    frontier_display = ", ".join(f"`{n}`" for n in frontier_names) if frontier_names else "None"
    dominated_display = ", ".join(f"`{n}`" for n in dominated_names) if dominated_names else "None"

    lines = [
        f"# Forward Deployed AI Executive Evaluation and ROI Brief: {org}",
        "",
        *([f"**{banner}**", ""] if (banner := synthetic_banner(roi_inputs, eval_data)) else []),
        f"**Dataset Size:** {total_cases} operational cases  ",
        f"**Candidates Benchmarked:** {len(summaries)}  ",
        f"**{selection_label}:** `{chosen_candidate}`  ",
        f"**Pareto Frontier Winners:** {frontier_display}",
        "",
        "## 1. Decision Summary",
        "",
        f"- **Selected architecture:** `{chosen_candidate}` achieves {agent_acc_pct:.1f}% deterministic pass rate at ${inf_cost_1k:.3f} per 1,000 tasks.",
        f"- **Financial impact:** Year 1 net savings of {_fmt_money(yr1_net, sym)} (after {_fmt_money(fde_dep, sym)} one-off FDE deployment), with payback in **{payback_str}** and **{roi_pct:.1f}%** 12-month ROI.",
        f"- **Steady-state run-rate:** {_fmt_money(steady_net, sym)} annual net savings; break-even volume is {breakeven_str}.",
        f"- **Dominated candidates eliminated:** {dominated_display}.",
        *([f"- **Excluded candidates:** {', '.join(excluded_names)}."] if excluded_names else []),
        "",
        "## 2. 3D Pareto Frontier (Accuracy vs p95 Latency vs Cost)",
        "",
        format_pareto_markdown(pareto_points),
        "",
        "## 3. Category Accuracy Breakdown",
        "",
    ]

    if categories:
        header = "| Candidate | " + " | ".join(categories) + " |"
        sep = "| --- | " + " | ".join("---:" for _ in categories) + " |"
        lines.extend([header, sep])
        for s in summaries:
            s_name = s["name"]
            cat_map = s.get("category_accuracy", {})
            vals = [f"{cat_map.get(c, 0.0) * 100:.1f}%" for c in categories]
            lines.append(f"| `{s_name}` | " + " | ".join(vals) + " |")
        lines.append("")

    base_m = float(roi_base["total_monthly"])
    post_m = float(roi_post["total_monthly"])
    base_a = float(roi_base["total_annual"])
    post_a = float(roi_post["total_annual"])
    base_r = float(roi_base["rework_monthly"])
    post_r = float(roi_post["rework_monthly"])
    post_i = float(roi_post["inference_monthly"])

    lines.extend([
        "## 4. CFO Financial Case",
        "",
        "| Financial Metric | Baseline | Post-Deployment |",
        "| --- | ---: | ---: |",
        f"| Monthly Operations Cost | {_fmt_money(base_m, sym)} | {_fmt_money(post_m, sym)} |",
        f"| Annual Operations Cost | {_fmt_money(base_a, sym)} | {_fmt_money(post_a, sym)} |",
        f"| Monthly Error Rework | {_fmt_money(base_r, sym)} | {_fmt_money(post_r, sym)} |",
        f"| Monthly Inference Spend | {_fmt_money(0.0, sym)} | {_fmt_money(post_i, sym)} |",
        "",
        "## 5. Sensitivity Matrix (Year 1 Net Savings and Payback)",
        "",
        "| Accuracy | Adoption | Year 1 Net Savings | Payback (Months) | 12-Month ROI |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for cell in roi_data.get("sensitivity_matrix", []):
        c_pb = cell.get("payback_months")
        pb = f"{c_pb:.2f}" if c_pb is not None else "N/A"
        c_acc = float(cell["accuracy"]) * 100.0
        c_adopt = float(cell["adoption"]) * 100.0
        c_net = float(cell["year1_net_savings"])
        c_roi = float(cell["roi_12m_pct"])
        lines.append(f"| {c_acc:.1f}% | {c_adopt:.1f}% | {_fmt_money(c_net, sym)} | {pb} | {c_roi:.1f}% |")

    markdown = "\n".join(lines) + "\n"
    consolidated = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "organisation_name": org,
        "selected_candidate": chosen_candidate,
        "frontier_candidates": frontier_names,
        "dominated_candidates": dominated_names,
        "excluded_candidates": excluded_names,
        "synthetic_banner": synthetic_banner(roi_inputs, eval_data),
        "eval": eval_data,
        "roi": roi_data,
    }
    return markdown, consolidated


def write_executive_report(
    eval_results_path: str | Path,
    roi_json_path: str | Path,
    out_md_path: str | Path,
    out_json_path: str | Path | None = None,
    out_html_path: str | Path | None = None,
) -> tuple[str, dict[str, Any]]:
    eval_data = json.loads(Path(eval_results_path).read_text(encoding="utf-8"))
    roi_data = json.loads(Path(roi_json_path).read_text(encoding="utf-8"))
    md, consolidated = build_executive_report(eval_data, roi_data)
    out_md = Path(out_md_path)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    if out_json_path is not None:
        out_json = Path(out_json_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(consolidated, indent=2) + "\n", encoding="utf-8")
    if out_html_path is not None:
        out_html = Path(out_html_path)
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_executive_html(eval_data, roi_data), encoding="utf-8")
    return md, consolidated
