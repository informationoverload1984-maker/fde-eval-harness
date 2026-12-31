"""Self-contained dark-navy (#07111F) JAXA/Kubrick blueprint HTML executive dashboard."""

from __future__ import annotations

import html
import json
import math
from typing import Any

from fde_harness.pareto import normalise_pareto
from fde_harness.roi import synthetic_banner


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _fmt_money(amount: float, symbol: str) -> str:
    sign = "-" if amount < 0 else ""
    return f"{sign}{symbol}{abs(amount):,.2f}"


def _build_pareto_svg(
    summaries: list[dict[str, Any]],
    pareto_points: list[dict[str, Any]],
    selected_candidate: str,
) -> str:
    """Render a 3D-annotated SVG Pareto frontier chart (X=p95 latency, Y=accuracy, R=cost/1k)."""
    width = 820
    height = 430
    pad_left = 74
    pad_right = 56
    pad_top = 42
    pad_bottom = 64
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    by_name = {s["name"]: s for s in summaries}
    if not pareto_points:
        return '<svg viewBox="0 0 820 200" width="100%"><text x="20" y="40" fill="#94A3B8">No candidates</text></svg>'

    plotted = [p for p in pareto_points if p.get("p95_latency_ms") is not None]
    latencies = [float(p["p95_latency_ms"]) for p in plotted]
    accuracies = [float(p["accuracy"]) * 100.0 for p in plotted]
    costs = [float(p["cost_per_1k_usd"]) for p in plotted]

    max_lat = max(latencies) if latencies else 1000.0
    x_max = max(500.0, math.ceil((max_lat * 1.18) / 100.0) * 100.0)
    x_min = 0.0

    min_acc = min(accuracies) if accuracies else 50.0
    y_min = max(0.0, math.floor((min_acc - 10.0) / 10.0) * 10.0)
    y_max = 104.0

    max_cost = max(costs) if costs else 1.0

    def x_px(lat: float) -> float:
        return pad_left + ((lat - x_min) / max(1e-9, x_max - x_min)) * plot_w

    def y_px(acc_pct: float) -> float:
        return pad_top + plot_h - ((acc_pct - y_min) / max(1e-9, y_max - y_min)) * plot_h

    def radius_px(cost: float) -> float:
        if max_cost <= 0:
            return 14.0
        ratio = math.sqrt(max(0.0, cost) / max_cost)
        return 11.0 + ratio * 17.0

    parts: list[str] = [
        f'<svg id="pareto-svg" viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="3D Pareto Frontier Chart">',
        "  <defs>",
        '    <pattern id="bp-grid" width="24" height="24" patternUnits="userSpaceOnUse">',
        '      <path d="M 24 0 L 0 0 0 24" fill="none" stroke="rgba(56,189,248,0.08)" stroke-width="1"/>',
        "    </pattern>",
        '    <filter id="cyan-glow" x="-40%" y="-40%" width="180%" height="180%">',
        '      <feGaussianBlur stdDeviation="3.5" result="blur"/>',
        '      <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>',
        "    </filter>",
        "  </defs>",
        f'  <rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" fill="url(#bp-grid)" stroke="rgba(56,189,248,0.28)" stroke-width="1"/>',
    ]

    # Y-axis gridlines and ticks (accuracy %)
    y_step = 10 if (y_max - y_min) <= 60 else 20
    tick_val = math.ceil(y_min / y_step) * y_step
    while tick_val <= 100:
        yy = y_px(float(tick_val))
        parts.append(
            f'  <line x1="{pad_left}" y1="{yy:.1f}" x2="{pad_left + plot_w}" y2="{yy:.1f}" stroke="rgba(56,189,248,0.14)" stroke-dasharray="3 4"/>'
        )
        parts.append(
            f'  <text x="{pad_left - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="#94A3B8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">{tick_val}%</text>'
        )
        tick_val += y_step

    # X-axis gridlines and ticks (p95 latency ms)
    x_ticks = 5
    for i in range(x_ticks + 1):
        val = x_min + (x_max - x_min) * (i / x_ticks)
        xx = x_px(val)
        parts.append(
            f'  <line x1="{xx:.1f}" y1="{pad_top}" x2="{xx:.1f}" y2="{pad_top + plot_h}" stroke="rgba(56,189,248,0.12)" stroke-dasharray="3 4"/>'
        )
        parts.append(
            f'  <text x="{xx:.1f}" y="{pad_top + plot_h + 22}" text-anchor="middle" fill="#94A3B8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">{int(round(val))} ms</text>'
        )

    # Axis titles
    parts.append(
        f'  <text x="{pad_left + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" fill="#38BDF8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11" letter-spacing="1.2">P95 LATENCY (MS, LOWER IS BETTER)</text>'
    )
    parts.append(
        f'  <text x="18" y="{pad_top + plot_h / 2:.1f}" text-anchor="middle" fill="#38BDF8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11" letter-spacing="1.2" transform="rotate(-90 18 {pad_top + plot_h / 2:.1f})">ACCURACY (%, HIGHER IS BETTER)</text>'
    )

    # Frontier dashed polyline ordered by latency ascending
    frontier_pts = sorted(
        [p for p in plotted if p.get("is_frontier") and not p.get("excluded_reason")],
        key=lambda item: (float(item["p95_latency_ms"]), -float(item["accuracy"])),
    )
    if len(frontier_pts) >= 2:
        coords = " ".join(
            f"{x_px(float(p['p95_latency_ms'])):.1f},{y_px(float(p['accuracy']) * 100.0):.1f}"
            for p in frontier_pts
        )
        parts.append(
            f'  <polyline points="{coords}" fill="none" stroke="#38BDF8" stroke-width="2" stroke-dasharray="7 5" opacity="0.85"/>'
        )

    # Nodes and blueprint callout badges
    for p in plotted:
        name = str(p["candidate_name"])
        acc_pct = float(p["accuracy"]) * 100.0
        lat_ms = float(p["p95_latency_ms"])
        cost = float(p["cost_per_1k_usd"])
        excluded_reason = p.get("excluded_reason")
        is_frontier = bool(p.get("is_frontier")) and not excluded_reason
        dom_by = list(p.get("dominated_by", []))
        is_selected = name == selected_candidate

        cx = x_px(lat_ms)
        cy = y_px(acc_pct)
        r = radius_px(cost)

        if is_selected and is_frontier:
            stroke = "#F59E0B"
            fill = "rgba(245,158,11,0.28)"
            badge_border = "#F59E0B"
            label_fill = "#FDE68A"
            glow = ' filter="url(#cyan-glow)"'
        elif is_frontier:
            stroke = "#38BDF8"
            fill = "rgba(56,189,248,0.24)"
            badge_border = "#38BDF8"
            label_fill = "#E0F2FE"
            glow = ' filter="url(#cyan-glow)"'
        else:
            stroke = "#64748B"
            fill = "rgba(100,116,139,0.22)"
            badge_border = "#475569"
            label_fill = "#94A3B8"
            glow = ""

        # Smart badge placement to avoid clipping on right/top edges
        place_left = cx > (pad_left + plot_w * 0.62)
        place_below = cy < (pad_top + 62)
        bx = cx - r - 186 if place_left else cx + r + 14
        bx = max(pad_left + 6, min(pad_left + plot_w - 182, bx))
        by = cy + r + 6 if place_below else cy - 36
        by = max(pad_top + 6, min(pad_top + plot_h - 52, by))
        badge_w = 176
        badge_h = 46 if not is_frontier else 36

        line_x2 = bx + badge_w if place_left else bx
        line_y2 = by + badge_h / 2.0

        status_txt = str(excluded_reason) if excluded_reason else ("FRONTIER" if is_frontier else f"Dominated by {', '.join(dom_by)}")
        summary_info = by_name.get(name, {})
        passed_cases = summary_info.get("passed_cases", "")
        total_cases = summary_info.get("total_cases", "")

        parts.append(
            f'  <g class="pareto-node" data-candidate="{_esc(name)}" tabindex="0" style="cursor:pointer" aria-label="{_esc(name)} {acc_pct:.1f}% {lat_ms:.1f}ms ${cost:.3f} {status_txt}">'
        )
        parts.append(
            f'    <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{line_x2:.1f}" y2="{line_y2:.1f}" stroke="{badge_border}" stroke-width="1" stroke-dasharray="2 2" opacity="0.7"/>'
        )
        parts.append(
            f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r + 5:.1f}" fill="none" stroke="{stroke}" stroke-width="1" opacity="0.35"/>'
        )
        parts.append(
            f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="2"{glow}/>'
        )
        parts.append(
            f'    <rect x="{bx:.1f}" y="{by:.1f}" width="{badge_w}" height="{badge_h}" rx="3" fill="rgba(7,17,31,0.94)" stroke="{badge_border}" stroke-width="1"/>'
        )
        parts.append(
            f'    <text x="{bx + 8:.1f}" y="{by + 14:.1f}" fill="{label_fill}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11" font-weight="700">{_esc(name)}</text>'
        )
        parts.append(
            f'    <text x="{bx + 8:.1f}" y="{by + 28:.1f}" fill="#CBD5E1" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">{acc_pct:.1f}% | {lat_ms:.0f}ms | ${cost:.3f}/1k</text>'
        )
        if not is_frontier:
            parts.append(
                f'    <text x="{bx + 8:.1f}" y="{by + 41:.1f}" fill="#94A3B8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="9.5">{_esc(status_txt)}</text>'
            )
        else:
            parts.append(
                f'    <title>{_esc(name)}: {passed_cases}/{total_cases} passed, p95 {lat_ms:.1f}ms, ${cost:.3f}/1k (FRONTIER)</title>'
            )
        parts.append("  </g>")

    # Legend
    parts.append(
        f'  <g transform="translate({pad_left + 10}, {pad_top - 22})" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10" fill="#CBD5E1">'
    )
    parts.append('    <circle cx="6" cy="4" r="5" fill="rgba(245,158,11,0.35)" stroke="#F59E0B" stroke-width="1.5"/>')
    parts.append('    <text x="16" y="8">Selected Frontier</text>')
    parts.append('    <circle cx="145" cy="4" r="5" fill="rgba(56,189,248,0.3)" stroke="#38BDF8" stroke-width="1.5"/>')
    parts.append('    <text x="155" y="8">Pareto Frontier</text>')
    parts.append('    <circle cx="272" cy="4" r="5" fill="rgba(100,116,139,0.3)" stroke="#64748B" stroke-width="1.5"/>')
    parts.append('    <text x="282" y="8">Dominated</text>')
    parts.append('    <text x="372" y="8" fill="#94A3B8">Bubble radius = Cost / 1k tasks (USD)</text>')
    parts.append("  </g>")
    parts.append("</svg>")
    return "\n".join(parts)


def render_executive_html(
    eval_data: dict[str, Any],
    roi_data: dict[str, Any],
) -> str:
    """Render a 100% self-contained dark-navy (#07111F) interactive executive HTML dashboard."""
    roi_inputs = roi_data["inputs"]
    roi_sum = roi_data["summary"]
    sym = str(roi_inputs.get("currency_symbol", "£"))
    org = str(roi_inputs.get("organisation_name", "Enterprise Operations"))
    selected_candidate = str(roi_inputs.get("candidate_name", "selected-candidate"))
    summaries = list(eval_data.get("summaries", []))
    pareto_points = normalise_pareto(eval_data)
    summaries = [dict(item) for item in summaries]
    for item in summaries:
        total = int(item.get("total_cases", 0))
        errors = int(item.get("provider_error_count", item.get("error_count", 0)))
        if total > 0 and errors >= total:
            for key in ("p50_latency_ms", "p95_latency_ms", "mean_latency_ms"):
                item[key] = None
    total_cases = int(eval_data.get("total_cases", 0))

    frontier_names = [p["candidate_name"] for p in pareto_points if p.get("is_frontier")]
    dominated_names = [p["candidate_name"] for p in pareto_points if not p.get("is_frontier") and not p.get("excluded_reason")]
    excluded_names = [p["candidate_name"] for p in pareto_points if p.get("excluded_reason")]

    svg_chart = _build_pareto_svg(summaries, pareto_points, selected_candidate)
    unplotted = [p for p in pareto_points if p.get("p95_latency_ms") is None]
    unplotted_html = ""
    if unplotted:
        rows = "".join(
            f'<tr class="pareto-node" data-candidate="{_esc(p["candidate_name"])}" tabindex="0">'
            f'<td>{_esc(p["candidate_name"])}</td>'
            f'<td>{float(p["accuracy"]) * 100:.1f}%</td>'
            '<td>N/A</td>'
            f'<td>{_esc(p.get("excluded_reason") or "Excluded (latency unavailable)")}</td></tr>'
            for p in unplotted
        )
        unplotted_html = (
            '<div class="footnote">Candidates without latency are not plotted.</div>'
            '<table aria-label="Candidates excluded from chart"><thead><tr>'
            '<th>Candidate</th><th>Accuracy</th><th>p95 Latency</th><th>Status</th>'
            f'</tr></thead><tbody>{rows}</tbody></table>'
        )

    banner = synthetic_banner(roi_inputs, eval_data)
    banner_html = (
        '<div id="synthetic-banner" role="note" style="background:rgba(245,158,11,0.12);'
        'border:1px solid rgba(245,158,11,0.55);color:#FDE68A;padding:8px 12px;'
        'margin-bottom:24px;font-family:var(--mono);font-size:12px;">'
        f'{_esc(banner)}</div>'
        if banner else ""
    )

    vol = int(roi_inputs["monthly_task_volume"])
    vol_min = max(1000, int(round(vol * 0.2 / 500.0) * 500))
    vol_max = max(vol + 5000, int(round(vol * 3.0 / 500.0) * 500))

    rate = float(roi_inputs["loaded_hourly_rate"])
    rate_min = max(10, int(round(rate * 0.5)))
    rate_max = max(int(rate) + 20, int(round(rate * 2.5)))

    dep = float(roi_inputs["fde_deployment_cost"])
    dep_max = max(100000, int(round(dep * 3.0 / 1000.0) * 1000))

    payback_val = roi_sum.get("payback_months")
    payback_str = f"{float(payback_val):.2f} mo" if payback_val is not None else "N/A"
    be_val = roi_sum.get("break_even_monthly_volume")
    be_str = f"{int(be_val):,} / mo" if be_val is not None else "N/A"

    excluded_pill = f'<span class="pill">EXCLUDED: <strong>{len(excluded_names)}</strong></span>' if excluded_names else ""
    embedded_state = json.dumps(
        {
            "selected_candidate": selected_candidate,
            "summaries": summaries,
            "pareto_frontier": pareto_points,
            "roi": roi_data,
        },
        separators=(",", ":"),
    ).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en-GB">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>FDE Executive Dashboard | {_esc(org)}</title>
  <style>
    :root {{
      --bg: #07111F;
      --panel: #0B182B;
      --panel-alt: #0E2038;
      --border: rgba(56, 189, 248, 0.24);
      --border-strong: rgba(56, 189, 248, 0.52);
      --cyan: #38BDF8;
      --amber: #F59E0B;
      --emerald: #34D399;
      --rose: #FB7185;
      --slate: #64748B;
      --text: #E2E8F0;
      --muted: #94A3B8;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      background-color: var(--bg);
      background-image:
        linear-gradient(rgba(56, 189, 248, 0.055) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.055) 1px, transparent 1px),
        linear-gradient(rgba(56, 189, 248, 0.11) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.11) 1px, transparent 1px);
      background-size: 24px 24px, 24px 24px, 120px 120px, 120px 120px;
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.5;
    }}
    .wrap {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 28px 24px 56px;
    }}
    .topbar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 16px;
      border-bottom: 1px solid var(--border-strong);
      padding-bottom: 16px;
      margin-bottom: 24px;
    }}
    .spec-tag {{
      font-family: var(--mono);
      font-size: 11px;
      letter-spacing: 0.14em;
      color: var(--cyan);
      text-transform: uppercase;
      margin-bottom: 6px;
    }}
    h1 {{
      margin: 0;
      font-size: 24px;
      font-weight: 600;
      letter-spacing: -0.01em;
    }}
    .meta-pills {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      font-family: var(--mono);
      font-size: 11.5px;
    }}
    .pill {{
      background: rgba(11, 24, 43, 0.9);
      border: 1px solid var(--border);
      padding: 4px 10px;
      border-radius: 3px;
      color: var(--muted);
    }}
    .pill strong {{ color: var(--amber); font-weight: 600; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin-bottom: 24px;
    }}
    .kpi {{
      background: rgba(11, 24, 43, 0.92);
      border: 1px solid var(--border);
      border-top: 2px solid var(--cyan);
      padding: 14px 16px;
      border-radius: 3px;
    }}
    .kpi.highlight {{ border-top-color: var(--amber); }}
    .kpi-label {{
      font-family: var(--mono);
      font-size: 10.5px;
      letter-spacing: 0.09em;
      color: var(--muted);
      text-transform: uppercase;
    }}
    .kpi-value {{
      font-family: var(--mono);
      font-size: 23px;
      font-weight: 700;
      margin-top: 6px;
      color: var(--text);
    }}
    .kpi-value.pos {{ color: var(--emerald); }}
    .kpi-value.neg {{ color: var(--rose); }}
    .kpi-sub {{
      font-family: var(--mono);
      font-size: 11px;
      color: var(--muted);
      margin-top: 4px;
    }}
    .section-grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.8fr) minmax(280px, 1fr);
      gap: 18px;
      margin-bottom: 24px;
    }}
    @media (max-width: 960px) {{
      .section-grid {{ grid-template-columns: 1fr; }}
    }}
    .panel {{
      background: rgba(11, 24, 43, 0.93);
      border: 1px solid var(--border);
      border-radius: 3px;
      padding: 18px 20px;
      position: relative;
    }}
    .panel-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 14px;
      border-bottom: 1px solid rgba(56, 189, 248, 0.14);
      padding-bottom: 10px;
    }}
    .panel-title {{
      font-family: var(--mono);
      font-size: 12px;
      letter-spacing: 0.11em;
      text-transform: uppercase;
      color: var(--cyan);
      margin: 0;
    }}
    .panel-note {{
      font-family: var(--mono);
      font-size: 11px;
      color: var(--muted);
    }}
    .inspector-row {{
      display: flex;
      justify-content: space-between;
      padding: 6px 0;
      border-bottom: 1px dashed rgba(148, 163, 184, 0.15);
      font-family: var(--mono);
      font-size: 12px;
    }}
    .inspector-row span:first-child {{ color: var(--muted); }}
    .status-badge {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 2px;
      font-family: var(--mono);
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.06em;
    }}
    .status-frontier {{ background: rgba(56, 189, 248, 0.18); color: var(--cyan); border: 1px solid var(--cyan); }}
    .status-dominated {{ background: rgba(100, 116, 139, 0.22); color: #CBD5E1; border: 1px solid var(--slate); }}
    .cat-bar-wrap {{ margin-top: 12px; }}
    .cat-bar-item {{ margin-bottom: 8px; font-family: var(--mono); font-size: 11px; }}
    .cat-bar-label {{ display: flex; justify-content: space-between; color: var(--muted); margin-bottom: 3px; }}
    .cat-bar-track {{ height: 6px; background: rgba(148, 163, 184, 0.16); border-radius: 2px; overflow: hidden; }}
    .cat-bar-fill {{ height: 100%; background: var(--cyan); }}
    .calc-grid {{
      display: grid;
      grid-template-columns: minmax(280px, 1fr) minmax(0, 1.4fr);
      gap: 20px;
    }}
    @media (max-width: 960px) {{
      .calc-grid {{ grid-template-columns: 1fr; }}
    }}
    .slider-group {{ margin-bottom: 16px; }}
    .slider-head {{
      display: flex;
      justify-content: space-between;
      font-family: var(--mono);
      font-size: 12px;
      margin-bottom: 6px;
    }}
    .slider-head output {{ color: var(--amber); font-weight: 700; }}
    input[type="range"] {{
      width: 100%;
      accent-color: var(--cyan);
      cursor: pointer;
    }}
    .btn-reset {{
      background: transparent;
      color: var(--cyan);
      border: 1px solid var(--cyan);
      font-family: var(--mono);
      font-size: 11px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      padding: 6px 12px;
      border-radius: 3px;
      cursor: pointer;
    }}
    .btn-reset:hover {{ background: rgba(56, 189, 248, 0.14); }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-family: var(--mono);
      font-size: 12px;
    }}
    th, td {{
      padding: 8px 10px;
      border: 1px solid rgba(56, 189, 248, 0.16);
      text-align: right;
    }}
    th {{
      background: rgba(14, 32, 56, 0.9);
      color: var(--cyan);
      font-weight: 600;
      font-size: 11px;
      letter-spacing: 0.05em;
    }}
    th:first-child, td:first-child {{ text-align: left; }}
    .footnote {{
      margin-top: 14px;
      font-family: var(--mono);
      font-size: 11px;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header class="topbar">
      <div>
        <div class="spec-tag">SPEC // FDE-HARNESS v0.1.0 // PARETO + CFO TELEMETRY</div>
        <h1>{_esc(org)}</h1>
      </div>
      <div class="meta-pills">
        <span class="pill">CASES: <strong>{total_cases}</strong></span>
        <span class="pill">CANDIDATES: <strong>{len(summaries)}</strong></span>
        <span class="pill">SELECTED: <strong>{_esc(selected_candidate)}</strong></span>
        {excluded_pill}<span class="pill">FRONTIER: <strong>{len(frontier_names)}</strong> / DOMINATED: <strong>{len(dominated_names)}</strong></span>
      </div>
    </header>
    {banner_html}

    <section class="kpi-grid" aria-label="Live CFO Financial KPIs">
      <div class="kpi highlight">
        <div class="kpi-label">Year 1 Net Savings</div>
        <div class="kpi-value pos" id="kpi-year1-net">{_esc(_fmt_money(float(roi_sum['year1_net_savings']), sym))}</div>
        <div class="kpi-sub">After one-off FDE deployment</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Steady-State Annual Net</div>
        <div class="kpi-value pos" id="kpi-steady-net">{_esc(_fmt_money(float(roi_sum['steady_state_annual_net_savings']), sym))}</div>
        <div class="kpi-sub">Annualised run-rate savings</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Payback Period</div>
        <div class="kpi-value" id="kpi-payback">{_esc(payback_str)}</div>
        <div class="kpi-sub">Deployment cost recovery</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">12-Month ROI</div>
        <div class="kpi-value" id="kpi-roi-pct">{float(roi_sum['roi_12m_pct']):.1f}%</div>
        <div class="kpi-sub">Net Year 1 / Year 1 spend</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Break-Even Volume</div>
        <div class="kpi-value" id="kpi-breakeven">{_esc(be_str)}</div>
        <div class="kpi-sub">Steady-state fixed ops cover</div>
      </div>
    </section>

    <section class="section-grid">
      <div class="panel">
        <div class="panel-head">
          <h2 class="panel-title">01 // 3D Pareto Frontier (Accuracy x p95 Latency x Cost)</h2>
          <span class="panel-note">Hover or click any node to inspect</span>
        </div>
        {svg_chart}{unplotted_html}
      </div>

      <div class="panel" id="candidate-inspector">
        <div class="panel-head">
          <h2 class="panel-title">02 // Candidate Telemetry</h2>
          <span class="panel-note" id="insp-badge"></span>
        </div>
        <div id="insp-body"></div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">03 // Interactive CFO Payback and Sensitivity Calculator</h2>
        <button type="button" class="btn-reset" id="btn-reset-roi">Reset Baseline</button>
      </div>
      <div class="calc-grid">
        <div>
          <div class="slider-group">
            <div class="slider-head">
              <label for="slider-monthly-volume">Monthly Task Volume</label>
              <output id="out-monthly-volume">{vol:,} tasks</output>
            </div>
            <input type="range" id="slider-monthly-volume" name="monthly_task_volume" min="{vol_min}" max="{vol_max}" step="500" value="{vol}" />
          </div>

          <div class="slider-group">
            <div class="slider-head">
              <label for="slider-hourly-rate">Loaded Hourly FTE Cost ({_esc(sym)}/hr)</label>
              <output id="out-hourly-rate">{_esc(sym)}{rate:.2f}</output>
            </div>
            <input type="range" id="slider-hourly-rate" name="loaded_hourly_rate" min="{rate_min}" max="{rate_max}" step="1" value="{rate:.0f}" />
          </div>

          <div class="slider-group">
            <div class="slider-head">
              <label for="slider-deployment-cost">One-Off FDE Deployment Cost ({_esc(sym)})</label>
              <output id="out-deployment-cost">{_esc(_fmt_money(dep, sym))}</output>
            </div>
            <input type="range" id="slider-deployment-cost" name="fde_deployment_cost" min="0" max="{dep_max}" step="1000" value="{dep:.0f}" />
          </div>

          <div class="footnote">
            Uses exact <code>fde_harness.roi</code> equations. Baseline FTE hours scale linearly with monthly task volume at the seeded minutes-per-task rate so baseline values match <code>roi.py</code> to the penny.
          </div>
        </div>

        <div>
          <table aria-label="3x3 Accuracy vs Adoption Sensitivity Matrix">
            <thead>
              <tr>
                <th>Accuracy</th>
                <th>Adoption</th>
                <th>Year 1 Net</th>
                <th>Payback (mo)</th>
                <th>12m ROI</th>
              </tr>
            </thead>
            <tbody id="sensitivity-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </div>

  <script id="fde-harness-data" type="application/json">{embedded_state}</script>
  <script>
    (function () {{
      "use strict";
      const state = JSON.parse(document.getElementById("fde-harness-data").textContent);
      const baseInputs = state.roi.inputs;
      const sym = baseInputs.currency_symbol || "£";
      const baseHoursPerTask = baseInputs.baseline_fte_hours_per_month / baseInputs.monthly_task_volume;

      function fmtMoney(v) {{
        const sign = v < 0 ? "-" : "";
        return sign + sym + Math.abs(v).toLocaleString("en-GB", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
      }}

      function computeCore(inp) {{
        const baselineLabour = inp.baseline_fte_hours_per_month * inp.loaded_hourly_rate;
        const baselineRework = inp.monthly_task_volume * inp.baseline_error_rate * inp.avg_rework_cost_per_error;
        const baselineTotal = baselineLabour + baselineRework;

        const automatedTasks = inp.monthly_task_volume * inp.automation_rate;
        const manualTasks = inp.monthly_task_volume - automatedTasks;
        const escalatedTasks = automatedTasks * (1.0 - inp.agent_accuracy);

        const postManualLabour = baselineLabour * (1.0 - inp.automation_rate);
        const postHitlLabour = ((escalatedTasks * inp.hitl_review_minutes_per_escalated_task) / 60.0) * inp.loaded_hourly_rate;
        const postRework = (manualTasks + escalatedTasks) * inp.baseline_error_rate * inp.avg_rework_cost_per_error;
        const postInference = (automatedTasks / 1000.0) * inp.inference_cost_per_1k_usd * inp.fx_usd_to_currency;
        const postFixedOps = inp.platform_monthly_cost + inp.monthly_maintenance_cost;
        const postTotal = postManualLabour + postHitlLabour + postRework + postInference + postFixedOps;

        const monthlyNet = baselineTotal - postTotal;
        const steadyAnnualNet = monthlyNet * 12.0;
        const year1Net = steadyAnnualNet - inp.fde_deployment_cost;
        const totalYear1Inv = inp.fde_deployment_cost + (postInference + postFixedOps) * 12.0;
        const payback = monthlyNet > 0 ? inp.fde_deployment_cost / monthlyNet : null;
        const roi12m = totalYear1Inv > 0 ? (year1Net / totalYear1Inv) * 100.0 : 0.0;

        const unitSavings = (baselineTotal - (postManualLabour + postHitlLabour + postRework + postInference)) / inp.monthly_task_volume;
        const breakeven = unitSavings > 0 ? (postFixedOps === 0 ? 0 : Math.ceil(postFixedOps / unitSavings)) : null;

        return {{
          monthlyNet,
          steadyAnnualNet,
          year1Net,
          payback,
          roi12m,
          breakeven,
        }};
      }}

      function renderInspector(candidateName) {{
        const summary = state.summaries.find((s) => s.name === candidateName) || state.summaries[0];
        const point = state.pareto_frontier.find((p) => p.candidate_name === summary.name) || {{}};
        const badge = document.getElementById("insp-badge");
        badge.innerHTML = point.excluded_reason
          ? '<span class="status-badge status-dominated">EXCLUDED</span>'
          : point.is_frontier
          ? '<span class="status-badge status-frontier">FRONTIER</span>'
          : '<span class="status-badge status-dominated">DOMINATED</span>';

        const domText = point.excluded_reason === "Excluded (0% accuracy / provider errors)"
          ? "Excluded (0% accuracy / provider errors)"
          : point.excluded_reason
          ? "Excluded (latency unavailable)"
          : (point.dominated_by && point.dominated_by.length)
          ? point.dominated_by.join(", ")
          : "None";

        let catHtml = '<div class="cat-bar-wrap">';
        const cats = summary.category_accuracy || {{}};
        for (const key of Object.keys(cats).sort()) {{
          const pct = (cats[key] * 100).toFixed(1);
          catHtml += '<div class="cat-bar-item">'
            + '<div class="cat-bar-label"><span>' + key + '</span><span>' + pct + '%</span></div>'
            + '<div class="cat-bar-track"><div class="cat-bar-fill" style="width:' + pct + '%"></div></div>'
            + '</div>';
        }}
        catHtml += "</div>";

        document.getElementById("insp-body").innerHTML =
          '<div class="inspector-row"><span>Candidate</span><strong>' + summary.name + '</strong></div>'
          + '<div class="inspector-row"><span>Model ID</span><span>' + summary.model_id + '</span></div>'
          + '<div class="inspector-row"><span>Accuracy</span><span>' + (summary.accuracy * 100).toFixed(1) + '% (' + summary.passed_cases + '/' + summary.total_cases + ')</span></div>'
          + '<div class="inspector-row"><span>p50 / p95 Latency</span><span>' + (summary.p50_latency_ms == null ? 'N/A' : summary.p50_latency_ms.toFixed(1) + ' ms') + ' / ' + (summary.p95_latency_ms == null ? 'N/A' : summary.p95_latency_ms.toFixed(1) + ' ms') + '</span></div>'
          + '<div class="inspector-row"><span>Cost / 1k Tasks</span><span>$' + summary.cost_per_1k_usd.toFixed(3) + '</span></div>'
          + '<div class="inspector-row"><span>Dominated By</span><span>' + domText + '</span></div>'
          + catHtml;
      }}

      document.querySelectorAll(".pareto-node").forEach((node) => {{
        const name = node.getAttribute("data-candidate");
        node.addEventListener("mouseenter", () => renderInspector(name));
        node.addEventListener("click", () => renderInspector(name));
        node.addEventListener("focus", () => renderInspector(name));
      }});

      const slVol = document.getElementById("slider-monthly-volume");
      const slRate = document.getElementById("slider-hourly-rate");
      const slDep = document.getElementById("slider-deployment-cost");

      function recalc() {{
        const vol = Number(slVol.value);
        const rate = Number(slRate.value);
        const dep = Number(slDep.value);

        document.getElementById("out-monthly-volume").textContent = vol.toLocaleString("en-GB") + " tasks";
        document.getElementById("out-hourly-rate").textContent = sym + rate.toFixed(2);
        document.getElementById("out-deployment-cost").textContent = fmtMoney(dep);

        const current = Object.assign({{}}, baseInputs, {{
          monthly_task_volume: vol,
          baseline_fte_hours_per_month: baseHoursPerTask * vol,
          loaded_hourly_rate: rate,
          fde_deployment_cost: dep,
        }});
        const res = computeCore(current);

        const elY1 = document.getElementById("kpi-year1-net");
        elY1.textContent = fmtMoney(res.year1Net);
        elY1.className = "kpi-value " + (res.year1Net >= 0 ? "pos" : "neg");

        const elSt = document.getElementById("kpi-steady-net");
        elSt.textContent = fmtMoney(res.steadyAnnualNet);
        elSt.className = "kpi-value " + (res.steadyAnnualNet >= 0 ? "pos" : "neg");

        document.getElementById("kpi-payback").textContent = res.payback !== null ? res.payback.toFixed(2) + " mo" : "N/A";
        document.getElementById("kpi-roi-pct").textContent = res.roi12m.toFixed(1) + "%";
        document.getElementById("kpi-breakeven").textContent = res.breakeven !== null ? res.breakeven.toLocaleString("en-GB") + " / mo" : "N/A";

        const accLevels = [
          Math.round(Math.max(0.50, current.agent_accuracy - 0.10) * 10000) / 10000,
          current.agent_accuracy,
          Math.round(Math.min(0.99, current.agent_accuracy + 0.05) * 10000) / 10000,
        ];
        const adoptLevels = [
          Math.round(Math.max(0.10, current.automation_rate - 0.20) * 10000) / 10000,
          current.automation_rate,
          Math.round(Math.min(0.98, current.automation_rate + 0.10) * 10000) / 10000,
        ];

        let rows = "";
        for (const acc of accLevels) {{
          for (const adopt of adoptLevels) {{
            const sc = computeCore(Object.assign({{}}, current, {{ agent_accuracy: acc, automation_rate: adopt }}));
            const alpha = sc.year1Net > 0 ? Math.min(0.28, 0.06 + (sc.roi12m / 1800) * 0.22) : 0.14;
            const bg = sc.year1Net >= 0
              ? "rgba(52,211,153," + alpha.toFixed(3) + ")"
              : "rgba(251,113,133," + alpha.toFixed(3) + ")";
            rows += '<tr style="background:' + bg + '">'
              + "<td>" + (acc * 100).toFixed(1) + "%</td>"
              + "<td>" + (adopt * 100).toFixed(1) + "%</td>"
              + "<td>" + fmtMoney(sc.year1Net) + "</td>"
              + "<td>" + (sc.payback !== null ? sc.payback.toFixed(2) : "N/A") + "</td>"
              + "<td>" + sc.roi12m.toFixed(1) + "%</td>"
              + "</tr>";
          }}
        }}
        document.getElementById("sensitivity-tbody").innerHTML = rows;
      }}

      slVol.addEventListener("input", recalc);
      slRate.addEventListener("input", recalc);
      slDep.addEventListener("input", recalc);
      document.getElementById("btn-reset-roi").addEventListener("click", () => {{
        slVol.value = String(baseInputs.monthly_task_volume);
        slRate.value = String(Math.round(baseInputs.loaded_hourly_rate));
        slDep.value = String(Math.round(baseInputs.fde_deployment_cost));
        recalc();
      }});

      renderInspector(state.selected_candidate);
      recalc();
    }})();
  </script>
</body>
</html>
"""
