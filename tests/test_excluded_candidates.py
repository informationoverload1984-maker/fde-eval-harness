from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from fde_harness.cli import main
from fde_harness.pareto import compute_pareto_frontier
from fde_harness.report import build_executive_report
from fde_harness.roi import compute_roi, load_roi_inputs, render_roi_markdown
from fde_harness.runner import load_dataset, load_models, run_eval

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def _run_mixed(tmp_path: Path) -> tuple[Path, dict]:
    models = json.loads((EXAMPLES / "models_replay.json").read_text(encoding="utf-8"))["models"]
    broken = {
        "name": "broken-provider",
        "provider": "replay",
        "model_id": "broken",
        "replay_profile": {},
    }
    models_path = tmp_path / "models.json"
    models_path.write_text(json.dumps({"models": [broken, *models]}), encoding="utf-8")
    eval_path = tmp_path / "eval.json"
    assert main([
        "eval",
        "--dataset", str(EXAMPLES / "retail_logistics_eval.jsonl"),
        "--models", str(models_path),
        "--out", str(eval_path),
    ]) == 0
    return eval_path, json.loads(eval_path.read_text(encoding="utf-8"))


def test_all_provider_errors_excluded_end_to_end(tmp_path: Path, capsys) -> None:
    eval_path, data = _run_mixed(tmp_path)
    summary = next(s for s in data["summaries"] if s["name"] == "broken-provider")
    assert summary["p50_latency_ms"] is None
    assert summary["p95_latency_ms"] is None
    assert summary["mean_latency_ms"] is None
    assert summary["provider_error_count"] == 12
    assert summary["valid_completions"] == 0

    points = {p["candidate_name"]: p for p in data["pareto_frontier"]}
    broken = points["broken-provider"]
    assert broken["p95_latency_ms"] is None
    assert broken["is_frontier"] is False
    assert broken["excluded_reason"] == "Excluded (0% accuracy / provider errors)"
    assert all("broken-provider" not in p["dominated_by"] for p in points.values())
    assert {n for n, p in points.items() if p["is_frontier"]} == {
        "local-8b-vllm", "grok-fast-api", "grok-high-effort-api"
    }
    assert "N/A" in capsys.readouterr().out

    roi_json = tmp_path / "roi.json"
    roi_md = tmp_path / "roi.md"
    assert main([
        "roi", "--config", str(EXAMPLES / "cfo_roi_retail_uk.json"),
        "--eval-results", str(eval_path),
        "--out-md", str(roi_md), "--out-json", str(roi_json),
    ]) == 0
    assert json.loads(roi_json.read_text(encoding="utf-8"))["inputs"]["candidate_name"] != "broken-provider"

    md = tmp_path / "report.md"
    html = tmp_path / "report.html"
    combined = tmp_path / "report.json"
    assert main([
        "report", "--eval-results", str(eval_path), "--roi-json", str(roi_json),
        "--out", str(md), "--out-json", str(combined), "--html", str(html),
    ]) == 0
    markdown = md.read_text(encoding="utf-8")
    winners = next(line for line in markdown.splitlines() if "Pareto Frontier Winners" in line)
    assert "broken-provider" not in winners
    row = next(line for line in markdown.splitlines() if line.startswith("| ") and "broken-provider" in line and "Excluded" in line)
    assert "| N/A |" in row
    assert "broken-provider" not in json.loads(combined.read_text(encoding="utf-8"))["frontier_candidates"]

    dashboard = html.read_text(encoding="utf-8")
    assert "Candidates excluded from chart" in dashboard
    assert "<td>N/A</td>" in dashboard
    assert 'class="pareto-node" data-candidate="broken-provider"' in dashboard
    svg = dashboard.split('<svg id="pareto-svg"', 1)[1].split("</svg>", 1)[0]
    assert "broken-provider" not in svg


def test_legacy_results_and_all_excluded_report(tmp_path: Path) -> None:
    cases = load_dataset(EXAMPLES / "retail_logistics_eval.jsonl")
    broken = replace(load_models(EXAMPLES / "models_replay.json")[0], name="broken-only", replay_profile={})
    data = run_eval(cases, [broken])
    # Simulate an earlier output that stored zero latency and incorrectly marked it as frontier.
    data["pareto_frontier"][0].update(p95_latency_ms=0.0, is_frontier=True, excluded_reason=None)
    inputs = load_roi_inputs(EXAMPLES / "cfo_roi_retail_uk.json")
    roi = compute_roi(inputs).to_dict()
    markdown, combined = build_executive_report(data, roi)
    assert "**Pareto Frontier Winners:** None" in markdown
    assert combined["frontier_candidates"] == []

    from fde_harness.html_report import render_executive_html
    dashboard = render_executive_html(data, roi)
    assert "Candidates excluded from chart" in dashboard

    assert main([
        "roi", "--config", str(EXAMPLES / "cfo_roi_retail_uk.json"),
        "--eval-results", str(_save(tmp_path / "legacy.json", data)),
        "--out-md", str(tmp_path / "r.md"), "--out-json", str(tmp_path / "r.json"),
    ]) == 1


def _save(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_zero_accuracy_and_missing_latency_never_dominate() -> None:
    cases = load_dataset(EXAMPLES / "retail_logistics_eval.jsonl")
    models = load_models(EXAMPLES / "models_replay.json")
    base = run_eval(cases[:1], [models[0]])["summaries"][0]
    from fde_harness.models import CandidateSummary

    fields = CandidateSummary.__dataclass_fields__
    candidate = CandidateSummary(**{k: v for k, v in base.items() if k in fields})
    zero = replace(candidate, name="zero", accuracy=0.0, p95_latency_ms=1.0, cost_per_1k_usd=0.0)
    missing = replace(candidate, name="missing", p95_latency_ms=None)
    points = {p.candidate_name: p for p in compute_pareto_frontier([zero, missing, candidate])}
    assert points[candidate.name].is_frontier
    assert points[candidate.name].dominated_by == []
    assert not points["zero"].is_frontier
    assert not points["missing"].is_frontier
    assert points["missing"].excluded_reason == "Excluded (latency unavailable)"


def test_synthetic_banner_is_configurable() -> None:
    from fde_harness.html_report import render_executive_html

    inputs = load_roi_inputs(EXAMPLES / "cfo_roi_retail_uk.json")
    evaluation: dict = {"summaries": [], "pareto_frontier": [], "total_cases": 0}
    report = compute_roi(inputs)
    assert "Synthetic demonstration data" in render_roi_markdown(report)
    assert "Synthetic demonstration data" in build_executive_report(evaluation, report.to_dict())[0]
    assert "Synthetic demonstration data" in render_executive_html(evaluation, report.to_dict())

    custom = compute_roi(replace(inputs, organisation_name="Another Retailer", synthetic=True))
    assert "Synthetic demonstration data" in render_roi_markdown(custom)

    real = compute_roi(replace(inputs, organisation_name="Another Retailer", synthetic=False))
    assert "Synthetic demonstration data" not in render_roi_markdown(real)
    assert "Synthetic demonstration data" not in build_executive_report(evaluation, real.to_dict())[0]
    assert "Synthetic demonstration data" not in render_executive_html(evaluation, real.to_dict())
