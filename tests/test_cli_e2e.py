"""End-to-end CLI tests for eval, roi, and report subcommands."""

from __future__ import annotations

import json
from pathlib import Path

from fde_harness.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / 'examples'


def test_cli_eval_roi_report_end_to_end(tmp_path: Path) -> None:
    eval_out = tmp_path / 'eval_results.json'
    roi_md = tmp_path / 'roi.md'
    roi_json = tmp_path / 'roi.json'
    exec_md = tmp_path / 'executive_report.md'
    exec_json = tmp_path / 'executive_report.json'

    rc_eval = main([
        "eval",
        "--dataset", str(EXAMPLES / "retail_logistics_eval.jsonl"),
        "--models", str(EXAMPLES / "models_replay.json"),
        "--out", str(eval_out),
    ])
    assert rc_eval == 0
    eval_data = json.loads(eval_out.read_text(encoding='utf-8'))
    assert eval_data["total_cases"] == 12
    assert len(eval_data["summaries"]) == 4
    dominated = [p["candidate_name"] for p in eval_data["pareto_frontier"] if not p["is_frontier"]]
    assert "local-32b-ollama" in dominated

    rc_roi = main([
        "roi",
        "--config", str(EXAMPLES / "cfo_roi_retail_uk.json"),
        "--eval-results", str(eval_out),
        "--candidate", "grok-fast-api",
        "--out-md", str(roi_md),
        "--out-json", str(roi_json),
    ])
    assert rc_roi == 0
    roi_data = json.loads(roi_json.read_text(encoding='utf-8'))
    assert roi_data["inputs"]["candidate_name"] == "grok-fast-api"
    assert roi_data["summary"]["year1_net_savings"] > 0
    assert roi_data["summary"]["payback_months"] is not None

    rc_rep = main([
        "report",
        "--eval-results", str(eval_out),
        "--roi-json", str(roi_json),
        "--out", str(exec_md),
        "--out-json", str(exec_json),
    ])
    assert rc_rep == 0
    md_text = exec_md.read_text(encoding='utf-8')
    assert "3D Pareto Frontier" in md_text
    assert "grok-fast-api" in md_text
    assert "local-32b-ollama" in md_text
    cons = json.loads(exec_json.read_text(encoding='utf-8'))
    assert cons["selected_candidate"] == "grok-fast-api"


def test_cli_eval_with_judge_model(tmp_path: Path) -> None:
    judge_cfg = tmp_path / 'judge.json'
    judge_cfg.write_text(
        json.dumps({
            "name": "replay-judge",
            "provider": "replay",
            "model_id": "judge-v1",
            "replay_profile": {
                "default_judge_response": {"score": 0.95, "passed": True, "rationale": "Verified."}
            },
        }),
        encoding='utf-8',
    )
    eval_out = tmp_path / 'eval_with_judge.json'
    rc = main([
        "eval",
        "--dataset", str(EXAMPLES / "retail_logistics_eval.jsonl"),
        "--models", str(EXAMPLES / "models_replay.json"),
        "--judge-model", str(judge_cfg),
        "--out", str(eval_out),
    ])
    assert rc == 0
    data = json.loads(eval_out.read_text(encoding='utf-8'))
    assert data["judge_model"] == "replay-judge"
    assert all(s["mean_judge_score"] == 0.95 for s in data["summaries"])

def test_cli_report_html_dashboard_is_self_contained_and_accurate(tmp_path: Path) -> None:
    import re

    eval_out = tmp_path / 'eval_results.json'
    roi_md = tmp_path / 'roi.md'
    roi_json = tmp_path / 'roi.json'
    exec_md = tmp_path / 'executive_report.md'
    exec_html = tmp_path / 'executive_report.html'

    assert main([
        "eval",
        "--dataset", str(EXAMPLES / "retail_logistics_eval.jsonl"),
        "--models", str(EXAMPLES / "models_replay.json"),
        "--out", str(eval_out),
    ]) == 0
    assert main([
        "roi",
        "--config", str(EXAMPLES / "cfo_roi_retail_uk.json"),
        "--eval-results", str(eval_out),
        "--candidate", "grok-fast-api",
        "--out-md", str(roi_md),
        "--out-json", str(roi_json),
    ]) == 0
    assert main([
        "report",
        "--eval-results", str(eval_out),
        "--roi-json", str(roi_json),
        "--out", str(exec_md),
        "--html", str(exec_html),
    ]) == 0

    html_text = exec_html.read_text(encoding='utf-8')
    assert len(html_text) > 5000
    assert "#07111F" in html_text
    assert "<script src=\"http" not in html_text.lower()
    assert "<link href=\"http" not in html_text.lower()
    assert "https://fonts.googleapis" not in html_text.lower()

    # SVG Pareto chart contains all 4 candidates and frontier/dominated indicators
    assert "<svg id=\"pareto-svg\"" in html_text
    for name in ("grok-high-effort-api", "grok-fast-api", "local-8b-vllm", "local-32b-ollama"):
        assert name in html_text
    assert "FRONTIER" in html_text
    assert "Dominated by grok-fast-api" in html_text

    # Interactive CFO sliders exist
    assert "id=\"slider-monthly-volume\"" in html_text
    assert "id=\"slider-hourly-rate\"" in html_text
    assert "id=\"slider-deployment-cost\"" in html_text

    # Embedded JSON state matches roi.py numbers
    match = re.search(r'<script id="fde-harness-data" type="application/json">(.*?)</script>', html_text, re.DOTALL)
    assert match is not None
    embedded = json.loads(match.group(1).replace('<\\/', '</'))
    roi_data = json.loads(roi_json.read_text(encoding='utf-8'))
    assert embedded["roi"]["summary"]["year1_net_savings"] == roi_data["summary"]["year1_net_savings"]
    assert embedded["roi"]["summary"]["payback_months"] == roi_data["summary"]["payback_months"]
    assert embedded["roi"]["summary"]["roi_12m_pct"] == roi_data["summary"]["roi_12m_pct"]
    assert embedded["roi"]["summary"]["break_even_monthly_volume"] == roi_data["summary"]["break_even_monthly_volume"]
