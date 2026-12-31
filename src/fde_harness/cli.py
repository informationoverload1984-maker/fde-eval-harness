"""Command-line interface for fde-harness: eval, roi, and report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from fde_harness.models import ModelConfig
from fde_harness.pareto import format_pareto_ascii, point_from_dict
from fde_harness.report import write_executive_report
from fde_harness.roi import compute_roi, load_roi_inputs, render_roi_markdown
from fde_harness.runner import load_dataset, load_models, run_eval


def _cmd_eval(args: argparse.Namespace) -> int:
    cases = load_dataset(args.dataset)
    models = load_models(args.models)
    judge_cfg: ModelConfig | None = None
    if args.judge_model:
        raw_judge = json.loads(Path(args.judge_model).read_text(encoding="utf-8"))
        judge_cfg = ModelConfig.from_dict(raw_judge)

    payload = run_eval(
        cases=cases,
        models=models,
        judge_config=judge_cfg,
        judge_threshold=args.judge_threshold,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    points = [point_from_dict(p) for p in payload["pareto_frontier"]]
    print(f"Evaluated {payload['total_cases']} cases across {len(models)} candidates.")
    print(format_pareto_ascii(points))
    print(f"Saved evaluation results to {out_path}")
    return 0


def _cmd_roi(args: argparse.Namespace) -> int:
    inputs = load_roi_inputs(
        config_path=args.config,
        eval_results_path=args.eval_results,
        candidate_name=args.candidate,
    )
    report = compute_roi(inputs)
    md = render_roi_markdown(report)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    sym = inputs.currency_symbol
    pb = f"{report.payback_months:.2f} months" if report.payback_months is not None else "N/A"
    print(
        f"CFO ROI ({inputs.candidate_name}): "
        f"Year 1 Net={sym}{report.year1_net_savings:,.2f}, "
        f"Payback={pb}, 12m ROI={report.roi_12m_pct:.1f}%"
    )
    print(f"Saved ROI Markdown to {out_md} and JSON to {out_json}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    _, consolidated = write_executive_report(
        eval_results_path=args.eval_results,
        roi_json_path=args.roi_json,
        out_md_path=args.out,
        out_json_path=args.out_json,
        out_html_path=args.html,
    )
    print(
        f"Generated executive report for {consolidated['organisation_name']} "
        f"(candidate: {consolidated['selected_candidate']})"
    )
    print(f"Saved executive Markdown to {args.out}")
    if args.out_json:
        print(f"Saved consolidated JSON to {args.out_json}")
    if args.html:
        print(f"Saved interactive HTML dashboard to {args.html}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fde-harness",
        description="Forward Deployed AI Evaluation, 3D Pareto Frontier, and CFO ROI Harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Run deterministic + optional LLM-judge evaluation.")
    p_eval.add_argument("--dataset", required=True, help="Path to JSONL evaluation dataset.")
    p_eval.add_argument("--models", required=True, help="Path to model candidates JSON config.")
    p_eval.add_argument("--out", required=True, help="Output path for evaluation JSON.")
    p_eval.add_argument(
        "--judge-model",
        default=None,
        help="Optional path to JSON config for an LLM-judge provider.",
    )
    p_eval.add_argument(
        "--judge-threshold",
        type=float,
        default=0.8,
        help="Minimum judge score (0.0 to 1.0) required to pass.",
    )
    p_eval.set_defaults(func=_cmd_eval)

    p_roi = sub.add_parser("roi", help="Compute enterprise CFO ROI and payback report.")
    p_roi.add_argument("--config", required=True, help="Path to CFO ROI assumptions JSON.")
    p_roi.add_argument(
        "--eval-results",
        default=None,
        help="Optional eval results JSON to inject accuracy and inference cost.",
    )
    p_roi.add_argument(
        "--candidate",
        default=None,
        help="Candidate name inside --eval-results (defaults to top Pareto frontier winner).",
    )
    p_roi.add_argument("--out-md", required=True, help="Output path for CFO ROI Markdown.")
    p_roi.add_argument("--out-json", required=True, help="Output path for CFO ROI JSON.")
    p_roi.set_defaults(func=_cmd_roi)

    p_rep = sub.add_parser(
        "report",
        help="Combine evaluation + Pareto frontier + CFO ROI into an executive report.",
    )
    p_rep.add_argument("--eval-results", required=True, help="Path to eval results JSON.")
    p_rep.add_argument("--roi-json", required=True, help="Path to CFO ROI JSON.")
    p_rep.add_argument("--out", required=True, help="Output path for executive Markdown report.")
    p_rep.add_argument(
        "--out-json",
        default=None,
        help="Optional output path for consolidated executive JSON.",
    )
    p_rep.add_argument(
        "--html",
        default=None,
        help="Optional output path for self-contained interactive HTML dashboard.",
    )
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
