# fde-harness: Forward Deployed AI Evaluation and CFO ROI Harness

A lightweight, zero-dependency Python package for Forward Deployed Engineers (FDEs) and AI deployment teams. It turns model selection from subjective demos into an auditable 3D Pareto frontier (accuracy, p95 latency, inference cost) paired with a CFO-ready payback and sensitivity model.

## Why This Exists

Enterprise AI pilots stall when engineering benchmarks and finance spreadsheets live in separate worlds. `fde-harness` bridges both in one reproducible pipeline:

- **Deterministic gates first:** validate strict JSON schemas, required fields, exact matches, numeric tolerances, enums, regexes, forbidden strings, and latency ceilings before spending tokens on a rubric judge.
- **Local and API endpoints without proprietary SDK bloat:** standard `/v1/chat/completions` and Ollama `/api/chat` client built purely on Python `urllib.request` (works with vLLM, Ollama, llama.cpp server, and the Grok API at `https://api.grok.com/v1/chat/completions`), plus an offline `replay` provider for deterministic CI.
- **Exact 3D Pareto frontier:** automatically separates non-dominated architectures from dominated candidates across accuracy (maximise), p95 latency (minimise), and cost per 1,000 tasks (minimise).
- **CFO-defensible financial model:** converts evaluated accuracy and inference cost into monthly/annual cost breakdowns, Year 1 net savings, payback period, 12-month ROI, steady-state break-even volume, and a 3x3 accuracy vs adoption sensitivity matrix.

## Architecture

```mermaid
flowchart LR
    A[Operational Dataset<br/>JSONL Cases + Ground Truth] --> B[Eval Runner<br/>HttpChat / Ollama / Replay]
    B --> C[Deterministic Gates<br/>Schema, Tolerance, Regex, SLA]
    B --> D[Optional LLM Judge<br/>Strict JSON Rubric + Fallback]
    C --> E[3D Pareto Scorer<br/>Accuracy x p95 Latency x Cost]
    D --> E
    E --> F[CFO ROI Model<br/>Payback, Break-Even, 3x3 Sensitivity]
    E --> G[Executive Report<br/>Board-Ready Markdown + JSON]
    F --> G
```

## Installation

Requires Python 3.10+. Runtime dependencies: none (Python standard library only). Test dependency: `pytest`.

Using `uv` (recommended):

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -e ".[dev]"
```

Or using standard `venv` and `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quickstart (Offline Replay Mode)

The repository ships with a synthetic 12-case UK retail and logistics operations dataset (`examples/retail_logistics_eval.jsonl`) covering supplier invoice discrepancy triage, customs HS-code validation, cold-chain escalation, warehouse picking exceptions, and carrier SLA breaches.

### 1. Run Evaluation and 3D Pareto Scoring

```bash
.venv/bin/fde-harness eval \
  --dataset examples/retail_logistics_eval.jsonl \
  --models examples/models_replay.json \
  --out examples/sample_outputs/eval_results.json
```

Live output:

```text
Evaluated 12 cases across 4 candidates.
Candidate                    Acc    p95 ms      $/1k Status      Dominated By
-----------------------------------------------------------------------------
grok-high-effort-api      100.0%    1492.1     2.272 FRONTIER    -
grok-fast-api              91.7%     536.8     0.310 FRONTIER    -
local-8b-vllm              75.0%     183.0     0.077 FRONTIER    -
local-32b-ollama           83.3%    1355.3     0.475 dominated   grok-fast-api
Saved evaluation results to examples/sample_outputs/eval_results.json
```

### 2. Compute CFO ROI and Payback Period

Inject the live evaluated accuracy and inference cost of a Pareto winner directly into the UK CFO assumptions file:

```bash
.venv/bin/fde-harness roi \
  --config examples/cfo_roi_retail_uk.json \
  --eval-results examples/sample_outputs/eval_results.json \
  --candidate grok-fast-api \
  --out-md examples/sample_outputs/cfo_roi_report.md \
  --out-json examples/sample_outputs/cfo_roi_report.json
```

Live output:

```text
CFO ROI (grok-fast-api): Year 1 Net=£626,728.27, Payback=0.58 months, 12m ROI=1083.5%
Saved ROI Markdown to examples/sample_outputs/cfo_roi_report.md and JSON to examples/sample_outputs/cfo_roi_report.json
```

These figures are **synthetic demonstration data** for a fictional retailer, produced from the assumptions in `examples/cfo_roi_retail_uk.json`:

- Deployment cost: £32,000 one-off. Payback of 0.58 months = £32,000 / £54,894.02 monthly net savings.
- Year 1 investment: £57,844.93 = £32,000 deployment + 12 x (£1,200 platform + £950 maintenance + £3.74 inference). 12-month ROI of 1083.5% = £626,728.27 Year 1 net savings / £57,844.93.
- Volume and labour: 18,000 tasks/month, 1,450 baseline FTE hours/month at £34/hour loaded, 4.5% baseline error rate at £28 rework per error.
- Agent: 91.7% evaluated accuracy, 85% automation rate, 3.5 minutes of human review per escalated task, £1,200/month platform cost, £950/month maintenance.

They are a worked example of the model, not measured results from a real deployment.

### 3. Generate the Combined Executive Report

```bash
.venv/bin/fde-harness report \
  --eval-results examples/sample_outputs/eval_results.json \
  --roi-json examples/sample_outputs/cfo_roi_report.json \
  --out examples/sample_outputs/executive_report.md \
  --out-json examples/sample_outputs/executive_report.json \
  --html examples/sample_outputs/executive_report.html
```

Passing `--html` writes a self-contained dark-navy (`#07111F`) blueprint dashboard (`examples/sample_outputs/executive_report.html`) with an interactive 3D-annotated SVG Pareto chart and live vanilla-JS CFO payback sliders. Zero external CDNs or JavaScript libraries; opens cleanly offline.

Reports automatically label replayed evaluations and the bundled retail example as **Synthetic demonstration data**. Set "synthetic" to true or false in the ROI configuration to control this notice.

## Connecting Live Local or Cloud Endpoints

Switch `"provider": "replay"` to `"http_chat"` (for vLLM, llama.cpp server, or the Grok API) or `"ollama"` (for local Ollama `/api/chat`):

```json
{
  "models": [
    {
      "name": "grok-fast-live",
      "provider": "http_chat",
      "model_id": "grok-3-mini-fast",
      "base_url": "https://api.grok.com/v1",
      "api_key_env": "GROK_API_KEY",
      "input_cost_per_1m_usd": 0.45,
      "output_cost_per_1m_usd": 1.05
    },
    {
      "name": "local-ollama-live",
      "provider": "ollama",
      "model_id": "qwen2.5:32b-instruct",
      "base_url": "http://localhost:11434",
      "input_cost_per_1m_usd": 0.72,
      "output_cost_per_1m_usd": 1.44
    }
  ]
}
```

## Running Tests

```bash
.venv/bin/pytest -v
```

## Project Layout

```text
pyproject.toml
src/fde_harness/
  models.py       # Typed dataclasses for cases, configs, Pareto points, and ROI
  providers.py    # Stdlib HttpChatProvider (/v1/chat/completions, Ollama) + ReplayProvider
  checks.py       # Deterministic gates + optional structured LlmJudge
  runner.py       # Dataset/model loaders, percentile latency, cost accounting, runner
  pareto.py       # Exact 3D Pareto dominance scorer + Markdown/ASCII formatters
  roi.py          # Enterprise CFO ROI, payback, break-even, and 3x3 sensitivity model
  report.py       # Combined board-ready executive Markdown + JSON + HTML generator
  html_report.py  # Self-contained #07111F blueprint interactive SVG + CFO HTML dashboard
  cli.py          # argparse CLI (eval, roi, report)
examples/         # Synthetic UK retail/logistics dataset, replay models, CFO config, sample outputs
tests/            # Pytest suite covering gates, HTTP retries, Pareto ties, ROI maths, and CLI e2e
```

## Licence

MIT. See `LICENSE`.
