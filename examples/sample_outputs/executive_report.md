# Forward Deployed AI Executive Evaluation and ROI Brief: Thames Valley Retail Logistics Ltd

**Synthetic demonstration data: illustrative figures only, not measured production results.**

**Dataset Size:** 12 operational cases  
**Candidates Benchmarked:** 4  
**Recommended Deployment Candidate:** `grok-fast-api`  
**Pareto Frontier Winners:** `grok-high-effort-api`, `grok-fast-api`, `local-8b-vllm`

## 1. Decision Summary

- **Selected architecture:** `grok-fast-api` achieves 91.7% deterministic pass rate at $0.310 per 1,000 tasks.
- **Financial impact:** Year 1 net savings of £626,728.27 (after £32,000.00 one-off FDE deployment), with payback in **0.58 months** and **1083.5%** 12-month ROI.
- **Steady-state run-rate:** £658,728.27 annual net savings; break-even volume is 679 tasks/month.
- **Dominated candidates eliminated:** `local-32b-ollama`.

## 2. 3D Pareto Frontier (Accuracy vs p95 Latency vs Cost)

| Candidate | Accuracy | p95 Latency (ms) | Cost / 1k Tasks (USD) | Status | Dominated By |
| --- | ---: | ---: | ---: | --- | --- |
| `grok-high-effort-api` | 100.0% | 1492.1 | $2.272 | FRONTIER | None |
| `grok-fast-api` | 91.7% | 536.8 | $0.310 | FRONTIER | None |
| `local-8b-vllm` | 75.0% | 183.0 | $0.077 | FRONTIER | None |
| `local-32b-ollama` | 83.3% | 1355.3 | $0.475 | Dominated | grok-fast-api |

## 3. Category Accuracy Breakdown

| Candidate | carrier_sla_breach | cold_chain_escalation | customs_hs_validation | invoice_discrepancy | picking_exception |
| --- | ---: | ---: | ---: | ---: | ---: |
| `local-8b-vllm` | 50.0% | 100.0% | 50.0% | 66.7% | 100.0% |
| `local-32b-ollama` | 100.0% | 66.7% | 50.0% | 100.0% | 100.0% |
| `grok-fast-api` | 100.0% | 100.0% | 50.0% | 100.0% | 100.0% |
| `grok-high-effort-api` | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

## 4. CFO Financial Case

| Financial Metric | Baseline | Post-Deployment |
| --- | ---: | ---: |
| Monthly Operations Cost | £71,980.00 | £17,085.98 |
| Annual Operations Cost | £863,760.00 | £205,031.73 |
| Monthly Error Rework | £22,680.00 | £5,008.49 |
| Monthly Inference Spend | £0.00 | £3.74 |

## 5. Sensitivity Matrix (Year 1 Net Savings and Payback)

| Accuracy | Adoption | Year 1 Net Savings | Payback (Months) | 12-Month ROI |
| ---: | ---: | ---: | ---: | ---: |
| 81.7% | 65.0% | £420,141.42 | 0.85 | 726.5% |
| 81.7% | 85.0% | £567,200.32 | 0.64 | 980.5% |
| 81.7% | 95.0% | £640,729.77 | 0.57 | 1107.6% |
| 91.7% | 65.0% | £465,662.80 | 0.77 | 805.2% |
| 91.7% | 85.0% | £626,728.27 | 0.58 | 1083.5% |
| 91.7% | 95.0% | £707,261.01 | 0.52 | 1222.6% |
| 96.7% | 65.0% | £488,446.02 | 0.74 | 844.6% |
| 96.7% | 85.0% | £656,521.72 | 0.56 | 1135.0% |
| 96.7% | 95.0% | £740,559.57 | 0.50 | 1280.1% |
