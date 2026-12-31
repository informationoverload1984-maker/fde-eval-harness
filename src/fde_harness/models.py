"""Typed data models for evaluation cases, provider responses, Pareto points, and CFO ROI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class EvalCase:
    """Single deterministic and/or judge-evaluated task case."""

    id: str
    category: str
    prompt: str
    ground_truth: dict[str, Any]
    checks: list[dict[str, Any]]
    system_prompt: str | None = None
    max_latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalCase:
        return cls(
            id=str(data["id"]),
            category=str(data.get("category", "general")),
            prompt=str(data["prompt"]),
            ground_truth=dict(data.get("ground_truth", {})),
            checks=list(data.get("checks", [])),
            system_prompt=data.get("system_prompt"),
            max_latency_ms=(
                float(data["max_latency_ms"])
                if data.get("max_latency_ms") is not None
                else None
            ),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(slots=True)
class ModelConfig:
    """Configuration for a model or workflow candidate."""

    name: str
    provider: str
    model_id: str
    base_url: str | None = None
    api_key_env: str | None = None
    input_cost_per_1m_usd: float = 0.0
    output_cost_per_1m_usd: float = 0.0
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_s: float = 30.0
    max_retries: int = 2
    system_prompt: str | None = None
    replay_profile: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(
            name=str(data["name"]),
            provider=str(data["provider"]),
            model_id=str(data["model_id"]),
            base_url=data.get("base_url"),
            api_key_env=data.get("api_key_env"),
            input_cost_per_1m_usd=float(data.get("input_cost_per_1m_usd", 0.0)),
            output_cost_per_1m_usd=float(data.get("output_cost_per_1m_usd", 0.0)),
            temperature=float(data.get("temperature", 0.0)),
            max_tokens=int(data.get("max_tokens", 512)),
            timeout_s=float(data.get("timeout_s", 30.0)),
            max_retries=int(data.get("max_retries", 2)),
            system_prompt=data.get("system_prompt"),
            replay_profile=dict(data.get("replay_profile", {})),
        )


@dataclass(slots=True)
class ProviderResponse:
    """Normalised output from a chat completion provider."""

    text: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CheckResult:
    """Outcome of one deterministic gate or rubric check."""

    name: str
    passed: bool
    detail: str
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EvalResult:
    """Per-case evaluation result for a single candidate."""

    case_id: str
    category: str
    candidate_name: str
    passed: bool
    score: float
    deterministic_passed: bool
    judge_score: float | None
    judge_rationale: str | None
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    checks: list[CheckResult]
    response_text: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "candidate_name": self.candidate_name,
            "passed": self.passed,
            "score": round(self.score, 6),
            "deterministic_passed": self.deterministic_passed,
            "judge_score": round(self.judge_score, 6) if self.judge_score is not None else None,
            "judge_rationale": self.judge_rationale,
            "latency_ms": round(self.latency_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "checks": [c.to_dict() for c in self.checks],
            "response_text": self.response_text,
            "error": self.error,
        }


@dataclass(slots=True)
class CandidateSummary:
    """Aggregate accuracy, latency, token, and cost metrics for one candidate."""

    name: str
    provider: str
    model_id: str
    total_cases: int
    passed_cases: int
    accuracy: float
    mean_score: float
    mean_judge_score: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    mean_latency_ms: float | None
    total_prompt_tokens: int
    total_completion_tokens: int
    cost_per_1k_usd: float
    error_count: int
    category_accuracy: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "provider": self.provider,
            "model_id": self.model_id,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "accuracy": round(self.accuracy, 6),
            "mean_score": round(self.mean_score, 6),
            "mean_judge_score": (
                round(self.mean_judge_score, 6) if self.mean_judge_score is not None else None
            ),
            "p50_latency_ms": round(self.p50_latency_ms, 2) if self.p50_latency_ms is not None else None,
            "p95_latency_ms": round(self.p95_latency_ms, 2) if self.p95_latency_ms is not None else None,
            "mean_latency_ms": round(self.mean_latency_ms, 2) if self.mean_latency_ms is not None else None,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "cost_per_1k_usd": round(self.cost_per_1k_usd, 6),
            "error_count": self.error_count,
            "provider_error_count": self.error_count,
            "valid_completions": self.total_cases - self.error_count,
            "category_accuracy": {k: round(v, 6) for k, v in self.category_accuracy.items()},
        }


@dataclass(slots=True)
class ParetoPoint:
    """3D Pareto dominance classification for one candidate."""

    candidate_name: str
    accuracy: float
    p95_latency_ms: float | None
    cost_per_1k_usd: float
    is_frontier: bool
    dominated_by: list[str] = field(default_factory=list)
    excluded_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_name": self.candidate_name,
            "accuracy": round(self.accuracy, 6),
            "p95_latency_ms": round(self.p95_latency_ms, 2) if self.p95_latency_ms is not None else None,
            "cost_per_1k_usd": round(self.cost_per_1k_usd, 6),
            "is_frontier": self.is_frontier,
            "dominated_by": list(self.dominated_by),
            "excluded_reason": self.excluded_reason,
        }


@dataclass(slots=True)
class RoiInputs:
    """Enterprise CFO ROI and payback model assumptions."""

    organisation_name: str
    currency: str
    currency_symbol: str
    fx_usd_to_currency: float
    monthly_task_volume: int
    baseline_fte_hours_per_month: float
    loaded_hourly_rate: float
    baseline_error_rate: float
    avg_rework_cost_per_error: float
    agent_accuracy: float
    automation_rate: float
    hitl_review_minutes_per_escalated_task: float
    inference_cost_per_1k_usd: float
    platform_monthly_cost: float
    fde_deployment_cost: float
    monthly_maintenance_cost: float
    candidate_name: str = "custom"
    synthetic: bool | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoiInputs:
        currency = str(data.get("currency", "GBP")).upper()
        default_symbol = "£" if currency == "GBP" else "$"
        default_fx = 0.79 if currency == "GBP" else 1.0
        return cls(
            organisation_name=str(data.get("organisation_name", "Enterprise Operations")),
            currency=currency,
            currency_symbol=str(data.get("currency_symbol", default_symbol)),
            fx_usd_to_currency=float(data.get("fx_usd_to_currency", default_fx)),
            monthly_task_volume=int(data["monthly_task_volume"]),
            baseline_fte_hours_per_month=float(data["baseline_fte_hours_per_month"]),
            loaded_hourly_rate=float(data["loaded_hourly_rate"]),
            baseline_error_rate=float(data["baseline_error_rate"]),
            avg_rework_cost_per_error=float(data["avg_rework_cost_per_error"]),
            agent_accuracy=float(data["agent_accuracy"]),
            automation_rate=float(data["automation_rate"]),
            hitl_review_minutes_per_escalated_task=float(
                data["hitl_review_minutes_per_escalated_task"]
            ),
            inference_cost_per_1k_usd=float(data["inference_cost_per_1k_usd"]),
            platform_monthly_cost=float(data["platform_monthly_cost"]),
            fde_deployment_cost=float(data["fde_deployment_cost"]),
            monthly_maintenance_cost=float(data["monthly_maintenance_cost"]),
            candidate_name=str(data.get("candidate_name", "custom")),
            synthetic=bool(data["synthetic"]) if data.get("synthetic") is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SensitivityCell:
    """Single cell in the 3x3 accuracy x adoption sensitivity matrix."""

    accuracy: float
    adoption: float
    year1_net_savings: float
    steady_state_annual_net_savings: float
    payback_months: float | None
    roi_12m_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": round(self.accuracy, 4),
            "adoption": round(self.adoption, 4),
            "year1_net_savings": round(self.year1_net_savings, 2),
            "steady_state_annual_net_savings": round(self.steady_state_annual_net_savings, 2),
            "payback_months": (
                round(self.payback_months, 2) if self.payback_months is not None else None
            ),
            "roi_12m_pct": round(self.roi_12m_pct, 2),
        }


@dataclass(slots=True)
class RoiReport:
    """Computed enterprise CFO ROI, payback period, and sensitivity output."""

    inputs: RoiInputs
    baseline_labour_monthly: float
    baseline_rework_monthly: float
    baseline_total_monthly: float
    baseline_total_annual: float
    post_manual_labour_monthly: float
    post_hitl_labour_monthly: float
    post_rework_monthly: float
    post_inference_monthly: float
    post_fixed_ops_monthly: float
    post_total_monthly: float
    post_total_annual: float
    monthly_net_savings: float
    gross_annual_savings: float
    steady_state_annual_net_savings: float
    year1_net_savings: float
    total_year1_investment: float
    payback_months: float | None
    roi_12m_pct: float
    break_even_monthly_volume: int | None
    sensitivity_matrix: list[SensitivityCell]

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": self.inputs.to_dict(),
            "baseline": {
                "labour_monthly": round(self.baseline_labour_monthly, 2),
                "rework_monthly": round(self.baseline_rework_monthly, 2),
                "total_monthly": round(self.baseline_total_monthly, 2),
                "total_annual": round(self.baseline_total_annual, 2),
            },
            "post_deployment": {
                "manual_labour_monthly": round(self.post_manual_labour_monthly, 2),
                "hitl_labour_monthly": round(self.post_hitl_labour_monthly, 2),
                "rework_monthly": round(self.post_rework_monthly, 2),
                "inference_monthly": round(self.post_inference_monthly, 2),
                "fixed_ops_monthly": round(self.post_fixed_ops_monthly, 2),
                "total_monthly": round(self.post_total_monthly, 2),
                "total_annual": round(self.post_total_annual, 2),
            },
            "summary": {
                "monthly_net_savings": round(self.monthly_net_savings, 2),
                "gross_annual_savings": round(self.gross_annual_savings, 2),
                "steady_state_annual_net_savings": round(self.steady_state_annual_net_savings, 2),
                "year1_net_savings": round(self.year1_net_savings, 2),
                "total_year1_investment": round(self.total_year1_investment, 2),
                "payback_months": (
                    round(self.payback_months, 2) if self.payback_months is not None else None
                ),
                "roi_12m_pct": round(self.roi_12m_pct, 2),
                "break_even_monthly_volume": self.break_even_monthly_volume,
            },
            "sensitivity_matrix": [c.to_dict() for c in self.sensitivity_matrix],
        }
