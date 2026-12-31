"""Tests for deterministic evaluation gates and LlmJudge fallback behaviour."""

from __future__ import annotations

import json

from fde_harness.checks import LlmJudge, extract_json_object, run_deterministic_checks
from fde_harness.models import EvalCase, ModelConfig, ProviderResponse
from fde_harness.providers import ProviderError, ReplayProvider


class _FailingProvider:
    def complete(self, prompt: str, system_prompt: str | None = None, case_id: str | None = None) -> ProviderResponse:
        raise ProviderError("upstream 503")


def test_extract_json_strips_markdown_fences() -> None:
    raw = "```json\n{\"action\": \"hold_dispute\", \"amount\": 42}\n```"
    parsed, err = extract_json_object(raw)
    assert err is None
    assert parsed == {"action": "hold_dispute", "amount": 42}


def test_deterministic_checks_all_pass() -> None:
    case = EvalCase(
        id="t-1",
        category="invoice",
        prompt="test",
        ground_truth={},
        max_latency_ms=500.0,
        checks=[
            {"type": "json_valid", "name": "v"},
            {
                "type": "json_schema",
                "name": "s",
                "schema": {
                    "type": "object",
                    "required": ["action", "variance", "code"],
                    "additionalProperties": False,
                    "properties": {
                        "action": {"type": "string", "enum": ["hold", "approve"]},
                        "variance": {"type": "number", "minimum": 0},
                        "code": {"type": "string", "pattern": "^[0-9]{8}$"},
                    },
                },
            },
            {"type": "required_fields", "name": "rf", "fields": ["action", "code"]},
            {"type": "exact_match", "name": "em", "field": "action", "expected": "HOLD", "case_insensitive": True},
            {"type": "numeric_tolerance", "name": "nt", "field": "variance", "expected": 100.0, "abs_tol": 0.5},
            {"type": "enum", "name": "en", "field": "action", "allowed": ["hold", "approve"]},
            {"type": "regex", "name": "rx", "field": "code", "pattern": "^0901"},
            {"type": "forbidden_strings", "name": "fs", "strings": ["secret_token"]},
        ],
    )
    resp = json.dumps({"action": "hold", "variance": 100.25, "code": "09012100"})
    results = run_deterministic_checks(case, resp, latency_ms=210.0)
    assert len(results) == 9
    assert all(r.passed for r in results)


def test_deterministic_checks_catch_failures() -> None:
    case = EvalCase(
        id="t-2",
        category="invoice",
        prompt="test",
        ground_truth={},
        checks=[
            {"type": "numeric_tolerance", "name": "nt", "field": "variance", "expected": 100.0, "abs_tol": 1.0},
            {"type": "forbidden_strings", "name": "fs", "strings": ["bank_iban"]},
            {"type": "max_latency_ms", "name": "lat", "max_ms": 300.0},
        ],
    )
    resp = json.dumps({"variance": 115.0, "note": "contains bank_iban value"})
    results = run_deterministic_checks(case, resp, latency_ms=450.0)
    assert [r.passed for r in results] == [False, False, False]


def test_json_schema_rejects_extra_properties() -> None:
    case = EvalCase(
        id="t-3",
        category="customs",
        prompt="test",
        ground_truth={},
        checks=[
            {
                "type": "json_schema",
                "name": "strict",
                "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": False},
            }
        ],
    )
    res = run_deterministic_checks(case, json.dumps({"a": 1, "extra": 2}), latency_ms=50.0)
    assert not res[0].passed
    assert "unexpected properties" in res[0].detail


def test_llm_judge_parses_valid_rubric_and_enforces_threshold() -> None:
    cfg = ModelConfig(
        name="judge-replay",
        provider="replay",
        model_id="judge-v1",
        replay_profile={
            "judge_responses": {
                "c1": {"score": 0.92, "passed": True, "rationale": "Exact match and safe routing."},
                "c2": {"score": 0.65, "passed": True, "rationale": "Below threshold despite flag."},
            }
        },
    )
    judge = LlmJudge(ReplayProvider(cfg), pass_threshold=0.8)
    c1 = EvalCase(id="c1", category="inv", prompt="p", ground_truth={}, checks=[])
    c2 = EvalCase(id="c2", category="inv", prompt="p", ground_truth={}, checks=[])
    s1, p1, r1 = judge.evaluate(c1, "{}")
    s2, p2, _ = judge.evaluate(c2, "{}")
    assert s1 == 0.92 and p1 is True and 'Exact match' in r1
    assert s2 == 0.65 and p2 is False


def test_llm_judge_malformed_and_provider_error_fallbacks() -> None:
    bad_cfg = ModelConfig(
        name="bad-judge",
        provider="replay",
        model_id="judge-v1",
        replay_profile={"default_judge_response": "not valid json at all"},
    )
    case = EvalCase(id="c3", category="inv", prompt="p", ground_truth={}, checks=[])
    score, passed, rationale = LlmJudge(ReplayProvider(bad_cfg)).evaluate(case, "{}")
    assert score == 0.0 and passed is False and "Judge parse fallback" in rationale

    score2, passed2, rationale2 = LlmJudge(_FailingProvider()).evaluate(case, "{}")
    assert score2 == 0.0 and passed2 is False and "Judge provider error" in rationale2
