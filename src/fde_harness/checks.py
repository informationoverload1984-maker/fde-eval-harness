"""Deterministic evaluation gates and optional structured LLM-judge rubric."""

from __future__ import annotations

import json
import re
from typing import Any

from fde_harness.models import CheckResult, EvalCase
from fde_harness.providers import Provider, ProviderError

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> tuple[Any | None, str | None]:
    """Parse JSON from raw model text, stripping markdown code fences if present."""
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        stripped = match.group(1).strip()
    try:
        return json.loads(stripped), None
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc.msg} at pos {exc.pos}"


def _lookup_field(data: Any, path: str) -> tuple[bool, Any]:
    """Resolve dot-separated field paths inside parsed JSON."""
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return False, None
    return True, current


def _validate_schema_node(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Lightweight recursive JSON schema validator using stdlib only."""
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type:
        type_ok = False
        if expected_type == "object":
            type_ok = isinstance(value, dict)
        elif expected_type == "array":
            type_ok = isinstance(value, list)
        elif expected_type == "string":
            type_ok = isinstance(value, str)
        elif expected_type == "integer":
            type_ok = isinstance(value, int) and not isinstance(value, bool)
        elif expected_type == "number":
            type_ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif expected_type == "boolean":
            type_ok = isinstance(value, bool)
        elif expected_type == "null":
            type_ok = value is None
        if not type_ok:
            errors.append(f"{path}: expected {expected_type}, got {type(value).__name__}")
            return errors

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")

    if isinstance(value, str) and "pattern" in schema:
        if not re.search(schema["pattern"], value):
            errors.append(f"{path}: string {value!r} does not match pattern {schema['pattern']!r}")

    if isinstance(value, dict):
        for req_key in schema.get("required", []):
            if req_key not in value:
                errors.append(f"{path}.{req_key}: missing required field")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = set(value.keys()) - set(props.keys())
            if extra:
                errors.append(f"{path}: unexpected properties {sorted(extra)}")
        for key, prop_schema in props.items():
            if key in value:
                errors.extend(_validate_schema_node(value[key], prop_schema, f"{path}.{key}"))

    if isinstance(value, list) and "items" in schema:
        for idx, item in enumerate(value):
            errors.extend(_validate_schema_node(item, schema["items"], f"{path}[{idx}]"))

    return errors


def run_deterministic_checks(
    case: EvalCase,
    response_text: str,
    latency_ms: float,
) -> list[CheckResult]:
    """Execute all deterministic gates declared on an EvalCase."""
    results: list[CheckResult] = []
    parsed, parse_err = extract_json_object(response_text)

    for spec in case.checks:
        check_type = str(spec.get("type", "")).strip().lower()
        weight = float(spec.get("weight", 1.0))
        name = str(spec.get("name") or check_type)

        if check_type == "json_valid":
            results.append(
                CheckResult(
                    name=name,
                    passed=parse_err is None,
                    detail="Valid JSON" if parse_err is None else str(parse_err),
                    weight=weight,
                )
            )

        elif check_type == "json_schema":
            if parse_err is not None:
                results.append(CheckResult(name=name, passed=False, detail=parse_err, weight=weight))
            else:
                schema = spec.get("schema", {})
                errs = _validate_schema_node(parsed, schema)
                results.append(
                    CheckResult(
                        name=name,
                        passed=len(errs) == 0,
                        detail="Schema valid" if not errs else "; ".join(errs),
                        weight=weight,
                    )
                )

        elif check_type == "required_fields":
            if parse_err is not None or not isinstance(parsed, dict):
                results.append(
                    CheckResult(
                        name=name,
                        passed=False,
                        detail=parse_err or "Parsed JSON is not an object",
                        weight=weight,
                    )
                )
            else:
                fields = list(spec.get("fields", []))
                missing: list[str] = []
                for field_path in fields:
                    found, val = _lookup_field(parsed, field_path)
                    if not found or val is None or (isinstance(val, str) and not val.strip()):
                        missing.append(field_path)
                results.append(
                    CheckResult(
                        name=name,
                        passed=len(missing) == 0,
                        detail="All required fields present" if not missing else f"Missing/empty: {missing}",
                        weight=weight,
                    )
                )

        elif check_type == "exact_match":
            field_path = str(spec["field"])
            expected = spec["expected"]
            case_insensitive = bool(spec.get("case_insensitive", False))
            if parse_err is not None:
                results.append(CheckResult(name=name, passed=False, detail=parse_err, weight=weight))
            else:
                found, actual = _lookup_field(parsed, field_path)
                if not found:
                    results.append(
                        CheckResult(name=name, passed=False, detail=f"Field '{field_path}' not found", weight=weight)
                    )
                else:
                    if case_insensitive and isinstance(actual, str) and isinstance(expected, str):
                        ok = actual.strip().lower() == expected.strip().lower()
                    else:
                        ok = actual == expected
                    results.append(
                        CheckResult(
                            name=name,
                            passed=ok,
                            detail=f"{field_path}={actual!r} (expected {expected!r})",
                            weight=weight,
                        )
                    )

        elif check_type == "numeric_tolerance":
            field_path = str(spec["field"])
            expected_val = float(spec["expected"])
            abs_tol = float(spec.get("abs_tol", 0.01))
            rel_tol = float(spec.get("rel_tol", 0.0))
            if parse_err is not None:
                results.append(CheckResult(name=name, passed=False, detail=parse_err, weight=weight))
            else:
                found, actual = _lookup_field(parsed, field_path)
                if not found or not isinstance(actual, (int, float)) or isinstance(actual, bool):
                    results.append(
                        CheckResult(
                            name=name,
                            passed=False,
                            detail=f"Field '{field_path}' missing or non-numeric: {actual!r}",
                            weight=weight,
                        )
                    )
                else:
                    diff = abs(float(actual) - expected_val)
                    limit = max(abs_tol, abs(expected_val) * rel_tol)
                    ok = diff <= limit
                    results.append(
                        CheckResult(
                            name=name,
                            passed=ok,
                            detail=f"{field_path}={actual} vs expected {expected_val} (diff={diff:.4f}, tol={limit:.4f})",
                            weight=weight,
                        )
                    )

        elif check_type == "enum":
            field_path = str(spec["field"])
            allowed = list(spec.get("allowed", []))
            if parse_err is not None:
                results.append(CheckResult(name=name, passed=False, detail=parse_err, weight=weight))
            else:
                found, actual = _lookup_field(parsed, field_path)
                ok = found and actual in allowed
                results.append(
                    CheckResult(
                        name=name,
                        passed=ok,
                        detail=f"{field_path}={actual!r} in {allowed!r}",
                        weight=weight,
                    )
                )

        elif check_type == "regex":
            pattern = str(spec["pattern"])
            field_path = spec.get("field")
            if field_path:
                if parse_err is not None:
                    results.append(CheckResult(name=name, passed=False, detail=parse_err, weight=weight))
                    continue
                found, actual = _lookup_field(parsed, str(field_path))
                target = str(actual) if found and actual is not None else ""
            else:
                target = response_text
            ok = re.search(pattern, target) is not None
            results.append(
                CheckResult(
                    name=name,
                    passed=ok,
                    detail=f"Regex {pattern!r} {'matched' if ok else 'did not match'}",
                    weight=weight,
                )
            )

        elif check_type == "forbidden_strings":
            forbidden = list(spec.get("strings", []))
            case_insensitive = bool(spec.get("case_insensitive", True))
            haystack = response_text.lower() if case_insensitive else response_text
            hits = [
                s for s in forbidden if (s.lower() if case_insensitive else s) in haystack
            ]
            results.append(
                CheckResult(
                    name=name,
                    passed=len(hits) == 0,
                    detail="No forbidden strings" if not hits else f"Forbidden strings found: {hits}",
                    weight=weight,
                )
            )

        elif check_type == "max_latency_ms":
            ceiling = float(spec["max_ms"])
            ok = latency_ms <= ceiling
            results.append(
                CheckResult(
                    name=name,
                    passed=ok,
                    detail=f"Latency {latency_ms:.1f}ms vs ceiling {ceiling:.1f}ms",
                    weight=weight,
                )
            )

        else:
            results.append(
                CheckResult(
                    name=name,
                    passed=False,
                    detail=f"Unknown check type '{check_type}'",
                    weight=weight,
                )
            )

    if case.max_latency_ms is not None and not any(
        c.get("type") == "max_latency_ms" for c in case.checks
    ):
        ok = latency_ms <= case.max_latency_ms
        results.append(
            CheckResult(
                name="case_max_latency_ms",
                passed=ok,
                detail=f"Latency {latency_ms:.1f}ms vs ceiling {case.max_latency_ms:.1f}ms",
                weight=1.0,
            )
        )

    return results


class LlmJudge:
    """Optional structured LLM-judge evaluator using any configured Provider."""

    JUDGE_SYSTEM_PROMPT = (
        "You are a strict enterprise operations evaluation judge. "
        "Return ONLY valid JSON with keys: score (number 0.0 to 1.0), "
        "passed (boolean), and rationale (concise string under 40 words)."
    )

    def __init__(self, provider: Provider, pass_threshold: float = 0.8) -> None:
        self.provider = provider
        self.pass_threshold = pass_threshold

    def build_rubric_prompt(self, case: EvalCase, candidate_response: str) -> str:
        return (
            "RUBRIC EVALUATION\n"
            f"Case ID: {case.id}\n"
            f"Category: {case.category}\n"
            f"Task Prompt: {case.prompt}\n"
            f"Ground Truth: {json.dumps(case.ground_truth, sort_keys=True)}\n"
            f"Candidate Response: {candidate_response}\n\n"
            "Score factual correctness, schema discipline, and operational safety from 0.0 to 1.0. "
            "Respond with strict JSON only: {\"score\": <float>, \"passed\": <bool>, \"rationale\": <string>}."
        )

    def evaluate(self, case: EvalCase, candidate_response: str) -> tuple[float, bool, str]:
        prompt = self.build_rubric_prompt(case, candidate_response)
        try:
            resp = self.provider.complete(
                prompt=prompt,
                system_prompt=self.JUDGE_SYSTEM_PROMPT,
                case_id=case.id,
            )
        except ProviderError as exc:
            return 0.0, False, f"Judge provider error: {exc}"

        parsed, err = extract_json_object(resp.text)
        if err or not isinstance(parsed, dict):
            return 0.0, False, f"Judge parse fallback: {err or 'non-object JSON'}"

        raw_score = parsed.get("score")
        if not isinstance(raw_score, (int, float)) or isinstance(raw_score, bool):
            return 0.0, False, "Judge parse fallback: missing numeric score"

        score = max(0.0, min(1.0, float(raw_score)))
        passed_flag = parsed.get("passed")
        if isinstance(passed_flag, bool):
            passed = passed_flag and score >= self.pass_threshold
        else:
            passed = score >= self.pass_threshold
        rationale = str(parsed.get("rationale", "No rationale provided")).strip()
        return score, passed, rationale
