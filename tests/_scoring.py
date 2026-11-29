# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Case status, summary and verdict computation, as the service does it.

This lives in the fake API only. The SDK never computes pass or fail: it reports raw scores
and reads the service's verdict. Keeping the rules here lets the fake behave like the service
so tests of the run loop mean something.

A rule is ``caseCriteria`` and ``gates``:

- a case passes when it meets every case criterion; it is NOT_SCORED when a criterion's
  evaluator has no result, an errored one, or not the value the threshold needs (a score for
  ``minScore`` or ``maxScore``, a label for ``passLabels``). With no criteria, a case that ran is
  PASSED. Without a
  rule a case that ran is COMPLETED. Evaluators outside the criteria never decide a case;
- the run's gates are checked in order, after an implicit ``notScoredRate`` max 0.05 gate that
  comes first when no gate names ``notScoredRate``. Every gate is reported; the first failing one
  decides the verdict.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omni_experiments.types import JsonDict

DEFAULT_MAX_NOT_SCORED_RATE = 0.05
IMPLICIT_NOT_SCORED_GATE: JsonDict = {
    "metric": {"notScoredRate": {}},
    "bound": {"max": DEFAULT_MAX_NOT_SCORED_RATE},
}
_REASON_CODES = {
    "notScoredRate": "NOT_SCORED_RATE_ABOVE_MAX",
    "passRate": "PASS_RATE_BELOW_MIN",
    "evaluatorAverage": "AVERAGE_BELOW_MIN",
}
# An evaluatorAverage max: a LOWER_IS_BETTER evaluator's average gate.
AVERAGE_ABOVE_MAX = "AVERAGE_ABOVE_MAX"


def criteria_of(rule: JsonDict | None) -> list[JsonDict]:
    """The rule's evaluator criteria (``EvaluatorCriterion``), in order."""
    if rule is None:
        return []
    return [c["evaluator"] for c in rule.get("caseCriteria") or [] if "evaluator" in c]


def _is_scored(result: JsonDict | None) -> bool:
    return (
        result is not None
        and "error" not in result
        and (result.get("score") is not None or result.get("label") is not None)
    )


def _has_value(threshold: JsonDict, result: JsonDict) -> bool:
    key = "label" if "passLabels" in threshold else "score"
    return result.get(key) is not None


def _meets(threshold: JsonDict, result: JsonDict) -> bool:
    score = result.get("score")
    if "minScore" in threshold:
        return score is not None and float(score) >= float(threshold["minScore"])
    if "maxScore" in threshold:
        return score is not None and float(score) <= float(threshold["maxScore"])
    label = result.get("label")
    return label is not None and label in threshold["passLabels"]


def derive_case_status(item: JsonDict, rule: JsonDict | None) -> tuple[str, str | None]:
    """Return ``(case.status, statusReason)`` for one reported item."""
    execution = item["executionStatus"]
    if execution in ("TARGET_ERROR", "TIMED_OUT", "NOT_RUN"):
        return execution, item.get("statusReason")
    if rule is None:
        return "COMPLETED", None

    by_id: dict[str, JsonDict] = {
        entry["evaluatorId"]: entry for entry in item.get("evaluators", [])
    }
    criteria = criteria_of(rule)
    for criterion in criteria:
        result = by_id.get(criterion["evaluatorId"])
        if (
            result is None
            or not _is_scored(result)
            or not _has_value(criterion["threshold"], result)
        ):
            error = (result or {}).get("error")
            return "NOT_SCORED", error["code"] if error else "EVALUATOR_ERROR"
    met = all(_meets(c["threshold"], by_id[c["evaluatorId"]]) for c in criteria)
    return ("PASSED" if met else "FAILED"), None


def _rate(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def summarize(
    cases: list[tuple[JsonDict, str]],
    declared_case_count: int | None,
    *,
    completed: bool,
    has_rule: bool,
) -> JsonDict:
    """Build ``ExperimentCaseSummary``. ``cases`` holds each case's latest item and derived status."""
    counts: dict[str, int] = {}
    for _item, status in cases:
        counts[status] = counts.get(status, 0) + 1
    reported = len(cases)
    total = max(declared_case_count or 0, reported)
    not_run = counts.get("NOT_RUN", 0) + (total - reported)
    done = reported - counts.get("NOT_RUN", 0)
    denominator = total if completed else done

    summary: JsonDict = {
        "casesTotal": total,
        "casesReported": reported,
        "casesDone": done,
        "passed": counts.get("PASSED", 0),
        "failed": counts.get("FAILED", 0),
        "completed": counts.get("COMPLETED", 0),
        "targetError": counts.get("TARGET_ERROR", 0),
        "timedOut": counts.get("TIMED_OUT", 0),
        "notScored": counts.get("NOT_SCORED", 0),
        "notRun": not_run,
    }
    not_scored_rate = _rate(counts.get("NOT_SCORED", 0), denominator)
    if not_scored_rate is not None:
        summary["notScoredRate"] = not_scored_rate
    # With a rule, whatever its gates: the share of cases that pass.
    if has_rule:
        pass_rate = _rate(counts.get("PASSED", 0), denominator)
        if pass_rate is not None:
            summary["passRate"] = pass_rate
    return summary


def metrics(
    cases: list[tuple[JsonDict, str]], declared: list[str], rule: JsonDict | None
) -> list[JsonDict]:
    """Per-evaluator metrics over scored cases (API EvaluatorMetric)."""
    criterion_by_id: dict[str, JsonDict] = {c["evaluatorId"]: c for c in criteria_of(rule)}
    out: list[JsonDict] = []
    for evaluator_id in declared:
        scores: list[float] = []
        labels: dict[str, int] = {}
        scored = 0
        passed = 0
        for item, _status in cases:
            result = next(
                (e for e in item.get("evaluators", []) if e["evaluatorId"] == evaluator_id), None
            )
            if result is None or not _is_scored(result):
                continue
            scored += 1
            if result.get("score") is not None:
                scores.append(float(result["score"]))
            if result.get("label") is not None:
                labels[result["label"]] = labels.get(result["label"], 0) + 1
            criterion = criterion_by_id.get(evaluator_id)
            if criterion is not None and _meets(criterion["threshold"], result):
                passed += 1
        metric: JsonDict = {"evaluatorId": evaluator_id, "scoredCount": scored}
        if scores:
            metric.update(average=sum(scores) / len(scores), min=min(scores), max=max(scores))
        if labels:
            metric["labelCounts"] = labels
        if evaluator_id in criterion_by_id:
            metric["passedCount"] = passed
        out.append(metric)
    return out


def gates_in_order(rule: JsonDict) -> list[JsonDict]:
    """The gates as the service checks them: the implicit not-scored gate first, when it applies."""
    gates: list[JsonDict] = list(rule["gates"])
    if not any("notScoredRate" in g["metric"] for g in gates):
        gates.insert(0, IMPLICIT_NOT_SCORED_GATE)
    return gates


def _percent(value: float) -> str:
    return f"{value * 100:.0f}%"


def _observed(metric: JsonDict, summary: JsonDict, by_id: dict[str, JsonDict]) -> float | None:
    if "passRate" in metric:
        return summary.get("passRate")
    if "notScoredRate" in metric:
        return summary.get("notScoredRate")
    return by_id.get(metric["evaluatorAverage"]["evaluatorId"], {}).get("average")


def _describe(metric: JsonDict, observed: float | None, limit: float, *, is_max: bool) -> str:
    """The service's verdict sentences (its verdict.experiment_* messages)."""
    if "notScoredRate" in metric:
        shown = "none" if observed is None else _percent(observed)
        return f"not-scored rate {shown} (maximum {_percent(limit)})"
    if "passRate" in metric:
        shown = "none" if observed is None else _percent(observed)
        return f"pass rate {shown} (required {_percent(limit)})"
    evaluator_id = metric["evaluatorAverage"]["evaluatorId"]
    shown = "none" if observed is None else f"{observed:.3f}"
    return f"{evaluator_id} average {shown} ({'maximum' if is_max else 'required'} {limit:.3f})"


def evaluate_rule(
    rule: JsonDict, summary: JsonDict, metric_list: list[JsonDict]
) -> tuple[list[JsonDict], str, str, str]:
    """Check every gate in order. Returns ``(checks, verdict, reasonCode, reason)`` for a COMPLETED run."""
    by_id: dict[str, JsonDict] = {m["evaluatorId"]: m for m in metric_list}
    checks: list[JsonDict] = []
    failing: tuple[str, str] | None = None
    for gate in gates_in_order(rule):
        metric, bound = gate["metric"], gate["bound"]
        observed = _observed(metric, summary, by_id)
        if "max" in bound:
            limit = float(bound["max"])
            # With nothing observed only a notScoredRate max holds (no case went unscored);
            # tests/golden/verdict pins it.
            ok = observed <= limit if observed is not None else "notScoredRate" in metric
        else:
            limit = float(bound["min"])
            ok = observed is not None and observed >= limit
        check: JsonDict = {
            "metric": dict(metric),
            "bound": dict(bound),
            "passed": ok,
            "decisive": False,
        }
        if observed is not None:
            check["observed"] = observed
        checks.append(check)
        if not ok and failing is None:
            name = next(iter(metric))
            code = AVERAGE_ABOVE_MAX if name == "evaluatorAverage" and "max" in bound else None
            failing = (
                code or _REASON_CODES[name],
                _describe(metric, observed, limit, is_max="max" in bound),
            )

    if failing is None:
        return checks, "PASSED", "PASSED", "all checks passed"
    first_failed = next(c for c in checks if not c["passed"])
    first_failed["decisive"] = True
    return checks, "FAILED", failing[0], failing[1]
