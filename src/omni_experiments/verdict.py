# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Case status, run summary and verdict, as the Experiments service computes them.

Used by local mode only (:mod:`omni_experiments.local`), where no service is called. For every
other run the service decides the verdict and the SDK reads it back from
``CompleteExperimentRun``.

It implements the verdict rules below, on the API's wire shapes: a reported case is an
``ExperimentCaseResult`` dict, a rule an ``ExperimentRule`` dict. The golden cases in
``tests/golden/verdict`` pin the rules, and the service must agree with them: a change to the rules
changes the golden cases first.

- **A case** passes when it meets every case criterion (a score at least ``minScore`` or at most
  ``maxScore``, or a label in ``passLabels``). It is NOT_SCORED when a criterion's evaluator has no
  result, an errored one, or not the value its threshold needs. With no criteria a case the agent
  completed passes; without a rule it stays COMPLETED. Evaluators in no criterion never decide a
  case.
- **The run** is checked against every gate, in order: an implicit ``notScoredRate`` max 0.05
  first when no min or max gate names it, then the rule's gates. Comparing with a control adds no
  gate. Every gate is reported; the first failing one decides the verdict.
- **A control** is compared under the overlap rules: only the cases both runs have (by caseId),
  only the evaluators both runs declare, and a result missing or errored on either side skipped.
  A vsControl check with nothing to compare is left out of the checks. ``regressedScores`` counts
  the case and evaluator pairs the run scored worse than its control, by each evaluator's
  direction in the run's evaluators (``scoreDirection``; absent is HIGHER_IS_BETTER).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Context, Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from omni_experiments.types import JsonDict

DEFAULT_MAX_NOT_SCORED_RATE = 0.05
IMPLICIT_NOT_SCORED_RATE_GATE: JsonDict = {
    "metric": {"notScoredRate": {}},
    "bound": {"max": DEFAULT_MAX_NOT_SCORED_RATE},
}
PAIRED_METRICS = frozenset({"regressedCases", "fixedCases", "regressedScores", "unpairedCaseRate"})
_HIGHER_IS_BETTER = frozenset({"passRate", "evaluatorAverage", "fixedCases"})
LOWER_IS_BETTER = "LOWER_IS_BETTER"
# Statuses of a case the agent completed: its scores count, and a control's can be judged again.
SCORED_STATUSES = frozenset({"PASSED", "FAILED", "NOT_SCORED", "COMPLETED"})
# Statuses that judge a case: what pairing counts on both sides.
_JUDGED_STATUSES = frozenset({"PASSED", "FAILED"})
_MAX_LABELS = 16
_OVERFLOW_LABEL = "overflow"
# Averages and relative deltas are divided to 16 significant digits, rounding half to even.
_DIVISION = Context(prec=16, rounding=ROUND_HALF_EVEN)

_REASON_CODES = {
    "notScoredRate": "NOT_SCORED_RATE_ABOVE_MAX",
    "passRate": "PASS_RATE_BELOW_MIN",
    "evaluatorAverage": "AVERAGE_BELOW_MIN",
    "regressedCases": "REGRESSED_CASES_ABOVE_MAX",
    "fixedCases": "FIXED_CASES_BELOW_MIN",
    "regressedScores": "SCORE_REGRESSED",
    "unpairedCaseRate": "UNPAIRED_CASE_RATE_ABOVE_MAX",
}

# The verdict reasons, in the English the service writes them.
MESSAGES = {
    "passed": "all checks passed",
    "did_not_finish": "run did not finish ({0})",
    "observed_none": "none",
    "not_scored_rate": "not-scored rate {0} (maximum {1})",
    "not_scored_rate_min": "not-scored rate {0} (minimum {1})",
    "pass_rate": "pass rate {0} (required {1})",
    "pass_rate_max": "pass rate {0} (maximum {1})",
    "average": "{0} average {1} (required {2})",
    "average_max": "{0} average {1} (maximum {2})",
    "pass_rate_vs_control": "pass rate {0} vs control {1} (change {2}, required at least {3})",
    "not_scored_rate_vs_control": (
        "not-scored rate {0} vs control {1} (change {2}, required at least {3})"
    ),
    "average_vs_control": "{0} average {1} vs control {2} (change {3}, required at least {4})",
    "regressed_cases": "regressed cases {0} (maximum {1})",
    "fixed_cases": "fixed cases {0} (required at least {1})",
    "regressed_scores": "{0} scores were worse than the control's",
    "unpaired_case_rate": "unpaired case rate {0} (maximum {1})",
    "control_did_not_finish": "the control run did not finish",
}


def _message(key: str, *args: str) -> str:
    return MESSAGES[key].format(*args)


# ------------------------------------------------------------------------------ rules


def _metric_name(metric: JsonDict) -> str:
    return next(iter(metric))


def criteria_of(rule: JsonDict | None) -> list[JsonDict]:
    """The rule's evaluator criteria (``EvaluatorCriterion``), in order."""
    if rule is None:
        return []
    return [c["evaluator"] for c in rule.get("caseCriteria") or [] if "evaluator" in c]


def needs_control(gate: JsonDict) -> bool:
    """Whether ``gate`` is judged against the control: a vsControl bound, or a paired metric."""
    return (
        "vsControl" in (gate.get("bound") or {}) or _metric_name(gate["metric"]) in PAIRED_METRICS
    )


def effective_gates(rule: JsonDict, *, with_control_gates: bool = True) -> list[JsonDict]:
    """The gates in the order the service checks them.

    The implicit notScoredRate max 0.05 first when no min or max gate names notScoredRate (a
    vsControl gate on it doesn't count), then the rule's gates. Without ``with_control_gates``,
    for when the control side isn't known, the gates that need the control are left out.
    """
    gates: list[JsonDict] = list(rule.get("gates") or [])
    bounded = any(
        _metric_name(g["metric"]) == "notScoredRate"
        and g.get("bound")
        and "vsControl" not in g["bound"]
        for g in gates
    )
    ordered = gates if bounded else [IMPLICIT_NOT_SCORED_RATE_GATE, *gates]
    return ordered if with_control_gates else [g for g in ordered if not needs_control(g)]


def lower_is_better_ids(evaluators: Iterable[JsonDict] | None) -> frozenset[str]:
    """The evaluators declared LOWER_IS_BETTER; every other one is higher-is-better."""
    return frozenset(
        str(e["evaluatorId"])
        for e in evaluators or []
        if e.get("scoreDirection") == LOWER_IS_BETTER
    )


def higher_is_better(metric: JsonDict, lower: frozenset[str] = frozenset()) -> bool:
    """Whether a higher value of ``metric`` is better: an evaluatorAverage by its evaluator's
    direction (``lower``: the run's LOWER_IS_BETTER evaluators)."""
    name = _metric_name(metric)
    if name == "evaluatorAverage":
        return metric["evaluatorAverage"]["evaluatorId"] not in lower
    return name in _HIGHER_IS_BETTER


# ------------------------------------------------------------------------- one case


def _is_scored(result: JsonDict | None) -> bool:
    return (
        result is not None
        and not result.get("error")
        and (result.get("score") is not None or result.get("label") is not None)
    )


def _has_threshold_value(result: JsonDict, criterion: JsonDict) -> bool:
    key = "label" if "passLabels" in criterion["threshold"] else "score"
    return result.get(key) is not None


def _meets(result: JsonDict, criterion: JsonDict) -> bool:
    threshold = criterion["threshold"]
    score = result.get("score")
    if "minScore" in threshold:
        return score is not None and float(score) >= float(threshold["minScore"])
    if "maxScore" in threshold:
        return score is not None and float(score) <= float(threshold["maxScore"])
    label = result.get("label")
    return label is not None and label in threshold["passLabels"]


def _error_code(result: JsonDict | None) -> str | None:
    error = (result or {}).get("error")
    return error.get("code") if isinstance(error, dict) else None


def derive_case(item: JsonDict, rule: JsonDict | None) -> tuple[str, str | None]:
    """``(status, statusReason)`` for one reported case, by the service's case status rules."""
    execution = item["executionStatus"]
    if execution != "COMPLETED":
        return execution, item.get("statusReason")
    if rule is None:
        return "COMPLETED", None
    by_id = {e["evaluatorId"]: e for e in item.get("evaluators") or []}
    criteria = criteria_of(rule)
    for criterion in criteria:
        result = by_id.get(criterion["evaluatorId"])
        if result is None or not _is_scored(result) or not _has_threshold_value(result, criterion):
            return "NOT_SCORED", _error_code(result) or "EVALUATOR_ERROR"
    met = all(_meets(by_id[c["evaluatorId"]], c) for c in criteria)
    return ("PASSED" if met else "FAILED"), None


def record_passed(result: JsonDict, rule: JsonDict | None) -> bool | None:
    """An evaluator entry's ``passed``: only for a criterion evaluator the rule could judge."""
    criterion = next(
        (c for c in criteria_of(rule) if c["evaluatorId"] == result.get("evaluatorId")), None
    )
    if criterion is None or not _is_scored(result) or not _has_threshold_value(result, criterion):
        return None
    return _meets(result, criterion)


def judged(item: JsonDict, status: str, rule: JsonDict) -> str:
    """A case's status under ``rule`` (a control's cases are judged with the target's rule)."""
    if status not in SCORED_STATUSES:
        return status
    return derive_case({**item, "executionStatus": "COMPLETED"}, rule)[0]


# ------------------------------------------------------------------------- the run


@dataclass(frozen=True)
class AcceptedCase:
    """A case as the run keeps it: the latest reported item and its derived status."""

    item: JsonDict
    status: str


@dataclass(frozen=True)
class PairedCases:
    """A run's cases paired with its control's by caseId, both judged under the run's rule."""

    regressed: int
    fixed: int
    unpaired_case_rate: float


@dataclass(frozen=True)
class RegressedScores:
    """The case and evaluator pairs the run scored worse than its control (``count``), and that
    count per evaluator compared (``by_evaluator``, in the run's evaluator order; an evaluator is
    listed once a case had a usable result for it on both sides, so 0 means compared, none worse)."""

    count: int
    by_evaluator: dict[str, int]


@dataclass(frozen=True)
class ControlSide:
    """What a verdict needs from the control: its cases, how many it declared, and the evaluators
    it declares (None: the run's own, as a live control's are)."""

    cases: Mapping[str, AcceptedCase]
    declared_case_count: int | None
    evaluators: list[JsonDict] | None = None


def _only_criteria_of(rule: JsonDict, evaluators: set[str]) -> JsonDict:
    """``rule`` with only the case criteria on ``evaluators``."""
    kept = [
        c
        for c in rule.get("caseCriteria") or []
        if "evaluator" not in c or c["evaluator"]["evaluatorId"] in evaluators
    ]
    return {**rule, "caseCriteria": kept}


def _shared(target: list[JsonDict], control: list[JsonDict]) -> list[str]:
    """The evaluator ids both runs declare, in the run's order."""
    theirs = {e["evaluatorId"] for e in control}
    return list(dict.fromkeys(e["evaluatorId"] for e in target if e["evaluatorId"] in theirs))


def pair(
    target: Mapping[str, AcceptedCase],
    control: Mapping[str, AcceptedCase],
    rule: JsonDict,
    shared: set[str] | None = None,
) -> PairedCases:
    """Regressed and fixed over the run's cases judged on both sides under ``rule`` with its
    criteria on ``shared`` only (all of them when None); unpairedCaseRate over every case either
    side has, under the whole rule."""
    tw = {k: judged(c.item, c.status, rule) for k, c in target.items()}
    cw = {k: judged(v.item, v.status, rule) for k, v in control.items()}
    union = set(tw) | set(cw)
    judged_on_both = sum(
        1 for k in union if tw.get(k) in _JUDGED_STATUSES and cw.get(k) in _JUDGED_STATUSES
    )
    narrowed = rule if shared is None else _only_criteria_of(rule, shared)
    t = {k: judged(c.item, c.status, narrowed) for k, c in target.items()}
    c = {k: judged(v.item, v.status, narrowed) for k, v in control.items()}
    paired = [k for k in target if t[k] in _JUDGED_STATUSES and c.get(k) in _JUDGED_STATUSES]
    return PairedCases(
        regressed=sum(1 for k in paired if c[k] == "PASSED" and t[k] == "FAILED"),
        fixed=sum(1 for k in paired if c[k] == "FAILED" and t[k] == "PASSED"),
        unpaired_case_rate=0.0 if not union else (len(union) - judged_on_both) / len(union),
    )


def _usable(case: AcceptedCase, evaluator_id: str) -> JsonDict | None:
    """The case's result for ``evaluator_id``, when it has one that isn't errored."""
    found = next(
        (e for e in case.item.get("evaluators") or [] if e.get("evaluatorId") == evaluator_id),
        None,
    )
    return None if found is None or found.get("error") else found


def regressed_scores(
    target: Mapping[str, AcceptedCase],
    control: Mapping[str, AcceptedCase],
    rule: JsonDict,
    target_evaluators: list[JsonDict],
    control_evaluators: list[JsonDict],
) -> RegressedScores:
    """The regressedScores metric: for each case both runs have and ran to scoring, on each
    evaluator both declare, whether the run scored worse than the control.

    By score (lower, or higher for an evaluator the run declares LOWER_IS_BETTER; the control's
    declared direction isn't read) for a minScore or maxScore criterion, or with none for a NUMERIC
    evaluator (the run's scale, else the control's) or one with no scale; by label for a passLabels
    criterion (the control's passes and the run's doesn't). A CATEGORICAL evaluator with no
    criterion isn't compared, and neither is a result missing, errored or lacking the value.
    """
    control_scales = {e["evaluatorId"]: e.get("ratingScale") for e in control_evaluators}
    thresholds = {c["evaluatorId"]: c["threshold"] for c in criteria_of(rule)}
    compared: list[tuple[str, str, bool]] = []  # (evaluator, "score" or "label", lower is better)
    seen: set[str] = set()
    for e in target_evaluators:
        evaluator_id = e["evaluatorId"]
        if evaluator_id not in control_scales or evaluator_id in seen:
            continue
        seen.add(evaluator_id)
        threshold = thresholds.get(evaluator_id)
        if threshold is not None and "passLabels" in threshold:
            compared.append((evaluator_id, "label", False))
        elif threshold is not None or (
            (e.get("ratingScale") or control_scales[evaluator_id]) != "CATEGORICAL"
        ):
            compared.append((evaluator_id, "score", e.get("scoreDirection") == LOWER_IS_BETTER))
    pairs = [
        k
        for k, case in target.items()
        if case.status in SCORED_STATUSES and k in control and control[k].status in SCORED_STATUSES
    ]
    by_evaluator: dict[str, int] = {}
    for evaluator_id, kind, lower in compared:
        for case_id in pairs:
            t = _usable(target[case_id], evaluator_id)
            c = _usable(control[case_id], evaluator_id)
            if t is None or c is None or t.get(kind) is None or c.get(kind) is None:
                continue
            if kind == "label":
                labels = thresholds[evaluator_id]["passLabels"]
                worse = c["label"] in labels and t["label"] not in labels
            else:
                ts, cs = float(t["score"]), float(c["score"])
                worse = ts > cs if lower else ts < cs
            by_evaluator[evaluator_id] = by_evaluator.get(evaluator_id, 0) + int(worse)
    return RegressedScores(sum(by_evaluator.values()), by_evaluator)


@dataclass(frozen=True)
class _ControlView:
    """The control's side of a verdict under the overlap rules: the paired metrics, each run's
    passRate and notScoredRate over the matched cases (None without one), and, per shared
    evaluator, each run's average over the matched cases scored on both (None without one)."""

    paired: PairedCases
    scores: RegressedScores
    target_rates: tuple[float | None, float | None]
    control_rates: tuple[float | None, float | None]
    averages: dict[str, tuple[float | None, float | None]]
    lower: frozenset[str]

    def vs_control(self, metric: JsonDict) -> tuple[float, float] | None:
        name = _metric_name(metric)
        if name == "passRate":
            t, c = self.target_rates[0], self.control_rates[0]
        elif name == "notScoredRate":
            t, c = self.target_rates[1], self.control_rates[1]
        elif name == "evaluatorAverage":
            found = self.averages.get(metric["evaluatorAverage"]["evaluatorId"])
            if found is None:
                return None
            t, c = found
        else:
            return None
        return None if t is None or c is None else (t, c)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    total = sum((_dec(v) for v in values), Decimal(0))
    return float(_DIVISION.divide(total, Decimal(len(values))))


def _control_view(
    target: Mapping[str, AcceptedCase],
    control: Mapping[str, AcceptedCase],
    target_evaluators: list[JsonDict],
    control_evaluators: list[JsonDict],
    rule: JsonDict,
) -> _ControlView:
    shared = _shared(target_evaluators, control_evaluators)
    shared_rule = _only_criteria_of(rule, set(shared))
    matched = [k for k in target if k in control]

    def rates(cases: Mapping[str, AcceptedCase]) -> tuple[float | None, float | None]:
        if not matched:
            return None, None
        statuses = [judged(cases[k].item, cases[k].status, shared_rule) for k in matched]
        return (
            sum(1 for s in statuses if s == "PASSED") / len(matched),
            sum(1 for s in statuses if s == "NOT_SCORED") / len(matched),
        )

    scored = [
        k
        for k in matched
        if target[k].status in SCORED_STATUSES and control[k].status in SCORED_STATUSES
    ]
    averages: dict[str, tuple[float | None, float | None]] = {}
    for evaluator_id in shared:
        both = []
        for k in scored:
            t, c = _usable(target[k], evaluator_id), _usable(control[k], evaluator_id)
            if t and c and t.get("score") is not None and c.get("score") is not None:
                both.append((float(t["score"]), float(c["score"])))
        averages[evaluator_id] = (_mean([b[0] for b in both]), _mean([b[1] for b in both]))
    return _ControlView(
        paired=pair(target, control, rule, set(shared)),
        scores=regressed_scores(target, control, rule, target_evaluators, control_evaluators),
        target_rates=rates(target),
        control_rates=rates(control),
        averages=averages,
        lower=lower_is_better_ids(target_evaluators),
    )


def _dec(value: float) -> Decimal:
    """A double's decimal value, as Java's ``BigDecimal.valueOf`` reads it (its shortest repr)."""
    return Decimal(repr(float(value)))


def delta(
    metric: JsonDict, target: float, control: float, mode: str, lower: frozenset[str] = frozenset()
) -> float:
    """The vsControl delta, signed so that positive is better (an evaluatorAverage by its
    evaluator's direction, ``lower`` being the LOWER_IS_BETTER ones); RATIO divides by |control|."""
    diff = _dec(target) - _dec(control)
    if not higher_is_better(metric, lower):
        diff = -diff
    if mode == "ABSOLUTE":
        return float(diff)
    if control != 0.0:
        return float(_DIVISION.divide(diff, abs(_dec(control))))
    if diff == 0:
        return 0.0
    return math.inf if diff > 0 else -math.inf


def _top_labels(counts: dict[str, int]) -> dict[str, int]:
    """The 16 most frequent labels (ties in code-point order), the rest summed under overflow."""
    counts = {k: v for k, v in counts.items() if v > 0}
    if not counts:
        return {}
    ranked = sorted(
        ((k, v) for k, v in counts.items() if k != _OVERFLOW_LABEL),
        key=lambda kv: (-kv[1], [ord(ch) for ch in kv[0]]),
    )
    top = dict(ranked[:_MAX_LABELS])
    overflow = sum(v for _, v in ranked[_MAX_LABELS:]) + counts.get(_OVERFLOW_LABEL, 0)
    if overflow > 0:
        top[_OVERFLOW_LABEL] = overflow
    return top


def _metrics(
    cases: Iterable[AcceptedCase], declared: list[str], rule: JsonDict | None
) -> list[JsonDict]:
    """Per-evaluator metrics over the cases the agent completed (the API's EvaluatorMetric)."""
    criteria = {c["evaluatorId"]: c for c in criteria_of(rule)}
    scored_cases = [c for c in cases if c.status in SCORED_STATUSES]
    out: list[JsonDict] = []
    for evaluator_id in declared:
        entries = [
            e
            for c in scored_cases
            for e in (c.item.get("evaluators") or [])
            if e["evaluatorId"] == evaluator_id
        ]
        ok = [e for e in entries if not e.get("error")]
        scores = [float(e["score"]) for e in ok if e.get("score") is not None]
        labels: dict[str, int] = {}
        for e in ok:
            if e.get("label") is not None:
                labels[e["label"]] = labels.get(e["label"], 0) + 1
        metric: JsonDict = {
            "evaluatorId": evaluator_id,
            "scoredCount": sum(1 for e in entries if _is_scored(e)),
        }
        if scores:
            metric["average"] = _mean(scores)
            metric["min"] = min(scores)
            metric["max"] = max(scores)
        top = _top_labels(labels)
        if top:
            metric["labelCounts"] = top
        criterion = criteria.get(evaluator_id)
        if criterion is not None:
            metric["passedCount"] = sum(
                1
                for e in entries
                if _is_scored(e) and _has_threshold_value(e, criterion) and _meets(e, criterion)
            )
        out.append(metric)
    return out


def _rate(numerator: int, denominator: int) -> float | None:
    return None if denominator <= 0 else numerator / denominator


def _summary(
    cases: list[AcceptedCase], declared_case_count: int | None, run_status: str, *, has_rule: bool
) -> JsonDict:
    counts: dict[str, int] = {}
    for case in cases:
        counts[case.status] = counts.get(case.status, 0) + 1
    reported = len(cases)
    total = max(declared_case_count or 0, reported)
    not_run_reported = counts.get("NOT_RUN", 0)
    done = reported - not_run_reported
    denominator = total if run_status == "COMPLETED" else done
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
        "notRun": not_run_reported + (total - reported),
    }
    pass_rate = _rate(counts.get("PASSED", 0), denominator) if has_rule else None
    if pass_rate is not None:
        summary["passRate"] = pass_rate
    not_scored_rate = _rate(counts.get("NOT_SCORED", 0), denominator)
    if not_scored_rate is not None:
        summary["notScoredRate"] = not_scored_rate
    return summary


def _observe(
    metric: JsonDict, summary: JsonDict, metrics: list[JsonDict], view: _ControlView | None
) -> float | None:
    name = _metric_name(metric)
    if name == "passRate":
        return summary.get("passRate")
    if name == "notScoredRate":
        return summary.get("notScoredRate")
    if name == "evaluatorAverage":
        evaluator_id = metric["evaluatorAverage"]["evaluatorId"]
        found = next((m for m in metrics if m["evaluatorId"] == evaluator_id), None)
        return None if found is None else found.get("average")
    if view is None:
        return None
    if name == "regressedCases":
        return float(view.paired.regressed)
    if name == "fixedCases":
        return float(view.paired.fixed)
    if name == "regressedScores":
        return float(view.scores.count)
    return view.paired.unpaired_case_rate


def holds(gate: JsonDict, observed: float | None) -> bool:
    """At least a min, at most a max, and, for regressedScores (no bound), none at all. With no
    observed value only a notScoredRate max holds."""
    bound = gate.get("bound")
    if observed is None:
        return _metric_name(gate["metric"]) == "notScoredRate" and "max" in (bound or {})
    if bound is None:
        return _metric_name(gate["metric"]) == "regressedScores" and observed == 0.0
    if "min" in bound:
        return observed >= float(bound["min"])
    if "max" in bound:
        return observed <= float(bound["max"])
    return False


def _check(gate: JsonDict, observed: float | None, *, passed: bool) -> JsonDict:
    check: JsonDict = {"metric": dict(gate["metric"])}
    if gate.get("bound") is not None:
        check["bound"] = dict(gate["bound"])
    check.update(passed=passed, decisive=False)
    if observed is not None:
        check["observed"] = observed
    return check


@dataclass(frozen=True)
class Outcome:
    """A run's computed fields: what ``CompleteExperimentRun`` would return."""

    summary: JsonDict
    metrics: list[JsonDict]
    checks: list[JsonDict]
    verdict: str | None = None
    verdict_reason_code: str | None = None
    verdict_reason: str | None = None
    control_pass_rate: float | None = None

    def to_wire(self) -> JsonDict:
        wire: JsonDict = {"summary": self.summary, "metrics": self.metrics}
        if self.checks:
            wire["checks"] = self.checks
        for key, value in (
            ("verdict", self.verdict),
            ("verdictReasonCode", self.verdict_reason_code),
            ("verdictReason", self.verdict_reason),
            # On the API's run summary (ExperimentRunSummary): the control's pass rate under
            # this run's rule, written when the run ends.
            ("controlPassRate", self.control_pass_rate),
        ):
            if value is not None:
                wire[key] = value
        return wire


def outcome(
    cases: Iterable[AcceptedCase],
    *,
    declared_case_count: int | None,
    declared: list[str],
    rule: JsonDict | None,
    run_status: str,
    status_reason: str | None = None,
    control: ControlSide | None = None,
    target_cases: Mapping[str, AcceptedCase] | None = None,
    with_control_gates: bool = True,
    evaluators: list[JsonDict] | None = None,
) -> Outcome:
    """The run's summary, metrics, checks and verdict, by the service's verdict rules.

    ``run_status`` is the status the outcome is for: COMPLETED rates over casesTotal, any other
    over casesDone. A COMPLETED run gets a verdict; DID_NOT_FINISH gets DID_NOT_FINISH with no
    decisive check; RUNNING gets its checks and no verdict. With ``control`` (and the run's cases
    by caseId in ``target_cases``) the vsControl and paired gates are judged against it, under the
    overlap rules. ``evaluators`` are the run's declared evaluators (ratingScale, scoreDirection);
    None is ``declared`` with neither.
    """
    run_evaluators = (
        evaluators if evaluators is not None else [{"evaluatorId": d} for d in declared]
    )
    case_list = list(cases)
    if control is not None and run_status != "COMPLETED":
        # The service judges the control gates only when the run completes; until then (and for
        # a run that didn't finish) they are left out of the checks.
        control, with_control_gates = None, False
    if rule is None or control is None:
        return _outcome(
            case_list,
            declared_case_count,
            declared,
            rule,
            run_status,
            status_reason,
            None,
            with_control_gates=with_control_gates,
        )
    control_cases = [
        AcceptedCase(c.item, judged(c.item, c.status, rule)) for c in control.cases.values()
    ]
    control_outcome = _outcome(
        control_cases,
        control.declared_case_count,
        declared,
        rule,
        "COMPLETED",
        None,
        None,
        with_control_gates=True,
    )
    by_id = target_cases if target_cases is not None else {c.item["caseId"]: c for c in case_list}
    view = _control_view(
        by_id,
        control.cases,
        run_evaluators,
        control.evaluators if control.evaluators is not None else run_evaluators,
        rule,
    )
    result = _outcome(
        case_list,
        declared_case_count,
        declared,
        rule,
        run_status,
        status_reason,
        view,
        with_control_gates=with_control_gates,
    )
    return Outcome(
        result.summary,
        result.metrics,
        result.checks,
        result.verdict,
        result.verdict_reason_code,
        result.verdict_reason,
        control_outcome.summary.get("passRate"),
    )


def control_did_not_finish(
    cases: Iterable[AcceptedCase],
    *,
    declared_case_count: int | None,
    declared: list[str],
    rule: JsonDict | None,
) -> Outcome:
    """A COMPLETED run whose control did not finish: no verdict from the gates, no checks."""
    own = _outcome(
        list(cases),
        declared_case_count,
        declared,
        rule,
        "COMPLETED",
        None,
        None,
        with_control_gates=False,
    )
    if rule is None:
        return own
    return Outcome(
        own.summary,
        own.metrics,
        [],
        "DID_NOT_FINISH",
        "CONTROL_DID_NOT_FINISH",
        _message("control_did_not_finish"),
    )


def _outcome(
    cases: list[AcceptedCase],
    declared_case_count: int | None,
    declared: list[str],
    rule: JsonDict | None,
    run_status: str,
    status_reason: str | None,
    control: _ControlView | None,
    *,
    with_control_gates: bool,
) -> Outcome:
    summary = _summary(cases, declared_case_count, run_status, has_rule=rule is not None)
    metrics = _metrics(cases, declared, rule)
    if rule is None:
        return Outcome(summary, metrics, [])

    checks: list[JsonDict] = []
    for gate in effective_gates(rule, with_control_gates=with_control_gates):
        vs = (gate.get("bound") or {}).get("vsControl")
        if control is not None and vs is not None:
            # Both values over the matched cases; nothing to compare leaves the check out.
            values = control.vs_control(gate["metric"])
            if values is None:
                continue
            observed, control_observed = values
            d = delta(gate["metric"], observed, control_observed, vs["mode"], control.lower)
            check = _check(gate, observed, passed=d >= float(vs["minDelta"]))
            check["controlObserved"] = control_observed
            if math.isfinite(d):
                check["delta"] = d
            checks.append(check)
        else:
            observed = _observe(gate["metric"], summary, metrics, control)
            check = _check(gate, observed, passed=holds(gate, observed))
            if control is not None and _metric_name(gate["metric"]) == "regressedScores":
                # As the service sends it: the evaluators with a regression, in the run's order.
                check["observedByEvaluator"] = [
                    {"evaluatorId": evaluator_id, "count": n}
                    for evaluator_id, n in control.scores.by_evaluator.items()
                    if n > 0
                ]
            checks.append(check)

    if run_status == "COMPLETED":
        decisive = next((c for c in checks if not c["passed"]), None)
        if decisive is None:
            return Outcome(summary, metrics, checks, "PASSED", "PASSED", _message("passed"))
        decisive["decisive"] = True
        lower = control.lower if control is not None else frozenset()
        return Outcome(
            summary, metrics, checks, "FAILED", reason_code(decisive), describe(decisive, lower)
        )
    if run_status == "DID_NOT_FINISH":
        return Outcome(
            summary,
            metrics,
            checks,
            "DID_NOT_FINISH",
            status_reason,
            _message("did_not_finish", status_reason or "UNKNOWN"),
        )
    return Outcome(summary, metrics, checks)


def reason_code(check: JsonDict) -> str:
    """BELOW_CONTROL for a failed vsControl check, AVERAGE_ABOVE_MAX for an evaluatorAverage max
    (a LOWER_IS_BETTER evaluator's), else its metric's code."""
    bound = check.get("bound") or {}
    if "vsControl" in bound:
        return "BELOW_CONTROL"
    if _metric_name(check["metric"]) == "evaluatorAverage" and "max" in bound:
        return "AVERAGE_ABOVE_MAX"
    return _REASON_CODES[_metric_name(check["metric"])]


# ------------------------------------------------------------------------ the reason


def _fixed(value: float, places: int) -> str:
    """Java's ``%.Nf``: half-up on the double's shortest decimal."""
    quantum = Decimal(1).scaleb(-places)
    return f"{_dec(value).quantize(quantum, rounding=ROUND_HALF_UP):f}"


def _percent(value: float) -> str:
    return _fixed(value * 100, 0) + "%"


def _average(value: float) -> str:
    return _fixed(value, 3)


def _signed(value: float, places: int, suffix: str) -> str:
    if value == math.inf:
        return "+∞"
    if value == -math.inf:
        return "-∞"
    text = _fixed(abs(value), places)
    sign = "-" if math.copysign(1.0, value) < 0 else "+"
    return f"{sign}{text}{suffix}"


def describe(check: JsonDict, lower: frozenset[str] = frozenset()) -> str:
    """The verdict reason for a failed ``check``, in the service's English (``lower``: the run's
    LOWER_IS_BETTER evaluators, for a delta the check leaves out)."""
    none = _message("observed_none")
    metric = check["metric"]
    name = _metric_name(metric)
    bound = check.get("bound") or {}
    observed: float | None = check.get("observed")
    if name == "regressedScores":
        return _message("regressed_scores", none if observed is None else _fixed(observed, 0))
    vs = bound.get("vsControl")
    if vs is not None and name not in PAIRED_METRICS:
        ratio = vs["mode"] == "RATIO"

        def value(v: float | None) -> str:
            if v is None:
                return none
            return _average(v) if name == "evaluatorAverage" else _percent(v)

        def change(v: float | None) -> str:
            if v is None:
                return none
            if ratio:
                return _signed(v * 100, 1, "%")
            if name == "evaluatorAverage":
                return _signed(v, 3, "")
            return _signed(v * 100, 1, " pp")

        delta_value = check.get("delta")
        if (
            delta_value is None
            and check.get("controlObserved") is not None
            and observed is not None
        ):
            # A delta left out of the check is infinite (RATIO against a control of 0).
            delta_value = delta(metric, observed, check["controlObserved"], vs["mode"], lower)
        args = (
            value(observed),
            value(check.get("controlObserved")),
            change(delta_value),
            change(float(vs["minDelta"])),
        )
        if name == "passRate":
            return _message("pass_rate_vs_control", *args)
        if name == "notScoredRate":
            return _message("not_scored_rate_vs_control", *args)
        return _message("average_vs_control", metric["evaluatorAverage"]["evaluatorId"], *args)

    limit = float(bound.get("min", bound.get("max")) or 0.0)
    is_max = "max" in bound
    if name == "notScoredRate":
        key = "not_scored_rate" if is_max else "not_scored_rate_min"
        return _message(key, none if observed is None else _percent(observed), _percent(limit))
    if name == "passRate":
        key = "pass_rate_max" if is_max else "pass_rate"
        return _message(key, none if observed is None else _percent(observed), _percent(limit))
    if name == "evaluatorAverage":
        key = "average_max" if is_max else "average"
        return _message(
            key,
            metric["evaluatorAverage"]["evaluatorId"],
            none if observed is None else _average(observed),
            _average(limit),
        )
    if name == "regressedCases":
        return _message(
            "regressed_cases", none if observed is None else _fixed(observed, 0), _fixed(limit, 0)
        )
    if name == "fixedCases":
        return _message(
            "fixed_cases", none if observed is None else _fixed(observed, 0), _fixed(limit, 0)
        )
    return _message(
        "unpaired_case_rate", none if observed is None else _percent(observed), _percent(limit)
    )
