# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load and validate a rule.

The SDK transports the rule; the service applies it. The API's rule is ``caseCriteria`` (what
a case must meet to pass) and ``gates`` (what the run must meet). A rule file is either:

- **the evaluator form**: ``minPassRate``, ``maxNotScoredRate`` and ``evaluators`` with a flat
  per-evaluator ``minScore``, ``maxScore`` or ``passLabels`` and an optional ``minAverage`` (with
  ``minScore``) or ``maxAverage`` (with ``maxScore``). It is translated field for field: each
  evaluator becomes an ``evaluator`` case criterion, in order; the gates are ``notScoredRate`` max
  (only when ``maxNotScoredRate`` is given and is not the service's 0.05 default), then
  ``passRate`` min, then ``evaluatorAverage`` min or max for each ``minAverage`` or
  ``maxAverage``, in evaluator order;
- **the API form**: ``caseCriteria`` and ``gates`` as the API takes them, checked here and sent
  as they are, and an optional ``scoreDirections`` map.

An evaluator's score direction (the API's ``scoreDirection``) is HIGHER_IS_BETTER unless the rule
says otherwise: a ``maxScore`` threshold or ``maxAverage``, an ``evaluatorAverage`` gate with a
``max``, an evaluator form ``scoreDirection``, or an API form ``scoreDirections`` entry, which is
how a rule names the direction of an evaluator it has no threshold or average for (one that only
a ``regressedScores`` or ``vsControl`` gate compares). They must agree.

Either form may carry a ``name``; a file's name defaults to the file's stem.
"""

from __future__ import annotations

import importlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omni_experiments.errors import UsageError

if TYPE_CHECKING:
    from omni_experiments.types import JsonDict

_YAML_SUFFIXES = (".yaml", ".yml")
# The service applies this not-scored bound when no gate names notScoredRate.
DEFAULT_MAX_NOT_SCORED_RATE = 0.05
_MAX_CRITERIA = 20
_MAX_GATES = 20
_EVALUATOR_FORM = ("minPassRate", "maxNotScoredRate", "evaluators")
_API_FORM = ("caseCriteria", "gates", "scoreDirections")
HIGHER_IS_BETTER = "HIGHER_IS_BETTER"
LOWER_IS_BETTER = "LOWER_IS_BETTER"
_DIRECTIONS = (HIGHER_IS_BETTER, LOWER_IS_BETTER)
# Each metric's direction: higher is better takes a min, lower is better a max. evaluatorAverage
# follows its evaluator's direction (min, or max for LOWER_IS_BETTER); regressedScores takes no bound.
_METRIC_BOUND: dict[str, str | None] = {
    "passRate": "min",
    "notScoredRate": "max",
    "evaluatorAverage": "min",
    "regressedCases": "max",
    "fixedCases": "min",
    "regressedScores": None,
    "unpairedCaseRate": "max",
}
_RATE_METRICS = frozenset({"passRate", "notScoredRate", "unpairedCaseRate"})
# Metrics that compare the run's cases with the control's: they need a control, and take a min or
# max only, or no bound for regressedScores (the API rejects vsControl on them).
PAIRED_METRICS = frozenset({"regressedCases", "fixedCases", "regressedScores", "unpairedCaseRate"})
_DELTA_MODES = ("ABSOLUTE", "RATIO")


@dataclass(frozen=True)
class LoadedRule:
    """A validated rule, ready for the ``rule`` block of a run."""

    rule: JsonDict  # the API's ExperimentRule: {source, name, caseCriteria, gates}
    # The rating scale each evaluator the rule names must have: from its criterion's threshold,
    # or NUMERIC for an evaluatorAverage gate. Used when the SDK creates the experiment.
    rating_scales: dict[str, str]
    # True when a gate names a paired metric or a vsControl bound: the run then needs a control.
    needs_control: bool = False
    # The evaluators the rule makes LOWER_IS_BETTER, declared with that scoreDirection. Every other
    # evaluator is HIGHER_IS_BETTER, the API's default, and is declared without one.
    lower_is_better: frozenset[str] = frozenset()

    @property
    def evaluator_ids(self) -> list[str]:
        return list(self.rating_scales)


def load_rule(rule: str | Path | JsonDict) -> LoadedRule:
    """Load a rule from a file path, an inline JSON string, or a dict."""
    source = "INLINE"
    name: str | None = None
    raw: Any
    if isinstance(rule, dict):
        raw = rule
    else:
        text = str(rule)
        path = Path(text)
        if text.lstrip().startswith("{"):
            raw = _parse_json(text, "inline rule")
        elif path.is_file():
            source = "FILE"
            name = path.stem
            raw = _parse_file(path)
        else:
            raise UsageError(f"rule {text!r} is neither a file nor inline JSON")
    return _validate(raw, source, name)


def _parse_json(text: str, what: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise UsageError(f"{what} is not valid JSON: {exc}") from exc


def _parse_file(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in _YAML_SUFFIXES:
        try:
            yaml: Any = importlib.import_module("yaml")
        except ImportError as exc:
            raise UsageError(
                f"{path} is YAML, which needs PyYAML (reinstall omni-experiments); "
                "or write the rule as JSON"
            ) from exc
        try:
            return yaml.safe_load(text)  # safe_load only: rule files are untrusted input
        except Exception as exc:  # yaml.YAMLError, but yaml is loaded dynamically
            raise UsageError(f"{path} is not valid YAML: {exc}") from exc
    return _parse_json(text, str(path))


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UsageError(f"rule: {field} must be a number")
    number = float(value)
    if not math.isfinite(number):
        # NaN and infinity parse from JSON/YAML, but no score is ever >= them, so every case
        # would fail with nothing explaining why.
        raise UsageError(f"rule: {field} must be a finite number")
    return number


def _rate(value: Any, field: str) -> float:
    number = _number(value, field)
    if not 0.0 <= number <= 1.0:
        raise UsageError(f"rule: {field} must be between 0 and 1")
    return number


def _validate(raw: Any, source: str, file_name: str | None) -> LoadedRule:
    if not isinstance(raw, dict):
        raise UsageError("rule must be an object")
    body: JsonDict = raw
    api_form = [k for k in _API_FORM if k in body]
    evaluator_form = [k for k in _EVALUATOR_FORM if k in body]
    if api_form and evaluator_form:
        raise UsageError(
            f"rule: {', '.join(api_form)} and {', '.join(evaluator_form)} are two rule forms; "
            "give caseCriteria and gates, or minPassRate and evaluators"
        )
    if api_form:
        criteria, gates, scales, lower = _from_api_form(body)
    else:
        criteria, gates, scales, lower = _from_evaluator_form(body)
    needs_control = any(
        next(iter(g["metric"])) in PAIRED_METRICS or "vsControl" in g.get("bound", {})
        for g in gates
    )

    rule_name = body.get("name") if isinstance(body.get("name"), str) else file_name
    experiment_rule: JsonDict = {"source": source, "caseCriteria": criteria, "gates": gates}
    if rule_name:
        experiment_rule["name"] = rule_name
    return LoadedRule(
        rule=experiment_rule,
        rating_scales=scales,
        needs_control=needs_control,
        lower_is_better=frozenset(lower),
    )


def _direction(value: Any, field: str) -> str:
    if value not in _DIRECTIONS:
        raise UsageError(f"rule: {field} must be one of {', '.join(_DIRECTIONS)}")
    return str(value)


class _Directions:
    """Each evaluator's score direction as the rule fixes it, refusing two that disagree."""

    def __init__(self) -> None:
        self._by_id: dict[str, tuple[str, str]] = {}  # evaluator -> (direction, what fixed it)

    def fix(self, evaluator_id: str, direction: str, why: str) -> None:
        known = self._by_id.get(evaluator_id)
        if known is None:
            self._by_id[evaluator_id] = (direction, why)
        elif known[0] != direction:
            raise UsageError(
                f"rule: evaluator {evaluator_id!r} is {known[0]} ({known[1]}) and "
                f"{direction} ({why}); a lower-is-better evaluator takes maxScore and maxAverage "
                "(an evaluatorAverage max), a higher-is-better one minScore and minAverage"
            )

    def lower(self) -> set[str]:
        return {k for k, (d, _) in self._by_id.items() if d == LOWER_IS_BETTER}


# ------------------------------------------------------------------ the evaluator form


def _from_evaluator_form(
    body: JsonDict,
) -> tuple[list[JsonDict], list[JsonDict], dict[str, str], set[str]]:
    if "minPassRate" not in body:
        raise UsageError("rule: minPassRate is required (or give caseCriteria and gates)")
    min_pass_rate = _rate(body["minPassRate"], "minPassRate")
    max_not_scored = (
        _rate(body["maxNotScoredRate"], "maxNotScoredRate") if "maxNotScoredRate" in body else None
    )

    evaluators_raw = body.get("evaluators")
    if not isinstance(evaluators_raw, list) or not evaluators_raw:
        raise UsageError("rule: evaluators must be a non-empty list")

    criteria: list[JsonDict] = []
    averages: list[JsonDict] = []
    scales: dict[str, str] = {}
    directions = _Directions()
    for position, entry in enumerate(evaluators_raw):
        if not isinstance(entry, dict):
            raise UsageError(f"rule: evaluators[{position}] must be an object")
        item: JsonDict = entry
        evaluator_id = item.get("evaluatorId")
        if not isinstance(evaluator_id, str) or not evaluator_id:
            raise UsageError(f"rule: evaluators[{position}].evaluatorId is required")
        if evaluator_id in scales:
            raise UsageError(f"rule: evaluator {evaluator_id!r} appears more than once")
        has_labels = "passLabels" in item
        threshold = _threshold(item, f"evaluator {evaluator_id!r}")
        scales[evaluator_id] = "CATEGORICAL" if has_labels else "NUMERIC"
        criteria.append({"evaluator": {"evaluatorId": evaluator_id, "threshold": threshold}})
        if "scoreDirection" in item:
            if has_labels:
                raise UsageError(
                    f"rule: evaluator {evaluator_id!r} has scoreDirection, which a categorical "
                    "evaluator (passLabels) doesn't take"
                )
            directions.fix(
                evaluator_id,
                _direction(item["scoreDirection"], f"evaluators[{position}].scoreDirection"),
                "its scoreDirection",
            )
        _fix_by_threshold(directions, evaluator_id, threshold)
        if "minAverage" in item and "maxAverage" in item:
            raise UsageError(
                f"rule: evaluator {evaluator_id!r} has minAverage and maxAverage; give the one its "
                "direction takes"
            )
        for key, side, direction in (
            ("minAverage", "min", HIGHER_IS_BETTER),
            ("maxAverage", "max", LOWER_IS_BETTER),
        ):
            if key not in item:
                continue
            if has_labels:
                raise UsageError(
                    f"rule: evaluator {evaluator_id!r} has {key}, which needs a numeric evaluator "
                    "(minScore or maxScore), not passLabels"
                )
            directions.fix(evaluator_id, direction, f"its {key}")
            averages.append(
                {
                    "metric": {"evaluatorAverage": {"evaluatorId": evaluator_id}},
                    "bound": {side: _number(item[key], key)},
                }
            )

    gates: list[JsonDict] = []
    # The service applies max 0.05 when no gate names notScoredRate, so that one is left out.
    if max_not_scored is not None and max_not_scored != DEFAULT_MAX_NOT_SCORED_RATE:
        gates.append({"metric": {"notScoredRate": {}}, "bound": {"max": max_not_scored}})
    gates.append({"metric": {"passRate": {}}, "bound": {"min": min_pass_rate}})
    gates.extend(averages)
    return criteria, gates, scales, directions.lower()


_THRESHOLDS = ("minScore", "maxScore", "passLabels")


def _threshold(item: JsonDict, where: str) -> JsonDict:
    """``{minScore}``, ``{maxScore}`` or ``{passLabels}`` from an object holding exactly one of them."""
    given = [k for k in _THRESHOLDS if k in item]
    if len(given) != 1:
        raise UsageError(f"rule: {where} needs exactly one of minScore, maxScore or passLabels")
    if given[0] != "passLabels":
        return {given[0]: _number(item[given[0]], given[0])}
    labels = item["passLabels"]
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(label, str) and label for label in labels)
    ):
        raise UsageError(f"rule: {where} passLabels must be non-empty strings")
    return {"passLabels": list(labels)}


def _fix_by_threshold(directions: _Directions, evaluator_id: str, threshold: JsonDict) -> None:
    """A minScore makes the evaluator HIGHER_IS_BETTER and a maxScore LOWER_IS_BETTER."""
    if "minScore" in threshold:
        directions.fix(evaluator_id, HIGHER_IS_BETTER, "its minScore")
    elif "maxScore" in threshold:
        directions.fix(evaluator_id, LOWER_IS_BETTER, "its maxScore")


# ------------------------------------------------------------------------ the API form


def _one_member(value: Any, field: str, members: tuple[str, ...]) -> tuple[str, Any]:
    """The single member of a union value such as ``{"passRate": {}}``."""
    if not isinstance(value, dict) or len(value) != 1 or next(iter(value)) not in members:
        raise UsageError(f"rule: {field} must have exactly one of {', '.join(members)}")
    key, inner = next(iter(value.items()))
    return str(key), inner


def _unit(value: Any, field: str) -> JsonDict:
    """A member with no value: ``{}``, or nothing (YAML's ``passRate:``)."""
    if value is None or value == {}:
        return {}
    raise UsageError(f"rule: {field} takes no value; write {{}}")


def _evaluator_id(value: Any, field: str) -> str:
    if not isinstance(value, dict) or not isinstance(value.get("evaluatorId"), str):
        raise UsageError(f"rule: {field}.evaluatorId is required")
    evaluator_id: str = value["evaluatorId"]
    if not evaluator_id:
        raise UsageError(f"rule: {field}.evaluatorId is required")
    return evaluator_id


def _control_bound(value: Any, field: str) -> JsonDict:
    """``{minDelta, mode}``: the least acceptable change from the control, positive being better."""
    if not isinstance(value, dict) or set(value) != {"minDelta", "mode"}:
        raise UsageError(f"rule: {field} must have minDelta and mode")
    if value["mode"] not in _DELTA_MODES:
        raise UsageError(f"rule: {field}.mode must be one of {', '.join(_DELTA_MODES)}")
    return {"minDelta": _number(value["minDelta"], f"{field}.minDelta"), "mode": value["mode"]}


def _from_api_form(
    body: JsonDict,
) -> tuple[list[JsonDict], list[JsonDict], dict[str, str], set[str]]:
    directions = _Directions()
    declared_raw = body.get("scoreDirections", {})
    if not isinstance(declared_raw, dict):
        raise UsageError("rule: scoreDirections must map evaluator ids to a direction")
    declared: dict[str, str] = {}
    for evaluator_id, value in declared_raw.items():
        if not isinstance(evaluator_id, str) or not evaluator_id:
            raise UsageError("rule: scoreDirections keys must be evaluator ids")
        declared[evaluator_id] = _direction(value, f"scoreDirections[{evaluator_id!r}]")
        directions.fix(evaluator_id, declared[evaluator_id], "its scoreDirections entry")
    criteria_raw = body.get("caseCriteria", [])
    if not isinstance(criteria_raw, list) or len(criteria_raw) > _MAX_CRITERIA:
        raise UsageError(f"rule: caseCriteria must be a list of at most {_MAX_CRITERIA}")
    criteria: list[JsonDict] = []
    scales: dict[str, str] = {}
    for position, entry in enumerate(criteria_raw):
        field = f"caseCriteria[{position}]"
        _kind, inner = _one_member(entry, field, ("evaluator",))
        evaluator_id = _evaluator_id(inner, f"{field}.evaluator")
        if evaluator_id in scales:
            raise UsageError(f"rule: evaluator {evaluator_id!r} has more than one case criterion")
        threshold_raw = inner.get("threshold")
        if not isinstance(threshold_raw, dict):
            raise UsageError(f"rule: {field}.evaluator.threshold is required")
        threshold = _threshold(threshold_raw, f"{field}.evaluator.threshold")
        scales[evaluator_id] = "CATEGORICAL" if "passLabels" in threshold else "NUMERIC"
        if scales[evaluator_id] == "CATEGORICAL" and evaluator_id in declared:
            raise UsageError(
                f"rule: scoreDirections names {evaluator_id!r}, which has passLabels; a "
                "categorical evaluator takes no direction"
            )
        _fix_by_threshold(directions, evaluator_id, threshold)
        criteria.append({"evaluator": {"evaluatorId": evaluator_id, "threshold": threshold}})

    gates_raw = body.get("gates")
    if not isinstance(gates_raw, list) or not 1 <= len(gates_raw) <= _MAX_GATES:
        raise UsageError(f"rule: gates must be a list of 1 to {_MAX_GATES}")
    gates: list[JsonDict] = []
    seen: set[tuple[str, str | None, bool]] = set()
    for position, entry in enumerate(gates_raw):
        field = f"gates[{position}]"
        if not isinstance(entry, dict):
            raise UsageError(f"rule: {field} must be an object with metric and bound")
        metric_name, metric_value = _one_member(
            entry.get("metric"), f"{field}.metric", tuple(_METRIC_BOUND)
        )
        evaluator_id: str | None = None
        if metric_name == "evaluatorAverage":
            evaluator_id = _evaluator_id(metric_value, f"{field}.metric.evaluatorAverage")
            if scales.get(evaluator_id) == "CATEGORICAL":
                raise UsageError(
                    f"rule: {field} averages evaluator {evaluator_id!r}, which has passLabels; "
                    "evaluatorAverage needs a numeric evaluator (minScore or maxScore)"
                )
            metric: JsonDict = {metric_name: {"evaluatorId": evaluator_id}}
        else:
            metric = {metric_name: _unit(metric_value, f"{field}.metric.{metric_name}")}
        if metric_name == "regressedScores":
            if entry.get("bound") is not None:
                raise UsageError(
                    f"rule: {field}: regressedScores takes no bound; it holds when no score is "
                    "worse than the control's"
                )
            identity = (metric_name, None, False)
            if identity in seen:
                raise UsageError(f"rule: {field} repeats the regressedScores gate")
            seen.add(identity)
            gates.append({"metric": metric})
            continue
        bound_name, bound_value = _one_member(
            entry.get("bound"), f"{field}.bound", ("min", "max", "vsControl")
        )
        bound_field = f"{field}.bound.{bound_name}"
        bound: Any
        if evaluator_id is not None and bound_name in ("min", "max"):
            directions.fix(
                evaluator_id,
                HIGHER_IS_BETTER if bound_name == "min" else LOWER_IS_BETTER,
                f"its evaluatorAverage {bound_name}",
            )
            bound = _number(bound_value, bound_field)
        elif bound_name == "vsControl":
            if metric_name in PAIRED_METRICS:
                raise UsageError(
                    f"rule: {field}: {metric_name} takes a {_METRIC_BOUND[metric_name]} bound, "
                    "not vsControl"
                )
            bound = _control_bound(bound_value, bound_field)
        elif bound_name != _METRIC_BOUND[metric_name]:
            raise UsageError(
                f"rule: {field}: {metric_name} takes a {_METRIC_BOUND[metric_name]} bound, not {bound_name}"
            )
        else:
            bound = (
                _rate(bound_value, bound_field)
                if metric_name in _RATE_METRICS
                else _number(bound_value, bound_field)
            )
        # A metric may have one absolute gate and one vsControl gate, as the API allows.
        identity = (metric_name, evaluator_id, bound_name == "vsControl")
        if identity in seen:
            named = f" of {evaluator_id!r}" if evaluator_id else ""
            kind = " vsControl" if bound_name == "vsControl" else ""
            raise UsageError(f"rule: {field} repeats the {metric_name}{named}{kind} gate")
        seen.add(identity)
        if evaluator_id is not None:
            scales.setdefault(evaluator_id, "NUMERIC")
        gates.append({"metric": metric, "bound": {bound_name: bound}})
    # An evaluator only scoreDirections names is still one of the run's, and numeric.
    for evaluator_id in declared:
        scales.setdefault(evaluator_id, "NUMERIC")
    return criteria, gates, scales, directions.lower()
