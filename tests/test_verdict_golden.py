# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The verdict golden cases (tests/golden/verdict): the verdict rules, case by case."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from omni_experiments import verdict

GOLDEN = json.loads(
    (Path(__file__).parent / "golden" / "verdict" / "verdicts.json").read_text("utf-8")
)
CASES = GOLDEN["cases"]


def _series(spec: Any) -> list[dict[str, Any]]:
    if isinstance(spec, list):
        return spec
    count, passing = spec["series"]["count"], spec["series"]["passing"]
    return [
        {
            "caseId": f"c{i}",
            "executionStatus": "COMPLETED",
            "evaluators": [
                {"evaluatorId": "correctness", "score": 0.9 if i <= passing else 0.5},
                {"evaluatorId": "tone", "label": "polite"},
            ],
        }
        for i in range(1, count + 1)
    ]


def _accepted(items: list[dict[str, Any]], rule: Any) -> dict[str, verdict.AcceptedCase]:
    out: dict[str, verdict.AcceptedCase] = {}
    for item in items:
        status = item.get("status") or verdict.derive_case(item, rule)[0]
        out[item["caseId"]] = verdict.AcceptedCase(item, status)
    return out


def _close(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        return actual == expected
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and math.isclose(
            actual, expected, rel_tol=0, abs_tol=1e-12
        )
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            k in actual and _close(actual[k], v) for k, v in expected.items()
        )
    return actual == expected


def _check_matches(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    for key, value in expected.items():
        if key.endswith("Absent"):
            assert key.removesuffix("Absent") not in actual, (key, actual)
        else:
            assert _close(actual.get(key), value), (key, actual.get(key), value)


def _definitions(declared: list[Any]) -> list[dict[str, Any]]:
    """``declared`` as evaluator definitions: an id alone has no scale and no direction."""
    return [d if isinstance(d, dict) else {"evaluatorId": d} for d in declared]


def _run(case: dict[str, Any]) -> tuple[verdict.Outcome, dict[str, Any]]:
    rule = case["rule"]
    target = _accepted(_series(case["cases"]), rule)
    evaluators = _definitions(case["declared"])
    common: dict[str, Any] = {
        "declared_case_count": case.get("declaredCaseCount"),
        "declared": [e["evaluatorId"] for e in evaluators],
        "rule": rule,
    }
    if case.get("controlDidNotFinish"):
        return verdict.control_did_not_finish(target.values(), **common), {}
    control = None
    if "control" in case:
        control_cases = _accepted(_series(case["control"]["cases"]), rule)
        declared = case["control"].get("declared")
        control = verdict.ControlSide(
            control_cases,
            case["control"].get("declaredCaseCount"),
            _definitions(declared) if declared is not None else None,
        )
    result = verdict.outcome(
        target.values(),
        run_status=case["runStatus"],
        status_reason=case.get("statusReason"),
        control=control,
        target_cases=target,
        evaluators=evaluators,
        **common,
    )
    return result, {}


@pytest.mark.parametrize("case", CASES, ids=[f"{c['kind']}:{c['name']}" for c in CASES])
def test_golden(case: dict[str, Any]) -> None:
    kind = case["kind"]
    expected = case["expected"]
    if kind == "case":
        assert verdict.derive_case(case["case"], case["rule"]) == (
            expected["status"],
            expected["statusReason"],
        )
        return
    if kind == "delta":
        want = expected
        lower = frozenset(case.get("lowerIsBetter", []))
        got = verdict.delta(case["metric"], case["target"], case["control"], case["mode"], lower)
        if isinstance(want, str):
            assert got == float(want)
        else:
            assert got == want  # exact: the service computes it on decimals
        return
    if kind == "holds":
        assert verdict.holds(case["gate"], case["observed"]) is expected
        return
    if kind == "pair":
        rule = case["rule"]
        got = verdict.pair(_accepted(case["target"], rule), _accepted(case["control"], rule), rule)
        assert got.regressed == expected["regressed"]
        assert got.fixed == expected["fixed"]
        assert math.isclose(got.unpaired_case_rate, expected["unpairedCaseRate"], abs_tol=1e-12)
        return

    result, _ = _run(case)
    for key in ("verdict", "verdictReasonCode", "verdictReason"):
        if key in expected:
            attr = {"verdictReasonCode": "verdict_reason_code", "verdictReason": "verdict_reason"}
            assert getattr(result, attr.get(key, key)) == expected[key], key
    if "summary" in expected:
        assert _close(result.summary, expected["summary"]), result.summary
    for key in expected.get("summaryAbsent", []):
        assert key not in result.summary
    if "checkCount" in expected:
        assert len(result.checks) == expected["checkCount"]
    if expected.get("noDecisive"):
        assert not any(c["decisive"] for c in result.checks)
    if "checks" in expected:
        assert len(result.checks) == len(expected["checks"]), result.checks
        for actual, want in zip(result.checks, expected["checks"], strict=True):
            _check_matches(actual, want)
    decisive = [c for c in result.checks if c["decisive"]]
    if "decisiveMetric" in expected:
        assert [c["metric"] for c in decisive] == [expected["decisiveMetric"]]
    if "decisiveCheck" in expected:
        assert len(decisive) == 1
        _check_matches(decisive[0], expected["decisiveCheck"])
    if "controlPassRate" in expected:
        assert _close(result.control_pass_rate, expected["controlPassRate"])
    by_id = {m["evaluatorId"]: m for m in result.metrics}
    for evaluator_id, want in expected.get("metrics", {}).items():
        assert _close(by_id[evaluator_id], want), by_id[evaluator_id]
    for evaluator_id, keys in expected.get("metricsAbsent", {}).items():
        for key in keys:
            assert key not in by_id[evaluator_id]


def test_every_message_has_its_service_text() -> None:
    # Every verdict reason the service writes, each one the SDK can render.
    assert len(verdict.MESSAGES) == 17


# The run cases again, reported to the local backend and completed there: what local mode returns.
_LOCAL = [
    c
    for c in CASES
    if c["kind"] == "run"
    and c["runStatus"] == "COMPLETED"
    and not any("status" in i for i in _series(c.get("control", {}).get("cases", [])))
    and not any("status" in i for i in _series(c["cases"]))
]


def _report(
    api: Any,
    experiment_id: str,
    run_id: str,
    case: dict[str, Any],
    items: list[dict[str, Any]],
    control: str | None,
    *,
    live: bool = False,
) -> dict[str, Any]:
    info: dict[str, Any] = {"evaluators": _definitions(case["declared"])}
    if case["rule"] is not None:
        info["rule"] = case["rule"]
    if case.get("declaredCaseCount") is not None:
        info["dataset"] = {"caseCount": case["declaredCaseCount"]}
    if live:
        info["control"] = {"target": {"custom": dict[str, Any]()}}
    elif control is not None:
        info["control"] = {"runId": control}
    api.put_experiment_run_results(
        experimentId=experiment_id, runId=run_id, run=info, results=items
    )
    return api.complete_experiment_run(experimentId=experiment_id, runId=run_id)["run"]


@pytest.mark.parametrize("case", _LOCAL, ids=[c["name"] for c in _LOCAL])
def test_golden_through_the_local_backend(case: dict[str, Any], tmp_path: Path) -> None:
    from omni_experiments.local import LocalExperimentsApi

    (tmp_path / ".omni").mkdir()
    api = LocalExperimentsApi(tmp_path)
    experiment_id = api.create_experiment(
        name="g", target={"serviceName": "s", "environment": "e", "definition": {"custom": {}}}
    )["experiment"]["experimentId"]
    control = None
    if "control" in case:
        control = "control"
        _report(api, experiment_id, control, case, _series(case["control"]["cases"]), None)
    elif case.get("controlDidNotFinish"):
        # Only a live control can end without finishing (a historical one must be COMPLETED):
        # the target is created with it, and its control's run is stopped before the target ends.
        target: dict[str, Any] = {"evaluators": [{"evaluatorId": e} for e in case["declared"]]}
        if case["rule"] is not None:
            target["rule"] = case["rule"]
        if case.get("declaredCaseCount") is not None:
            target["dataset"] = {"caseCount": case["declaredCaseCount"]}
        api.put_experiment_run_results(
            experimentId=experiment_id,
            runId="target",
            run=target | {"control": {"target": {"custom": {}}}},
            results=[],
        )
        api.put_experiment_run_results(
            experimentId=experiment_id,
            runId="target-control",
            run=target | {"role": "CONTROL", "targetRunId": "target"},
            results=[],
        )
        api.stop_experiment_run(experimentId=experiment_id, runId="target-control")
        live = _report(api, experiment_id, "target", case, _series(case["cases"]), None, live=True)
        assert live["controlRunId"] == "target-control"
        _check_golden_run(live, case["expected"])
        return
    run = _report(api, experiment_id, "target", case, _series(case["cases"]), control)
    _check_golden_run(run, case["expected"])


def _check_golden_run(run: dict[str, Any], expected: dict[str, Any]) -> None:
    for key in ("verdict", "verdictReasonCode", "verdictReason"):
        if key in expected:
            assert run.get(key) == expected[key], key
    if "summary" in expected:
        assert _close(run["summary"], expected["summary"])
    if "checkCount" in expected:
        assert len(run.get("checks", [])) == expected["checkCount"]
    if "checks" in expected:
        assert len(run["checks"]) == len(expected["checks"])
