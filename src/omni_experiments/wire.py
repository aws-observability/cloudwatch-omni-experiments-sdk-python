# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wire shapes: an experiment's typed configuration, and CaseResult -> ``ExperimentCaseResult``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from omni_experiments.types import CaseResult, EvaluatorResult, JsonDict, TurnRecord

# The API's ExperimentType. The SDK creates only DATASET experiments: runs test the target against
# a dataset's cases. The configuration has no dataset: each run declares the one it tests.
DATASET_EXPERIMENT = "DATASET"

# Where a new experiment writes its results when the caller names no group.
DEFAULT_RESULTS_LOG_GROUP = "/aws/cloudwatch/experiments/results"


def dataset_experiment_config(
    *,
    execution_role_arn: str | None,
    results_log_group: str,
    trace_log_groups: list[str] | None,
    collect_trace_stats: bool = False,
) -> JsonDict:
    """CreateExperiment's ``experimentType`` and ``experimentConfig`` for a DATASET experiment.

    ``collect_trace_stats`` sets ``collectTraceStats``: after each run ends, the service collects
    statistics from the agent's spans for the run's cases. Left out (not sent as false) when off,
    as the service stores it.
    """
    config: JsonDict = {"resultsLogGroup": results_log_group}
    # Every experiment the service creates has one; only local mode (no service) has none.
    if execution_role_arn is not None:
        config["executionRoleArn"] = execution_role_arn
    if trace_log_groups:
        config["traceLogGroups"] = list(trace_log_groups)
    if collect_trace_stats:
        config["collectTraceStats"] = True
    return {"experimentType": DATASET_EXPERIMENT, "experimentConfig": {"dataset": config}}


def dataset_config(experiment: JsonDict) -> JsonDict:
    """An experiment's (details or summary) DATASET configuration: its role and log groups.

    Empty when the experiment is of another type, so every field reads as absent.
    """
    config: Any = experiment.get("experimentConfig") or {}
    member: Any = config.get("dataset") if isinstance(config, dict) else None
    return member if isinstance(member, dict) else {}


# Local mode caps an evaluator's error message at this length.
_ERROR_MESSAGE_MAX = 1024

# A PutExperimentRunResults request is kept under this many bytes (see wire_size). The service
# caps a request at 1 MiB, counted on the CBOR body the client sends, not on characters or on a
# JSON copy. Batches are kept well under that limit, so a request near it is never sent.
REQUEST_BUDGET = 900_000

# A CBOR item's header (its type and its length or value) is at most 9 bytes.
_HEADER = 9
# A number or a timestamp (a tag, then an integer or a float) is at most two such headers.
_NUMBER = 2 * _HEADER


def wire_size(value: object) -> int:
    """An upper bound on the bytes CBOR spends on ``value``, a request or part of one.

    The service counts the CBOR body, so this counts UTF-8 bytes, not characters: a JSON copy
    would count a control character as 6 bytes and a non-ASCII one as up to 12, and split requests
    that were far under the limit. Every length is counted at its worst case, so the result never
    falls below the real body (checked against botocore's serializer for the service model).
    """
    if value is None or isinstance(value, bool):
        return 1
    if isinstance(value, str):
        # surrogatepass: text that cannot be encoded must not raise here; botocore reports it.
        return len(value.encode("utf-8", "surrogatepass")) + _HEADER
    if isinstance(value, dict):
        return _HEADER + sum(wire_size(str(k)) + wire_size(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return _HEADER + sum(wire_size(v) for v in value)
    return _NUMBER


def _turn(turn: TurnRecord) -> JsonDict:
    wire: JsonDict = {}
    if turn.trace_id is not None:
        wire["traceId"] = turn.trace_id
    if turn.input is not None:
        wire["input"] = turn.input
    if turn.output is not None:
        wire["output"] = turn.output
    return wire


def _evaluator(result: EvaluatorResult, *, local: bool) -> JsonDict:
    wire: JsonDict = {"evaluatorId": result.evaluator_id}
    if result.score is not None:
        wire["score"] = result.score
    if result.label is not None:
        wire["label"] = result.label
    if result.explanation is not None:
        wire["explanation"] = result.explanation
    if result.error_code is not None:
        error: JsonDict = {"code": result.error_code}
        # Only local mode keeps the reason, which the extension shows for a failed evaluator.
        if local and result.error_message:
            error["message"] = result.error_message[:_ERROR_MESSAGE_MAX]
        wire["error"] = error
    return wire


def case_result_to_wire(result: CaseResult, *, local: bool = False) -> JsonDict:
    """Build one ``ExperimentCaseResult``. Never sets the derived case status or ``passed``.

    The item carries only the members the service keeps, in local mode too, except that local
    mode keeps an evaluator's error message.
    """
    wire: JsonDict = {"caseId": result.case.case_id, "executionStatus": result.execution_status}
    if result.session_id:
        wire["sessionId"] = result.session_id
    if result.status_reason:
        wire["statusReason"] = result.status_reason
    wire["turns"] = [_turn(turn) for turn in result.turns]
    if result.evaluators:
        wire["evaluators"] = [_evaluator(e, local=local) for e in result.evaluators]
    return wire
