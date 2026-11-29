# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""An in-memory Experiments API with the service's validation, idempotency and verdict rules.

Use it to build and test the SDK before the real operations are public. It enforces what
the service enforces on the SDK path: validation (each run's evaluators, rule, dataset, trace
ids, case ids), ``clientToken`` idempotency, caller-chosen run ids, the ``RUN_*`` conflicts, and the summary
and verdict computation. Hosted runs (``StartExperimentRun``) follow a script
(:class:`HostedScript`): there is no AgentCore behind them. It is not a substitute for the
service: it has no quotas and no IAM, and it does not check that the results log group exists.
Whether an AgentCore Runtime target's runtime exists is up to :attr:`known_runtimes`.
"""

from __future__ import annotations

import copy
import json
import re
import secrets
import threading
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

from omni_experiments.errors import ApiError, UsageError

from . import _scoring

if TYPE_CHECKING:
    from collections.abc import Callable

    from omni_experiments.types import JsonDict

_ID_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_RUN_ID = re.compile(r"^[a-zA-Z0-9_.-]+$")
_TRACE_ID = re.compile(r"^[0-9a-fA-F]{32}$")
_ALLOWED_REASONS: dict[str, frozenset[str | None]] = {
    "COMPLETED": frozenset({None}),
    "TARGET_ERROR": frozenset({"TARGET_INVOKE_ERROR", "TARGET_RESPONSE_INVALID", "RUN_STOPPED"}),
    "TIMED_OUT": frozenset({"TURN_TIME_LIMIT", "RUN_STOPPED"}),
    "NOT_RUN": frozenset({None, "RUN_STOPPED"}),
}
_ACTIVE = ("RUNNING", "STOPPING")
_RUN_ID_MAX = 128
_DATASET_SOURCES = frozenset({"AGENTCORE", "FILE", "OTHER"})
_LOG_GROUP = re.compile(r"^[\.\-_/#A-Za-z0-9]+$")
_LOG_GROUP_MAX = 512
_RESULTS_LOG_GROUP_PREFIX = "/aws/cloudwatch/"
# DatasetExperimentConfig.executionRoleArn in the service model: 20 to 2048 characters of this shape.
_EXECUTION_ROLE_ARN = re.compile(r"arn:aws[a-z-]*:iam::[0-9]{12}:role/\S+")
_EXECUTION_ROLE_ARN_LENGTH = (20, 2048)
# ExperimentType, and the ExperimentConfig member each one takes.
_EXPERIMENT_CONFIG_MEMBERS = {"DATASET": "dataset"}
# CreateExperiment members moved into experimentConfig.dataset: botocore refuses them now.
_MOVED_CREATE_MEMBERS = ("dataset", "resultsLogGroup", "traceLogGroups", "executionRoleArn")
_CONTENT_HASH = re.compile(r"^sha256:[0-9a-f]{64}$")
# A run's evaluators (StartExperimentRun.evaluators, ReportedRunInfo.evaluators): 1 to 20, and at
# most 10 for a hosted run (AgentCore's batch evaluation limit).
_MAX_EVALUATORS = 20
_MAX_HOSTED_EVALUATORS = 10
_EVALUATOR_LEVELS = frozenset({"SESSION", "TRACE", "SPAN"})
_RATING_SCALES = frozenset({"NUMERIC", "CATEGORICAL"})
_SCORE_DIRECTIONS = frozenset({"HIGHER_IS_BETTER", "LOWER_IS_BETTER"})
# Limits from the service model (ExperimentRunDataset*).
_DATASET_FIELD_MAX = 256
_RUN_DATASET_VERSION_MAX = 128
_RUN_DATASET_CASES_MAX = 100_000
_MAX_TRACE_LOG_GROUPS = 10
_HOSTED_TRACE_LOG_GROUPS = (1, 5)  # the service's reason: HOSTED_TRACE_LOG_GROUPS
_RUN_DEFINITION_FIELDS = (
    "producer",
    "rule",
    "control",
    "evaluators",
    "target",
    "dataset",
    "metadata",
    "description",
)
# A run's description (Description): 0 to 1024 characters, none of them a control character.
_RUN_DESCRIPTION_MAX = 1024
# Targets: ExperimentTarget.definition and a run's TargetConfig, one member each.
_TARGET_KINDS = ("agentCoreRuntime", "lambda", "httpsEndpoint", "custom")
_RUNTIME_ARN = re.compile(
    r"^arn:aws[a-z-]*:bedrock-agentcore:[a-z0-9-]+:\d{12}:runtime/[A-Za-z0-9_-]+$"
)
_FUNCTION_ARN = re.compile(r"^arn:aws[a-z-]*:lambda:[a-z0-9-]+:\d{12}:function:[A-Za-z0-9_-]+$")
_TARGET_FIELD_MAX = 256  # ExperimentTarget name, serviceName, environment
_TARGET_STRING_MAX = 2048  # ARNs, URLs and endpoints
_TARGET_VERSION_MAX = 128
_ENDPOINT_SEPARATOR = "/runtime-endpoint/"
# Rules: CaseCriterionList and RunGateList, and each metric's bound.
_MAX_CRITERIA = 20
_MAX_GATES = 20
# evaluatorAverage takes max on a LOWER_IS_BETTER evaluator; regressedScores takes no bound.
_METRIC_BOUND = {
    "passRate": "min",
    "notScoredRate": "max",
    "evaluatorAverage": "min",
    "regressedCases": "max",
    "fixedCases": "min",
    "regressedScores": None,
    "unpairedCaseRate": "max",
}
_PAIRED_METRICS = frozenset({"regressedCases", "fixedCases", "regressedScores", "unpairedCaseRate"})


@dataclass
class HostedScript:
    """What the fake does with a hosted run after ``StartExperimentRun``.

    The run stays ``RUNNING`` for ``polls`` calls to ``GetExperimentRun`` (its batch evaluation
    progress grows with each), then ends as ``ends_as``. A ``COMPLETED`` run gets ``cases``
    case records, every evaluator the run declares scoring ``score``. A ``DID_NOT_FINISH`` run has
    none, and ends with ``reason`` and ``detail`` (for example ``RUNNER_FAILED``). After a
    ``StopExperimentRun`` the run is ``STOPPING`` for ``stopping_polls`` more polls (AgentCore
    takes a while to stop), then ends ``STOPPED``.
    """

    stopping_polls: int = 1
    polls: int = 2
    cases: int = 3
    score: float = 0.9
    ends_as: str = "COMPLETED"
    reason: str | None = "RUNNER_FAILED"
    detail: str | None = None
    # The runtime version the service reads from the endpoint when the run starts.
    target_version: str | None = "1"


def _dataset_config(experiment: JsonDict) -> JsonDict:
    """A stored experiment's DATASET configuration (the only type there is)."""
    config: JsonDict = experiment["experimentConfig"]["dataset"]
    return config


def _validation(message: str, reason: str | None = None) -> ApiError:
    return ApiError("ValidationException", message, reason)


def _unknown_member(member: str, where: str = "input") -> UsageError:
    """A member the model doesn't have: botocore refuses it before sending, and the client
    reports that as a setup problem."""
    return UsageError(
        "client setup problem (ParamValidationError): Parameter validation "
        f'failed:\nUnknown parameter in {where}: "{member}"'
    )


def _conflict(message: str, conflict_type: str) -> ApiError:
    return ApiError("ConflictException", message, conflict_type)


def _progress(total: int, done: int) -> JsonDict:
    """A hosted run's ``batchEvaluation`` block (BatchEvaluationProgress)."""
    return {
        "totalSessions": total,
        "sessionsCompleted": done,
        "sessionsInProgress": total - done,
        "sessionsFailed": 0,
        "sessionsIgnored": 0,
    }


def _hosted_case(index: int, declared: list[str], score: float) -> JsonDict:
    """One case record of a finished hosted run: answered, and every evaluator scored."""
    return {
        "caseId": f"case-{index + 1}",
        "executionStatus": "COMPLETED",
        "turns": [{"traceId": secrets.token_hex(16)}],
        "evaluators": [{"evaluatorId": e, "score": score, "label": "Yes"} for e in declared],
    }


def _fingerprint(request: JsonDict) -> str:
    return json.dumps(request, sort_keys=True, default=str)


def _strip_url(value: str) -> str:
    """Userinfo, query and fragment removed, as the service stores endpoints."""
    parts = urlsplit(value)
    host = parts.hostname or ""
    netloc = f"[{host}]" if ":" in host else host
    if parts.port:
        netloc += f":{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _is_absolute_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(parts.scheme and parts.netloc)


def _one_member(value: Any, field: str, members: tuple[str, ...]) -> tuple[str, Any]:
    """The single member of a union, or a validation error."""
    if not isinstance(value, dict) or len(value) != 1 or next(iter(value)) not in members:
        raise _validation(f"{field} must set exactly one of {', '.join(members)}")
    key, inner = next(iter(value.items()))
    return str(key), inner


def _needs_control(gate: JsonDict) -> bool:
    """A gate that compares the run with its control: vsControl, or a paired metric."""
    return "vsControl" in (gate.get("bound") or {}) or bool(
        _PAIRED_METRICS & set(gate.get("metric") or {})
    )


def _belongs(endpoint_arn: str, runtime_arn: str) -> bool:
    prefix = runtime_arn + _ENDPOINT_SEPARATOR
    name = endpoint_arn[len(prefix) :]
    return endpoint_arn.startswith(prefix) and bool(name) and "/" not in name


def _check_description(value: Any, field: str) -> None:
    """Description, a model constraint: checked on every request that carries one."""
    if value is None:
        return
    if (
        not isinstance(value, str)
        or len(value) > _RUN_DESCRIPTION_MAX
        or any(unicodedata.category(c).startswith("C") for c in value)
    ):
        raise _validation(
            f"{field} must be at most {_RUN_DESCRIPTION_MAX} characters with no control characters"
        )


def _check_length(value: Any, field: str, high: int) -> None:
    if value is not None and (not isinstance(value, str) or not 1 <= len(value) <= high):
        raise _validation(f"{field} must be 1 to {high} characters")


def _control_mismatch(
    run: JsonDict, dataset: JsonDict, evaluators: list[JsonDict], theirs: list[JsonDict]
) -> str | None:
    """Why ``run`` (with its evaluators ``theirs``) can't be the historical control of a run on
    ``dataset`` with ``evaluators``, as the service words it; None when it can."""
    found = run.get("dataset") or {}
    same = found.get("source") == dataset.get("source") and (
        found.get("id") == dataset.get("id")
        if found.get("id") is not None or dataset.get("id") is not None
        else found.get("name") == dataset.get("name")
    )
    if not same:
        return "which ran on another dataset"
    if found.get("version") != dataset.get("version"):
        return (
            f"which ran on dataset version {found.get('version') or 'none'}, not "
            f"{dataset.get('version') or 'none'}; a control must be on the run's dataset version"
        )
    ours = {e["evaluatorId"]: e.get("ratingScale") for e in evaluators}
    other = {e["evaluatorId"]: e.get("ratingScale") for e in theirs}
    if set(ours) != set(other):
        missing = ", ".join(sorted(set(ours) - set(other))) or "none"
        extra = ", ".join(sorted(set(other) - set(ours))) or "none"
        return (
            f"whose evaluators differ from the run's (missing: {missing}; extra: {extra}); a "
            "control must have the same evaluators"
        )
    for evaluator_id in sorted(ours):
        if ours[evaluator_id] and other[evaluator_id] and ours[evaluator_id] != other[evaluator_id]:
            return (
                f"which scores {evaluator_id} as {other[evaluator_id]}, not {ours[evaluator_id]}; "
                "a control must use the run's rating scales"
            )
    return None


def _direction_of(evaluator: JsonDict) -> str:
    """An evaluator's scoreDirection: HIGHER_IS_BETTER unless it declares otherwise."""
    return str(evaluator.get("scoreDirection") or "HIGHER_IS_BETTER")


def _bound_side(metric: str, body: Any, evaluators: dict[str, JsonDict]) -> str | None:
    """The bound a gate on ``metric`` takes: an evaluatorAverage's follows its evaluator."""
    if metric == "evaluatorAverage":
        evaluator = evaluators.get(str(body.get("evaluatorId"))) if isinstance(body, dict) else None
        if evaluator is not None and _direction_of(evaluator) == "LOWER_IS_BETTER":
            return "max"
    return _METRIC_BOUND[metric]


def _check_evaluators(evaluators: Any, field: str) -> None:
    """A run's evaluators, checked as the service checks them (``field`` names them).

    1 to 20, each with an id at most once, and a valid level, ratingScale and scoreDirection when
    given; a CATEGORICAL evaluator takes no scoreDirection.
    """
    if not isinstance(evaluators, list) or not 1 <= len(evaluators) <= _MAX_EVALUATORS:
        raise _validation(
            f"EVALUATOR_COUNT: {field} has 1 to {_MAX_EVALUATORS} evaluators", "EVALUATOR_COUNT"
        )
    seen: set[str] = set()
    for i, evaluator in enumerate(evaluators):
        at = f"{field}[{i}]"
        evaluator_id = evaluator.get("evaluatorId") if isinstance(evaluator, dict) else None
        if not evaluator_id:
            raise _validation(f"FIELD_REQUIRED: {at}.evaluatorId is required", "FIELD_REQUIRED")
        for member, high in (("evaluatorId", 256), ("evaluatorArn", 2048)):
            value = evaluator.get(member)
            if value is not None and not 1 <= len(value) <= high:
                raise _validation(
                    f"FIELD_LENGTH_INVALID: {at}.{member} must be 1 to {high} characters long",
                    "FIELD_LENGTH_INVALID",
                )
        for member, allowed in (
            ("level", _EVALUATOR_LEVELS),
            ("ratingScale", _RATING_SCALES),
            ("scoreDirection", _SCORE_DIRECTIONS),
        ):
            if evaluator.get(member) is not None and evaluator[member] not in allowed:
                raise _validation(
                    f"FIELD_INVALID: {at}.{member} is not a valid value", "FIELD_INVALID"
                )
        if evaluator.get("scoreDirection") and evaluator.get("ratingScale") == "CATEGORICAL":
            raise _validation(
                f"FIELD_INVALID: {at}.scoreDirection is not a valid value", "FIELD_INVALID"
            )
        if evaluator_id in seen:
            raise _validation(
                f"EVALUATOR_DUPLICATE: {at} declares evaluator '{evaluator_id}' more than once",
                "EVALUATOR_DUPLICATE",
            )
        seen.add(evaluator_id)


def _check_definition(target: Any) -> None:
    """CreateExperiment.target: the service and environment, and exactly one definition."""
    if not isinstance(target, dict):
        raise _validation("target is required")
    for field in ("serviceName", "environment"):
        if target.get(field) is None:
            raise _validation(f"target.{field} is required")
        _check_length(target[field], f"target.{field}", _TARGET_FIELD_MAX)
    _check_length(target.get("name"), "target.name", _TARGET_FIELD_MAX)
    kind, body = _one_member(target.get("definition"), "target.definition", _TARGET_KINDS)
    if kind == "custom":
        if body != {}:
            raise _validation("target.definition.custom takes no members")
        return
    body = body if isinstance(body, dict) else {}
    if kind == "agentCoreRuntime":
        arn = body.get("runtimeArn")
        if not isinstance(arn, str) or not _RUNTIME_ARN.match(arn):
            raise _validation(
                "target.definition.agentCoreRuntime.runtimeArn must be an AgentCore Runtime ARN "
                "(arn:aws:bedrock-agentcore:<region>:<account>:runtime/<id>)"
            )
    elif kind == "lambda":
        arn = body.get("functionArn")
        if not isinstance(arn, str) or not _FUNCTION_ARN.match(arn):
            raise _validation(
                "target.definition.lambda.functionArn must be an unqualified Lambda function ARN"
            )
    else:
        url = body.get("baseUrl")
        _check_length(url, "target.definition.httpsEndpoint.baseUrl", _TARGET_STRING_MAX)
        parts = urlsplit(url) if isinstance(url, str) else None
        if (
            parts is None
            or parts.scheme != "https"
            or not parts.hostname
            or "@" in parts.netloc
            or parts.query
            or parts.fragment
        ):
            raise _validation(
                "target.definition.httpsEndpoint.baseUrl must be an https URL with no userinfo, "
                "query or fragment"
            )


class FakeExperimentsApi:
    """Thread-safe: the run loop reports from one thread, but tests may call concurrently."""

    def __init__(
        self,
        *,
        region: str = "us-east-1",
        account: str = "111122223333",
        now: Callable[[], datetime] | None = None,
        tags_enabled: bool = False,
    ) -> None:
        # The service can reject experiment tags (TAGS_NOT_SUPPORTED), so the fake does too by
        # default.
        self._tags_enabled = tags_enabled
        self._region = region
        self._account = account
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._lock = threading.RLock()
        self._experiments: dict[str, JsonDict] = {}
        self._runs: dict[tuple[str, str], JsonDict] = {}
        self._cases: dict[tuple[str, str], dict[str, JsonDict]] = {}
        self._tokens: dict[tuple[str, str, str], tuple[str, JsonDict]] = {}
        # Test hooks: the next call to ``operation`` raises ``error`` (then clears).
        self.fail_next: dict[str, list[ApiError]] = {}
        self.calls: list[tuple[str, JsonDict]] = []
        # Hosted runs: how they unfold (see HostedScript), and where each one has got to.
        self.hosted = HostedScript()
        self._hosted_state: dict[tuple[str, str], JsonDict] = {}
        # The AgentCore Runtimes that exist in the caller's account and Region, as GetAgentRuntime
        # sees them when CreateExperiment checks an agentCoreRuntime target. None: every
        # well-formed runtime ARN exists.
        self.known_runtimes: set[str] | None = None

    def _run_evaluators(self, run: JsonDict) -> list[JsonDict]:
        """The evaluators ``run`` is scored with: the ones it declared."""
        return list(run.get("evaluators") or [])

    def _run_evaluator_ids(self, run: JsonDict) -> list[str]:
        return [e["evaluatorId"] for e in self._run_evaluators(run)]

    # ------------------------------------------------------------------ helpers

    def _enter(self, operation: str, request: JsonDict) -> None:
        self.calls.append((operation, copy.deepcopy(request)))
        pending = self.fail_next.get(operation)
        if pending:
            raise pending.pop(0)

    def _new_id(self, prefix: str) -> str:
        return prefix + "".join(secrets.choice(_ID_ALPHABET) for _ in range(26))

    def _idempotent(
        self, op: str, scope: str, token: str | None, request: JsonDict
    ) -> JsonDict | None:
        if not token:
            return None
        stored = self._tokens.get((op, scope, token))
        if stored is None:
            return None
        if stored[0] != _fingerprint(request):
            raise _conflict(
                "the same clientToken came with a different request", "CLIENT_TOKEN_REUSED"
            )
        return copy.deepcopy(stored[1])

    def _remember(
        self, op: str, scope: str, token: str | None, request: JsonDict, response: JsonDict
    ) -> None:
        if token:
            self._tokens[(op, scope, token)] = (_fingerprint(request), copy.deepcopy(response))

    def _experiment(self, experiment_id: str) -> JsonDict:
        experiment = self._experiments.get(experiment_id)
        if experiment is None:
            raise ApiError("ResourceNotFoundException", f"experiment {experiment_id} not found")
        return experiment

    def _run(self, experiment_id: str, run_id: str) -> JsonDict:
        self._experiment(experiment_id)
        run = self._runs.get((experiment_id, run_id))
        if run is None:
            raise ApiError("ResourceNotFoundException", f"run {run_id} not found")
        return run

    def _experiment_view(self, experiment: JsonDict) -> JsonDict:
        runs = [r for (eid, _), r in self._runs.items() if eid == experiment["experimentId"]]
        view = {k: copy.deepcopy(v) for k, v in experiment.items() if k != "tags"}
        view["runCount"] = len(runs)
        # Runs that aren't a live control's run: what the service counts as targetRunCount.
        view["targetRunCount"] = sum(1 for r in runs if r.get("role") != "CONTROL")
        if runs:
            latest = max(runs, key=lambda r: r["createdAt"])
            view["latestRun"] = self._run_summary(latest)
        return view

    def _run_summary(self, run: JsonDict) -> JsonDict:
        summary: JsonDict = {
            "runId": run["runId"],
            "source": run["source"],
            "status": run["status"],
            "createdAt": run["createdAt"],
        }
        target = next(iter((run.get("target") or {}).values()), None)
        if isinstance(target, dict) and target.get("version") is not None:
            summary["targetVersion"] = target["version"]
        for key in (
            "statusReason",
            "verdict",
            "verdictReasonCode",
            "verdictReason",
            "completedAt",
            "metadata",
            "description",
            "role",
            "controlRunId",
        ):
            if key in run:
                summary[key] = copy.deepcopy(run[key])
        if "producer" in run:
            summary["producerKind"] = run["producer"]["kind"]
        # The run's dataset, so list and compare can group runs by it.
        dataset = run.get("dataset") or {}
        for src, dst in (
            ("source", "datasetSource"),
            ("id", "datasetId"),
            ("name", "datasetName"),
            ("version", "datasetVersion"),
        ):
            if dataset.get(src):
                summary[dst] = dataset[src]
        if run.get("rule", {}).get("name"):
            summary["ruleName"] = run["rule"]["name"]
        run_summary = run.get("summary") or {}
        for src, dst in (
            ("passRate", "passRate"),
            ("casesTotal", "casesTotal"),
            ("passed", "passed"),
        ):
            if src in run_summary:
                summary[dst] = run_summary[src]
        return summary

    # -------------------------------------------------------------- experiments

    def create_experiment(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("CreateExperiment", kwargs)
            token = kwargs.get("clientToken")
            replay = self._idempotent("CreateExperiment", "", token, kwargs)
            if replay is not None:
                return replay
            for member in ("evaluators", *_MOVED_CREATE_MEMBERS):
                if member in kwargs:
                    # Not a member of CreateExperiment any more.
                    raise _unknown_member(member)
            _check_definition(kwargs.get("target"))
            config = self._check_experiment_config(
                kwargs.get("experimentType"), kwargs.get("experimentConfig")
            )
            self._check_tags(kwargs.get("tags"), "tags")
            self._check_runtime(kwargs["target"]["definition"])
            now = self._now()
            experiment_id = self._new_id("exp-")
            experiment: JsonDict = {
                "experimentId": experiment_id,
                "experimentArn": f"arn:aws:cloudwatch:{self._region}:{self._account}:experiment/{experiment_id}",
                "target": copy.deepcopy(kwargs["target"]),
                "experimentType": kwargs["experimentType"],
                "experimentConfig": {"dataset": copy.deepcopy(config)},
                "tags": {t["key"]: t["value"] for t in kwargs.get("tags", [])}
                if isinstance(kwargs.get("tags"), list)
                else dict(kwargs.get("tags") or {}),
                "createdAt": now,
                "updatedAt": now,
            }
            for key in ("name", "description"):
                if kwargs.get(key):
                    experiment[key] = copy.deepcopy(kwargs[key])
            self._experiments[experiment_id] = experiment
            response: JsonDict = {"experiment": self._experiment_view(experiment)}
            self._remember("CreateExperiment", "", token, kwargs, response)
            return response

    def _check_runtime(self, definition: JsonDict) -> None:
        """TARGET_RUNTIME_NOT_FOUND: an agentCoreRuntime target's runtime must exist, by its exact ARN.

        The service asks GetAgentRuntime for the ARN's runtime id, which answers for the caller's
        account and Region, so a runtime of that id with another ARN is refused too.
        """
        runtime = definition.get("agentCoreRuntime")
        if runtime is None or self.known_runtimes is None:
            return
        arn = runtime["runtimeArn"]
        if arn in self.known_runtimes:
            return
        field = "target.definition.agentCoreRuntime.runtimeArn"
        runtime_id = arn.rsplit("/", 1)[-1]
        same_id = sorted(k for k in self.known_runtimes if k.rsplit("/", 1)[-1] == runtime_id)
        if same_id:
            raise _validation(
                f"TARGET_RUNTIME_NOT_FOUND: {field} names {arn}, but the runtime with that id in "
                f"the caller's account and Region has a different ARN, {same_id[0]}. Name a "
                "runtime in this account and Region",
                "TARGET_RUNTIME_NOT_FOUND",
            )
        raise _validation(
            f"TARGET_RUNTIME_NOT_FOUND: {field} names {arn}, which AgentCore doesn't have in this "
            f"account and Region: Runtime {runtime_id} not found",
            "TARGET_RUNTIME_NOT_FOUND",
        )

    def get_experiment(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("GetExperiment", kwargs)
            return {"experiment": self._experiment_view(self._experiment(kwargs["experimentId"]))}

    def delete_experiment(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("DeleteExperiment", kwargs)
            experiment_id = kwargs["experimentId"]
            if experiment_id not in self._experiments:
                return {}  # missing or already deleted: success, like the service
            if any(
                eid == experiment_id and r["status"] in _ACTIVE
                for (eid, _), r in self._runs.items()
            ):
                raise _conflict(
                    "a run is still active; stop it first", "EXPERIMENT_HAS_ACTIVE_RUNS"
                )
            del self._experiments[experiment_id]
            for key in [k for k in self._runs if k[0] == experiment_id]:
                del self._runs[key]
                self._cases.pop(key, None)
            return {}  # idempotent in the service; the response carries nothing

    def update_experiment(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("UpdateExperiment", kwargs)
            experiment = self._experiment(kwargs["experimentId"])
            members = ("name", "description", "experimentConfig")
            if not any(kwargs.get(m) is not None for m in members):
                raise _validation(
                    "UPDATE_EMPTY: set at least one of name, description or experimentConfig",
                    "UPDATE_EMPTY",
                )
            config = kwargs.get("experimentConfig")
            if config is not None:
                body = self._check_experiment_config(experiment["experimentType"], config)
                if any(
                    eid == experiment["experimentId"] and r["status"] in _ACTIVE
                    for (eid, _), r in self._runs.items()
                ):
                    # The code leads the message; conflictType may be absent.
                    raise ApiError(
                        "ConflictException",
                        "EXPERIMENT_HAS_ACTIVE_RUNS: the configuration can't change while a "
                        "run is RUNNING or STOPPING",
                    )
                experiment["experimentConfig"] = {"dataset": copy.deepcopy(body)}
            if kwargs.get("name") is not None:
                experiment["name"] = kwargs["name"]
            if kwargs.get("description") is not None:
                if kwargs["description"]:
                    experiment["description"] = kwargs["description"]
                else:
                    experiment.pop("description", None)
            experiment["updatedAt"] = self._now()
            return {"experiment": self._experiment_view(experiment)}

    def delete_experiment_run(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("DeleteExperimentRun", kwargs)
            experiment_id, run_id = kwargs["experimentId"], kwargs["runId"]
            self._experiment(experiment_id)
            run = self._runs.get((experiment_id, run_id))
            if run is None:
                return {}  # missing or already deleted: success, like the service
            if run["status"] in _ACTIVE:
                # The code leads the message; conflictType may be absent.
                raise ApiError(
                    "ConflictException",
                    f"RUN_ACTIVE: run {run_id} is {run['status']}; stop it first",
                )
            del self._runs[(experiment_id, run_id)]
            self._cases.pop((experiment_id, run_id), None)
            self._hosted_state.pop((experiment_id, run_id), None)
            return {}

    def list_experiments(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("ListExperiments", kwargs)
            if "datasetId" in kwargs:
                # Not a member: an experiment has no dataset, each run names its own.
                raise _unknown_member("datasetId")
            after, before = kwargs.get("createdAfter"), kwargs.get("createdBefore")
            if after and before and not after < before:
                raise _validation("createdAfter must be earlier than createdBefore")
            if "tagFilters" in kwargs:
                # Not a member of ListExperiments.
                raise _unknown_member("tagFilters")
            kind = kwargs.get("experimentType")
            if kind is not None and kind not in _EXPERIMENT_CONFIG_MEMBERS:
                raise _validation(
                    f"experimentType must be one of {sorted(_EXPERIMENT_CONFIG_MEMBERS)}"
                )
            rows = sorted(self._experiments.values(), key=lambda e: e["createdAt"], reverse=True)
            matched: list[JsonDict] = []
            for experiment in rows:
                service = kwargs.get("targetServiceName")
                if service and experiment["target"]["serviceName"] != service:
                    continue
                if kind and experiment["experimentType"] != kind:
                    continue
                if (after and experiment["createdAt"] < after) or (
                    before and experiment["createdAt"] >= before
                ):
                    continue
                view = self._experiment_view(experiment)
                matched.append(
                    {
                        k: view[k]
                        for k in (
                            "experimentId",
                            "experimentArn",
                            "name",
                            "target",
                            "experimentType",
                            "experimentConfig",
                            "runCount",
                            "targetRunCount",
                            "latestRun",
                            "createdAt",
                        )
                        if k in view
                    }
                )
            return self._page(matched, kwargs, "items")

    @staticmethod
    def _page(rows: list[JsonDict], request: JsonDict, key: str) -> JsonDict:
        size = int(request.get("maxResults") or 50)
        start = int(request.get("nextToken") or 0)
        page = rows[start : start + size]
        response: JsonDict = {key: page}
        if start + size < len(rows):
            response["nextToken"] = str(start + size)
        return response

    # --------------------------------------------------------------------- runs

    def get_experiment_run(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("GetExperimentRun", kwargs)
            run = self._run(kwargs["experimentId"], kwargs["runId"])
            self._advance_hosted(run)
            view = copy.deepcopy(run)
            evaluators = self._run_evaluators(run)
            if evaluators:
                view["evaluators"] = copy.deepcopy(evaluators)
            return {"run": view}

    # ------------------------------------------------------------------ hosted runs

    def start_experiment_run(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("StartExperimentRun", kwargs)
            _check_description(kwargs.get("description"), "description")
            experiment_id = kwargs["experimentId"]
            experiment = self._experiment(experiment_id)
            token = kwargs.get("clientToken")
            replay = self._idempotent("StartExperimentRun", experiment_id, token, kwargs)
            if replay is not None:
                return replay
            # The run's evaluators, then the rule, which may name only those; then the hosted checks.
            evaluators: list[JsonDict] = kwargs.get("evaluators") or []
            _check_evaluators(evaluators, "evaluators")
            rule = kwargs.get("rule")
            control = kwargs.get("control")
            if rule is not None:
                self._check_rule(rule, evaluators, "rule", control)
            if "datasetVersion" in kwargs:
                # Not a member: the version is the request's dataset.version.
                raise _unknown_member("datasetVersion")
            target = self._hosted_target(kwargs.get("target"), experiment)
            control_kind = None
            control_target: JsonDict = {}
            if control is not None:
                control_kind, control_body = _one_member(
                    control, "control", ("target", "runId", "latestPassed")
                )
                if control_kind == "target":
                    # A live control: another endpoint of the experiment's runtime.
                    control_target = self._hosted_target(control_body, experiment, "control.target")
            config = _dataset_config(experiment)
            dataset = self._hosted_dataset(kwargs.get("dataset"))
            version = dataset.get("version")
            # AgentCore's batch evaluation takes at most 10; a reported run can declare up to 20.
            if len(evaluators) > _MAX_HOSTED_EVALUATORS:
                raise _validation(
                    "HOSTED_EVALUATOR_COUNT: a hosted run declares at most "
                    f"{_MAX_HOSTED_EVALUATORS} evaluators",
                    "HOSTED_EVALUATOR_COUNT",
                )
            low, high = _HOSTED_TRACE_LOG_GROUPS
            if not low <= len(config.get("traceLogGroups") or []) <= high:
                raise _validation(
                    f"hosted runs need an experiment with {low} to {high} traceLogGroups, "
                    "where AgentCore reads the agent's sessions",
                    "HOSTED_TRACE_LOG_GROUPS",
                )
            control_run_id = None
            if control is not None and control_kind in ("runId", "latestPassed"):
                control_run_id = self._historical_control(
                    experiment_id, control, dataset, kwargs.get("evaluators")
                )
            now = self._now()
            run_id = self._new_id("run-")
            script = self.hosted
            run: JsonDict = {
                "experimentId": experiment_id,
                "runId": run_id,
                "source": "HOSTED",
                "status": "RUNNING",
                "producerPrincipal": "arn:aws:iam::111122223333:role/fake",
                "target": target,
                # As the request named it; the service fills in the case count from the dataset.
                "dataset": {**dataset, "version": version or "1", "caseCount": script.cases},
                "evaluators": copy.deepcopy(evaluators),
                "batchEvaluation": _progress(script.cases, 0),
                "createdAt": now,
                "startedAt": now,
                "updatedAt": now,
            }
            for key in ("rule", "metadata", "description", "control"):
                if kwargs.get(key) is not None:
                    run[key] = copy.deepcopy(kwargs[key])
            run["role"] = "TARGET"
            pair: list[JsonDict] = [run]
            if control_kind == "target":
                # The live control's run: {runId}-control, role CONTROL, the target's dataset,
                # evaluators and rule, its own endpoint. Created with the run, in one write.
                control_run_id = f"{run_id}-control"
                live: JsonDict = {
                    **copy.deepcopy({k: v for k, v in run.items() if k != "control"}),
                    "runId": control_run_id,
                    "target": control_target,
                    "role": "CONTROL",
                    "targetRunId": run_id,
                }
                pair.append(live)
            if control_run_id is not None:
                run["controlRunId"] = control_run_id
            for each in pair:
                key2 = (experiment_id, each["runId"])
                self._runs[key2] = each
                self._cases[key2] = {}
                self._hosted_state[key2] = {"polls": 0, "stop_detail": None}
            response: JsonDict = {"run": copy.deepcopy(run)}
            self._remember("StartExperimentRun", experiment_id, token, kwargs, response)
            return response

    def _historical_control(
        self,
        experiment_id: str,
        control: JsonDict,
        dataset: JsonDict,
        evaluators: list[JsonDict] | None = None,
    ) -> str:
        """A historical control's run, resolved when the run starts, as the service does it.

        It must match the run: the same dataset (source and id, or name without ids) at the same
        version, the same evaluator ids, each shared one on the same rating scale (an absent scale
        matching any). A run id that doesn't is CONTROL_RUN_INVALID; latestPassed takes the newest
        run that does.
        """
        declared = evaluators or []
        if "runId" in control:
            found = self._runs.get((experiment_id, control["runId"]))
            if found is None or found["status"] != "COMPLETED" or found.get("role") == "CONTROL":
                raise _validation(
                    f"CONTROL_RUN_INVALID: control.runId names {control['runId']}, which isn't a "
                    "COMPLETED run of this experiment, or is a control run itself",
                    "CONTROL_RUN_INVALID",
                )
            why = _control_mismatch(found, dataset, declared, self._run_evaluators(found))
            if why is not None:
                raise _validation(
                    f"CONTROL_RUN_INVALID: control.runId is {control['runId']}, {why}",
                    "CONTROL_RUN_INVALID",
                )
            return str(control["runId"])
        endpoint = (control.get("latestPassed") or {}).get("endpointArn")
        passed = [
            r
            for (eid, _), r in self._runs.items()
            if eid == experiment_id
            and r.get("verdict") == "PASSED"
            and r.get("role") != "CONTROL"
            and _control_mismatch(r, dataset, declared, self._run_evaluators(r)) is None
            and (
                endpoint is None
                or (r["target"].get("agentCoreRuntime") or {}).get("endpointArn") == endpoint
            )
        ]
        if not passed:
            raise _validation(
                "CONTROL_RUN_NOT_FOUND: control.latestPassed found no earlier run of this "
                "experiment with verdict PASSED on this run's dataset and dataset version, with "
                "the same evaluators",
                "CONTROL_RUN_NOT_FOUND",
            )
        return str(max(passed, key=lambda r: r["createdAt"])["runId"])

    def _hosted_target(self, value: Any, experiment: JsonDict, field: str = "target") -> JsonDict:
        """StartExperimentRun.target: an endpoint of the experiment's AgentCore Runtime.

        Only agentCoreRuntime runs hosted (HOSTED_TARGET_UNSUPPORTED, before any other check).
        An input version is ignored: the service reads the endpoint's live version at start.
        A live control's (``control.target``) is checked the same way.
        """
        kind, body = _one_member(value, field, _TARGET_KINDS)
        if kind != "agentCoreRuntime":
            raise _validation(
                f"hosted runs support agentCoreRuntime targets only, not {kind}",
                "HOSTED_TARGET_UNSUPPORTED",
            )
        body = body if isinstance(body, dict) else {}
        endpoint_arn = body.get("endpointArn")
        _check_length(endpoint_arn, f"{field}.agentCoreRuntime.endpointArn", _TARGET_STRING_MAX)
        if endpoint_arn is None:
            raise _validation(f"{field}.agentCoreRuntime.endpointArn is required")
        template = body.get("requestTemplate")
        if template is not None and len(template) > 10240:
            raise _validation(
                f"{field}.agentCoreRuntime.requestTemplate is at most 10240 characters"
            )
        self._check_target_matches(kind, body, experiment)
        stored: JsonDict = {"endpointArn": endpoint_arn}
        if template is not None:
            stored["requestTemplate"] = template
        if self.hosted.target_version is not None:
            stored["version"] = self.hosted.target_version
        return {kind: stored}

    @staticmethod
    def _check_target_matches(kind: str, body: JsonDict, experiment: JsonDict) -> None:
        """TARGET_MISMATCH: the run's member must be the experiment's, an endpoint its runtime's."""
        definition: JsonDict = experiment["target"]["definition"]
        stored_kind = next(iter(definition))
        if kind != stored_kind:
            raise _validation(
                f"the run's target is {kind}, and the experiment's is {stored_kind}",
                "TARGET_MISMATCH",
            )
        if kind == "agentCoreRuntime":
            runtime_arn = definition[kind]["runtimeArn"]
            if not _belongs(str(body.get("endpointArn")), runtime_arn):
                raise _validation(
                    f"target.agentCoreRuntime.endpointArn is not an endpoint of {runtime_arn}",
                    "TARGET_MISMATCH",
                )

    def _reported_target(self, value: Any, experiment: JsonDict) -> JsonDict:
        """ReportedRunInfo.target, checked and with userinfo, query and fragment stripped.

        Omitted, it is an empty target of the experiment's kind, except for an AgentCore Runtime,
        whose endpointArn is required (TARGET_REQUIRED).
        """
        if value is None:
            kind = next(iter(experiment["target"]["definition"]))
            if kind == "agentCoreRuntime":
                raise _validation(
                    "run.target is required for an agentCoreRuntime experiment", "TARGET_REQUIRED"
                )
            return {kind: {}}
        kind, body = _one_member(value, "run.target", _TARGET_KINDS)
        stored: JsonDict = copy.deepcopy(body) if isinstance(body, dict) else {}
        _check_length(stored.get("version"), f"run.target.{kind}.version", _TARGET_VERSION_MAX)
        if kind == "agentCoreRuntime" and stored.get("endpointArn") is None:
            raise _validation("run.target.agentCoreRuntime.endpointArn is required")
        if kind == "httpsEndpoint" and stored.get("auth") is not None:
            raise _validation(
                "run.target.httpsEndpoint.auth is for hosted runs; a reported run calls its "
                "target itself",
                "HTTPS_AUTH_NOT_ALLOWED",
            )
        for field in ("endpointArn", "url", "endpoint", "qualifier"):
            _check_length(stored.get(field), f"run.target.{kind}.{field}", _TARGET_STRING_MAX)
        self._check_target_matches(kind, stored, experiment)
        if kind == "httpsEndpoint" and stored.get("url"):
            stored["url"] = _strip_url(stored["url"])
        if kind == "custom" and stored.get("endpoint") and _is_absolute_url(stored["endpoint"]):
            stored["endpoint"] = _strip_url(stored["endpoint"])
        return {kind: stored}

    def _advance_hosted(self, run: JsonDict) -> None:
        """One poll of a hosted run: progress, or its end. Reported runs are untouched."""
        key = (run["experimentId"], run["runId"])
        state = self._hosted_state.get(key)
        if run["source"] != "HOSTED" or state is None or run["status"] not in _ACTIVE:
            return
        experiment = self._experiments[run["experimentId"]]
        script = self.hosted
        live = run.get("controlRunId") if "target" in (run.get("control") or {}) else None
        if live is not None and (run["experimentId"], live) in self._runs:
            # The pair runs alongside: each poll of the run moves its live control too, first, so
            # the control has ended by the time the run does.
            self._advance_hosted(self._runs[(run["experimentId"], live)])
        if run["status"] == "STOPPING":
            state["stopping_polls"] = state.get("stopping_polls", 0) + 1
            if state["stopping_polls"] > script.stopping_polls:
                self._finalize(run, experiment, "DID_NOT_FINISH", "STOPPED", state["stop_detail"])
                del self._hosted_state[key]
            return
        state["polls"] += 1
        total = run["dataset"]["caseCount"]
        if state["polls"] < script.polls:
            run["batchEvaluation"] = _progress(total, total * state["polls"] // script.polls)
            run["updatedAt"] = self._now()
            return
        if script.ends_as == "COMPLETED":
            declared = self._run_evaluator_ids(run)
            items = [_hosted_case(i, declared, script.score) for i in range(total)]
            self._write_cases(run["experimentId"], run["runId"], items, declared, run.get("rule"))
            run["batchEvaluation"] = _progress(total, total)
            self._finalize(run, experiment, "COMPLETED", None, None)
        else:
            self._finalize(run, experiment, "DID_NOT_FINISH", script.reason, script.detail)
        del self._hosted_state[key]

    def list_experiment_runs(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("ListExperimentRuns", kwargs)
            experiment_id = kwargs["experimentId"]
            self._experiment(experiment_id)
            runs = [r for (eid, _), r in self._runs.items() if eid == experiment_id]
            runs.sort(key=lambda r: r["createdAt"], reverse=True)
            return self._page([self._run_summary(r) for r in runs], kwargs, "items")

    def put_experiment_run_results(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("PutExperimentRunResults", kwargs)
            _check_description((kwargs.get("run") or {}).get("description"), "run.description")
            experiment_id, run_id = kwargs["experimentId"], kwargs["runId"]
            experiment = self._experiment(experiment_id)
            token = kwargs.get("clientToken")
            replay = self._idempotent(
                "PutExperimentRunResults", f"{experiment_id}/{run_id}", token, kwargs
            )
            if replay is not None:
                return replay

            run = self._runs.get((experiment_id, run_id))
            info: JsonDict | None = kwargs.get("run")
            # The evaluators the cases may name: an existing run's, or those the creating call
            # declares, which are checked first. With no run block at all the creating call is
            # refused later (RUN_INFO_REQUIRED), so its cases aren't checked against nothing.
            declared: list[str] | None = None
            if run is not None:
                declared = self._run_evaluator_ids(run)
            elif info is not None:
                _check_evaluators(info.get("evaluators"), "run.evaluators")
                declared = [e["evaluatorId"] for e in info["evaluators"]]
            results: list[JsonDict] = kwargs.get("results") or []
            self._validate_batch(results, declared)
            created = run is None
            if run is not None:
                if run["source"] == "HOSTED":
                    raise _conflict("run is hosted", "RUN_SOURCE_NOT_SUPPORTED")
                if run["status"] != "RUNNING":
                    raise _conflict("run has ended", "RUN_TERMINAL")
                if info is not None:
                    info = dict(info, target=self._reported_target(info.get("target"), experiment))
                if info is not None and self._definition(info) != self._definition(run):
                    raise _conflict(
                        "run differs from the details stored when the run was created",
                        "RUN_DEFINITION_MISMATCH",
                    )
            else:
                run = self._create_run(experiment, run_id, info)

            writes = self._write_cases(
                experiment_id, run_id, results, self._run_evaluator_ids(run), run.get("rule")
            )
            run["updatedAt"] = self._now()
            response: JsonDict = {
                "experimentId": experiment_id,
                "runId": run_id,
                "caseWrites": writes,
                "runCreated": created,
            }
            self._remember(
                "PutExperimentRunResults", f"{experiment_id}/{run_id}", token, kwargs, response
            )
            return response

    def _check_experiment_config(self, kind: Any, config: Any) -> JsonDict:
        """CreateExperiment's experimentType and experimentConfig; returns the DATASET member.

        Field paths in the messages are the service's: ``experimentConfig.dataset.<field>``.
        """
        if kind not in _EXPERIMENT_CONFIG_MEMBERS:
            raise _validation(
                f"experimentType is required, one of {sorted(_EXPERIMENT_CONFIG_MEMBERS)}"
            )
        if not isinstance(config, dict) or len(config) != 1:
            raise _validation("experimentConfig is required, with exactly one member")
        member = _EXPERIMENT_CONFIG_MEMBERS[kind]
        if member not in config:
            raise _validation(
                f"EXPERIMENT_CONFIG_MISMATCH: experimentConfig.{next(iter(config))} doesn't "
                f"match experimentType {kind}",
                "EXPERIMENT_CONFIG_MISMATCH",
            )
        body: JsonDict = config[member]
        prefix = "experimentConfig.dataset"
        if "dataset" in body:
            # Not a member: each run declares the dataset it tests.
            raise _unknown_member("dataset", prefix)
        self._check_log_group(body.get("resultsLogGroup"), f"{prefix}.resultsLogGroup")
        if not str(body["resultsLogGroup"]).startswith(_RESULTS_LOG_GROUP_PREFIX):
            raise _validation(
                f"{prefix}.resultsLogGroup must start with {_RESULTS_LOG_GROUP_PREFIX}",
                "RESULTS_LOG_GROUP_PREFIX",
            )
        trace_groups = body.get("traceLogGroups")
        if trace_groups is not None:
            if not trace_groups or len(trace_groups) > _MAX_TRACE_LOG_GROUPS:
                raise _validation(
                    f"{prefix}.traceLogGroups must hold 1 to {_MAX_TRACE_LOG_GROUPS} log groups"
                )
            for i, group in enumerate(trace_groups):
                self._check_log_group(group, f"{prefix}.traceLogGroups[{i}]")
        self._check_execution_role(body.get("executionRoleArn"), f"{prefix}.executionRoleArn")
        return body

    @staticmethod
    def _check_run_dataset(dataset: JsonDict | None, path: str) -> None:
        """A run's dataset (ExperimentRunDataset): its source, the identity that source needs
        (AGENTCORE an id; FILE and OTHER an id or a name), then its version, count and hash.

        ``path`` is ``run.dataset`` (PutExperimentRunResults) or ``dataset`` (StartExperimentRun).
        Runs of one experiment may test different datasets.
        """
        if dataset is None:
            return
        source = dataset.get("source")
        if source is None:
            raise _validation(f"FIELD_REQUIRED: {path}.source is required", "FIELD_REQUIRED")
        if source not in _DATASET_SOURCES:
            raise _validation(f"FIELD_INVALID: {path}.source is not a valid value", "FIELD_INVALID")
        for field in ("id", "name"):
            value = dataset.get(field)
            if value is not None and not 1 <= len(value) <= _DATASET_FIELD_MAX:
                raise _validation(f"{path}.{field} must be 1 to {_DATASET_FIELD_MAX} characters")
        unidentified = (
            dataset.get("id") is None
            if source == "AGENTCORE"
            else dataset.get("id") is None and dataset.get("name") is None
        )
        if unidentified:
            raise _validation(
                f"DATASET_ID_REQUIRED: {path} needs an id (AGENTCORE) or an id or name "
                "(FILE, OTHER)",
                "DATASET_ID_REQUIRED",
            )
        version = dataset.get("version")
        if version is not None and not 1 <= len(version) <= _RUN_DATASET_VERSION_MAX:
            raise _validation(f"{path}.version must be 1 to {_RUN_DATASET_VERSION_MAX} characters")
        count = dataset.get("caseCount")
        if count is not None and not 1 <= count <= _RUN_DATASET_CASES_MAX:
            raise _validation(f"{path}.caseCount must be 1 to {_RUN_DATASET_CASES_MAX}")
        content_hash = dataset.get("contentHash")
        if content_hash is not None and not _CONTENT_HASH.match(content_hash):
            raise _validation(f"{path}.contentHash must be sha256:<64 lowercase hex>")

    def _hosted_dataset(self, dataset: JsonDict | None) -> JsonDict:
        """StartExperimentRun's dataset: required, a published version of an AgentCore dataset.

        caseCount and contentHash are the service's to fill in, so the request may not give them.
        """
        if dataset is None:
            raise _validation("FIELD_REQUIRED: dataset is required", "FIELD_REQUIRED")
        self._check_run_dataset(dataset, "dataset")
        if dataset["source"] != "AGENTCORE" or not dataset.get("id"):
            raise _validation(
                "HOSTED_DATASET_UNSUPPORTED: hosted runs need a dataset whose source is "
                "AGENTCORE, with dataset.id",
                "HOSTED_DATASET_UNSUPPORTED",
            )
        for field in ("caseCount", "contentHash"):
            if dataset.get(field) is not None:
                raise _validation(
                    f"HOSTED_DATASET_OUTPUT_ONLY: dataset.{field} is output only for a hosted "
                    "run; the service fills it from the dataset",
                    "HOSTED_DATASET_OUTPUT_ONLY",
                )
        version = dataset.get("version")
        if version is not None and version.upper() == "DRAFT":
            raise _validation(
                "HOSTED_DATASET_DRAFT: dataset.version must be a published version, not DRAFT",
                "HOSTED_DATASET_DRAFT",
            )
        return copy.deepcopy(dataset)

    @staticmethod
    def _check_log_group(name: str | None, field: str) -> None:
        if not name or len(name) > _LOG_GROUP_MAX or not _LOG_GROUP.match(name):
            raise _validation(f"{field} is not a valid log group name")

    def _check_execution_role(self, value: Any, field: str) -> None:
        """The DATASET config's executionRoleArn: required, a role ARN, in the caller's own account.

        The real service also assumes the role and checks ``iam:PassRole``; the fake has no
        principals or roles, so it cannot refuse a role it cannot assume.
        """
        if value is None:
            raise _validation(f"{field} is required", "EXECUTION_ROLE_REQUIRED")
        low, high = _EXECUTION_ROLE_ARN_LENGTH
        if not isinstance(value, str) or not low <= len(value) <= high:
            raise _validation(f"{field} must be {low} to {high} characters")
        if not _EXECUTION_ROLE_ARN.fullmatch(value):
            raise _validation(f"{field} must be an IAM role ARN")
        if value.split(":")[4] != self._account:
            raise _validation(f"{field} must belong to the calling account")

    def _check_tags(self, value: Any, field: str) -> None:
        if value and not self._tags_enabled:
            raise _validation(f"{field} are not supported yet", "TAGS_NOT_SUPPORTED")

    @staticmethod
    def _definition(source: JsonDict) -> JsonDict:
        """The fields that define a run, from a ``run`` block or a stored run, for the mismatch check."""
        return {k: source.get(k) for k in _RUN_DEFINITION_FIELDS}

    def _create_run(self, experiment: JsonDict, run_id: str, info: JsonDict | None) -> JsonDict:
        if not _RUN_ID.match(run_id) or len(run_id) > _RUN_ID_MAX:
            raise _validation(
                f"runId must match ^[a-zA-Z0-9_.-]+$ and be at most {_RUN_ID_MAX} characters"
            )
        if run_id.startswith("run-"):
            raise _validation(
                "runId may not start with 'run-', which is reserved for service-generated ids"
            )
        if info is None:
            raise _validation(
                "run is required on the call that creates the run", "RUN_INFO_REQUIRED"
            )
        if (info.get("dataset") or {}).get("caseCount") is None:
            raise _validation(
                "RUN_DATASET_REQUIRED: run.dataset with its caseCount is required on the "
                "PutExperimentRunResults call that creates the run",
                "RUN_DATASET_REQUIRED",
            )
        self._check_run_dataset(info["dataset"], "run.dataset")
        if (info.get("producer") or {}).get("kind") is None:
            raise _validation("run.producer.kind is required")
        target = self._reported_target(info.get("target"), experiment)
        rule = info.get("rule")
        if rule is not None:
            self._check_rule(rule, info["evaluators"], "run.rule", info.get("control"))
        if info.get("control") is not None:
            _one_member(info["control"], "run.control", ("runId", "latestPassed"))
        now = self._now()
        run: JsonDict = {
            "experimentId": experiment["experimentId"],
            "runId": run_id,
            "source": "REPORTED",
            "status": "RUNNING",
            "producerPrincipal": "arn:aws:iam::111122223333:role/fake",
            "role": "TARGET",
            "createdAt": now,
            "startedAt": info.get("startedAt") or now,
            "updatedAt": now,
        }
        for key in _RUN_DEFINITION_FIELDS:
            if info.get(key) is not None:
                run[key] = copy.deepcopy(info[key])
        run["target"] = target
        self._runs[(experiment["experimentId"], run_id)] = run
        self._cases[(experiment["experimentId"], run_id)] = {}
        return run

    @staticmethod
    def _check_rule(
        rule: JsonDict, evaluators: list[JsonDict], field: str, control: JsonDict | None = None
    ) -> None:
        """ExperimentRule: 0 to 20 case criteria and 1 to 20 gates, against the run's evaluators.

        ``field`` names the rule: ``rule`` on StartExperimentRun, ``run.rule`` on the creating
        PutExperimentRunResults.
        """
        by_id = {e["evaluatorId"]: e for e in evaluators}

        def declared(evaluator_id: str, path: str) -> JsonDict:
            if evaluator_id not in by_id:
                raise _validation(
                    f"RULE_EVALUATOR_UNKNOWN: {path} names evaluator '{evaluator_id}', which is "
                    "not one of the run's evaluators",
                    "RULE_EVALUATOR_UNKNOWN",
                )
            return by_id[evaluator_id]

        criteria = rule.get("caseCriteria") or []
        if len(criteria) > _MAX_CRITERIA:
            raise _validation(f"{field}.caseCriteria has at most {_MAX_CRITERIA} members")
        seen: set[str] = set()
        for position, entry in enumerate(criteria):
            where = f"{field}.caseCriteria[{position}]"
            _kind, criterion = _one_member(entry, where, ("evaluator",))
            path = f"{where}.evaluator"
            evaluator_id = criterion["evaluatorId"]
            scale = declared(evaluator_id, path).get("ratingScale")
            if evaluator_id in seen:
                raise _validation(
                    f"RULE_EVALUATOR_DUPLICATE: {path} repeats evaluator '{evaluator_id}' in "
                    "caseCriteria",
                    "RULE_EVALUATOR_DUPLICATE",
                )
            seen.add(evaluator_id)
            threshold_kind, _value = _one_member(
                criterion.get("threshold"),
                f"{path}.threshold",
                ("minScore", "maxScore", "passLabels"),
            )
            if (scale == "NUMERIC" and threshold_kind == "passLabels") or (
                scale == "CATEGORICAL" and threshold_kind != "passLabels"
            ):
                raise _validation(
                    f"RULE_THRESHOLD_MISMATCH: {path}.threshold doesn't match evaluator "
                    f"'{evaluator_id}' ratingScale {scale}: use minScore or maxScore for NUMERIC, "
                    "passLabels for CATEGORICAL",
                    "RULE_THRESHOLD_MISMATCH",
                )
            direction = _direction_of(declared(evaluator_id, path))
            wanted = "maxScore" if direction == "LOWER_IS_BETTER" else "minScore"
            if threshold_kind not in ("passLabels", wanted):
                raise _validation(
                    f"RULE_THRESHOLD_MISMATCH: {path}.threshold doesn't match evaluator "
                    f"'{evaluator_id}' scoreDirection {direction}: use {wanted} for a "
                    f"{direction} evaluator",
                    "RULE_THRESHOLD_MISMATCH",
                )

        gates = rule.get("gates") or []
        if not 1 <= len(gates) <= _MAX_GATES:
            raise _validation(f"{field}.gates has 1 to {_MAX_GATES} members")
        gate_ids: set[tuple[str, str | None, bool]] = set()
        for position, gate in enumerate(gates):
            where = f"{field}.gates[{position}]"
            metric, metric_body = _one_member(
                gate.get("metric"), f"{where}.metric", tuple(_METRIC_BOUND)
            )
            if metric == "regressedScores":
                if gate.get("bound") is not None:
                    raise _validation(
                        f"RULE_BOUND_INVALID: {where}.bound must be absent for regressedScores, "
                        "which takes no bound: the gate fails the run when any score is worse "
                        "than the control's",
                        "RULE_BOUND_INVALID",
                    )
                if control is None:
                    raise _validation(
                        f"RULE_CONTROL_REQUIRED: {where} compares with a control, and the run "
                        "has none",
                        "RULE_CONTROL_REQUIRED",
                    )
                if ("regressedScores", None, False) in gate_ids:
                    raise _validation(f"{where} repeats a gate", "RULE_GATE_DUPLICATE")
                gate_ids.add(("regressedScores", None, False))
                continue
            side, value = _one_member(
                gate.get("bound"), f"{where}.bound", ("min", "max", "vsControl")
            )
            if (metric in _PAIRED_METRICS or side == "vsControl") and control is None:
                raise _validation(
                    f"RULE_CONTROL_REQUIRED: {where} compares with a control, and the run has none",
                    "RULE_CONTROL_REQUIRED",
                )
            if side == "vsControl":
                if metric in _PAIRED_METRICS:
                    raise _validation(f"{where}: {metric} takes no vsControl", "RULE_BOUND_INVALID")
                value = 0.0
            elif side != _bound_side(metric, metric_body, by_id):
                raise _validation(
                    f"{where}: {metric} takes a {_bound_side(metric, metric_body, by_id)} bound, "
                    f"not {side}",
                    "RULE_BOUND_INVALID",
                )
            if metric == "evaluatorAverage":
                evaluator_id = metric_body["evaluatorId"]
                path = f"{where}.metric.evaluatorAverage"
                if declared(evaluator_id, path).get("ratingScale") != "NUMERIC":
                    raise _validation(
                        f"RULE_MIN_AVERAGE_NOT_NUMERIC: {path} gates on an average, which only an "
                        f"evaluator whose ratingScale is NUMERIC has ('{evaluator_id}')",
                        "RULE_MIN_AVERAGE_NOT_NUMERIC",
                    )
            else:
                evaluator_id = None
                if (
                    metric not in ("regressedCases", "fixedCases")
                    and not 0.0 <= float(value) <= 1.0
                ):
                    raise _validation(f"{where}.bound.{side} must be between 0 and 1")
            gate_id = (metric, evaluator_id, side == "vsControl")
            if gate_id in gate_ids:
                raise _validation(f"{where} repeats a gate", "RULE_GATE_DUPLICATE")
            gate_ids.add(gate_id)

    @staticmethod
    def _validate_batch(results: list[JsonDict], declared: list[str] | None) -> None:
        """A batch's cases; ``declared`` is the run's evaluators (None: not known yet)."""
        if not results:
            raise _validation("results must contain at least one item")
        seen: set[tuple[str, int]] = set()
        for position, item in enumerate(results):
            where = f"results[{position}] ({item.get('caseId')})"
            key = (item["caseId"], int(item.get("attempt") or 1))
            if key in seen:
                raise _validation(f"{where}: caseId and attempt appear twice in the batch")
            seen.add(key)
            execution, reason = item["executionStatus"], item.get("statusReason")
            if reason not in _ALLOWED_REASONS.get(execution, frozenset()):
                raise _validation(
                    f"{where}: statusReason {reason!r} is not allowed with {execution}"
                )
            seen_evaluators: set[str] = set()
            for e, entry in enumerate(item.get("evaluators", [])):
                at = f"results[{position}].evaluators[{e}].evaluatorId"
                evaluator_id = entry.get("evaluatorId")
                if evaluator_id is None or (declared is not None and evaluator_id not in declared):
                    raise _validation(
                        f"RESULT_EVALUATOR_UNKNOWN: {at} is '{evaluator_id or 'none'}', which the "
                        "run doesn't declare",
                        "RESULT_EVALUATOR_UNKNOWN",
                    )
                if evaluator_id in seen_evaluators:
                    raise _validation(
                        f"RESULT_EVALUATOR_DUPLICATE: {at} reports evaluator '{evaluator_id}' "
                        "more than once",
                        "RESULT_EVALUATOR_DUPLICATE",
                    )
                seen_evaluators.add(evaluator_id)
            turns = item.get("turns", [])
            if not turns and execution != "NOT_RUN":
                raise _validation(f"{where}: turns may be empty only for NOT_RUN")
            # A case that never reached the target has no traces, so its turns may omit traceId.
            exempt = execution == "NOT_RUN" or (
                execution == "TARGET_ERROR" and reason == "TARGET_INVOKE_ERROR"
            )
            for t, turn in enumerate(turns):
                trace_id = turn.get("traceId")
                if trace_id is None and not exempt:
                    raise _validation(f"{where}: turns[{t}] needs a traceId", "TRACE_ID_REQUIRED")
                if trace_id is not None and not _TRACE_ID.match(trace_id):
                    raise _validation(f"{where}: traceId must be 32 hex characters")

    def _write_cases(
        self,
        experiment_id: str,
        run_id: str,
        results: list[JsonDict],
        declared: list[str],
        rule: JsonDict | None,
    ) -> list[JsonDict]:
        store = self._cases[(experiment_id, run_id)]
        writes: list[JsonDict] = []
        # Check attempts for the whole batch before writing any item.
        for item in results:
            current = store.get(item["caseId"])
            if current is not None and int(item.get("attempt") or 1) < current["attempt"]:
                raise _conflict(
                    f"{item['caseId']}: attempt is lower than one already accepted",
                    "ATTEMPT_REGRESSED",
                )
        for item in results:
            attempt = int(item.get("attempt") or 1)
            current = store.get(item["caseId"])
            revision = (
                current["revision"] + 1
                if current is not None and current["attempt"] == attempt
                else 1
            )
            status, reason = _scoring.derive_case_status(item, rule)
            store[item["caseId"]] = {
                "item": copy.deepcopy(item),
                "attempt": attempt,
                "revision": revision,
                "status": status,
            }
            write: JsonDict = {"caseId": item["caseId"], "status": status}
            if reason:
                write["statusReason"] = reason
            writes.append(write)
        return writes

    def _finalize(
        self,
        run: JsonDict,
        experiment: JsonDict,
        ended_as: str,
        reason: str | None,
        detail: str | None,
    ) -> None:
        key = (run["experimentId"], run["runId"])
        declared = self._run_evaluator_ids(run)
        rule = run.get("rule")
        latest = [(c["item"], c["status"]) for c in self._cases[key].values()]
        completed = ended_as == "COMPLETED"
        summary = _scoring.summarize(
            latest,
            (run.get("dataset") or {}).get("caseCount"),
            completed=completed,
            has_rule=rule is not None,
        )
        metric_list = _scoring.metrics(latest, declared, rule)
        run.update(
            status=ended_as,
            summary=summary,
            metrics=metric_list,
            completedAt=self._now(),
            updatedAt=self._now(),
        )
        run["caseRecordsWritten"] = sum(c["revision"] for c in self._cases[key].values())
        if reason:
            run["statusReason"] = reason
        if detail:
            run["statusDetail"] = detail
        if rule is None or run.get("role") == "CONTROL":
            return  # a live control's run keeps the target's rule but is never judged
        if run.get("controlRunId"):
            # The fake doesn't pair cases: it judges the gates that don't need the control.
            rule = {**rule, "gates": [g for g in rule["gates"] if not _needs_control(g)]}
        checks, verdict, code, sentence = _scoring.evaluate_rule(rule, summary, metric_list)
        control = self._runs.get((run["experimentId"], run.get("controlRunId") or ""))
        if completed and control is not None and control["status"] != "COMPLETED":
            verdict, code, sentence = (
                "DID_NOT_FINISH",
                "CONTROL_DID_NOT_FINISH",
                "the control run did not finish",
            )
        if ended_as == "DID_NOT_FINISH":
            for check in checks:
                check["decisive"] = False
            verdict, code, sentence = (
                "DID_NOT_FINISH",
                reason or "STOPPED",
                f"run did not finish ({reason})",
            )
        run.update(checks=checks, verdict=verdict, verdictReasonCode=code, verdictReason=sentence)

    def complete_experiment_run(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("CompleteExperimentRun", kwargs)
            experiment = self._experiment(kwargs["experimentId"])
            run = self._run(kwargs["experimentId"], kwargs["runId"])
            if run["source"] == "HOSTED":
                raise _conflict("run is hosted", "RUN_SOURCE_NOT_SUPPORTED")
            if run["status"] == "COMPLETED":
                return {"run": copy.deepcopy(run)}  # repeating Complete returns the stored result
            if run["status"] != "RUNNING":
                raise _conflict("run has ended", "RUN_TERMINAL")
            self._finalize(run, experiment, "COMPLETED", None, None)
            return {"run": copy.deepcopy(run)}

    def stop_experiment_run(self, **kwargs: Any) -> JsonDict:
        with self._lock:
            self._enter("StopExperimentRun", kwargs)
            experiment = self._experiment(kwargs["experimentId"])
            run = self._run(kwargs["experimentId"], kwargs["runId"])
            # Stopping either run of a live control's pair stops both: this one, then the other.
            partner = run.get("targetRunId") or (
                run.get("controlRunId") if "target" in (run.get("control") or {}) else None
            )
            pair = [run, self._runs.get((run["experimentId"], partner or ""))]
            for each in (r for r in pair if r is not None and r["status"] == "RUNNING"):
                if each["source"] == "HOSTED":
                    # AgentCore has to stop first: the run is STOPPING until the next poll sees it.
                    each["status"] = "STOPPING"
                    each["updatedAt"] = self._now()
                    self._hosted_state[(each["experimentId"], each["runId"])]["stop_detail"] = (
                        kwargs.get("detail")
                    )
                else:
                    self._finalize(
                        each, experiment, "DID_NOT_FINISH", "STOPPED", kwargs.get("detail")
                    )
            return {"run": copy.deepcopy(run)}
