# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hosted runs: start one, then wait for it.

A hosted run is run by the service, not by this process: ``StartExperimentRun`` makes the
service run the AgentCore dataset the run names against an AgentCore Runtime agent on AgentCore
BatchEvaluate, and the SDK only starts it and polls ``GetExperimentRun`` until it ends. The
SDK never calls ``PutExperimentRunResults`` or ``CompleteExperimentRun`` for one (the service
refuses both with ``RUN_SOURCE_NOT_SUPPORTED``).

The service generates the ``runId``. Stopping the wait does not stop the run: that is
``StopExperimentRun`` (``experiments stop``).
"""

from __future__ import annotations

import contextlib
import math
import secrets
import threading
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from omni_experiments.errors import EXIT_DID_NOT_FINISH, ApiError, ExperimentsError, UsageError
from omni_experiments.lookup import is_experiment_id, resolve_experiment
from omni_experiments.permissions import hosted_permission_hint
from omni_experiments.rules import load_rule
from omni_experiments.runner import (
    _Api,
    _control_source,
    _find_experiment,
    _to_result,
    _use_or_create_experiment,
    check_execution_role_arn,
    check_run_description,
    run_evaluators,
)
from omni_experiments.targets import (
    AGENTCORE_RUNTIME,
    CUSTOM,
    Target,
    check_experiment_target,
    definition_kind,
    hosted_target,
)
from omni_experiments.wire import dataset_config

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from omni_experiments.api import ExperimentsApi
    from omni_experiments.types import JsonDict, RunResult

TERMINAL_STATUSES = frozenset({"COMPLETED", "DID_NOT_FINISH"})
DEFAULT_POLL_SECONDS = 15.0
# A wait can last as long as AgentCore's batch evaluation does, so one failed poll must not end
# it. Each poll already retries a retryable error; this many polls in a row failing ends it.
_MAX_POLL_FAILURES = 5
# Trace log groups a hosted run's experiment must have (the service answers HOSTED_TRACE_LOG_GROUPS).
_TRACE_LOG_GROUPS = (1, 5)


class WaitEndedError(ExperimentsError):
    """The wait ended while the run was still going: the run itself carries on."""

    exit_code = EXIT_DID_NOT_FINISH

    def __init__(self, reason: str, experiment_id: str, run_id: str, status: str) -> None:
        super().__init__(
            f"{reason}; run {run_id} in experiment {experiment_id} is still {status}. "
            f"Wait again with `experiments wait {experiment_id} {run_id}`, "
            f"or stop it with `experiments stop {experiment_id} {run_id}`"
        )
        self.experiment_id = experiment_id
        self.run_id = run_id
        self.status = status


@dataclass(frozen=True)
class StartedRun:
    """A hosted run the service accepted."""

    experiment: JsonDict
    run: JsonDict
    created: bool = False  # the experiment did not exist and this start created it

    @property
    def experiment_id(self) -> str:
        return str(self.run["experimentId"])

    @property
    def run_id(self) -> str:
        return str(self.run["runId"])


@dataclass(frozen=True)
class HostedCreate:
    """What ``start_run`` needs to create the experiment when none has the name given.

    A hosted run's experiment must have an AgentCore Runtime target and 1 to 5 trace log groups,
    both fixed when it is created. With this, ``start_run`` finds the experiment by name as
    ``experiments run`` does and creates it if it is missing, so one command both sets up and
    starts the run. An experiment that exists is used as it is, but it must match. The dataset
    isn't part of it: each run names its own (``start_run``'s ``dataset``).
    """

    service_name: str
    environment: str
    trace_log_groups: list[str]
    # Evaluators for the run being started, beside the rule's and start_run's evaluators=. An
    # experiment has no evaluators of its own, so these apply to the run.
    evaluators: list[str]
    # Where the new experiment writes its results; left out, the default group. An existing
    # experiment keeps its own, and one that stores another group than the one given is refused.
    results_log_group: str | None = None
    # An IAM role in the caller's account that the service assumes for the experiment's runs.
    # Required to create the experiment, and fixed then; an existing one must match it when given.
    execution_role_arn: str | None = None
    # Create the experiment with trace stats on (the role needs the two Trace stats statements). An
    # existing experiment must already have them on; turn them on with `experiments update`.
    collect_trace_stats: bool = False


def _find_or_create(
    client: _Api,
    name: str,
    create: HostedCreate,
    target: Target,
) -> tuple[JsonDict, bool]:
    """The experiment called ``name`` for this service, created when it does not exist."""
    check_execution_role_arn(create.execution_role_arn)
    if is_experiment_id(name):
        raise UsageError(
            f"{name!r} is an experiment id; to create an experiment, --experiment is its name"
        )
    if not create.trace_log_groups:
        raise UsageError("a hosted run reads the agent's sessions from 1 to 5 trace log groups")
    existing = _find_experiment(client, name, create.service_name)
    experiment = _use_or_create_experiment(
        client,
        existing,
        key=name,
        service_name=create.service_name,
        environment=create.environment,
        target=target,
        results_log_group=create.results_log_group,
        trace_log_groups=create.trace_log_groups,
        tags=None,
        execution_role_arn=create.execution_role_arn,
        hosted=True,
        collect_trace_stats=create.collect_trace_stats,
    )
    return experiment, existing is None


# ExperimentRunDataset.name in the service model.
_DATASET_NAME_LENGTH = (1, 256)


def _hosted_dataset(reference: str, name: str | None = None) -> JsonDict:
    """StartExperimentRun's ``dataset`` for ``agentcore:<datasetId>@<version>``.

    The service runs only AgentCore datasets, and only a published version it is named: a reference
    without one is refused (the service's FIELD_REQUIRED), as is ``DRAFT``. The SDK doesn't look up
    the latest version, so a run never tests a dataset version nobody chose. It fills in the case count and content hash itself, so
    neither is sent. Checked here so a bad reference can't leave a newly created experiment behind.

    The service stores the dataset as given and doesn't look up its name, so the run has a name
    only when the caller gives one (``name``). The reference has no name in it, and the SDK makes no
    AgentCore call for one: the caller's role may not have ``GetDataset``.
    """
    body = reference.removeprefix("agentcore:")
    dataset_id, _, version = body.partition("@")
    if body == reference or not dataset_id:
        raise UsageError(
            f"{reference!r}: a hosted run needs an AgentCore dataset, "
            "agentcore:<datasetId>@<version>"
        )
    if not version:
        raise UsageError(
            f"{reference!r}: a hosted run needs the dataset's published version, "
            f"agentcore:{dataset_id}@<version> (`experiments agentcore-datasets get {dataset_id}` "
            "lists them)"
        )
    if version.upper() == "DRAFT":
        raise UsageError(
            f"{reference!r}: a hosted run needs a published dataset version, not DRAFT"
        )
    low, high = _DATASET_NAME_LENGTH
    if name is not None and not low <= len(name) <= high:
        raise UsageError(f"the dataset name must be {low} to {high} characters")
    wire: JsonDict = {"source": "AGENTCORE", "id": dataset_id}
    if name:
        wire["name"] = name
    wire["version"] = version
    return wire


def _hosted_target(agent_endpoint: str, request_template: str | None) -> Target:
    """A hosted run is AgentCore Runtime only; anything else is refused before the API is used.

    A runtime ARN with no endpoint runs its ``DEFAULT`` endpoint.
    """
    try:
        return hosted_target(agent_endpoint, request_template)
    except UsageError:
        raise UsageError(
            f"{agent_endpoint!r} is not an AgentCore Runtime ARN "
            "(arn:aws:bedrock-agentcore:<region>:<account>:runtime/<id>[/runtime-endpoint/<name>]): "
            "a hosted run can only run an AgentCore Runtime agent"
        ) from None


def _live_control_target(
    control_endpoint: str, request_template: str | None, target: Target
) -> Target:
    """A live control's target: another endpoint of the run's own AgentCore Runtime.

    Checked as ``--agent-endpoint`` is (a runtime ARN runs its ``DEFAULT`` endpoint), and refused
    when it is the run's own endpoint or one of another runtime: the service runs a live control
    as a second run of the same experiment (``TARGET_MISMATCH`` for another runtime), and a
    control on the run's own endpoint compares the endpoint with itself.
    """
    try:
        control = hosted_target(control_endpoint, request_template)
    except UsageError:
        raise UsageError(
            f"--control-endpoint {control_endpoint!r} is not an AgentCore Runtime ARN "
            "(arn:aws:bedrock-agentcore:<region>:<account>:runtime/<id>[/runtime-endpoint/<name>]): "
            "a hosted run's live control is another endpoint of the agent's runtime"
        ) from None
    own = target.config[AGENTCORE_RUNTIME]["endpointArn"]
    other = control.config[AGENTCORE_RUNTIME]["endpointArn"]
    if other == own:
        raise UsageError(
            f"--control-endpoint is the run's own endpoint ({own}); a live control runs another "
            "endpoint of the runtime, such as the version in production"
        )
    runtime = target.definition[AGENTCORE_RUNTIME]["runtimeArn"]
    if control.definition[AGENTCORE_RUNTIME]["runtimeArn"] != runtime:
        raise UsageError(
            f"--control-endpoint {other} is not an endpoint of the agent's runtime {runtime}; an "
            "experiment tests one runtime, and a live control is another of its endpoints"
        )
    return control


def start_run(
    api: ExperimentsApi,
    *,
    experiment: str,
    agent_endpoint: str,
    dataset: str,
    dataset_name: str | None = None,
    service_name: str | None = None,
    rule: str | JsonDict | None = None,
    evaluators: list[str] | None = None,
    metadata: Mapping[str, str] | None = None,
    description: str | None = None,
    request_template: str | None = None,
    create: HostedCreate | None = None,
    sleep: Callable[[float], None] | None = None,
    collect_trace_stats: bool = False,
    control: str | None = None,
    control_endpoint: str | None = None,
) -> StartedRun:
    """Start a hosted run of ``experiment`` (an experiment id, or its name) and return it.

    With ``create``, ``experiment`` is a name, and the experiment is created when no experiment
    of that name exists for the service (one that does is used, if it matches ``create``).

    ``dataset`` is the AgentCore dataset the run tests, at a published version,
    ``agentcore:<datasetId>@<version>``; without a version it is refused. Runs of one experiment may test
    different datasets. ``dataset_name`` is stored as the run's dataset name (the service doesn't
    look it up); without it the run's dataset has an id and no name.

    The run's target is ``agentCoreRuntime: {endpointArn, requestTemplate}``: ``agent_endpoint``
    as given when it is a runtime endpoint ARN, else the runtime's ``DEFAULT`` endpoint. No
    version is sent; the service reads the endpoint's version when the run starts.

    The run declares the evaluators it is scored with: the rule's, then ``evaluators``, then
    ``create.evaluators``; 1 to 10 of them, AgentCore's limit.

    ``description`` says what the run is for, in your words (up to 1024 characters, one line); it
    is stored on the run, and an empty one is not sent.

    ``collect_trace_stats`` asks for trace stats: a created experiment gets them on (as
    ``create.collect_trace_stats`` does), and an experiment that exists must already have them on, or
    nothing is started. A run can't turn them on: ``experiments update --collect-trace-stats`` does.

    ``control`` compares the run with an earlier run of the experiment: ``latest-passed`` (sent
    as ``{"latestPassed": {}}``: the newest PASSED target run on the same dataset, on any endpoint)
    or a run id (``{"runId": ...}``). ``control_endpoint`` instead runs a live control: another
    endpoint of the experiment's runtime, run by the service alongside the run over the same
    dataset, with the same evaluators, rule and ``request_template``, as a second run
    (``<runId>-control``, role CONTROL, never judged) that counts toward the experiment's run
    quota. It is sent as ``{"target": {"agentCoreRuntime": {endpointArn, requestTemplate}}}``, the
    run's own target shape. The run's verdict is against the control; a rule that gates on the
    control (``vsControl``, ``regressedCases``, ``fixedCases``, ``unpairedCaseRate``) needs one of
    the two.

    Checked here, before the service is asked: the agent is a Runtime ARN, the dataset an AgentCore
    dataset at a published version, the run's evaluators (before an experiment is created), and
    that the experiment's target is an AgentCore Runtime that the endpoint belongs to (the only
    combination the service can run). Throttling and server errors are retried with the same ``clientToken``,
    so a retry cannot start two runs.
    """
    check_run_description(description)
    target = _hosted_target(agent_endpoint, request_template)
    if control is not None and control_endpoint is not None:
        raise UsageError(
            "--control and --control-endpoint are two controls (an earlier run, or another "
            "endpoint run alongside); pass one"
        )
    control_source = _control_source(control)
    control_target = (
        _live_control_target(control_endpoint, request_template, target)
        if control_endpoint is not None
        else None
    )
    if control_target is not None:
        control_source = {"target": control_target.config}
    run_dataset = _hosted_dataset(dataset, dataset_name)
    loaded_rule = load_rule(rule) if rule is not None else None
    if loaded_rule is not None and loaded_rule.needs_control and control_source is None:
        raise UsageError(
            "RULE_CONTROL_REQUIRED: the rule gates on the control (vsControl, regressedCases, "
            "fixedCases or unpairedCaseRate); pass --control latest-passed|<runId> (control=) or "
            "--control-endpoint <endpoint ARN> (control_endpoint=)"
        )
    extra = [*(evaluators or []), *(create.evaluators if create is not None else [])]
    declared = run_evaluators(loaded_rule, extra, hosted=True)
    client = _Api(api, sleep or time.sleep)
    created = False
    if create is not None:
        if collect_trace_stats and not create.collect_trace_stats:
            create = replace(create, collect_trace_stats=True)
        found, created = _find_or_create(client, experiment, create, target)
    else:
        found = resolve_experiment(client, experiment, service_name)
        if collect_trace_stats and not dataset_config(found).get("collectTraceStats"):
            raise UsageError(
                f"experiment {found['experimentId']} doesn't collect trace stats; a run can't turn "
                f"that on. Turn it on with `experiments update {found['experimentId']} "
                "--collect-trace-stats` (its execution role needs the two Trace stats statements in "
                "docs/permissions.md), or leave --collect-trace-stats out"
            )
    kind = definition_kind(found)
    if kind == CUSTOM:
        check_experiment_target(found, target, str(found["experimentId"]), hosted=True)
    config = dataset_config(found)
    if kind != AGENTCORE_RUNTIME:
        raise UsageError(
            f"experiment {found['experimentId']} has a {kind or 'missing'} target; a hosted run "
            f"needs an {AGENTCORE_RUNTIME} target. Use `experiments run` to run it from here instead"
        )
    check_experiment_target(found, target, str(found["experimentId"]), hosted=True)
    if control_target is not None:
        check_experiment_target(found, control_target, str(found["experimentId"]), hosted=True)
    groups = config.get("traceLogGroups") or []
    if not _TRACE_LOG_GROUPS[0] <= len(groups) <= _TRACE_LOG_GROUPS[1]:
        raise UsageError(
            f"experiment {found['experimentId']} has no trace log groups, and a hosted run reads "
            "the agent's sessions from them (the service wants "
            f"{_TRACE_LOG_GROUPS[0]} to {_TRACE_LOG_GROUPS[1]}). They are fixed when the "
            "experiment is created: create it with `experiments run --trace-log-group "
            "<the agent's log group> ...` or with CreateExperiment"
        )
    request: JsonDict = {
        "experimentId": found["experimentId"],
        "target": target.config,
        "dataset": run_dataset,
        "evaluators": declared,
        # One token for the whole call: a retried start returns the run it already made.
        "clientToken": secrets.token_hex(16),
    }
    if loaded_rule is not None:
        request["rule"] = loaded_rule.rule
    if control_source is not None:
        request["control"] = control_source
    if metadata:
        request["metadata"] = dict(metadata)
    if description:
        request["description"] = description
    try:
        response = client.call("start_experiment_run", **request)
    except ApiError as exc:
        if exc.code == "AccessDeniedException":
            exc.hint = hosted_permission_hint(exc.message)
        if exc.outcome_unknown:
            exc.run_note = (
                f"a hosted run may have been started in experiment {found['experimentId']}; "
                f"check with `experiments list {found['experimentId']}`"
            )
        raise
    return StartedRun(found, response["run"], created)


def live_control_run_id(run: JsonDict) -> str | None:
    """The run id of ``run``'s live control (``control.target``), or None: a historical control's
    run (``runId``, ``latestPassed``) isn't run alongside it."""
    control = run.get("control")
    if isinstance(control, dict) and "target" in control and run.get("controlRunId"):
        return str(run["controlRunId"])
    return None


def check_wait_settings(poll_seconds: float, timeout_seconds: float | None) -> None:
    """A wait needs a real poll interval and, if given, a real timeout.

    Checked before a run is started as well as before it is waited on, so a bad value cannot leave
    a started run behind. ``nan`` and ``inf`` pass a plain ``<= 0`` test and would make the wait
    never poll or never end, so they are refused too.
    """
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise UsageError("the poll interval must be a number above 0 seconds")
    if timeout_seconds is not None and (not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise UsageError("the wait timeout must be a number above 0 seconds")


def wait_for_run(
    api: ExperimentsApi,
    experiment_id: str,
    run_id: str,
    *,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    timeout_seconds: float | None = None,
    stop: threading.Event | None = None,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    on_poll: Callable[[JsonDict], None] | None = None,
    on_control_poll: Callable[[JsonDict], None] | None = None,
) -> RunResult:
    """Poll ``GetExperimentRun`` until the run ends and return its outcome.

    The service is authoritative for the verdict. ``STOPPING`` is not an end: a hosted run
    that is being stopped is waited on until it is ``DID_NOT_FINISH``. ``stop`` (set by a
    signal handler) or ``timeout_seconds`` ends the *wait*, with :class:`WaitEndedError`; the run
    is left as it is. ``on_poll`` sees each polled run (for progress output).

    The wait is on ``run_id`` alone. A run with a live control (``control.target``) has a second
    run, ``controlRunId`` (role CONTROL), that the service runs alongside it; with
    ``on_control_poll`` that run is polled after each poll of this one and passed to it, for
    progress output only: its status never ends the wait, and a failed poll of it is skipped. The
    result is this run's, with its ``control_run_id`` and ``role``. Waiting on a CONTROL run
    itself returns that run (``role`` CONTROL, no verdict): its target's verdict is on the target.
    """
    check_wait_settings(poll_seconds, timeout_seconds)
    stopper = stop or threading.Event()

    def default_pause(seconds: float) -> None:
        stopper.wait(seconds)  # wakes at once when the stop event is set

    pause = sleep or default_pause
    # The same stop-aware pause backs off a retryable poll, so Ctrl-C ends the wait without
    # first sleeping through a whole retry backoff. The deadline is checked after every poll.
    client = _Api(api, pause, should_stop=stopper.is_set)
    experiment: JsonDict = client.call("get_experiment", experimentId=experiment_id)["experiment"]
    deadline = None if timeout_seconds is None else monotonic() + timeout_seconds
    failures = 0
    status = "RUNNING"
    while True:
        if stopper.is_set():
            raise WaitEndedError("stopped waiting", experiment_id, run_id, status)
        try:
            run: JsonDict = client.call(
                "get_experiment_run", experimentId=experiment_id, runId=run_id
            )["run"]
        except ApiError as exc:
            failures += 1
            if stopper.is_set():
                # Stopped while the poll was failing: end the wait, not with the poll's error.
                raise WaitEndedError("stopped waiting", experiment_id, run_id, status) from exc
            if not exc.retryable or failures >= _MAX_POLL_FAILURES:
                raise
        else:
            failures = 0
            status = str(run["status"])
            if on_poll is not None:
                on_poll(run)
            live_control = live_control_run_id(run)
            if on_control_poll is not None and live_control is not None:
                # Progress only: a failed poll of it is skipped, and the run's own poll decides.
                with contextlib.suppress(ApiError):
                    on_control_poll(
                        client.call(
                            "get_experiment_run", experimentId=experiment_id, runId=live_control
                        )["run"]
                    )
            if status in TERMINAL_STATUSES:
                return _to_result(run, experiment, [])
        if deadline is not None and monotonic() >= deadline:
            raise WaitEndedError(
                f"gave up waiting after {timeout_seconds:g} seconds", experiment_id, run_id, status
            )
        pause(poll_seconds)
