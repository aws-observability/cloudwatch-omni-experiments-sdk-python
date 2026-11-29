# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The management operations behind ``experiments get / list / stop / delete``, ``delete-run``
and ``update``.

Thin on purpose: the client already makes each call; what is added here is the checking a
command needs (an experiment found by name must be unambiguous, a stop needs both ids) and the
way a list is followed to its end or to a limit.
"""

from __future__ import annotations

import copy
import time
from typing import TYPE_CHECKING, Any

from omni_experiments.errors import ApiError, UsageError
from omni_experiments.lookup import list_all, resolve_experiment
from omni_experiments.runner import _Api
from omni_experiments.wire import dataset_config

if TYPE_CHECKING:
    from collections.abc import Callable

    from omni_experiments.api import ExperimentsApi
    from omni_experiments.types import JsonDict

STOP_DETAIL_MAX = 1024  # StopExperimentRunInput.detail


def _client(api: ExperimentsApi, sleep: Callable[[float], None] | None) -> _Api:
    return _Api(api, sleep or time.sleep)


def get_experiment(
    api: ExperimentsApi, experiment_id: str, *, sleep: Callable[[float], None] | None = None
) -> JsonDict:
    result: JsonDict = _client(api, sleep).call("get_experiment", experimentId=experiment_id)[
        "experiment"
    ]
    return result


def find_experiment(
    api: ExperimentsApi,
    reference: str,
    service_name: str | None = None,
    *,
    sleep: Callable[[float], None] | None = None,
) -> JsonDict:
    """The experiment an id or a name refers to (an unknown or ambiguous name is a usage error)."""
    return resolve_experiment(_client(api, sleep), reference, service_name)


def get_run(
    api: ExperimentsApi,
    experiment_id: str,
    run_id: str,
    *,
    sleep: Callable[[float], None] | None = None,
) -> JsonDict:
    result: JsonDict = _client(api, sleep).call(
        "get_experiment_run", experimentId=experiment_id, runId=run_id
    )["run"]
    return result


def list_experiments(
    api: ExperimentsApi,
    *,
    service_name: str | None = None,
    tags: dict[str, str] | None = None,
    limit: int | None = None,
    sleep: Callable[[float], None] | None = None,
) -> list[JsonDict]:
    """The caller's experiments, newest first, narrowed by target service.

    ``tags`` is refused: the Experiments API no longer filters experiments by tag, nor returns
    their tags.
    """
    if tags:
        raise UsageError(
            "the Experiments API no longer filters experiments by tag; "
            "filter by --service-name, or list them all"
        )
    request: JsonDict = {}
    if service_name:
        request["targetServiceName"] = service_name
    return list_all(_client(api, sleep), "list_experiments", limit=limit, **request)


def list_runs(
    api: ExperimentsApi,
    experiment_id: str,
    *,
    limit: int | None = None,
    sleep: Callable[[float], None] | None = None,
) -> list[JsonDict]:
    """One experiment's runs, newest first."""
    return list_all(
        _client(api, sleep), "list_experiment_runs", limit=limit, experimentId=experiment_id
    )


def stop_run(
    api: ExperimentsApi,
    *,
    experiment: str,
    run_id: str,
    service_name: str | None = None,
    detail: str | None = None,
    sleep: Callable[[float], None] | None = None,
) -> JsonDict:
    """Stop a reported or hosted run. ``experiment`` is an experiment id or a name.

    A hosted run goes to ``STOPPING`` first (AgentCore has to stop), so the returned run may not
    be terminal yet. Stopping a run that has already ended returns it unchanged.
    """
    if detail is not None and len(detail) > STOP_DETAIL_MAX:
        raise UsageError(f"--detail is {len(detail)} characters; the API allows {STOP_DETAIL_MAX}")
    client = _client(api, sleep)
    experiment_id = str(resolve_experiment(client, experiment, service_name)["experimentId"])
    request: JsonDict = {"experimentId": experiment_id, "runId": run_id}
    if detail:
        request["detail"] = detail
    stopped: JsonDict = client.call("stop_experiment_run", **request)["run"]
    return stopped


def get_experiment_or_none(
    api: ExperimentsApi, experiment_id: str, *, sleep: Callable[[float], None] | None = None
) -> JsonDict | None:
    """The experiment, or None when it does not exist (delete treats that as already done)."""
    try:
        return get_experiment(api, experiment_id, sleep=sleep)
    except ApiError as exc:
        if exc.code == "ResourceNotFoundException":
            return None
        raise


def delete_experiment(
    api: ExperimentsApi, experiment_id: str, *, sleep: Callable[[float], None] | None = None
) -> None:
    """Delete an experiment and its runs. Deleting one that is not there succeeds.

    The service refuses while a run is ``RUNNING`` or ``STOPPING`` (``ConflictException``): the
    error is passed on, with the way out, rather than stopping the runs on the caller's behalf.
    The log records the runs wrote to the caller's log group are kept.
    """
    try:
        _client(api, sleep).call("delete_experiment", experimentId=experiment_id)
    except ApiError as exc:
        if exc.code == "ConflictException":
            raise ApiError(
                exc.code,
                f"{exc.message.rstrip('. ')}. Find them with `experiments list {experiment_id}` "
                f"and stop each with `experiments stop {experiment_id} <runId>`",
                exc.reason,
            ) from exc
        raise


def get_run_or_none(
    api: ExperimentsApi,
    experiment_id: str,
    run_id: str,
    *,
    sleep: Callable[[float], None] | None = None,
) -> JsonDict | None:
    """The run, or None when the experiment exists and the run does not (a deleted run).

    A missing experiment is still an error: the run is only known to be absent once the
    experiment is known to be there.
    """
    try:
        return get_run(api, experiment_id, run_id, sleep=sleep)
    except ApiError as exc:
        if exc.code != "ResourceNotFoundException":
            raise
    get_experiment(api, experiment_id, sleep=sleep)
    return None


def _is_conflict(exc: ApiError, code: str) -> bool:
    """A ``ConflictException`` for ``code``: the service puts the code first in the message.

    ``conflictType`` may be absent, and ``ApiError.reason`` can't be trusted here: the client
    also fills it from a code found anywhere in the message, so a message that merely mentions
    the code would match.
    """
    return exc.code == "ConflictException" and exc.message.startswith(code)


def _with_hint(exc: ApiError, hint: str) -> ApiError:
    return ApiError(exc.code, f"{exc.message.rstrip('. ')}. {hint}", exc.reason)


def delete_run(
    api: ExperimentsApi,
    experiment_id: str,
    run_id: str,
    *,
    sleep: Callable[[float], None] | None = None,
) -> None:
    """Delete an ended run, with its stored results and cases. A run that is not there succeeds.

    The service refuses a run that is ``RUNNING`` or ``STOPPING`` (``RUN_ACTIVE``): the error is
    passed on, with the way out. A very large run may need more than one call
    (``DELETE_IN_PROGRESS``); repeating the call continues it.
    """
    try:
        _client(api, sleep).call("delete_experiment_run", experimentId=experiment_id, runId=run_id)
    except ApiError as exc:
        if _is_conflict(exc, "RUN_ACTIVE"):
            raise _with_hint(
                exc, f"Stop it with `experiments stop {experiment_id} {run_id}`"
            ) from exc
        if _is_conflict(exc, "DELETE_IN_PROGRESS"):
            raise _with_hint(
                exc, "The run is partly deleted; repeat the command to continue"
            ) from exc
        raise


def _updated_config(
    client: Any,
    experiment_id: str,
    *,
    execution_role_arn: str | None,
    results_log_group: str | None,
    trace_log_groups: list[str] | None,
    collect_trace_stats: bool | None,
) -> JsonDict:
    """The full DATASET configuration an update sends: the service replaces it, not merges it.

    From the flags when the role and results log group are given; else the experiment's own, so
    ``--collect-trace-stats`` alone changes only that. ``collectTraceStats`` is the one asked for,
    else the experiment's, and is sent only when on (the service reads it absent as off).
    """
    current: JsonDict = {}
    if not (execution_role_arn and results_log_group) or collect_trace_stats is None:
        current = dataset_config(
            client.call("get_experiment", experimentId=experiment_id)["experiment"]
        )
    if execution_role_arn and results_log_group:
        config: JsonDict = {
            "executionRoleArn": execution_role_arn,
            "resultsLogGroup": results_log_group,
        }
        if trace_log_groups:
            config["traceLogGroups"] = list(trace_log_groups)
    else:
        missing = [k for k in ("executionRoleArn", "resultsLogGroup") if not current.get(k)]
        if missing:
            raise UsageError(
                f"experiment {experiment_id} has no {' or '.join(missing)} to keep; give "
                "--execution-role-arn and --results-log-group too"
            )
        config = {
            k: copy.deepcopy(current[k])
            for k in ("executionRoleArn", "resultsLogGroup", "traceLogGroups")
            if current.get(k)
        }
    on = (
        collect_trace_stats
        if collect_trace_stats is not None
        else bool(current.get("collectTraceStats"))
    )
    if on:
        config["collectTraceStats"] = True
    return config


def update_experiment(
    api: ExperimentsApi,
    experiment: str,
    *,
    service_name: str | None = None,
    name: str | None = None,
    description: str | None = None,
    execution_role_arn: str | None = None,
    results_log_group: str | None = None,
    trace_log_groups: list[str] | None = None,
    collect_trace_stats: bool | None = None,
    sleep: Callable[[float], None] | None = None,
) -> JsonDict:
    """Change an experiment's name, description or configuration; returns the updated experiment.

    ``experiment`` is an experiment id or a name. Fields left out are unchanged, and an empty
    ``description`` clears it. The configuration is replaced in full, not merged: give the
    execution role and the results log group together, and any ``trace_log_groups`` you want to
    keep (leaving them out clears them). The service refuses a configuration change while a run
    is ``RUNNING`` or ``STOPPING``.

    ``collect_trace_stats`` turns trace stats on (True) or off (False). Alone, it keeps the rest of
    the configuration as it is. With the other configuration flags, it applies to the new one; left
    out (None), the experiment keeps the setting it has, so changing the role or the log groups
    never turns trace stats off by accident. Turning them on needs the two Trace stats statements on
    the execution role (docs/permissions.md); the service checks it.
    """
    has_config = any((execution_role_arn, results_log_group, trace_log_groups))
    if name is None and description is None and not has_config and collect_trace_stats is None:
        raise UsageError(
            "nothing to update: pass --name, --description, --collect-trace-stats or "
            "--no-collect-trace-stats, or the configuration (--execution-role-arn and "
            "--results-log-group)"
        )
    if has_config:
        missing = [
            flag
            for flag, value in (
                ("--execution-role-arn", execution_role_arn),
                ("--results-log-group", results_log_group),
            )
            if not value
        ]
        if missing:
            raise UsageError(
                f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} required "
                "with the other configuration flags: an update replaces the whole configuration, "
                "and leaving out --trace-log-group clears the trace log groups"
            )
    client = _client(api, sleep)
    experiment_id = str(resolve_experiment(client, experiment, service_name)["experimentId"])
    request: JsonDict = {"experimentId": experiment_id}
    if name is not None:
        request["name"] = name
    if description is not None:
        request["description"] = description
    if has_config or collect_trace_stats is not None:
        request["experimentConfig"] = {
            "dataset": _updated_config(
                client,
                experiment_id,
                execution_role_arn=execution_role_arn,
                results_log_group=results_log_group,
                trace_log_groups=trace_log_groups,
                collect_trace_stats=collect_trace_stats,
            )
        }
    try:
        updated: JsonDict = client.call("update_experiment", **request)["experiment"]
    except ApiError as exc:
        if _is_conflict(exc, "EXPERIMENT_HAS_ACTIVE_RUNS"):
            raise _with_hint(
                exc,
                f"Find the runs with `experiments list {experiment_id}` and stop each with "
                f"`experiments stop {experiment_id} <runId>`",
            ) from exc
        if "TRACE_STATS_ACCESS_DENIED" in (exc.message or ""):
            raise _with_hint(
                exc,
                "The statements are in docs/permissions.md (Trace stats); "
                "--no-collect-trace-stats turns trace stats off",
            ) from exc
        raise
    return updated
