# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reported-run loop: run the cases, report them, complete the run.

Orchestration only. No scoring or verdict logic lives here: the SDK reports per-case facts
and raw scores, and reads the verdict the service returns from ``CompleteExperimentRun``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import re
import secrets
import sys
import threading
import time
import unicodedata
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from omni_experiments import control_match
from omni_experiments._version import __version__
from omni_experiments.agentcore import (
    AgentCoreDatasetSource,
    AgentCoreRuntimeInvoker,
    arn_region,
    check_turn_timeout,
)
from omni_experiments.datasets import (
    DatasetInfo,
    LoadedDataset,
    is_local_dataset,
    load_local_dataset,
    validate_case_ids,
)
from omni_experiments.errors import EXIT_DID_NOT_FINISH, EXIT_FAILED, EXIT_OK, ApiError, UsageError
from omni_experiments.http_invoker import HttpInvoker, load_http_agent_spec, sanitize_endpoint
from omni_experiments.rules import LOWER_IS_BETTER, LoadedRule, load_rule
from omni_experiments.targets import (
    Target,
    check_experiment_target,
    predates_targets_note,
    reported_target,
)
from omni_experiments.types import (
    COMPLETED,
    NOT_RUN,
    TARGET_ERROR,
    AgentOutput,
    Case,
    CaseResult,
    EvaluatorResult,
    FailedCase,
    JsonDict,
    RunResult,
    TurnRecord,
)
from omni_experiments.wire import (
    DEFAULT_RESULTS_LOG_GROUP,
    REQUEST_BUDGET,
    case_result_to_wire,
    dataset_config,
    dataset_experiment_config,
    wire_size,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from omni_experiments.api import ExperimentsApi
    from omni_experiments.providers import AgentInvoker, CaseEngine, DatasetSource, Evaluator

_RUN_ID = re.compile(r"^[a-zA-Z0-9_.-]+$")
_RUN_ID_MAX = 128
_RUN_DESCRIPTION_MAX = 1024  # Description: StartExperimentRun, ReportedRunInfo
_FAILED_STATUSES = frozenset({"FAILED", "NOT_SCORED", "TARGET_ERROR", "TIMED_OUT"})
# Run statuses after which nothing more can be reported (the run is no longer RUNNING).
_ENDED_STATUSES = frozenset({"COMPLETED", "DID_NOT_FINISH"})


def mint_trace_id() -> str:
    """A fresh W3C trace id (32 lowercase hex)."""
    return secrets.token_hex(16)


def session_id_for(run_id: str, case_id: str) -> str:
    """A fixed-length session id, the same for the same run and case.

    A hash, not the raw concatenation: AgentCore enforces a minimum session id length that
    short ids like ``build-7`` + ``refund-04`` fall below.
    """
    return hashlib.sha256(f"{run_id}\0{case_id}".encode()).hexdigest()


def default_run_id(env: Mapping[str, str] | None = None) -> str:
    """A CI build id when one is detected (with the retry attempt), else a generated id."""
    env = os.environ if env is None else env
    candidates = (
        ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"),
        ("CODEBUILD_BUILD_ID", None),
        ("BUILD_ID", None),
        ("CI_PIPELINE_ID", "CI_JOB_ID"),
    )
    for main, attempt in candidates:
        if env.get(main):
            parts = [env[main]] + ([env[attempt]] if attempt and env.get(attempt) else [])
            cleaned = re.sub(r"[^a-zA-Z0-9_.-]", "-", "-".join(parts))[: _RUN_ID_MAX - 3]
            # "run-" is reserved for service-generated ids, so prefix the CI id.
            return f"ci-{cleaned}"
    return f"sdk-{secrets.token_hex(8)}"


def validate_run_id(run_id: str) -> None:
    if not run_id or len(run_id) > _RUN_ID_MAX or not _RUN_ID.match(run_id):
        raise UsageError(
            f"run id {run_id!r} must be 1-{_RUN_ID_MAX} characters from letters, digits and _ . -"
        )
    if run_id.startswith("run-"):
        raise UsageError("run id may not start with 'run-' (reserved for service-generated ids)")


def check_run_description(description: str | None) -> None:
    """A run's description: at most 1024 characters, and no control characters (one line).

    The API's limits, checked before anything runs: a reported run sends its description on the
    first PutExperimentRunResults, after its first cases have run.
    """
    if description is None:
        return
    if len(description) > _RUN_DESCRIPTION_MAX:
        raise UsageError(
            f"the run's description is {len(description)} characters; the API allows "
            f"{_RUN_DESCRIPTION_MAX}"
        )
    bad = next((c for c in description if unicodedata.category(c).startswith("C")), None)
    if bad is not None:
        raise UsageError(
            f"the run's description has a control character ({bad!a}); it must be one line of text"
        )


def _control_source(control: str | None) -> JsonDict | None:
    """The API's ControlSource for a ``control`` argument: ``latest-passed`` or a run id."""
    if control is None:
        return None
    if not control.strip():
        raise UsageError("control must be 'latest-passed' or a run id")
    return {"latestPassed": {}} if control == "latest-passed" else {"runId": control}


@dataclass(frozen=True)
class LiveControl:
    """A second agent run over the same dataset as the run's live control, for comparison.

    Local mode only (:class:`~omni_experiments.local.LocalExperimentsApi`): the service runs a
    live control for hosted runs only (``start_run(control_endpoint=)``), and refuses one on a
    reported run (CONTROL_TARGET_UNSUPPORTED). ``agent_endpoint``, ``agent_invoker`` and
    ``agent_version`` are the control agent's, as the run's own are; ``engine`` runs and scores
    its cases. The run's dataset, evaluators and rule apply to both.
    """

    agent_endpoint: str
    engine: CaseEngine
    agent_invoker: AgentInvoker | None = None
    agent_version: str | None = None


CONTROL_TARGET_UNSUPPORTED = (
    "CONTROL_TARGET_UNSUPPORTED: a run reported to the service can't have a live control. For a "
    "deployed AgentCore Runtime, start a hosted run with one: `experiments start "
    "--control-endpoint <endpoint ARN>` (start_run(control_endpoint=)); for local agents, use "
    "--local; or compare with an earlier run with --control (control=): latest-passed or a run id"
)


# A server error or lost connection: up to this many attempts, sleeping 0.25, 0.5, 1, 2 s between.
_API_ATTEMPTS = 5
_API_BACKOFF_BASE_SECONDS = 0.25
_API_BACKOFF_CAP_SECONDS = 8.0
# A throttle. The service's rate limits are per account and shared by every caller in it (parallel
# CI jobs, say), so throttled callers back off longer and with full jitter: each sleep is drawn
# from [0, min(cap, base * 2**n)], so callers throttled together do not retry together. With 8
# attempts the 7 sleeps are at most 0.5+1+2+4+8+10+10 = 35.5 s, about 18 s on average.
_THROTTLE_ATTEMPTS = 8
_THROTTLE_BACKOFF_BASE_SECONDS = 0.5
_THROTTLE_BACKOFF_CAP_SECONDS = 10.0


class _Api:
    """Calls the API, retrying retryable errors with the same arguments (so the same clientToken).

    A throttle and a server error each count against their own attempts, and back off from
    their own count: throttles with full jitter, server errors without.
    """

    def __init__(
        self,
        api: ExperimentsApi,
        sleep: Callable[[float], None],
        attempts: int = _API_ATTEMPTS,
        should_stop: Callable[[], bool] | None = None,
        *,
        throttle_attempts: int = _THROTTLE_ATTEMPTS,
        jitter: Callable[[float, float], float] = random.uniform,
    ) -> None:
        self._api = api
        # Local mode (omni_experiments.local) creates experiments with no execution role.
        self.requires_execution_role: bool = getattr(api, "requires_execution_role", True)
        # Local mode keeps case fields in cases.jsonl that the service drops.
        self.keeps_case_details: bool = getattr(api, "keeps_case_details", False)
        self._sleep = sleep
        self._attempts = attempts
        self._throttle_attempts = throttle_attempts
        # Draws a sleep from [low, high]; injectable so tests can pin it.
        self._jitter = jitter
        # Asked after a failed attempt: when it is true the error is raised instead of retried,
        # so a caller that was told to stop (Ctrl-C on a wait) does not keep calling the API.
        self._should_stop = should_stop

    def call(self, operation: str, **kwargs: Any) -> JsonDict:
        method: Callable[..., JsonDict] = getattr(self._api, operation)
        failures = 0  # server errors and lost connections so far
        throttles = 0
        while True:
            try:
                return method(**kwargs)
            except ApiError as exc:
                if not exc.retryable:
                    raise
                if exc.throttled:
                    throttles += 1
                    if throttles >= self._throttle_attempts:
                        raise
                    ceiling = min(
                        _THROTTLE_BACKOFF_CAP_SECONDS,
                        _THROTTLE_BACKOFF_BASE_SECONDS * 2 ** (throttles - 1),
                    )
                    delay = self._jitter(0.0, ceiling)
                else:
                    failures += 1
                    if failures >= self._attempts:
                        raise
                    delay = min(
                        _API_BACKOFF_BASE_SECONDS * 2 ** (failures - 1), _API_BACKOFF_CAP_SECONDS
                    )
                if self._should_stop is not None and self._should_stop():
                    raise
                self._sleep(delay)


# --------------------------------------------------------------------------- inputs


def _resolve_invoker(
    endpoint: str, invoker: AgentInvoker | None, turn_timeout_seconds: float | None = None
) -> tuple[AgentInvoker, str]:
    """Return the invoker and the endpoint string to record on the run (userinfo/query removed).

    An AgentCore Runtime ARN gets the built-in :class:`~omni_experiments.agentcore.AgentCoreRuntimeInvoker`
    with its defaults; pass ``agent_invoker=`` to set a qualifier, request template or region.

    ``turn_timeout_seconds`` is how long one turn may take. It sets the Runtime client's read
    timeout, or overrides an HTTP-agent spec's ``timeoutSeconds``. An invoker the caller built
    keeps its own, so combining the two is refused rather than ignored.
    """
    if turn_timeout_seconds is not None:
        check_turn_timeout(turn_timeout_seconds)
        if invoker is not None:
            raise UsageError(
                "turn_timeout_seconds applies to the invoker the SDK builds; "
                "set the timeout on the agent_invoker you passed instead"
            )
    if invoker is not None:
        recorded = (
            sanitize_endpoint(endpoint)
            if endpoint.startswith(("http://", "https://"))
            else endpoint
        )
        return invoker, recorded
    if endpoint.startswith("arn:"):
        return AgentCoreRuntimeInvoker(
            endpoint, turn_timeout_seconds=turn_timeout_seconds
        ), endpoint
    spec = load_http_agent_spec(endpoint)
    if turn_timeout_seconds is not None:
        spec = replace(spec, timeout_seconds=turn_timeout_seconds)
    return HttpInvoker(spec), sanitize_endpoint(spec.url)


def _agentcore_region(engine: CaseEngine | None, agent_endpoint: str) -> str | None:
    """The one region every AgentCore call uses: the dataset, the invocation, spans and Evaluate.

    An AgentCore Runtime agent exists only in its ARN's region, and its spans land there, so with
    a Runtime ARN that is the region, and an engine set to another one is a usage error (it would
    invoke in one region and look for spans in another). Otherwise it is the engine's region.
    """
    engine_region: Any = getattr(engine, "region", None)
    engine_region = engine_region if isinstance(engine_region, str) and engine_region else None
    runtime_region = arn_region(agent_endpoint) if agent_endpoint.startswith("arn:") else None
    if runtime_region and engine_region and engine_region != runtime_region:
        raise UsageError(
            f"the AgentCore engine's region {engine_region!r} differs from the agent's "
            f"{runtime_region!r}; a Runtime agent is invoked, and its spans are, in its ARN's region"
        )
    return runtime_region or engine_region


def _resolve_dataset(
    reference: str, source: DatasetSource | None, dataset_id: str | None, region: str | None = None
) -> LoadedDataset:
    if source is None and reference.startswith("agentcore:"):
        # The dataset lives in the agent's region unless the caller passes a source of their own;
        # otherwise AgentCore's client falls back to the session's region or us-west-2.
        source = AgentCoreDatasetSource.from_reference(reference, region=region)
    if source is not None:
        cases = list(source.load())
        if not cases:
            raise UsageError("the dataset source returned no cases")
        validate_case_ids([c.case_id for c in cases])
        # A source that knows its own identity (an AgentCore dataset) names itself.
        describe: Callable[[int], DatasetInfo] | None = getattr(source, "describe", None)
        if describe is not None:
            return LoadedDataset(cases, describe(len(cases)))
        name, _, version = reference.partition(":")
        info = DatasetInfo("OTHER", dataset_id or name, None, version or None, len(cases), None)
        return LoadedDataset(cases, info)
    if is_local_dataset(reference) or os.path.isfile(reference):
        return load_local_dataset(reference, dataset_id)
    raise UsageError(
        f"dataset {reference!r} is not a local .jsonl/.csv file or an AgentCore dataset "
        "(agentcore:<datasetId>[@<version>]); pass dataset_source= for anything else"
    )


def derive_experiment_key(
    service_name: str, environment: str, agent_endpoint: str, dataset: DatasetInfo
) -> str:
    """The stable key used when ``--experiment`` is omitted.

    The agent and the dataset are both part of the key, so a run without ``--experiment`` of the
    same agent on a different dataset goes into a different experiment. The API does not tie an
    experiment to one dataset: to put runs of different datasets in one experiment
    (a smoke set and a full set, say), name it with ``--experiment``.
    """
    source, dataset_id, dataset_name = dataset.identity
    digest = hashlib.sha256(
        "\0".join(
            (
                service_name,
                environment,
                agent_endpoint,
                source,
                dataset_id or "",
                dataset_name or "",
            )
        ).encode()
    ).hexdigest()[:12]
    return f"{service_name}-{environment}-{digest}"


# ------------------------------------------------------------------------ control


def _no_control_message(control: str, key: str, why: str) -> str:
    if control == "latest-passed":
        return (
            f"CONTROL_RUN_NOT_FOUND: --control latest-passed needs an earlier run of experiment "
            f"{key!r} that passed on this dataset and version, with the same evaluators, and "
            f"{why}. Run it once without --control (and without a rule that compares with a "
            "control) to make one, or pass a run id"
        )
    return f"CONTROL_RUN_INVALID: --control {control} names a run of experiment {key!r}, and {why}"


def check_control(
    api: _Api, experiment: JsonDict, control: str, dataset: JsonDict, evaluators: list[JsonDict]
) -> str:
    """The control run ``control`` names, checked before any case runs (exit 3 if it can't be).

    The service resolves the control only when the first batch of results creates the run, after
    the agent has answered those cases (every case, for a dataset of up to ``batch_size``), and
    then refuses the run. This applies the same rules first: a run id must be a COMPLETED run of
    the experiment that isn't itself a control run; ``latest-passed`` is the newest such run with
    verdict PASSED; and either must match the run (:mod:`omni_experiments.control_match`): its
    ``dataset`` at the same version, the same ``evaluators``, each on the same rating scale. The
    service still resolves the control itself: should a newer run pass in between, it compares
    with that.
    """
    key = experiment.get("name") or experiment["experimentId"]
    experiment_id = experiment["experimentId"]
    want = control_match.run_dataset({"dataset": dataset})

    def get(run_id: str) -> JsonDict:
        found: JsonDict = api.call("get_experiment_run", experimentId=experiment_id, runId=run_id)[
            "run"
        ]
        return found

    if control == "latest-passed":
        candidates: list[JsonDict] = []
        token: str | None = None
        while True:
            request: JsonDict = {"experimentId": experiment_id}
            if token:
                request["nextToken"] = token
            page = api.call("list_experiment_runs", **request)
            candidates.extend(
                r
                for r in page.get("items", [])
                if r.get("status") == "COMPLETED"
                and r.get("verdict") == "PASSED"
                and r.get("role") != "CONTROL"
                and control_match.same_dataset(control_match.run_dataset(r), want)
                and control_match.run_dataset(r).get("version") == want.get("version")
            )
            token = page.get("nextToken")
            if not token:
                break
        # A run summary has no evaluators: read the newest ones until one matches.
        for summary in sorted(candidates, key=lambda r: r["createdAt"], reverse=True):
            if control_match.mismatch(get(str(summary["runId"])), dataset, evaluators) is None:
                return str(summary["runId"])
        raise UsageError(
            _no_control_message(
                control,
                key,
                f"none of its runs on {control_match.dataset_label(want)} version "
                f"{want.get('version') or 'none'} with these evaluators has passed",
            )
        )
    try:
        run = get(control)
    except ApiError as exc:
        if exc.code != "ResourceNotFoundException":
            raise
        raise UsageError(_no_control_message(control, key, "it has no such run")) from exc
    field = f"--control {control}"
    if run.get("status") != "COMPLETED" or run.get("role") == "CONTROL":
        what = "a control run itself" if run.get("role") == "CONTROL" else run.get("status")
        raise UsageError(
            f"CONTROL_RUN_INVALID: {field} is a run of experiment {key!r}, and it is "
            f"{what}; a control must be a COMPLETED run that isn't a control run"
        )
    why = control_match.mismatch(run, dataset, evaluators)
    if why is not None:
        raise UsageError(f"CONTROL_RUN_INVALID: {field}, {why}")
    return control


# ------------------------------------------------------------------------ experiment


def _find_experiment(api: _Api, key: str, service_name: str) -> JsonDict | None:
    """Find the experiment named ``key`` for this service.

    The key is the experiment's name. It is not a tag, because the service can reject tags, and
    the API has no name filter: list the service's experiments and match.
    """
    found: list[JsonDict] = []
    token: str | None = None
    while True:
        request: JsonDict = {"targetServiceName": service_name, "maxResults": 100}
        if token:
            request["nextToken"] = token
        page = api.call("list_experiments", **request)
        found.extend(e for e in page.get("items", []) if e.get("name") == key)
        token = page.get("nextToken")
        if not token:
            break
    if not found:
        return None
    # Names are not unique, so several first runs can each create one. Pick the oldest.
    oldest = min(found, key=lambda e: e["createdAt"])
    return api.call("get_experiment", experimentId=oldest["experimentId"])["experiment"]


# \S, not .: an IAM ARN has no whitespace, and ``$`` would let a trailing newline through.
_EXECUTION_ROLE_ARN = re.compile(r"arn:aws[a-z-]*:iam::[0-9]{12}:role/\S+")
_EXECUTION_ROLE_ARN_MAX = 2048


def check_execution_role_arn(arn: str | None) -> None:
    """Refuse a value that is not an IAM role ARN, before the service is asked (exit 3).

    The service model gives the same shape: at most 2048 characters of ``arn:aws*:iam::<account>:role/...``
    (its 20-character minimum is below the shortest ARN of that shape). Whether the role exists,
    trusts the service or is in the caller's account is the service's to check.
    """
    if arn is None:
        return
    if not (len(arn) <= _EXECUTION_ROLE_ARN_MAX and _EXECUTION_ROLE_ARN.fullmatch(arn)):
        raise UsageError(
            f"{arn!r} is not an IAM role ARN (arn:aws:iam::<12-digit account>:role/<name>)"
        )


# A run's evaluators: the service takes 1 to 20 (EVALUATOR_COUNT), and AgentCore's batch
# evaluation at most 10 for a hosted run (HOSTED_EVALUATOR_COUNT).
MAX_RUN_EVALUATORS = 20
MAX_HOSTED_RUN_EVALUATORS = 10


def run_evaluators(
    rule: LoadedRule | None, extra: list[str] | None, *, hosted: bool = False
) -> list[JsonDict]:
    """The evaluators a run declares: the rule's, then ``extra``, each once, in that order.

    Each the rule names carries the ratingScale its threshold or average needs, so the rule only
    names the run's evaluators and averages only a NUMERIC one, and the scoreDirection
    LOWER_IS_BETTER when the rule makes it so (a maxScore, a max average, or a direction it
    names); a higher-is-better evaluator is declared without one, the API's default. Checked here,
    before the service is asked or an experiment created: a run has 1 to 20, a hosted run at most
    10.
    """
    wanted = list(dict.fromkeys((rule.evaluator_ids if rule else []) + (extra or [])))
    if not wanted:
        raise UsageError("a run needs evaluators: pass a rule or evaluators")
    limit = MAX_HOSTED_RUN_EVALUATORS if hosted else MAX_RUN_EVALUATORS
    if len(wanted) > limit:
        what = "a hosted run declares at most" if hosted else "a run has 1 to"
        why = " (AgentCore's limit for a batch evaluation)" if hosted else ""
        raise UsageError(
            f"{what} {limit} evaluators{why}, and the rule and evaluators name {len(wanted)}: "
            + ", ".join(wanted)
        )
    scales: dict[str, str] = rule.rating_scales if rule else {}
    lower = rule.lower_is_better if rule else frozenset()
    declared: list[JsonDict] = []
    for evaluator_id in wanted:
        evaluator: JsonDict = {"evaluatorId": evaluator_id}
        if evaluator_id in scales:
            evaluator["ratingScale"] = scales[evaluator_id]
        if evaluator_id in lower:
            evaluator["scoreDirection"] = LOWER_IS_BETTER
        declared.append(evaluator)
    return declared


def _use_or_create_experiment(
    api: _Api,
    existing: JsonDict | None,
    *,
    key: str,
    service_name: str,
    environment: str,
    target: Target,
    results_log_group: str | None,
    trace_log_groups: list[str] | None,
    tags: Mapping[str, str] | None,
    execution_role_arn: str | None = None,
    hosted: bool = False,
    collect_trace_stats: bool = False,
) -> JsonDict:
    """Use ``existing`` (what ``_find_experiment`` found, or None) after checking it matches, else create it.

    It takes what was found rather than looking itself, so ``run`` and ``start``, which need to
    know whether the experiment was there, list the service's experiments once.
    Evaluators and the dataset are not part of it: each run declares its own
    (:func:`run_evaluators`, the run's ``dataset``).
    """
    if existing is not None:
        stored_target = existing["target"]
        if (stored_target["serviceName"], stored_target["environment"]) != (
            service_name,
            environment,
        ):
            raise UsageError(
                f"experiment {key!r} is for {stored_target['serviceName']}/"
                f"{stored_target['environment']}, not {service_name}/{environment}; the target's "
                "service and environment are fixed at create"
            )
        check_experiment_target(existing, target, key, hosted=hosted)
        config = dataset_config(existing)
        stored_role = config.get("executionRoleArn")
        if execution_role_arn is not None and stored_role != execution_role_arn:
            was = f"runs as {stored_role}" if stored_role else "has no execution role"
            raise UsageError(
                f"experiment {key!r} {was}, not {execution_role_arn}; a run can't change the "
                "execution role. Change it with `experiments update --execution-role-arn` (which "
                "needs iam:PassRole on the new role), or use another --experiment name"
            )
        stored_group = config.get("resultsLogGroup")
        if results_log_group is not None and stored_group not in (None, results_log_group):
            raise UsageError(
                f"experiment {key!r} writes its results to {stored_group}, not "
                f"{results_log_group}; the results log group is set when the experiment is "
                "created, or changed with `experiments update`, and a run can't pick another. "
                "Leave --results-log-group out (results_log_group= from Python) to use the "
                "experiment's, or use another --experiment name"
            )
        if collect_trace_stats and not config.get("collectTraceStats"):
            # Asked for, but the experiment doesn't collect them: a run can't turn that on, and
            # running without it would leave the caller waiting for trace stats that never come.
            raise UsageError(
                f"experiment {key!r} doesn't collect trace stats; a run can't turn that on. Turn it on "
                f"with `experiments update {existing['experimentId']} --collect-trace-stats` (its "
                "execution role needs the two Trace stats statements in docs/permissions.md), or "
                "leave --collect-trace-stats out (collect_trace_stats= from Python)"
            )
        return existing

    results_log_group = results_log_group or DEFAULT_RESULTS_LOG_GROUP
    if not execution_role_arn and api.requires_execution_role:
        raise UsageError(
            f"experiment {key!r} does not exist, and creating it needs an execution role: pass "
            "--execution-role-arn (execution_role_arn= from Python), an IAM role in your account "
            "that the service assumes for the experiment's runs"
        )
    request: JsonDict = {
        "name": key,
        "target": {
            "serviceName": service_name,
            "environment": environment,
            "definition": target.definition,
        },
        **dataset_experiment_config(
            execution_role_arn=execution_role_arn,
            results_log_group=results_log_group,
            trace_log_groups=trace_log_groups,
            collect_trace_stats=collect_trace_stats,
        ),
    }
    if tags:
        request["tags"] = dict(tags)
    # The token covers the whole request, not just the key. A retry of the same request replays
    # (idempotent), while two first runs that share a key but differ in tags/name/log groups get
    # different tokens, so both creates succeed and _find_experiment picks the oldest.
    # Reusing one token across different bodies would be rejected as CLIENT_TOKEN_REUSED.
    canonical = json.dumps(request, sort_keys=True, separators=(",", ":"))
    request["clientToken"] = "key-" + hashlib.sha256(canonical.encode()).hexdigest()[:40]
    try:
        created: JsonDict = api.call("create_experiment", **request)["experiment"]
    except ApiError as exc:
        if collect_trace_stats and "TRACE_STATS_ACCESS_DENIED" in (exc.message or ""):
            # The role can't read the telemetry: say where the statements are, and how to go on
            # without trace stats.
            raise ApiError(
                exc.code,
                f"{(exc.message or '').rstrip('. ')}. The statements are in docs/permissions.md "
                "(Trace stats); or leave --collect-trace-stats out (collect_trace_stats= from "
                "Python) to create the experiment without trace stats",
                exc.reason,
            ) from exc
        raise
    return created


# ------------------------------------------------------------------------- one case


def _print_note(message: str) -> None:
    print(f"note: {message}", file=sys.stderr, flush=True)  # noqa: T201 - a one-line notice


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _error_entries(evaluator_ids: list[str], code: str, message: str) -> list[EvaluatorResult]:
    return [EvaluatorResult(e, error_code=code, error_message=message) for e in evaluator_ids]


def execute_case(
    case: Case,
    *,
    run_id: str,
    invoker: AgentInvoker,
    evaluator: Evaluator,
    evaluator_ids: list[str],
) -> CaseResult:
    """Invoke every turn of a case in one session, then score it. Never raises."""
    session_id = session_id_for(run_id, case.case_id)
    result = CaseResult(
        case=case, execution_status=COMPLETED, session_id=session_id, started_at=_now()
    )
    outputs: list[AgentOutput] = []

    for turn in case.turns:
        trace_id = mint_trace_id()
        try:
            output = invoker.invoke(turn.input, session_id, trace_id)
        except Exception as exc:  # noqa: BLE001 - a custom invoker's failure must not take the run down
            # Any other agent error is not retried: a partly-run turn could repeat side effects.
            output = AgentOutput(
                "",
                trace_id,
                TARGET_ERROR,
                error=f"{type(exc).__name__}: {exc}",
                status_reason="TARGET_RESPONSE_INVALID",
            )
        outputs.append(output)
        # An unreachable agent has no trace to link to (API: the TARGET_INVOKE_ERROR exception).
        no_trace = output.status == TARGET_ERROR and output.status_reason == "TARGET_INVOKE_ERROR"
        result.turns.append(
            TurnRecord(
                trace_id=None if no_trace else output.trace_id,
                latency_ms=output.latency_ms,
                input=turn.input,
                expected_response=turn.expected_response,
                output=output.output_text if output.status == COMPLETED else None,
            )
        )
        if output.status != COMPLETED:
            result.execution_status = output.status
            result.status_reason = output.status_reason or "TARGET_RESPONSE_INVALID"
            result.status_detail = output.error
            break

    if result.execution_status == COMPLETED:
        try:
            scored = list(evaluator.score(case, outputs))
        except Exception as exc:  # noqa: BLE001 - a custom evaluator's failure is a scoring error, not a crash
            scored = _error_entries(evaluator_ids, "SCORING_ERROR", f"{type(exc).__name__}: {exc}")
        # Send an entry for every declared evaluator; one left out is appended by the service
        # as EVALUATOR_ERROR, so say why instead.
        have = {s.evaluator_id for s in scored}
        scored.extend(
            _error_entries(
                [e for e in evaluator_ids if e not in have], "EVALUATOR_ERROR", "no result"
            )
        )
        result.evaluators = [s for s in scored if s.evaluator_id in evaluator_ids]
    result.completed_at = _now()
    return result


def not_run_result(case: Case) -> CaseResult:
    return CaseResult(case=case, execution_status=NOT_RUN, status_reason="RUN_STOPPED")


# --------------------------------------------------------------------------- the run


def exit_code_for_run(run: JsonDict) -> int:
    """Keys on the run's status first, then the verdict. A COMPLETED run's verdict can still be
    DID_NOT_FINISH (CONTROL_DID_NOT_FINISH: its control didn't finish), which is not a pass."""
    status = run["status"]
    if status != "COMPLETED":
        return EXIT_DID_NOT_FINISH
    verdict = run.get("verdict")
    if verdict == "FAILED":
        return EXIT_FAILED
    return EXIT_DID_NOT_FINISH if verdict == "DID_NOT_FINISH" else EXIT_OK


def _to_result(run: JsonDict, experiment: JsonDict, failed: list[FailedCase]) -> RunResult:
    return RunResult(
        experiment_id=run["experimentId"],
        experiment_arn=experiment.get("experimentArn"),
        run_id=run["runId"],
        status=run["status"],
        exit_code=exit_code_for_run(run),
        verdict=run.get("verdict"),
        verdict_reason_code=run.get("verdictReasonCode"),
        verdict_reason=run.get("verdictReason"),
        status_reason=run.get("statusReason"),
        status_detail=run.get("statusDetail"),
        summary=run.get("summary", {}),
        checks=run.get("checks", []),
        failed_cases=failed,
        target=run.get("target"),
        control_run_id=run.get("controlRunId"),
        role=run.get("role"),
    )


class _Reporter:
    """Sends scored cases in batches. The first batch creates the run (it carries the ``run`` block).

    A batch holds at most ``batch_size`` cases and is kept under ``REQUEST_BUDGET`` bytes (see
    :func:`~omni_experiments.wire.wire_size`), so a few large cases cannot make a request the
    service refuses. A case that is over the budget by itself is sent alone, as it always was.
    """

    def __init__(
        self, api: _Api, experiment_id: str, run_id: str, run_block: JsonDict, batch_size: int
    ) -> None:
        self._api = api
        self._experiment_id = experiment_id
        self.run_id = run_id
        self._run_block: JsonDict | None = run_block
        self._batch_size = batch_size
        self._budget = REQUEST_BUDGET
        # Each pending case beside its estimated size in the request.
        self._pending: list[tuple[JsonDict, int]] = []
        self.created = False
        # The first put failed in a way that may have created the run before it errored.
        self.maybe_created = False
        self.failed: list[FailedCase] = []
        self.reported = 0

    def add(self, result: CaseResult) -> None:
        item = case_result_to_wire(result, local=self._api.keeps_case_details)
        self._pending.append((item, wire_size(item)))
        self._send(final=False)

    @property
    def has_results(self) -> bool:
        """True once at least one case result has been handed over (sent or waiting to be sent)."""
        return self.reported > 0 or bool(self._pending)

    def flush(self) -> None:
        self._send(final=True)

    def create(self) -> None:
        """Create the run now, with no cases, so it exists before anything else runs (a live
        control's pair: the target, then its control, are created before either's cases)."""
        try:
            self._api.call("put_experiment_run_results", **self._request([]))
        except ApiError as exc:
            if exc.outcome_unknown:
                self.maybe_created = True
            raise
        self._run_block = None
        self.created = True

    def _request(self, results: list[JsonDict]) -> JsonDict:
        request: JsonDict = {
            "experimentId": self._experiment_id,
            "runId": self.run_id,
            # One token per batch, reused on every retry of that batch (idempotent).
            "clientToken": secrets.token_hex(16),
            "results": results,
        }
        if self._run_block is not None:
            request["run"] = self._run_block
        return request

    def _fitting(self) -> int:
        """How many pending cases the next request takes: at least 1, at most ``batch_size``,
        and as many as keep the request under the budget."""
        size = wire_size(self._request([]))  # the ids, the token and, at first, the run block
        count = 0
        for _item, item_size in self._pending[: self._batch_size]:
            if count and size + item_size > self._budget:
                break
            size += item_size
            count += 1
        return count

    def _send(self, *, final: bool) -> None:
        """Send the requests that are ready; with ``final``, also the last, partly filled one."""
        while self._pending:
            count = self._fitting()
            # Ready: the batch is full, or the next case would not fit beside it.
            if not final and count == len(self._pending) and count < self._batch_size:
                return
            batch = [item for item, _size in self._pending[:count]]
            del self._pending[:count]
            request = self._request(batch)
            try:
                response = self._api.call("put_experiment_run_results", **request)
            except ApiError as exc:
                if self._run_block is not None and exc.outcome_unknown:
                    # The create may have been applied before the error, so the run may exist.
                    self.maybe_created = True
                raise
            self._run_block = None
            self.created = True
            self.reported += len(batch)
            for write in response.get("caseWrites", []):
                if write["status"] in _FAILED_STATUSES:
                    self.failed.append(
                        FailedCase(write["caseId"], write["status"], write.get("statusReason"))
                    )


def run_experiment(
    *,
    dataset: str,
    agent_endpoint: str,
    service_name: str,
    environment: str,
    api: ExperimentsApi,
    evaluator: Evaluator | None = None,
    engine: CaseEngine | None = None,
    rule: str | JsonDict | None = None,
    control: str | None = None,
    live_control: LiveControl | None = None,
    experiment: str | None = None,
    run_id: str | None = None,
    evaluators: list[str] | None = None,
    tags: Mapping[str, str] | None = None,
    metadata: Mapping[str, str] | None = None,
    description: str | None = None,
    concurrency: int = 4,
    results_log_group: str | None = None,
    trace_log_groups: list[str] | None = None,
    execution_role_arn: str | None = None,
    collect_trace_stats: bool = False,
    turn_timeout_seconds: float | None = None,
    agent_version: str | None = None,
    dataset_id: str | None = None,
    dataset_source: DatasetSource | None = None,
    agent_invoker: AgentInvoker | None = None,
    batch_size: int = 25,
    grace_seconds: float = 30.0,
    stop_event: threading.Event | None = None,
    env: Mapping[str, str] | None = None,
    on_note: Callable[[str], None] | None = None,
    on_start: Callable[[], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RunResult:
    """Run a dataset against an agent, report it, and return the service's outcome.

    Cases are run and scored by ``engine``: :class:`~omni_experiments.agentcore.AgentCoreEngine`
    scores with AgentCore Evaluate. ``evaluator=`` is shorthand for an :class:`InProcessEngine`
    that scores each case in-process (custom scoring), using ``concurrency`` and
    ``grace_seconds``.

    The run declares the evaluators it is scored with: the rule's, then ``evaluators``, 1 to 20
    in all.

    ``control`` compares the run with an earlier run of the experiment: ``"latest-passed"`` (the
    newest earlier run that passed, looked up when the run is created) or that run's id. A rule
    that gates on the control (``vsControl``, ``regressedCases``, ``fixedCases`` or
    ``unpairedCaseRate``) needs one. The control is checked (:func:`check_control`) before the
    experiment is created or any case runs, since the service checks it only when the first batch
    of results arrives; a control that can't be found or used is a :class:`UsageError`.

    ``live_control`` (local mode only, instead of ``control``) runs a second agent over the same
    dataset as the run's control, with the same evaluators and rule. The run is created first,
    with ``control`` ``{"target": ...}``; then the control agent runs as its own run of the
    experiment (role CONTROL, never judged), and then the run's own agent. The run's verdict is
    against the control's run, as with ``control=<runId>``, and DID_NOT_FINISH
    (CONTROL_DID_NOT_FINISH) when the control didn't finish. The result is the run's own.

    The experiment (``experiment``, or a key derived from the target and dataset) is reused when
    it exists, and must then match the target and, when given, ``execution_role_arn``. Creating it
    needs ``execution_role_arn``: it is created as a DATASET experiment, with the role and the log
    groups in its ``experimentConfig``. The run declares the dataset it tests, so runs of one
    experiment may test different datasets.

    ``collect_trace_stats`` creates the experiment with trace stats on: after each run ends, the
    service collects statistics from the agent's spans for the run's cases (models, tools, calls,
    tokens, latency, failures) onto the run, which ``experiments get`` shows. The execution role then needs
    the two Trace stats statements (docs/permissions.md); the service checks them at create. A reused
    experiment must already have it on (``experiments update --collect-trace-stats``).

    ``on_start`` is called once every check has passed, just before the first case runs.

    ``description`` says what the run is for, in your words (up to 1024 characters, one line). It
    is stored on the run with its definition, and ``experiments get`` shows it; an empty one is not
    sent.

    Raises :class:`UsageError` (exit 3) for bad input before the run exists, and
    :class:`ApiError` for service errors that the SDK cannot recover from.
    """
    if (engine is None) == (evaluator is None):
        raise UsageError("pass exactly one of engine= or evaluator= (in-process scoring)")
    if engine is None:
        assert evaluator is not None  # noqa: S101 - checked just above
        engine = InProcessEngine(evaluator, concurrency=concurrency, grace_seconds=grace_seconds)
    stop = stop_event or threading.Event()
    client = _Api(api, sleep)

    # 1. Validate everything that can be checked locally before touching the service.
    loaded_rule = load_rule(rule) if rule is not None else None
    control_source = _control_source(control)
    name_live_control: Callable[[str], str] | None = None
    if live_control is not None:
        if control_source is not None:
            raise UsageError(
                "pass one of control= (--control) and live_control= (--control-endpoint)"
            )
        # The API that runs live controls names their runs (LocalExperimentsApi).
        name_live_control = getattr(api, "live_control_run_id", None)
        if name_live_control is None:
            raise UsageError(CONTROL_TARGET_UNSUPPORTED)
    if (
        loaded_rule is not None
        and loaded_rule.needs_control
        and control_source is None
        and live_control is None
    ):
        raise UsageError("the rule gates on the control: pass control= (--control)")
    check_execution_role_arn(execution_role_arn)
    data = _resolve_dataset(
        dataset,
        dataset_source,
        dataset_id,
        region=_agentcore_region(engine, agent_endpoint),
    )
    invoker, recorded_endpoint = _resolve_invoker(
        agent_endpoint, agent_invoker, turn_timeout_seconds
    )
    target = reported_target(
        agent_endpoint,
        recorded=recorded_endpoint,
        version=agent_version,
        # A Runtime ARN with no endpoint names the one the invoker calls.
        qualifier=invoker.qualifier if isinstance(invoker, AgentCoreRuntimeInvoker) else None,
    )
    chosen_run_id = run_id if run_id is not None else default_run_id(env)
    validate_run_id(chosen_run_id)
    check_run_description(description)
    # The control agent's engine, invoker, target and run id.
    control_agent: tuple[CaseEngine, AgentInvoker, Target, str] | None = None
    if live_control is not None and name_live_control is not None:
        control_invoker, control_recorded = _resolve_invoker(
            live_control.agent_endpoint, live_control.agent_invoker, turn_timeout_seconds
        )
        control_target = reported_target(
            live_control.agent_endpoint,
            recorded=control_recorded,
            version=live_control.agent_version,
        )
        if control_target.kind != target.kind:
            raise UsageError(
                f"the control agent is a {control_target.kind} target and the agent a "
                f"{target.kind} one; an experiment tests one kind, so give both as "
                "http://localhost URLs, https URLs or spec files of the same kind"
            )
        control_run_id = name_live_control(chosen_run_id)
        try:
            validate_run_id(control_run_id)
        except UsageError:
            raise UsageError(
                f"run id {chosen_run_id!r} is too long for a live control: its control's run is "
                f"{control_run_id!r}, at most {_RUN_ID_MAX} characters"
            ) from None
        control_agent = (live_control.engine, control_invoker, control_target, control_run_id)
    declared = run_evaluators(loaded_rule, evaluators)
    if concurrency < 1 or batch_size < 1:
        raise UsageError("concurrency and batch_size must be at least 1")

    # 2. Create or reuse the experiment container.
    key = experiment or derive_experiment_key(
        service_name, environment, recorded_endpoint, data.info
    )
    existing = _find_experiment(client, key, service_name)
    if control is not None and existing is None:
        # Nothing to compare with: the service would refuse the run once the first cases had run.
        raise UsageError(_no_control_message(control, key, "it doesn't exist yet"))
    exp = _use_or_create_experiment(
        client,
        existing,
        key=key,
        service_name=service_name,
        environment=environment,
        target=target,
        results_log_group=results_log_group,
        trace_log_groups=trace_log_groups,
        tags=tags,
        execution_role_arn=execution_role_arn,
        collect_trace_stats=collect_trace_stats,
    )
    experiment_id: str = exp["experimentId"]
    if control is not None:
        control_run_id = check_control(client, exp, control, data.info.to_run_wire(), declared)
        (on_note or _print_note)(
            f"control: run {control_run_id}"
            + (" (the latest that passed)" if control == "latest-passed" else "")
        )
    # Score every evaluator the run declares: the service marks a case NOT_SCORED otherwise.
    evaluator_ids = [e["evaluatorId"] for e in declared]
    # An experiment from before targets is custom: the run goes in as a custom target.
    sent = check_experiment_target(exp, target, key)
    if sent.kind != target.kind:
        (on_note or _print_note)(predates_targets_note(key))

    # 3. The run block rides on the first PutExperimentRunResults, which creates the run.
    started_at = _now()
    run_block: JsonDict = {
        "producer": {"kind": "SDK", "name": "omni-experiments", "version": __version__},
        "dataset": data.info.to_run_wire(),
        "target": sent.config,
        "evaluators": declared,
        "startedAt": started_at,
    }
    if loaded_rule is not None:
        run_block["rule"] = loaded_rule.rule
    if control_source is not None:
        run_block["control"] = control_source
    if metadata:
        run_block["metadata"] = dict(metadata)
    if description:
        run_block["description"] = description
    control_reporter: _Reporter | None = None
    if control_agent is not None:
        _, _, control_target, control_run_id = control_agent
        control_sent = check_experiment_target(exp, control_target, key)
        # The run is compared with its live control's run, as the service records it.
        run_block["control"] = {"target": control_sent.config}
        control_block = {k: v for k, v in run_block.items() if k != "control"}
        control_block.update(target=control_sent.config, role="CONTROL", targetRunId=chosen_run_id)
        control_reporter = _Reporter(
            client, experiment_id, control_run_id, control_block, batch_size
        )
    reporter = _Reporter(client, experiment_id, chosen_run_id, run_block, batch_size)

    # 4. Invoke, score and report; 5. complete (the verdict comes back inline) or stop.
    if on_start is not None:
        on_start()  # every check has passed: the first case is about to run
    try:
        if control_agent is not None and control_reporter is not None:
            # Both runs exist before either agent is called, so a reader sees the pair.
            reporter.create()
            control_reporter.create()
            control_engine, control_invoker, _, _ = control_agent
            _run_live_control(
                client,
                exp,
                control_reporter,
                control_engine,
                data.cases,
                control_invoker,
                evaluator_ids,
                stop,
            )
        if control_agent is not None and stop.is_set():
            unreported = list(data.cases)  # stopped during the control: the agent isn't called
        else:
            unreported = engine.execute(
                data.cases,
                run_id=chosen_run_id,
                invoker=invoker,
                evaluator_ids=evaluator_ids,
                report=reporter.add,
                stop=stop,
            )
        if unreported:
            return _stop_run(client, exp, chosen_run_id, reporter, unreported)
        reporter.flush()
        run = _complete(client, experiment_id, chosen_run_id)
    except ApiError as exc:
        if exc.reason == "RUN_TERMINAL" and reporter.created:
            # Stopped from outside mid-run: do not retry, report where the run ended.
            return _ended_elsewhere(client, exp, chosen_run_id, reporter)
        if reporter.created or reporter.maybe_created:
            exc.run_note = _stop_after_failure(
                client, experiment_id, chosen_run_id, f"SDK error: {exc.code}"
            )
        raise
    return _to_result(run, exp, reporter.failed)


class _ControlStop(threading.Event):
    """The live control's stop: set whenever the run's is (Ctrl-C), and set by the control's
    engine alone when its run fails or is stopped from outside, so the run's own agent still
    runs. Engines ask ``is_set``; ``wait`` sees only this event."""

    def __init__(self, parent: threading.Event) -> None:
        super().__init__()
        self._parent = parent

    def is_set(self) -> bool:  # pyrefly: ignore[missing-override-decorator]
        return super().is_set() or self._parent.is_set()


def _run_live_control(
    client: _Api,
    exp: JsonDict,
    reporter: _Reporter,
    engine: CaseEngine,
    cases: list[Case],
    invoker: AgentInvoker,
    evaluator_ids: list[str],
    stop: threading.Event,
) -> None:
    """Run the control agent's cases into its run (already created) and end it: COMPLETED, or
    DID_NOT_FINISH when stopped. The target's verdict then reads it."""
    run_id = reporter.run_id
    own_stop = _ControlStop(stop)
    try:
        unreported = engine.execute(
            cases,
            run_id=run_id,
            invoker=invoker,
            evaluator_ids=evaluator_ids,
            report=reporter.add,
            stop=own_stop,
        )
        if unreported:
            if own_stop.is_set():
                stop.set()  # interrupted (Ctrl-C): the run's own agent isn't called either
            _stop_run(client, exp, run_id, reporter, unreported)
            return
        reporter.flush()
        _complete(client, exp["experimentId"], run_id)
    except ApiError as exc:
        if exc.reason == "RUN_TERMINAL":
            return  # stopped from outside: the target's verdict says its control didn't finish
        _stop_after_failure(client, exp["experimentId"], run_id, f"SDK error: {exc.code}")
        raise


class InProcessEngine:
    """A :class:`~omni_experiments.providers.CaseEngine` that scores each case in-process.

    Runs up to ``concurrency`` cases at once, each through :func:`execute_case` (invoke every
    turn, then ``evaluator.score``), and reports each as it finishes. On a stop it cancels the
    cases not yet started and gives in-flight ones ``grace_seconds`` to finish.
    """

    def __init__(
        self, evaluator: Evaluator, *, concurrency: int = 4, grace_seconds: float = 30.0
    ) -> None:
        self._evaluator = evaluator
        self._concurrency = concurrency
        self._grace_seconds = grace_seconds

    def execute(
        self,
        cases: list[Case],
        *,
        run_id: str,
        invoker: AgentInvoker,
        evaluator_ids: list[str],
        report: Callable[[CaseResult], None],
        stop: threading.Event,
    ) -> list[Case]:
        """Run the cases and hand each finished one to ``report``.

        Returns the cases that were not reported because ``stop`` was set (empty on a normal
        finish). A second Ctrl-C while stopping raises ``KeyboardInterrupt`` straight out, with
        no Stop call.
        """
        return _execute(
            cases,
            run_id,
            invoker,
            self._evaluator,
            evaluator_ids,
            self._concurrency,
            report,
            stop,
            self._grace_seconds,
        )


def _execute(
    cases: list[Case],
    run_id: str,
    invoker: AgentInvoker,
    evaluator: Evaluator,
    evaluator_ids: list[str],
    concurrency: int,
    report: Callable[[CaseResult], None],
    stop: threading.Event,
    grace_seconds: float,
) -> list[Case]:
    def work(case: Case) -> CaseResult | None:
        if stop.is_set():
            return None
        return execute_case(
            case, run_id=run_id, invoker=invoker, evaluator=evaluator, evaluator_ids=evaluator_ids
        )

    reported: set[str] = set()
    pool = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="omni-experiments")
    try:
        outstanding: dict[Future[CaseResult | None], Case] = {
            pool.submit(work, case): case for case in cases
        }
        deadline: float | None = None
        while outstanding:
            try:
                if stop.is_set() and deadline is None:
                    deadline = time.monotonic() + grace_seconds
                    for future in list(outstanding):
                        if future.cancel():
                            outstanding.pop(future)
                    continue
                if deadline is not None and time.monotonic() > deadline:
                    break  # in-flight turns did not finish within the grace period
                finished, _ = wait(list(outstanding), timeout=0.2, return_when=FIRST_COMPLETED)
            except KeyboardInterrupt:
                if stop.is_set():
                    raise  # second Ctrl-C: exit immediately without Stop
                stop.set()
                continue
            for future in finished:
                case = outstanding.pop(future)
                result = future.result()
                if result is not None:
                    report(result)
                    reported.add(case.case_id)
    except ApiError:
        stop.set()  # let in-flight workers see it and stop starting new cases
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return [c for c in cases if c.case_id not in reported]


def _complete(client: _Api, experiment_id: str, run_id: str) -> JsonDict:
    """Complete the run and return it.

    A 5xx or a lost reply on Complete does not say whether the run completed, so read it back
    before giving up: if it already ended, its real verdict is the answer, not an error.
    """
    try:
        return client.call("complete_experiment_run", experimentId=experiment_id, runId=run_id)[
            "run"
        ]
    except ApiError as exc:
        if not exc.outcome_unknown:
            raise
        try:
            run = client.call("get_experiment_run", experimentId=experiment_id, runId=run_id)["run"]
        except ApiError:
            raise exc from None  # the original error is the one worth surfacing
        if run["status"] in _ENDED_STATUSES:
            return run
        raise


def _stop_after_failure(client: _Api, experiment_id: str, run_id: str, detail: str) -> str | None:
    """Stop a run an error may have left behind, and say what became of it.

    Returns None when there is nothing to report: the stop found no such run, so the failed
    create never took effect. Stopping gives ``DID_NOT_FINISH``; Complete would instead mark the
    cases that never arrived ``NOT_RUN`` and record a ``FAILED`` verdict the agent did not earn.
    """
    where = f"run {run_id} in experiment {experiment_id}"
    try:
        client.call(
            "stop_experiment_run", experimentId=experiment_id, runId=run_id, detail=detail[:1024]
        )
    except ApiError as stop_exc:
        if stop_exc.code == "ResourceNotFoundException":
            return None
        return (
            f"{where} could not be stopped ({stop_exc.code}) and may still be RUNNING; "
            "stop it with StopExperimentRun"
        )
    return f"{where} was stopped (DID_NOT_FINISH)"


def _ended_elsewhere(client: _Api, exp: JsonDict, run_id: str, reporter: _Reporter) -> RunResult:
    run = client.call("get_experiment_run", experimentId=exp["experimentId"], runId=run_id)["run"]
    return _to_result(run, exp, reporter.failed)


def _stop_run(
    client: _Api, exp: JsonDict, run_id: str, reporter: _Reporter, unreported: list[Case]
) -> RunResult:
    """Report what finished, report the rest as NOT_RUN (RUN_STOPPED), then stop the run.

    If nothing finished before the stop, no run is created: a stopped run with no results
    would only add noise to the experiment's history. A run created before its cases (a live
    control's pair) is stopped with every case NOT_RUN.
    """
    if not reporter.has_results and not reporter.created:
        raise UsageError("interrupted before any case finished; no run was created")
    for case in unreported:
        reporter.add(not_run_result(case))
    with contextlib.suppress(ApiError):  # still try to stop the run below
        reporter.flush()
    if not reporter.created:
        raise UsageError("interrupted before any case was reported; no run was created")
    run = client.call(
        "stop_experiment_run",
        experimentId=exp["experimentId"],
        runId=run_id,
        detail="stopped by the SDK: interrupted",
    )["run"]
    return _to_result(run, exp, reporter.failed)
