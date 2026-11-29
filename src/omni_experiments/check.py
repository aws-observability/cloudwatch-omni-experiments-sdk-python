# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``experiments check``: is everything a run needs in place? Read-only.

Each check says what it found and, when something is wrong, what to do. Nothing is created and
the agent is not called. The checks that need AgentCore or CloudWatch Logs run only when the
command names an agent, a dataset or a service name.

The span check answers the question that otherwise needs a hand-written Logs Insights query:
which ``service.name`` the agent's spans carry, and how many sessions it has. A hosted run scores
every one of those sessions, so the count is also roughly what a hosted run would score.

In local mode (``--local``) the checks are of the workspace instead: the agent listening, the
dataset file, and the spans in ``.omni/traces.jsonl``, where local runs read them. CloudWatch and
the Experiments service are not called; AWS is, only to check scoring with AgentCore evaluators.
"""

from __future__ import annotations

import importlib
import shlex
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from omni_experiments._terminal import escape
from omni_experiments.agentcore import SPANS_LOG_GROUP, _error_code, arn_region
from omni_experiments.datasets import is_local_dataset, load_local_dataset
from omni_experiments.errors import ExperimentsError
from omni_experiments.local import OMNI_DIR, inside_workspace
from omni_experiments.local_run import agent_url, check_agent_reachable, is_agentcore_evaluator
from omni_experiments.omni_spans import summarize_spans
from omni_experiments.permissions import (
    CLIENT_SIDE_PERMISSIONS_DOC,
    PERMISSIONS_DOC,
    looks_like_a_denial,
    missing_permission,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from omni_experiments.api import ExperimentsApi

OK = "ok"
FAIL = "FAIL"
NOTE = "note"

SPAN_WINDOW_DAYS = 7
_QUERY_TIMEOUT_SECONDS = 90.0
_SESSIONS_BY_SERVICE = (
    "filter ispresent(attributes.session.id) "
    "| stats count_distinct(attributes.session.id) as sessions by resource.attributes.service.name "
    "| sort sessions desc | limit 1000"
)
_MAX_SUGGESTIONS = 5


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # OK, FAIL or NOTE
    detail: str
    fix: str | None = None


@dataclass
class CheckReport:
    checks: list[Check] = field(default_factory=lambda: list[Check]())
    # The `experiments run` command for what was checked, when everything it needs was found.
    next_command: str | None = None

    @property
    def ok(self) -> bool:
        return all(check.status != FAIL for check in self.checks)

    def add(self, name: str, status: str, detail: str, fix: str | None = None) -> None:
        self.checks.append(Check(name, status, detail, fix))


def _error_text(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error") or {}
        code, message = error.get("Code"), error.get("Message")
        if code or message:
            return f"{code}: {message}" if code and message else str(code or message)
    return str(exc) or type(exc).__name__


# Clients for AgentCore, Logs and (with --endpoint-url) the Experiments API need a region. STS does
# not, so without one the credentials check passes and the next client is the first to fail.
_REGION_FIX = "pass --region (or set OMNI_EXPERIMENTS_REGION)"
_MAX_CAUSES = 5


def _fix_for(exc: Exception, fix: str, *, iam: bool = False) -> str:
    """``fix``, unless the call failed for want of a region: then the fix is to give one.

    The SDK wraps client errors (``raise ... from``), so the cause chain is followed too.

    With ``iam=True``, a call that IAM refused gets the permission it names instead of ``fix``,
    which would send the reader to check an id or a region that are fine. It is for calls made
    with the caller's own credentials. The Experiments API check leaves it off: that service can
    refuse a call for reasons other than a missing IAM permission.
    """
    cause: BaseException | None = exc
    for _ in range(_MAX_CAUSES):
        if cause is None:
            break
        if type(cause).__name__ == "NoRegionError":
            return _REGION_FIX
        cause = cause.__cause__
    text = _error_text(exc)
    if iam and looks_like_a_denial(text):
        missing = missing_permission(text)
        lead = f"missing permission: {missing}" if missing else "a permission is probably missing"
        return f"{lead}; {PERMISSIONS_DOC} lists what a run needs"
    return fix


def _name_when_only_the_version_is_missing(
    control: Any, dataset_id: str, version: str, exc: Exception
) -> str | None:
    """The dataset's name when ``exc`` is the pinned version not being found, else None.

    AgentCore answers ``ResourceNotFoundException`` both for a dataset that does not exist and for
    a version that does not, and the two are told apart by reading the draft: if the dataset
    answers, it is the version that is missing. Any other failure, or a dataset that does not
    answer, is for the caller to report as it came.
    """
    if control is None or not version or _error_code(exc) != "ResourceNotFoundException":
        return None
    try:
        found = control.get_dataset(datasetId=dataset_id)
    except Exception:  # noqa: BLE001 - the first error is the one to report
        return None
    return str(found.get("datasetName") or found.get("name") or dataset_id)


def _runtime_id(agent_endpoint: str) -> str | None:
    if agent_endpoint.startswith("arn:") and ":runtime/" in agent_endpoint:
        return agent_endpoint.rsplit("/", 1)[-1]
    return None


def _runtime_name(runtime_id: str) -> str:
    """``support_agent-S1sA4f2d5J`` -> ``support_agent``: the id is the name plus a suffix."""
    name, sep, _suffix = runtime_id.rpartition("-")
    return name if sep else runtime_id


def _sessions_by_service(
    logs: Any, *, now: datetime, sleep: Callable[[float], None]
) -> dict[str, int]:
    end = int(now.timestamp())
    start = int((now - timedelta(days=SPAN_WINDOW_DAYS)).timestamp())
    query_id = logs.start_query(
        logGroupName=SPANS_LOG_GROUP, startTime=start, endTime=end, queryString=_SESSIONS_BY_SERVICE
    )["queryId"]
    waited = 0.0
    while True:
        result = logs.get_query_results(queryId=query_id)
        status = result.get("status")
        if status == "Complete":
            break
        if status in ("Failed", "Cancelled", "Timeout") or waited >= _QUERY_TIMEOUT_SECONDS:
            raise ExperimentsError(f"the Logs Insights query on {SPANS_LOG_GROUP} ended {status}")
        sleep(1.0)
        waited += 1.0
    counts: dict[str, int] = {}
    for row in result.get("results", []):
        fields = {cell.get("field"): cell.get("value") for cell in row}
        name = fields.get("resource.attributes.service.name")
        sessions = fields.get("sessions")
        if name and sessions is not None:
            counts[str(name)] = int(float(sessions))
    return counts


def _suggest(counts: dict[str, int], runtime_name: str | None) -> list[str]:
    if not runtime_name:
        return []
    matches = [
        name for name in counts if name == runtime_name or name.startswith(runtime_name + ".")
    ]
    if not matches:
        matches = [name for name in counts if runtime_name in name]
    return sorted(matches, key=lambda name: -counts[name])[:_MAX_SUGGESTIONS]


def _listed(names: list[str], counts: dict[str, int]) -> str:
    return ", ".join(f"{name} ({counts[name]} sessions)" for name in names)


# The evaluator the scoring check asks about when --evaluators is not given: a built-in every
# account has.
_PROBE_EVALUATOR = "Builtin.Helpfulness"
_SCORING_FIX = (
    "grant bedrock-agentcore:GetEvaluator and bedrock-agentcore:Evaluate to your identity: a "
    f"client-side run scores with your own credentials ({CLIENT_SIDE_PERMISSIONS_DOC}). A hosted "
    "run scores as its execution role and doesn't need them"
)


def _check_scoring(
    report: CheckReport, session: Any, region: str | None, evaluator_ids: list[str]
) -> None:
    """Whether the caller may score each evaluator: ``GetEvaluator``, then ``Evaluate``.

    ``Evaluate`` is asked with one empty span, which the service refuses as invalid only after it
    has authorized the call: ``ValidationException`` means the caller may score, and nothing is
    scored or written.
    """
    for evaluator_id in dict.fromkeys(evaluator_ids):
        name = f"scoring {evaluator_id}"
        try:
            session.client("bedrock-agentcore-control", region_name=region).get_evaluator(
                evaluatorId=evaluator_id
            )
        except Exception as exc:  # noqa: BLE001 - report it; the other checks still help
            code = _error_code(exc)
            if code in ("ResourceNotFoundException", "ValidationException"):
                report.add(name, FAIL, _error_text(exc), "check the evaluator id and its region")
            elif code == "AccessDeniedException":
                report.add(name, FAIL, _error_text(exc), _SCORING_FIX)
            elif _fix_for(exc, "") == _REGION_FIX:
                report.add(name, FAIL, _error_text(exc), _REGION_FIX)
            else:
                # Throttling or a server error says nothing about the permission, as for Evaluate.
                report.add(
                    name,
                    NOTE,
                    f"could not check bedrock-agentcore:GetEvaluator: {_error_text(exc)}",
                )
            continue
        try:
            session.client("bedrock-agentcore", region_name=region).evaluate(
                evaluatorId=evaluator_id, evaluationInput={"sessionSpans": [{}]}
            )
        except Exception as exc:  # noqa: BLE001 - ValidationException is the expected answer
            code = _error_code(exc)
            if code == "AccessDeniedException":
                report.add(name, FAIL, _error_text(exc), _SCORING_FIX)
                continue
            if code != "ValidationException":
                report.add(
                    name,
                    NOTE,
                    f"could not check bedrock-agentcore:Evaluate: {_error_text(exc)}",
                )
                continue
        report.add(name, OK, "bedrock-agentcore:GetEvaluator and Evaluate are allowed")


def run_checks(
    *,
    api_factory: Callable[[], ExperimentsApi],
    api_label: str,
    region: str | None,
    agent_endpoint: str | None = None,
    service_name: str | None = None,
    dataset: str | None = None,
    evaluators: Sequence[str] = (),
    session: Any = None,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    sleep: Callable[[float], None] = time.sleep,
) -> CheckReport:
    """Run every check that the arguments make possible. Never raises for what it finds."""
    report = CheckReport()
    if session is None:
        try:
            boto3: Any = importlib.import_module("boto3")
        except ImportError:
            report.add("setup", FAIL, "boto3 is not installed", "reinstall omni-experiments")
            return report
        session = boto3.Session()
    agentcore_region = (
        arn_region(agent_endpoint) if agent_endpoint and agent_endpoint.startswith("arn:") else None
    ) or region

    # 1. Who is calling.
    try:
        identity = session.client("sts", region_name=region).get_caller_identity()
        report.add("credentials", OK, str(identity.get("Arn")))
    except Exception as exc:  # noqa: BLE001 - any failure here is the caller's setup
        report.add(
            "credentials",
            FAIL,
            _error_text(exc),
            "set AWS credentials, or pass --profile (refresh expired ones)",
        )
        return report

    # 2. The Experiments API.
    try:
        api_factory().list_experiments(maxResults=1)
        report.add("Experiments API", OK, f"{api_label} answered")
    except ExperimentsError as exc:
        report.add(
            "Experiments API",
            FAIL,
            str(exc),
            _fix_for(
                exc,
                "check --endpoint-url and --region, and that the account has access to Experiments",
            ),
        )

    def control_client() -> Any:
        # Made where it is used, inside that check's try: a check that doesn't call AgentCore
        # needs no region, and one that does reports a missing region instead of raising.
        return session.client("bedrock-agentcore-control", region_name=agentcore_region)

    # 3. The agent.
    runtime_id = _runtime_id(agent_endpoint) if agent_endpoint else None
    if runtime_id:
        try:
            runtime = control_client().get_agent_runtime(agentRuntimeId=runtime_id)
            status = runtime.get("status", "unknown")
            report.add(
                "agent",
                OK if status == "READY" else FAIL,
                f"{runtime_id} is {status}",
                None if status == "READY" else "wait for the runtime to be READY",
            )
        except Exception as exc:  # noqa: BLE001 - report it; the other checks still help
            report.add(
                "agent",
                FAIL,
                _error_text(exc),
                _fix_for(exc, "check the runtime ARN and its region", iam=True),
            )
    elif agent_endpoint:
        report.add("agent", NOTE, f"{agent_endpoint} is not a Runtime ARN; it is not called here")

    # 4. The dataset.
    if dataset and is_local_dataset(dataset):
        try:
            cases = len(load_local_dataset(dataset).cases)
            report.add("dataset", OK, f"{dataset}: {cases} cases")
        except ExperimentsError as exc:
            report.add("dataset", FAIL, str(exc))
    elif dataset:
        reference = dataset.removeprefix("agentcore:")
        dataset_id, _, version = reference.partition("@")
        control: Any = None
        try:
            control = control_client()
            # The read a run makes: GetDataset, of the pinned version when there is one. Listing
            # the versions would need ListDatasetVersions, which a run does not and the
            # documented permissions do not include.
            if version:
                found = control.get_dataset(datasetId=dataset_id, datasetVersion=version)
            else:
                found = control.get_dataset(datasetId=dataset_id)
            name = found.get("datasetName") or found.get("name") or dataset_id
            if version:
                report.add("dataset", OK, f"{name}, version {version}")
            else:
                report.add("dataset", OK, f"{name} (draft; add @<version> for a published one)")
        except Exception as exc:  # noqa: BLE001 - report it; the other checks still help
            name = _name_when_only_the_version_is_missing(control, dataset_id, version, exc)
            if name is not None:
                report.add(
                    "dataset",
                    FAIL,
                    f"{name} has no version {version}",
                    "publish a version, or leave @<version> off to use the draft",
                )
            else:
                report.add(
                    "dataset",
                    FAIL,
                    _error_text(exc),
                    _fix_for(exc, "check the dataset id and its region", iam=True),
                )

    # 5. Scoring with the caller's own credentials, as a client-side run does. Asked for with
    # --evaluators, it always runs (and reports a missing region); implied by --agent-endpoint, only
    # where AgentCore has a region: an HTTP agent with none asks for none, as the other checks do.
    if evaluators or (agent_endpoint and agentcore_region):
        _check_scoring(report, session, agentcore_region, list(evaluators) or [_PROBE_EVALUATOR])

    # 6. The agent's spans, by service.name.
    found_service: str | None = None
    if service_name or runtime_id:
        try:
            counts = _sessions_by_service(
                session.client("logs", region_name=agentcore_region), now=now(), sleep=sleep
            )
        except Exception as exc:  # noqa: BLE001 - report it; the other checks still help
            report.add(
                "spans",
                FAIL,
                _error_text(exc),
                _fix_for(exc, f"check logs:StartQuery on {SPANS_LOG_GROUP}"),
            )
            return report
        suggestions = _suggest(counts, _runtime_name(runtime_id) if runtime_id else None)
        window = f"in {SPANS_LOG_GROUP} in the last {SPAN_WINDOW_DAYS} days"
        if service_name and counts.get(service_name):
            found_service = service_name
            report.add(
                "spans",
                OK,
                f"{service_name}: {counts[service_name]} sessions {window}. A hosted run scores "
                "every session in its trace log groups, so expect about that many",
            )
        elif service_name:
            report.add(
                "spans",
                FAIL,
                f"no sessions for service.name {service_name!r} {window}",
                f"use one of: {_listed(suggestions, counts)}"
                if suggestions
                else "check the agent is instrumented and sets session.id on its spans",
            )
        elif suggestions:
            found_service = suggestions[0] if len(suggestions) == 1 else None
            report.add(
                "spans",
                NOTE,
                f"--service-name not given; spans {window} that match the runtime: "
                f"{_listed(suggestions, counts)}",
            )
        else:
            report.add(
                "spans",
                FAIL,
                f"no spans that match {runtime_id} {window}",
                "check the agent is instrumented and sets session.id on its spans",
            )
    if report.ok and agent_endpoint and dataset and found_service:
        report.next_command = run_command(
            agent_endpoint, dataset, found_service, None if runtime_id else agentcore_region
        )
    return report


_LOCAL_REGION = "us-east-1"
_SPANS_FIX = (
    "the agent's spans aren't reaching the CloudWatch Omni extension's collector: start the agent with the OTEL "
    "settings in .env.omni, and check it is instrumented"
)


def _check_local_spans(
    report: CheckReport, root: Path, service_name: str | None, *, needed: bool
) -> None:
    """The spans in ``.omni/traces.jsonl``. With no spans there, AgentCore evaluators would have
    nothing to score: a FAIL when they were asked for (``needed``), else a note."""
    summary = summarize_spans(root / OMNI_DIR / "traces.jsonl")
    if summary is None or summary.spans == 0:
        found = "no .omni/traces.jsonl" if summary is None else ".omni/traces.jsonl has no spans"
        report.add(
            "spans",
            FAIL if needed else NOTE,
            found + ("" if needed else "; only AgentCore evaluators need the agent's spans"),
            _SPANS_FIX,
        )
        return
    detail = (
        f".omni/traces.jsonl: {summary.spans} spans in {summary.traces} traces, "
        f"{summary.sessions} sessions"
    )
    if summary.service_names:
        detail += f"; service.name {', '.join(summary.service_names)}"
    if service_name and service_name not in summary.service_names:
        detail += (
            f". None has service.name {service_name!r}, which is fine: a local run finds a case's "
            "spans by its trace and session ids"
        )
    report.add("spans", OK, detail)


def run_local_checks(
    root: Path,
    *,
    agent_endpoint: str | None = None,
    service_name: str | None = None,
    dataset: str | None = None,
    evaluators: Sequence[str] = (),
    profile: str | None = None,
    session: Any = None,
) -> CheckReport:
    """``experiments check --local``: the checks of a local run, in the workspace at ``root``.

    The agent is only connected to (nothing is sent), as ``run --local`` does before its first
    case. Credentials and scoring are checked only for AgentCore evaluators, the one part of a
    local run that calls AWS. Never raises for what it finds.
    """
    report = CheckReport()
    report.add("workspace", OK, f"{root} (runs are kept in {OMNI_DIR})")

    # 1. The agent: listening, as run --local checks before its first case.
    if agent_endpoint and agent_endpoint.startswith("arn:"):
        report.add(
            "agent",
            FAIL,
            f"{agent_endpoint} is an AgentCore Runtime ARN",
            "local mode calls an agent over HTTP: http://localhost:<port>, or an HTTP-agent spec "
            "file",
        )
    elif agent_endpoint:
        try:
            spec = agent_endpoint
            if not spec.startswith(("http://", "https://")):
                spec = str(inside_workspace(root, spec))
            url = agent_url(spec)
            check_agent_reachable(url)
            report.add("agent", OK, f"{url} is listening (nothing was sent)")
        except ExperimentsError as exc:
            report.add("agent", FAIL, str(exc))

    # 2. The dataset: a file in the workspace, as run --local reads it.
    if dataset and dataset.startswith("agentcore:"):
        report.add(
            "dataset",
            FAIL,
            f"{dataset} is an AgentCore dataset",
            "local mode reads a dataset file in the workspace (.jsonl or .csv)",
        )
    elif dataset:
        try:
            cases = len(load_local_dataset(inside_workspace(root, dataset)).cases)
            report.add("dataset", OK, f"{dataset}: {cases} cases")
        except ExperimentsError as exc:
            report.add("dataset", FAIL, str(exc))

    # 3. Scoring with AgentCore evaluators, which needs AWS credentials. Code evaluators are
    # loaded by run --local, which runs their code; check doesn't.
    agentcore_ids = [e for e in evaluators if is_agentcore_evaluator(e)]
    for ref in evaluators:
        if not is_agentcore_evaluator(ref):
            report.add(f"evaluator {ref}", NOTE, "a code evaluator; run --local loads it")
    if agentcore_ids:
        _check_local_scoring(report, session, profile, agentcore_ids)

    # 4. The agent's spans, where local runs read them.
    _check_local_spans(report, root, service_name, needed=bool(agentcore_ids))

    if report.ok and agent_endpoint and dataset:
        report.next_command = local_run_command(agent_endpoint, dataset, list(evaluators))
    return report


def _check_local_scoring(
    report: CheckReport, session: Any, profile: str | None, evaluator_ids: list[str]
) -> None:
    """Credentials, then scoring, in the region run --local scores in without
    ``--agentcore-region``: the AWS session's, else us-east-1."""
    if session is None:
        try:
            boto3: Any = importlib.import_module("boto3")
        except ImportError:
            report.add("setup", FAIL, "boto3 is not installed", "reinstall omni-experiments")
            return
        session = boto3.Session(profile_name=profile)
    region = getattr(session, "region_name", None) or _LOCAL_REGION
    try:
        identity = session.client("sts", region_name=region).get_caller_identity()
        report.add("credentials", OK, str(identity.get("Arn")))
    except Exception as exc:  # noqa: BLE001 - any failure here is the caller's setup
        report.add(
            "credentials",
            FAIL,
            _error_text(exc),
            "AgentCore evaluators need AWS credentials: set them, or pass --profile (refresh "
            "expired ones)",
        )
        return
    _check_scoring(report, session, region, evaluator_ids)


def local_run_command(agent_endpoint: str, dataset: str, evaluators: list[str]) -> str:
    """The ``experiments run --local`` command for a checked agent and dataset, quoted as
    :func:`run_command` quotes its values."""
    lines = [
        "experiments run --local",
        f"--dataset {_arg(dataset)}",
        f"--agent-endpoint {_arg(agent_endpoint)}",
    ]
    lines += [f"--evaluator {_arg(e)}" for e in evaluators] or [
        "--evaluator <FILE.py:CLASS or evaluator id>"
    ]
    return " \\\n  ".join(lines)


def _arg(value: str) -> str:
    """``value`` as one shell word: control characters written out, then quoted if needed."""
    return shlex.quote(escape(value))


def run_command(
    agent_endpoint: str,
    dataset: str,
    service_name: str,
    agentcore_region: str | None,
) -> str:
    """The ``experiments run`` command for a checked agent, dataset and service name.

    ``--environment`` is left as a placeholder: it is the agent's environment, which nothing
    checked here tells (the Experiments API endpoint called is a different thing).

    The service name comes from the account's logs, and an agent's telemetry can influence it, so
    each value is made safe twice: its control characters are written out (none can add a line),
    then it is shell-quoted (``$(...)``, backticks, ``;`` and spaces are text, not syntax). A value
    with nothing special in it is printed as it is.
    """
    lines = [
        "experiments run",
        f"--dataset {_arg(dataset)}",
        f"--agent-endpoint {_arg(agent_endpoint)}",
        f"--service-name {_arg(service_name)} --environment <environment>",
        "--rule <rule.json>",
        # Creating the experiment needs a role; a run of an existing one can leave it out.
        "--execution-role-arn <role-arn>",
    ]
    if agentcore_region:
        lines.append(f"--agentcore-region {_arg(agentcore_region)}")
    return " \\\n  ".join(lines)


def format_report(report: CheckReport) -> str:
    """The report as text. A check's detail can be an AWS error message and its fix can name a
    service found in the account's logs, so each is shown on one line with its control characters
    written out: text like that must not start a line of its own or redraw the terminal.
    """
    width = max((len(check.name) for check in report.checks), default=0)
    lines: list[str] = []
    for check in report.checks:
        lines.append(f"{check.status:<4}  {check.name:<{width}}  {escape(check.detail)}")
        if check.fix:
            lines.append(f"{'':<4}  {'':<{width}}  -> {escape(check.fix)}")
    lines.append("ready" if report.ok else "not ready: fix the FAIL lines above")
    if report.next_command:
        lines += ["", "next, with your rule file:", "", "  " + report.next_command]
    return "\n".join(lines)
