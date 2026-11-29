# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``experiments check``: what each check finds, and what it says to do."""

from __future__ import annotations

import json
import socket
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pytest

from omni_experiments import cli
from omni_experiments.check import FAIL, NOTE, OK, format_report, run_checks, run_local_checks
from omni_experiments.errors import ApiError, UsageError

from .fake_api import FakeExperimentsApi

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

ARN = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support_agent-AbC123xyZ9"
NOW = datetime(2026, 11, 3, tzinfo=timezone.utc)


class _ClientError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.response = {"Error": {"Code": code, "Message": message}}


class _Sts:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def get_caller_identity(self) -> dict[str, str]:
        if self.fail:
            raise _ClientError(
                "ExpiredToken", "The security token included in the request is expired"
            )
        return {"Arn": "arn:aws:sts::111122223333:assumed-role/Dev/me"}


class _Control:
    """The AgentCore control plane, as the tester role sees it.

    ``GetDataset`` answers for the draft and for a published version, and says
    ``ResourceNotFoundException`` for a version that does not exist. ``ListDatasetVersions`` is
    refused, as it is for a role with only the documented permissions. ``calls`` records what
    was asked, so a test can say exactly which calls a check made.
    """

    def __init__(self, status: str = "READY", versions: tuple[str, ...] = ("1",)) -> None:
        self.status = status
        self.versions = versions
        self.calls: list[tuple[str, str, str | None]] = []
        self.denied_evaluators: set[str] = set()
        self.throttled_evaluators: set[str] = set()
        self.custom_evaluators: set[str] = set()

    def get_agent_runtime(self, agentRuntimeId: str) -> dict[str, str]:  # noqa: N803
        self.calls.append(("get_agent_runtime", agentRuntimeId, None))
        return {"agentRuntimeId": agentRuntimeId, "status": self.status}

    def get_dataset(
        self,
        datasetId: str,  # noqa: N803
        datasetVersion: str | None = None,  # noqa: N803
    ) -> dict[str, str]:
        self.calls.append(("get_dataset", datasetId, datasetVersion))
        if datasetId == "missing":
            raise _ClientError("ResourceNotFoundException", "dataset missing not found")
        if datasetVersion is not None and datasetVersion not in (*self.versions, "DRAFT"):
            raise _ClientError(
                "ResourceNotFoundException",
                f"Dataset version {datasetVersion} not found for datasetId={datasetId}",
            )
        return {"datasetName": "smoke"}

    def get_evaluator(self, evaluatorId: str) -> dict[str, str]:  # noqa: N803
        self.calls.append(("get_evaluator", evaluatorId, None))
        if evaluatorId in self.throttled_evaluators:
            raise _ClientError("ThrottlingException", "Rate exceeded")
        if evaluatorId in self.denied_evaluators:
            raise _ClientError(
                "AccessDeniedException",
                "User: arn:aws:sts::111122223333:assumed-role/Tester/me is not authorized to "
                "perform: bedrock-agentcore:GetEvaluator on resource: "
                f"arn:aws:bedrock-agentcore:::evaluator/{evaluatorId}",
            )
        if not evaluatorId.startswith("Builtin.") and evaluatorId not in self.custom_evaluators:
            raise _ClientError("ResourceNotFoundException", f"Evaluator {evaluatorId} not found")
        return {"evaluatorId": evaluatorId, "level": "SESSION"}

    def list_dataset_versions(self, datasetId: str) -> dict[str, Any]:  # noqa: N803
        self.calls.append(("list_dataset_versions", datasetId, None))
        raise _ClientError(
            "AccessDeniedException",
            "User: arn:aws:sts::111122223333:assumed-role/Tester/me is not authorized to "
            "perform: bedrock-agentcore:ListDatasetVersions on resource: "
            f"arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/{datasetId}",
        )


class _Logs:
    def __init__(self, sessions: dict[str, int], polls: int = 1) -> None:
        self.sessions = sessions
        self.polls = polls
        self.query: dict[str, Any] = {}

    def start_query(self, **kwargs: Any) -> dict[str, str]:
        self.query = kwargs
        return {"queryId": "q-1"}

    def get_query_results(self, queryId: str) -> dict[str, Any]:  # noqa: N803
        self.polls -= 1
        if self.polls > 0:
            return {"status": "Running"}
        return {
            "status": "Complete",
            "results": [
                [
                    {"field": "resource.attributes.service.name", "value": name},
                    {"field": "sessions", "value": str(count)},
                ]
                for name, count in self.sessions.items()
            ],
        }


class _DataPlane:
    """AgentCore's data plane. Evaluate refuses the check's empty span as invalid, which is the
    answer an allowed caller gets; ``code`` stands in for what a caller without it gets."""

    def __init__(self, code: str = "ValidationException") -> None:
        self.code = code
        self.calls: list[dict[str, Any]] = []

    def evaluate(self, **params: Any) -> dict[str, Any]:
        self.calls.append(params)
        if self.code == "AccessDeniedException":
            raise _ClientError(
                self.code,
                "User: arn:aws:sts::111122223333:assumed-role/Tester/me is not authorized to "
                "perform: bedrock-agentcore:Evaluate on resource: "
                f"arn:aws:bedrock-agentcore:::evaluator/{params['evaluatorId']}",
            )
        raise _ClientError(self.code, "Failed to parse span data for entry at index [0]")


class _Session:
    def __init__(self, sts: _Sts, control: _Control, logs: _Logs) -> None:
        self.clients = {
            "sts": sts,
            "bedrock-agentcore-control": control,
            "logs": logs,
            "bedrock-agentcore": _DataPlane(),
        }
        self.regions: dict[str, str | None] = {}

    def client(self, name: str, region_name: str | None = None) -> Any:
        self.regions[name] = region_name
        return self.clients[name]


SPANS = {"support_agent.DEFAULT": 45, "other_agent.DEFAULT": 900}


def _session(
    *, sts_fails: bool = False, status: str = "READY", sessions: dict[str, int] | None = None
) -> _Session:
    return _Session(
        _Sts(sts_fails), _Control(status), _Logs(SPANS if sessions is None else sessions)
    )


def _run(
    session: _Session, api: Any = None, region: str | None = "us-east-1", **kwargs: Any
) -> Any:
    return run_checks(
        api_factory=lambda: api or FakeExperimentsApi(),
        api_label="https://api.example.com",
        region=region,
        session=session,
        now=lambda: NOW,
        sleep=lambda _s: None,
        **kwargs,
    )


def _by_name(report: Any) -> dict[str, Any]:
    return {check.name: check for check in report.checks}


class _RegionlessSession(_Session):
    """boto3 with no region configured: STS has a global endpoint, AgentCore and Logs do not."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.requested: list[str] = []

    def client(self, name: str, region_name: str | None = None) -> Any:
        self.requested.append(name)
        if name != "sts" and region_name is None:
            raise pytest.importorskip("botocore.exceptions").NoRegionError
        return super().client(name, region_name)


def _regionless_session() -> _RegionlessSession:
    return _RegionlessSession(_Sts(), _Control(), _Logs(SPANS))


def test_everything_in_place_is_ready() -> None:
    session = _session()
    report = _run(
        session,
        agent_endpoint=ARN,
        service_name="support_agent.DEFAULT",
        dataset="agentcore:ds-1@1",
    )
    checks = _by_name(report)
    assert report.ok
    assert [c.status for c in report.checks] == [OK] * 6
    assert checks["scoring Builtin.Helpfulness"].detail == (
        "bedrock-agentcore:GetEvaluator and Evaluate are allowed"
    )
    assert "45 sessions" in checks["spans"].detail
    assert "hosted run" in checks["spans"].detail
    # AgentCore and Logs are asked in the runtime's region.
    assert session.regions["bedrock-agentcore-control"] == "us-east-1"
    assert session.regions["logs"] == "us-east-1"
    text = format_report(report)
    assert "\nready\n" in text
    # Everything a run needs was found, so the report ends with the command to run.
    assert report.next_command == (
        "experiments run \\\n"
        "  --dataset agentcore:ds-1@1 \\\n"
        f"  --agent-endpoint {ARN} \\\n"
        "  --service-name support_agent.DEFAULT --environment <environment> \\\n"
        "  --rule <rule.json> \\\n"
        "  --execution-role-arn <role-arn>"
    )
    assert text.endswith("  " + report.next_command)


def test_the_suggested_command_leaves_the_agents_environment_to_fill_in() -> None:
    # Nothing checked tells the agent's environment (the Experiments API endpoint called is unrelated to it).
    report = _run(_session(), agent_endpoint=ARN, dataset="agentcore:ds-1@1")
    assert report.next_command is not None
    assert "--service-name support_agent.DEFAULT --environment <environment>" in report.next_command


def test_no_command_is_suggested_without_a_dataset_or_when_not_ready() -> None:
    assert (
        _run(_session(), agent_endpoint=ARN, service_name="support_agent.DEFAULT").next_command
        is None
    )
    wrong = _run(
        _session(), agent_endpoint=ARN, service_name="support_agent", dataset="agentcore:ds-1"
    )
    assert wrong.next_command is None


def test_the_runtime_name_instead_of_its_service_name_suggests_the_real_one() -> None:
    report = _run(_session(), agent_endpoint=ARN, service_name="support_agent")
    spans = _by_name(report)["spans"]
    assert not report.ok
    assert spans.status == FAIL
    assert spans.fix == "use one of: support_agent.DEFAULT (45 sessions)"


def test_without_a_service_name_it_lists_the_runtimes_service_names() -> None:
    report = _run(_session(), agent_endpoint=ARN)
    spans = _by_name(report)["spans"]
    assert report.ok
    assert spans.status == NOTE
    assert "support_agent.DEFAULT (45 sessions)" in spans.detail
    assert "other_agent" not in spans.detail


def test_an_agent_with_no_spans_says_to_instrument_it() -> None:
    report = _run(_session(sessions={}), agent_endpoint=ARN, service_name="support_agent.DEFAULT")
    spans = _by_name(report)["spans"]
    assert spans.status == FAIL
    assert spans.fix is not None and "instrumented" in spans.fix


def test_expired_credentials_stop_the_checks_with_a_fix() -> None:
    report = _run(_session(sts_fails=True), agent_endpoint=ARN)
    assert [c.name for c in report.checks] == ["credentials"]
    assert report.checks[0].status == FAIL
    assert "expired" in report.checks[0].detail
    assert report.checks[0].fix is not None and "--profile" in report.checks[0].fix


def test_an_unreachable_api_is_reported_and_the_other_checks_still_run() -> None:
    def refuse() -> Any:
        raise UsageError("could not reach the Experiments API")

    report = run_checks(
        api_factory=refuse,
        api_label="https://api.example.com",
        region="us-east-1",
        agent_endpoint=ARN,
        service_name="support_agent.DEFAULT",
        session=_session(),
        now=lambda: NOW,
        sleep=lambda _s: None,
    )
    checks = _by_name(report)
    assert checks["Experiments API"].status == FAIL
    assert (
        checks["Experiments API"].fix is not None
        and "has access to Experiments" in checks["Experiments API"].fix
    )
    assert checks["agent"].status == OK
    assert checks["spans"].status == OK


def test_a_runtime_that_is_not_ready_fails() -> None:
    report = _run(_session(status="UPDATING"), agent_endpoint=ARN)
    assert _by_name(report)["agent"].status == FAIL


@pytest.mark.parametrize(
    ("dataset", "status", "text"),
    [
        ("agentcore:ds-1", OK, "draft"),
        ("agentcore:ds-1@1", OK, "version 1"),
        ("agentcore:ds-1@7", FAIL, "no version 7"),
        ("agentcore:missing", FAIL, "not found"),
    ],
)
def test_the_dataset_and_its_version(dataset: str, status: str, text: str) -> None:
    check = _by_name(_run(_session(), dataset=dataset))["dataset"]
    assert check.status == status
    assert text in check.detail


def test_a_local_dataset_is_loaded(tmp_path: Any) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text('{"case_id": "a", "input": "hi"}\n', encoding="utf-8")
    check = _by_name(_run(_session(), dataset=str(path)))["dataset"]
    assert (check.status, check.detail) == (OK, f"{path}: 1 cases")


# --------------------------------------------------------------- the dataset, with one read


def _control_of(session: _Session) -> _Control:
    control = session.clients["bedrock-agentcore-control"]
    assert isinstance(control, _Control)
    return control


def test_a_pinned_version_is_read_with_get_dataset_alone() -> None:
    # A run reads the dataset with GetDataset and never lists versions, so check must not need
    # ListDatasetVersions either: the documented permissions do not include it.
    session = _session()
    check = _by_name(_run(session, dataset="agentcore:ds-1@1"))["dataset"]
    assert (check.status, check.detail, check.fix) == (OK, "smoke, version 1", None)
    assert _control_of(session).calls == [("get_dataset", "ds-1", "1")]


def test_the_draft_is_read_without_a_version() -> None:
    session = _session()
    check = _by_name(_run(session, dataset="agentcore:ds-1"))["dataset"]
    assert (check.status, check.detail) == (OK, "smoke (draft; add @<version> for a published one)")
    assert _control_of(session).calls == [("get_dataset", "ds-1", None)]


def test_a_version_that_does_not_exist_is_told_apart_from_a_dataset_that_does_not() -> None:
    session = _session()
    check = _by_name(_run(session, dataset="agentcore:ds-1@7"))["dataset"]
    assert (check.status, check.detail) == (FAIL, "smoke has no version 7")
    assert check.fix == "publish a version, or leave @<version> off to use the draft"
    # The pinned read, then the draft to see that the dataset itself is there.
    assert _control_of(session).calls == [
        ("get_dataset", "ds-1", "7"),
        ("get_dataset", "ds-1", None),
    ]


def test_a_pinned_version_of_a_dataset_that_does_not_exist_reports_the_dataset() -> None:
    session = _session()
    check = _by_name(_run(session, dataset="agentcore:missing@1"))["dataset"]
    assert check.status == FAIL
    assert "dataset missing not found" in check.detail
    assert "has no version" not in check.detail
    assert check.fix == "check the dataset id and its region"
    assert _control_of(session).calls == [
        ("get_dataset", "missing", "1"),
        ("get_dataset", "missing", None),
    ]


def test_a_pinned_draft_is_read_like_any_other_version() -> None:
    # GetDataset accepts DRAFT, and so does a client-side run (a hosted run refuses it with its
    # own message), so check reports what a run would find.
    session = _session()
    check = _by_name(_run(session, dataset="agentcore:ds-1@DRAFT"))["dataset"]
    assert (check.status, check.detail) == (OK, "smoke, version DRAFT")
    assert _control_of(session).calls == [("get_dataset", "ds-1", "DRAFT")]


def test_only_a_missing_version_gets_the_second_read() -> None:
    class _Throttled(_Control):
        def get_dataset(
            self,
            datasetId: str,  # noqa: N803
            datasetVersion: str | None = None,  # noqa: N803
        ) -> dict[str, str]:
            self.calls.append(("get_dataset", datasetId, datasetVersion))
            raise _ClientError("ThrottlingException", "Rate exceeded")

    session = _Session(_Sts(), _Throttled(), _Logs(SPANS))
    check = _by_name(_run(session, dataset="agentcore:ds-1@1"))["dataset"]
    assert (check.status, check.detail) == (FAIL, "ThrottlingException: Rate exceeded")
    assert check.fix == "check the dataset id and its region"
    assert _control_of(session).calls == [("get_dataset", "ds-1", "1")]


def test_an_http_agent_is_noted_not_called() -> None:
    check = _by_name(_run(_session(), agent_endpoint="https://agent.example.com"))["agent"]
    assert check.status == NOTE


# --------------------------------------------------------------- a refused call says why

_DENIED_DATASET = (
    "User: arn:aws:sts::111122223333:assumed-role/Tester/me is not authorized to perform: "
    "bedrock-agentcore:GetDataset on resource: "
    "arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/ds-1 because no identity-based "
    "policy allows the bedrock-agentcore:GetDataset action"
)
_PERMISSIONS = '"Permissions for hosted runs" in docs/permissions.md'


class _Denying(_Control):
    """Refuses GetDataset and GetAgentRuntime with ``message``."""

    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message

    def get_dataset(
        self,
        datasetId: str,  # noqa: N803
        datasetVersion: str | None = None,  # noqa: N803
    ) -> dict[str, str]:
        raise _ClientError("AccessDeniedException", self.message)

    def get_agent_runtime(self, agentRuntimeId: str) -> dict[str, str]:  # noqa: N803
        raise _ClientError("AccessDeniedException", self.message)


@pytest.mark.parametrize("dataset", ["agentcore:ds-1", "agentcore:ds-1@1"])
def test_a_refused_dataset_read_names_the_permission_not_the_id_or_region(dataset: str) -> None:
    session = _Session(_Sts(), _Denying(_DENIED_DATASET), _Logs(SPANS))
    check = _by_name(_run(session, dataset=dataset))["dataset"]
    assert check.status == FAIL
    assert check.fix == (
        "missing permission: bedrock-agentcore:GetDataset on "
        "arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/ds-1; "
        f"{_PERMISSIONS} lists what a run needs"
    )


def test_a_refused_runtime_read_names_the_permission_not_the_arn_or_region() -> None:
    message = _DENIED_DATASET.replace("GetDataset", "GetAgentRuntime").replace(
        "dataset/ds-1", "runtime/r"
    )
    session = _Session(_Sts(), _Denying(message), _Logs(SPANS))
    check = _by_name(_run(session, agent_endpoint=ARN))["agent"]
    assert check.status == FAIL
    assert check.fix == (
        "missing permission: bedrock-agentcore:GetAgentRuntime on "
        "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/r; "
        f"{_PERMISSIONS} lists what a run needs"
    )


def test_a_refusal_that_names_no_action_still_points_at_the_permissions() -> None:
    session = _Session(_Sts(), _Denying("Access denied by a policy"), _Logs(SPANS))
    check = _by_name(_run(session, dataset="agentcore:ds-1@1"))["dataset"]
    assert check.fix == f"a permission is probably missing; {_PERMISSIONS} lists what a run needs"


def test_a_failure_that_is_not_a_refusal_keeps_its_own_fix() -> None:
    # "not found" is not a permission problem: the id and region really are the thing to check.
    session = _session()
    check = _by_name(_run(session, dataset="agentcore:missing"))["dataset"]
    assert check.fix == "check the dataset id and its region"
    # No version was pinned, so there is no version to tell apart: one read, not two.
    assert _control_of(session).calls == [("get_dataset", "missing", None)]


def test_the_experiments_api_check_keeps_its_access_fix_when_refused() -> None:
    # That service can refuse a call for reasons other than a missing IAM permission, so its fix
    # is not turned into a permission one.
    def refuse() -> Any:
        raise ApiError("AccessDeniedException", _DENIED_DATASET)

    report = run_checks(
        api_factory=refuse,
        api_label="https://api.example.com",
        region="us-east-1",
        session=_session(),
        now=lambda: NOW,
        sleep=lambda _s: None,
    )
    check = _by_name(report)["Experiments API"]
    assert check.status == FAIL
    assert check.fix == (
        "check --endpoint-url and --region, and that the account has access to Experiments"
    )


def test_the_spans_check_keeps_its_own_fix_when_refused() -> None:
    class _Refused(_Logs):
        def start_query(self, **kwargs: Any) -> dict[str, str]:
            raise _ClientError("AccessDeniedException", _DENIED_DATASET)

    session = _Session(_Sts(), _Control(), _Refused(SPANS))
    check = _by_name(_run(session, agent_endpoint=ARN))["spans"]
    assert check.status == FAIL
    assert check.fix == "check logs:StartQuery on aws/spans"


def test_a_hostile_refusal_cannot_reach_the_terminal_through_the_new_fix() -> None:
    # The permission in the fix comes out of the service's message, so it is written out like any
    # other text from the service: no raw escape sequence.
    hostile = _DENIED_DATASET.replace(
        "arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/ds-1",
        "arn:aws:x:\x1b[2J\x1b[31mPWNED",
    )
    session = _Session(_Sts(), _Denying(hostile), _Logs(SPANS))
    out = format_report(_run(session, dataset="agentcore:ds-1"))
    assert "\x1b" not in out
    assert "missing permission: bedrock-agentcore:GetDataset on arn:aws:x:\\x1b[2J" in out


def test_the_dataset_call_matches_the_real_service_model() -> None:
    # The fake above is hand-written. botocore's model is the oracle for what GetDataset takes, so
    # a wrong argument name fails here and not only against the service.
    session = pytest.importorskip("botocore.session").get_session()
    model = session.get_service_model("bedrock-agentcore-control")
    if "GetDataset" not in model.operation_names:
        pytest.skip("this botocore predates the datasets API")
    members = model.operation_model("GetDataset").input_shape.members
    assert {"datasetId", "datasetVersion"} <= set(members)


def test_without_a_region_the_checks_that_need_one_fail_and_say_to_give_one() -> None:
    """A custom endpoint and no region used to end in a NoRegionError traceback (exit 1)."""
    report = _run(
        _regionless_session(),
        region=None,
        agent_endpoint="https://agent.example.com",
        dataset="agentcore:ds-1",
        service_name="support_agent.DEFAULT",
    )
    checks = _by_name(report)
    assert checks["credentials"].status == OK
    assert checks["Experiments API"].status == OK
    for name in ("dataset", "spans"):
        assert checks[name].status == FAIL
        assert "region" in checks[name].detail
        assert checks[name].fix is not None and "--region" in checks[name].fix
        assert "StartQuery" not in checks[name].fix
    assert not report.ok


def test_a_runtime_arn_carries_its_own_region_so_none_is_needed() -> None:
    session = _regionless_session()
    report = _run(session, region=None, agent_endpoint=ARN, service_name="support_agent.DEFAULT")
    assert report.ok
    assert session.regions["bedrock-agentcore-control"] == "us-east-1"


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"agent_endpoint": "https://agent.example.com"},
    ],
)
def test_nothing_asks_for_a_region_that_no_check_uses(arguments: dict[str, str]) -> None:
    session = _regionless_session()
    report = _run(session, region=None, **arguments)
    assert report.ok
    assert session.requested == ["sts"]


def test_a_region_missing_from_the_api_client_says_to_give_one_not_to_check_access() -> None:
    """With --endpoint-url the Experiments API client needs a region too; create_client wraps it."""
    exceptions = pytest.importorskip("botocore.exceptions")

    def no_region() -> Any:
        try:
            raise exceptions.NoRegionError
        except exceptions.NoRegionError as cause:
            message = f"client setup problem (NoRegionError): {cause}"
            raise UsageError(message) from cause

    report = run_checks(
        api_factory=no_region,
        api_label="https://api.example.com",
        region=None,
        session=_regionless_session(),
        now=lambda: NOW,
        sleep=lambda _s: None,
    )
    check = _by_name(report)["Experiments API"]
    assert check.status == FAIL
    assert check.fix == "pass --region (or set OMNI_EXPERIMENTS_REGION)"


def test_a_local_dataset_needs_no_region(tmp_path: Any) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text('{"case_id": "a", "input": "hi"}\n', encoding="utf-8")
    session = _regionless_session()
    report = _run(session, region=None, dataset=str(path))
    assert report.ok
    assert "bedrock-agentcore-control" not in session.requested


def test_other_failures_to_make_a_client_keep_their_own_fix() -> None:
    """Only a missing region gets the region fix: any other error keeps the check's usual one."""

    class _NoSuchServiceError(Exception):  # botocore's UnknownServiceError, by name
        pass

    _NoSuchServiceError.__name__ = "UnknownServiceError"

    class _Broken(_Session):
        def client(self, name: str, region_name: str | None = None) -> Any:
            if name == "bedrock-agentcore-control":
                raise _NoSuchServiceError("Unknown service: 'bedrock-agentcore-control'")
            return super().client(name, region_name)

    broken = _Broken(_Sts(), _Control(), _Logs(SPANS))
    checks = _by_name(_run(broken, agent_endpoint=ARN, dataset="agentcore:ds-1"))
    assert checks["agent"].fix == "check the runtime ARN and its region"
    assert checks["dataset"].fix == "check the dataset id and its region"


def test_the_span_query_waits_until_it_completes() -> None:
    session = _session()
    logs = session.clients["logs"]
    assert isinstance(logs, _Logs)
    logs.polls = 3
    _run(session, agent_endpoint=ARN)
    assert logs.query["logGroupName"] == "aws/spans"
    assert logs.query["endTime"] - logs.query["startTime"] == 7 * 86400


def test_the_command_exits_three_when_not_ready(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def fake_run_checks(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return _run(_session(), agent_endpoint=ARN, service_name="support_agent")

    monkeypatch.setattr(cli.check_module, "run_checks", fake_run_checks)
    assert cli.main(["check", "--agent-endpoint", ARN, "--service-name", "support_agent"]) == 3
    out = capsys.readouterr().out
    assert "-> use one of: support_agent.DEFAULT (45 sessions)" in out
    assert seen["api_label"] == "https://cloudwatch-omni.us-east-1.api.aws"
    assert seen["region"] == "us-east-1"


def test_the_command_without_a_region_reports_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """F5: --endpoint-url and no region ended in a traceback and exit 1, the code of a failed gate.

    The Experiments API client is the real one (it fails before any network call, with no region);
    only the boto3 session the other checks use is replaced.
    """
    boto3 = pytest.importorskip("boto3")
    pytest.importorskip("botocore")
    monkeypatch.setattr(boto3, "Session", _regionless_session)
    code = cli.main(
        [
            "check",
            "--endpoint-url",
            "https://api.example.com",
            "--agent-endpoint",
            "https://agent.example.com",
            "--dataset",
            "agentcore:ds-1",
        ]
    )
    out = capsys.readouterr().out
    assert code == 3
    assert out.count("-> pass --region (or set OMNI_EXPERIMENTS_REGION)") == 2
    assert "FAIL  Experiments API" in out
    assert "FAIL  dataset" in out
    assert "has access to Experiments" not in out
    assert "not ready" in out


# ------------------------------------------------- scoring with the caller's own credentials


def test_scoring_is_checked_with_a_builtin_when_no_evaluators_are_given() -> None:
    session = _session()
    report = _run(session, agent_endpoint=ARN)
    assert _by_name(report)["scoring Builtin.Helpfulness"].status == OK
    data_plane = session.clients["bedrock-agentcore"]
    # One Evaluate call with an empty span: refused as invalid, so nothing is scored.
    assert data_plane.calls == [
        {"evaluatorId": "Builtin.Helpfulness", "evaluationInput": {"sessionSpans": [{}]}}
    ]
    assert session.regions["bedrock-agentcore"] == "us-east-1"


def test_each_given_evaluator_is_checked_once() -> None:
    session = _session()
    session.clients["bedrock-agentcore-control"].custom_evaluators.add("tone-1234567890")
    report = _run(
        session,
        agent_endpoint=ARN,
        evaluators=["Builtin.Correctness", "tone-1234567890", "Builtin.Correctness"],
    )
    names = [c.name for c in report.checks if c.name.startswith("scoring")]
    assert names == ["scoring Builtin.Correctness", "scoring tone-1234567890"]
    assert report.ok


def test_without_an_agent_or_evaluators_scoring_is_not_checked() -> None:
    report = _run(_session())
    assert not [c for c in report.checks if c.name.startswith("scoring")]


def test_a_refused_get_evaluator_fails_with_both_permissions_and_the_hosted_note() -> None:
    session = _session()
    session.clients["bedrock-agentcore-control"].denied_evaluators.add("Builtin.Helpfulness")
    report = _run(session, agent_endpoint=ARN)
    check = _by_name(report)["scoring Builtin.Helpfulness"]
    assert not report.ok
    assert check.status == FAIL
    assert "bedrock-agentcore:GetEvaluator" in check.detail
    assert check.fix is not None
    assert "bedrock-agentcore:GetEvaluator and bedrock-agentcore:Evaluate" in check.fix
    assert '"Client-side runs" in docs/permissions.md' in check.fix
    assert "hosted run" in check.fix
    # Evaluate is not asked once the lookup is refused.
    assert session.clients["bedrock-agentcore"].calls == []


def test_a_refused_evaluate_fails_with_both_permissions() -> None:
    session = _session()
    session.clients["bedrock-agentcore"] = _DataPlane("AccessDeniedException")
    report = _run(session, agent_endpoint=ARN)
    check = _by_name(report)["scoring Builtin.Helpfulness"]
    assert check.status == FAIL
    assert "bedrock-agentcore:Evaluate" in check.detail
    assert check.fix is not None
    assert "bedrock-agentcore:GetEvaluator and bedrock-agentcore:Evaluate" in check.fix


def test_an_evaluator_that_does_not_exist_says_to_check_the_id() -> None:
    report = _run(_session(), agent_endpoint=ARN, evaluators=["Typo.A"])
    check = _by_name(report)["scoring Typo.A"]
    assert check.status == FAIL
    assert check.fix == "check the evaluator id and its region"


def test_an_evaluate_answer_that_says_nothing_is_a_note() -> None:
    session = _session()
    session.clients["bedrock-agentcore"] = _DataPlane("ThrottlingException")
    report = _run(session, agent_endpoint=ARN)
    check = _by_name(report)["scoring Builtin.Helpfulness"]
    assert check.status == NOTE
    assert check.detail.startswith("could not check bedrock-agentcore:Evaluate")
    assert report.ok


def test_the_cli_passes_evaluators_to_the_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_run_checks(**kwargs: Any) -> Any:
        seen.update(kwargs)
        from omni_experiments.check import CheckReport

        return CheckReport()

    monkeypatch.setattr(cli.check_module, "run_checks", fake_run_checks)
    cli.main(["check", "--evaluators", "Builtin.Helpfulness, tone-1 ,"])
    assert seen["evaluators"] == ["Builtin.Helpfulness", "tone-1"]


def test_a_get_evaluator_answer_that_says_nothing_is_a_note_not_a_permission_fail() -> None:
    session = _session()
    session.clients["bedrock-agentcore-control"].throttled_evaluators.add("Builtin.Helpfulness")
    report = _run(session, agent_endpoint=ARN)
    check = _by_name(report)["scoring Builtin.Helpfulness"]
    assert check.status == NOTE
    assert check.detail.startswith("could not check bedrock-agentcore:GetEvaluator")
    assert report.ok
    assert session.clients["bedrock-agentcore"].calls == []


def test_a_missing_region_for_scoring_says_to_give_one() -> None:
    exceptions = pytest.importorskip("botocore.exceptions")

    class _NoRegionControl(_Control):
        def get_evaluator(self, evaluatorId: str) -> dict[str, str]:  # noqa: N803
            raise exceptions.NoRegionError

    session = _session()
    session.clients["bedrock-agentcore-control"] = _NoRegionControl()
    report = _run(session, evaluators=["Builtin.Helpfulness"])
    check = _by_name(report)["scoring Builtin.Helpfulness"]
    assert check.status == FAIL
    assert check.fix == "pass --region (or set OMNI_EXPERIMENTS_REGION)"


def test_evaluators_asked_for_without_a_region_say_to_give_one() -> None:
    session = _regionless_session()
    report = _run(session, region=None, evaluators=["Builtin.Helpfulness"])
    check = _by_name(report)["scoring Builtin.Helpfulness"]
    assert check.status == FAIL
    assert check.fix == "pass --region (or set OMNI_EXPERIMENTS_REGION)"


# ------------------------------------------------------------------------------ --local


def _span_line(trace_id: str, span_id: str, session_id: str, service: str = "agent") -> str:
    def kv(attrs: dict[str, str]) -> list[dict[str, Any]]:
        return [{"key": k, "value": {"stringValue": v}} for k, v in attrs.items()]

    return json.dumps(
        {
            "resourceSpans": [
                {
                    "resource": {"attributes": kv({"service.name": service})},
                    "scopeSpans": [
                        {
                            "scope": {"name": "strands.telemetry"},
                            "spans": [
                                {
                                    "traceId": trace_id,
                                    "spanId": span_id,
                                    "name": "invoke_agent",
                                    "attributes": kv({"session.id": session_id}),
                                }
                            ],
                        }
                    ],
                }
            ]
        }
    )


class _NoLogs(_Logs):
    def start_query(self, **_kwargs: Any) -> Any:
        raise AssertionError("local mode queried CloudWatch")


def _local_session() -> _Session:
    return _Session(_Sts(), _Control(), _NoLogs({}))


@pytest.fixture
def omni_root(tmp_path: Path) -> Path:
    (tmp_path / ".omni").mkdir()
    (tmp_path / "cases.jsonl").write_text('{"case_id": "c1", "input": "hi"}\n')
    return tmp_path


@pytest.fixture
def listening() -> Iterator[str]:
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    yield f"http://127.0.0.1:{server.getsockname()[1]}/invoke"
    server.close()


def _write_spans(root: Path, *lines: str) -> None:
    (root / ".omni" / "traces.jsonl").write_text("".join(line + "\n" for line in lines))


def test_local_spans_in_the_omni_folder_are_counted(omni_root: Path, listening: str) -> None:
    _write_spans(
        omni_root,
        _span_line("a" * 32, "1" * 16, "s-1"),
        _span_line("a" * 32, "2" * 16, "s-1"),
        "not json",
        _span_line("b" * 32, "3" * 16, "s-2", service="tools"),
    )
    report = run_local_checks(
        omni_root, agent_endpoint=listening, dataset="cases.jsonl", session=_local_session()
    )
    checks = _by_name(report)
    assert report.ok
    assert [c.name for c in report.checks] == ["workspace", "agent", "dataset", "spans"]
    assert checks["spans"].status == OK
    assert checks["spans"].detail == (
        ".omni/traces.jsonl: 3 spans in 2 traces, 2 sessions; service.name agent, tools"
    )
    assert checks["agent"].detail == f"{listening} is listening (nothing was sent)"
    assert checks["dataset"].detail == "cases.jsonl: 1 cases"
    assert report.next_command == (
        "experiments run --local \\\n"
        "  --dataset cases.jsonl \\\n"
        f"  --agent-endpoint {listening} \\\n"
        "  --evaluator <FILE.py:CLASS or evaluator id>"
    )


def test_local_mode_never_calls_cloudwatch_or_the_service(omni_root: Path) -> None:
    # The service.name of `run --local` ('local') is a label there: spans are matched by trace.
    _write_spans(omni_root, _span_line("a" * 32, "1" * 16, "s-1"))
    session = _local_session()
    report = run_local_checks(
        omni_root, service_name="local", evaluators=["Builtin.Helpfulness"], session=session
    )
    checks = _by_name(report)
    assert report.ok
    assert "logs" not in session.regions
    assert checks["credentials"].status == OK
    assert checks["scoring Builtin.Helpfulness"].status == OK
    assert "None has service.name 'local', which is fine" in checks["spans"].detail
    # No --agentcore-region on check: the session's region, else us-east-1, as run --local.
    assert session.regions["bedrock-agentcore"] == "us-east-1"


@pytest.mark.parametrize("content", [None, "", "\n{}\n"])
def test_no_spans_fail_when_agentcore_evaluators_need_them(
    omni_root: Path, content: str | None
) -> None:
    if content is not None:
        (omni_root / ".omni" / "traces.jsonl").write_text(content)
    report = run_local_checks(
        omni_root, evaluators=["Builtin.Helpfulness"], session=_local_session()
    )
    spans = _by_name(report)["spans"]
    assert not report.ok
    assert spans.status == FAIL
    assert spans.detail == (
        "no .omni/traces.jsonl" if content is None else ".omni/traces.jsonl has no spans"
    )
    assert spans.fix is not None
    assert "aren't reaching the CloudWatch Omni extension's collector" in spans.fix
    assert ".env.omni" in spans.fix


def test_no_spans_are_a_note_with_code_evaluators_only(omni_root: Path) -> None:
    def no_aws() -> Any:
        raise AssertionError("code evaluators need no AWS")

    report = run_local_checks(omni_root, evaluators=["evals/c.py:Correctness"], session=no_aws)
    checks = _by_name(report)
    assert report.ok
    assert checks["spans"].status == NOTE
    assert "only AgentCore evaluators need the agent's spans" in checks["spans"].detail
    assert checks["evaluator evals/c.py:Correctness"].status == NOTE
    assert "credentials" not in checks


def test_local_refuses_what_a_local_run_refuses(omni_root: Path, tmp_path: Path) -> None:
    report = run_local_checks(omni_root, agent_endpoint=ARN, dataset="agentcore:ds-1@1")
    checks = _by_name(report)
    assert checks["agent"].status == FAIL and "over HTTP" in (checks["agent"].fix or "")
    assert checks["dataset"].status == FAIL and "dataset file" in (checks["dataset"].fix or "")
    outside = run_local_checks(omni_root, dataset="../elsewhere.jsonl")
    assert "outside the workspace root" in _by_name(outside)["dataset"].detail
    assert report.next_command is None


def test_a_stopped_local_agent_fails(omni_root: Path) -> None:
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    report = run_local_checks(omni_root, agent_endpoint=f"http://127.0.0.1:{port}/invoke")
    agent = _by_name(report)["agent"]
    assert agent.status == FAIL
    assert "isn't reachable" in agent.detail


def test_a_local_scoring_refusal_is_reported(omni_root: Path) -> None:
    session = _local_session()
    session.clients["sts"] = _Sts(fail=True)
    report = run_local_checks(omni_root, evaluators=["Builtin.Helpfulness"], session=session)
    checks = _by_name(report)
    assert checks["credentials"].status == FAIL
    assert "AgentCore evaluators need AWS credentials" in (checks["credentials"].fix or "")
    assert "scoring Builtin.Helpfulness" not in checks


@pytest.mark.parametrize("flag", [["--local"], []])
def test_the_command_checks_the_workspace_in_local_mode(
    omni_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: list[str],
) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("check --local called AWS or the service")

    monkeypatch.setattr(cli.check_module, "run_checks", refuse)
    monkeypatch.setattr(cli, "create_client", refuse)
    if not flag:
        monkeypatch.setenv("OMNI_EXPERIMENTS_MODE", "local")
    monkeypatch.chdir(omni_root)
    code = cli.main(["check", *flag, "--service-name", "local", "--dataset", "cases.jsonl"])
    out = capsys.readouterr().out
    assert code == 0
    assert "note  spans" in out
    assert "aws/spans" not in out
    assert "-> the agent's spans aren't reaching the CloudWatch Omni extension's collector" in out


def test_the_local_command_needs_the_workspace_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.main(["check", "--local"]) == 3
    assert "no .omni folder" in capsys.readouterr().err


def test_local_span_summary_skips_malformed_exports(tmp_path: Path) -> None:
    from omni_experiments.omni_spans import summarize_spans

    (tmp_path / "traces.jsonl").write_text(
        '{"resourceSpans": ["x", {"scopeSpans": [3, {"spans": ["y"]}]}]}\n'
    )
    summary = summarize_spans(tmp_path / "traces.jsonl")
    assert summary is not None and summary.spans == 0
