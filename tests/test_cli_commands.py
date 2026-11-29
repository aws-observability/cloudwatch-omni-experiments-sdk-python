# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``experiments start / wait / get / list / stop / delete / delete-run / update``.

Each test hands the command a fake API through ``cli._build_api``, the same seam the ``run``
tests use, so what is under test is flags, output and exit codes.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import pytest

from omni_experiments import ApiError, UsageError, cli, manage, render
from omni_experiments.errors import EXIT_DID_NOT_FINISH, EXIT_USAGE

from .fake_api import FakeExperimentsApi, HostedScript
from .helpers import ROLE, config_of, typed_create

ARN = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent-AbC123"
ENDPOINT_ARN = ARN + "/runtime-endpoint/DEFAULT"
HOSTED = {"agentCoreRuntime": {"endpointArn": ENDPOINT_ARN}}
HOSTED_DATASET = {"source": "AGENTCORE", "id": "ds-1", "version": "1"}
RULE_JSON = json.dumps({"minPassRate": 0.5, "evaluators": [{"evaluatorId": "E1", "minScore": 0.7}]})
FAST = ["--poll-seconds", "0.001"]
EVALUATORS: list[dict[str, Any]] = [{"evaluatorId": "E1", "ratingScale": "NUMERIC"}]


def target(service: str = "svc", definition: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "serviceName": service,
        "environment": "beta",
        "definition": definition or {"agentCoreRuntime": {"runtimeArn": ARN}},
    }


HTTPS_TARGET = target(definition={"httpsEndpoint": {"baseUrl": "https://agent.example.com"}})


def make(api: FakeExperimentsApi, name: str = "release-gate", **overrides: Any) -> str:
    request: dict[str, Any] = {
        "name": name,
        "target": target(),
        "resultsLogGroup": "/aws/cloudwatch/results",
        "traceLogGroups": ["/aws/bedrock-agentcore/runtimes/agent-AbC123-DEFAULT"],
    }
    request.update(overrides)
    return str(api.create_experiment(**typed_create(request))["experiment"]["experimentId"])


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeExperimentsApi:
    fake = FakeExperimentsApi()
    monkeypatch.setattr(cli, "_build_api", lambda _args: fake)
    return fake


def run_cli(*argv: str) -> int:
    return cli.main(list(argv))


# ----------------------------------------------------------------------------------- start


class TestStart:
    def test_it_starts_a_run_and_says_how_to_wait_or_stop(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert (
            run_cli(
                "start",
                "--dataset",
                "agentcore:ds-1@1",
                "--evaluators",
                "E1",
                "--experiment",
                "release-gate",
                "--agent-endpoint",
                ARN,
            )
            == 0
        )
        out, err = capsys.readouterr()
        (run,) = api.list_experiment_runs(experimentId=exp)["items"]
        assert f"started run {run['runId']} in experiment {exp} (RUNNING)" in out
        assert f"experiments wait {exp} {run['runId']}" in out
        assert f"experiments stop {exp} {run['runId']}" in out
        assert "[hosted run] started" in err

    def test_json_output_names_the_ids(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert (
            run_cli(
                "start",
                "--dataset",
                "agentcore:ds-1@1",
                "--evaluators",
                "E1",
                "--experiment",
                exp,
                "--agent-endpoint",
                ARN,
                "--output",
                "json",
            )
            == 0
        )
        body = json.loads(capsys.readouterr().out)
        assert body["experiment_id"] == exp and body["run_id"].startswith("run-")
        assert body["status"] == "RUNNING"

    def test_every_start_names_its_dataset(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # The dataset is the run's, so --dataset is required whether or not start creates.
        make(api)
        argv = [
            "start",
            "--evaluators",
            "E1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
        ]
        with pytest.raises(SystemExit) as stopped:
            run_cli(*argv)
        assert stopped.value.code == EXIT_USAGE
        assert "--dataset" in capsys.readouterr().err
        assert [op for op, _ in api.calls] == ["CreateExperiment"]  # only make()'s

    @pytest.mark.parametrize(
        ("dataset", "message"),
        [("cases.jsonl", "needs an AgentCore dataset"), ("agentcore:ds-1@DRAFT", "not DRAFT")],
    )
    def test_a_dataset_a_hosted_run_cannot_use_is_exit_three_before_anything_is_created(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        dataset: str,
        message: str,
    ) -> None:
        argv = [
            "start", "--dataset", dataset, "--evaluators", "E1", "--experiment", "new-gate",
            "--agent-endpoint", ARN, *CREATE_FLAGS,
        ]  # fmt: skip
        assert run_cli(*argv) == 3
        assert message in capsys.readouterr().err
        assert api.calls == []

    def test_runs_of_one_experiment_may_start_different_datasets(
        self, api: FakeExperimentsApi
    ) -> None:
        exp = make(api)
        for dataset in ("agentcore:ds-smoke@1", "agentcore:ds-full@2"):
            argv = [
                "start", "--dataset", dataset, "--evaluators", "E1", "--experiment", exp,
                "--agent-endpoint", ARN,
            ]  # fmt: skip
            assert run_cli(*argv) == 0
        sent = [req["dataset"] for op, req in api.calls if op == "StartExperimentRun"]
        assert sent == [
            {"source": "AGENTCORE", "id": "ds-smoke", "version": "1"},
            {"source": "AGENTCORE", "id": "ds-full", "version": "2"},
        ]

    def test_the_flags_reach_the_request(self, api: FakeExperimentsApi) -> None:
        make(api)
        argv = [
            "start", "--evaluators", "E1", "--experiment", "release-gate", "--agent-endpoint", ARN,
            "--dataset", "agentcore:ds-1@4", "--rule", RULE_JSON, "--metadata", "gitCommit=abc",
            "--request-template", '{"prompt": "{{turn.input}}"}', "--service-name", "svc",
        ]  # fmt: skip
        assert run_cli(*argv) == 0
        sent = next(req for op, req in api.calls if op == "StartExperimentRun")
        assert sent["dataset"] == {"source": "AGENTCORE", "id": "ds-1", "version": "4"}
        assert sent["metadata"] == {"gitCommit": "abc"}
        assert sent["rule"]["gates"] == [{"metric": {"passRate": {}}, "bound": {"min": 0.5}}]
        assert sent["target"] == {
            "agentCoreRuntime": {
                "endpointArn": ENDPOINT_ARN,
                "requestTemplate": '{"prompt": "{{turn.input}}"}',
            }
        }

    def test_a_dataset_name_reaches_the_request_and_the_run(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        argv = [
            "start", "--dataset", "agentcore:ds-1@1", "--dataset-name", "golden",
            "--evaluators", "E1", "--experiment", exp, "--agent-endpoint", ARN,
        ]  # fmt: skip
        assert run_cli(*argv) == 0
        sent = next(req for op, req in api.calls if op == "StartExperimentRun")
        assert sent["dataset"] == {
            "source": "AGENTCORE",
            "id": "ds-1",
            "name": "golden",
            "version": "1",
        }
        (row,) = api.list_experiment_runs(experimentId=exp)["items"]
        capsys.readouterr()
        assert run_cli("get", exp, row["runId"]) == 0
        assert "dataset AGENTCORE ds-1" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("script", "code", "first_line"),
        [
            (HostedScript(polls=2, score=0.9), 0, "PASSED"),
            (HostedScript(polls=2, score=0.1), 1, "FAILED"),
            (HostedScript(polls=2, ends_as="DID_NOT_FINISH", detail="no"), 2, "DID NOT FINISH"),
        ],
    )
    def test_wait_exits_on_the_verdict_with_the_verdict_first(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        script: HostedScript,
        code: int,
        first_line: str,
    ) -> None:
        api.hosted = script
        make(api)
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON, "--wait", *FAST) == code
        out, err = capsys.readouterr()
        assert out.splitlines()[0].startswith(first_line)
        assert "RUNNING" in err  # progress was shown while it ran

    def test_wait_shows_progress_only_when_it_changes(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=6, cases=6)
        make(api)
        run_cli(
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
            "--wait",
            *FAST,
        )
        lines = [ln for ln in capsys.readouterr().err.splitlines() if "sessions done" in ln]
        assert len(lines) == len(set(lines)) and len(lines) >= 3

    def test_the_finished_run_is_summarised_after_the_verdict(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1, cases=4)
        make(api)
        run_cli(
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
            "--rule",
            RULE_JSON,
            "--wait",
        )
        out = capsys.readouterr().out
        assert "cases: 4 total, 4 passed" in out and "pass rate 100%" in out
        assert "E1: avg 0.90, min 0.90, max 0.90, 4 scored" in out

    def test_a_timeout_leaves_the_run_going_and_exits_two(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=100_000)
        exp = make(api)
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
            "--wait",
        ]
        assert run_cli(*argv, "--poll-seconds", "0.01", "--timeout-seconds", "0.05") == 2
        err = capsys.readouterr().err
        assert "gave up waiting" in err and "experiments wait" in err
        (run,) = api.list_experiment_runs(experimentId=exp)["items"]
        assert run["status"] == "RUNNING"

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            (["--agent-endpoint", "https://agent.example.com"], "AgentCore Runtime ARN"),
            (["--agent-endpoint", ARN, "--request-template", "not json"], "not JSON"),
            (["--agent-endpoint", ARN, "--request-template", "[1]"], "must be a JSON object"),
            (["--agent-endpoint", ARN, "--metadata", "no-equals"], "key=value"),
        ],
    )
    def test_bad_input_is_exit_three_and_starts_nothing(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        extra: list[str],
        message: str,
    ) -> None:
        exp = make(api)
        assert (
            run_cli(
                "start",
                "--dataset",
                "agentcore:ds-1@1",
                "--evaluators",
                "E1",
                "--experiment",
                "release-gate",
                *extra,
            )
            == 3
        )
        assert message in capsys.readouterr().err
        assert api.list_experiment_runs(experimentId=exp)["items"] == []

    @pytest.mark.parametrize(
        "flags",
        [
            ["--poll-seconds", "0"],
            ["--poll-seconds", "-3"],
            ["--poll-seconds", "nan"],
            ["--poll-seconds", "inf"],
            ["--timeout-seconds", "0"],
            ["--timeout-seconds", "nan"],
        ],
    )
    def test_a_bad_wait_setting_is_refused_before_a_run_is_started(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str], flags: list[str]
    ) -> None:
        exp = make(api)
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
            *flags,
        ]
        assert run_cli(*argv) == 3
        assert "must be a number above 0" in capsys.readouterr().err
        assert api.list_experiment_runs(experimentId=exp)["items"] == []  # nothing was started
        assert "StartExperimentRun" not in {op for op, _ in api.calls}

    def test_an_experiment_that_cannot_be_hosted_says_why(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api, target=HTTPS_TARGET)
        assert (
            run_cli(
                "start",
                "--dataset",
                "agentcore:ds-1@1",
                "--evaluators",
                "E1",
                "--experiment",
                "release-gate",
                "--agent-endpoint",
                ARN,
            )
            == 3
        )
        assert "httpsEndpoint target" in capsys.readouterr().err

    def test_a_failed_start_prints_the_note_about_a_run_that_may_exist(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        make(api)
        api.fail_next["StartExperimentRun"] = [ApiError("ServiceUnavailableException", "x")] * 8
        monkeypatch.setattr("time.sleep", lambda _s: None)
        assert (
            run_cli(
                "start",
                "--dataset",
                "agentcore:ds-1@1",
                "--evaluators",
                "E1",
                "--experiment",
                "release-gate",
                "--agent-endpoint",
                ARN,
            )
            == 3
        )
        err = capsys.readouterr().err
        assert "may have been started" in err and "experiments list" in err


class TestPermissionHints:
    def test_a_denied_start_prints_the_missing_permission_as_a_hint(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        denied = (
            "User: x is not authorized to perform: bedrock-agentcore:StartBatchEvaluation "
            "on resource: arn:aws:bedrock-agentcore:us-east-1:1:dataset/ds-1"
        )
        api.fail_next["StartExperimentRun"] = [ApiError("AccessDeniedException", denied)]
        assert (
            run_cli(
                "start",
                "--dataset",
                "agentcore:ds-1@1",
                "--evaluators",
                "E1",
                "--experiment",
                "release-gate",
                "--agent-endpoint",
                ARN,
            )
            == 3
        )
        err = capsys.readouterr().err
        assert "error: AccessDeniedException" in err
        assert "hint: Missing permission: bedrock-agentcore:StartBatchEvaluation on arn:" in err
        assert 'Permissions for hosted runs" in docs/permissions.md' in err

    def test_a_role_the_service_cannot_assume_prints_the_trust_policy_hint(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        message = (
            "EXECUTION_ROLE_NOT_ASSUMABLE: the service couldn't assume executionRoleArn "
            "arn:aws:iam::111122223333:role/runner. Its trust policy must allow sts:AssumeRole"
        )
        api.fail_next["StartExperimentRun"] = [ApiError("AccessDeniedException", message)]
        assert (
            run_cli(
                "start",
                "--dataset",
                "agentcore:ds-1@1",
                "--evaluators",
                "E1",
                "--experiment",
                "release-gate",
                "--agent-endpoint",
                ARN,
            )
            == 3
        )
        err = capsys.readouterr().err
        assert f"error: AccessDeniedException: {message}" in err
        hint = next(line for line in err.splitlines() if line.startswith("hint:"))
        assert "trust policy" in hint and "aws:SourceArn" in hint
        assert "your own permissions" not in hint and "Missing permission" not in hint

    def test_a_create_refused_for_identity_center_credentials_gets_the_hint_too(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # The refusal comes from the create, not from start_run, so main() adds the hint.
        message = "EXECUTION_ROLE_REQUIRED: executionRoleArn is required when the caller signs in with IAM Identity Center"
        api.fail_next["CreateExperiment"] = [ApiError("ValidationException", message)]
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            *CREATE_FLAGS,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON) == 3
        err = capsys.readouterr().err
        assert "error: ValidationException: EXECUTION_ROLE_REQUIRED" in err
        hint = next(line for line in err.splitlines() if line.startswith("hint:"))
        assert "IAM Identity Center" in hint and "--execution-role-arn" in hint
        assert "does not set one yet" not in hint

    def test_a_denied_runtime_check_on_create_says_the_runtime_may_be_missing(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        message = (
            f"TARGET_RUNTIME_CHECK_DENIED: {ROLE} was denied bedrock-agentcore:GetAgentRuntime on "
            f"{ARN}, or the runtime doesn't exist in this account and Region"
        )
        api.fail_next["CreateExperiment"] = [ApiError("AccessDeniedException", message)]
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            *CREATE_FLAGS,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON) == 3
        err = capsys.readouterr().err
        assert "error: AccessDeniedException: TARGET_RUNTIME_CHECK_DENIED" in err
        hint = next(line for line in err.splitlines() if line.startswith("hint:"))
        assert "runtime ARN first" in hint and "bedrock-agentcore:GetAgentRuntime" in hint

    def test_a_denied_endpoint_on_start_says_the_endpoint_may_be_missing(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        message = (
            f"TARGET_ENDPOINT_DENIED: AgentCore denied GetAgentRuntimeEndpoint on {ARN}/"
            "runtime-endpoint/DEFAULT (denied), or the endpoint doesn't exist in this account and Region"
        )
        api.fail_next["StartExperimentRun"] = [ApiError("AccessDeniedException", message)]
        assert (
            run_cli(
                "start",
                "--dataset",
                "agentcore:ds-1@1",
                "--evaluators",
                "E1",
                "--experiment",
                "release-gate",
                "--agent-endpoint",
                ARN,
            )
            == 3
        )
        err = capsys.readouterr().err
        hint = next(line for line in err.splitlines() if line.startswith("hint:"))
        assert "endpoint ARN first" in hint and "bedrock-agentcore:GetAgentRuntimeEndpoint" in hint
        assert "Missing permission" not in hint

    def test_a_retryable_role_failure_gets_no_hint_beyond_its_own_message(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        make(api)
        message = "The service couldn't assume the experiment's executionRoleArn right now (Throttling). Retry the request with the same clientToken"
        api.fail_next["StartExperimentRun"] = [ApiError("ServiceUnavailableException", message)] * 8
        monkeypatch.setattr("time.sleep", lambda _s: None)
        assert (
            run_cli(
                "start",
                "--dataset",
                "agentcore:ds-1@1",
                "--evaluators",
                "E1",
                "--experiment",
                "release-gate",
                "--agent-endpoint",
                ARN,
            )
            == 3
        )
        assert "hint:" not in capsys.readouterr().err

    def test_another_failed_start_prints_no_hint(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        api.fail_next["StartExperimentRun"] = [ApiError("ValidationException", "bad")]
        assert (
            run_cli(
                "start",
                "--dataset",
                "agentcore:ds-1@1",
                "--evaluators",
                "E1",
                "--experiment",
                "release-gate",
                "--agent-endpoint",
                ARN,
            )
            == 3
        )
        assert "hint:" not in capsys.readouterr().err

    def test_a_run_that_ends_on_a_late_denial_shows_the_detail_and_the_likely_cause(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        detail = "User: x is not authorized to perform: bedrock-agentcore:GetDataset on resource: r"
        api.hosted = HostedScript(polls=2, ends_as="DID_NOT_FINISH", detail=detail)
        make(api)
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
            "--wait",
            *FAST,
        ]
        assert run_cli(*argv) == 2
        out = capsys.readouterr().out.splitlines()
        assert out[0] == f"DID NOT FINISH (RUNNER_FAILED): {detail}"
        assert out[1].startswith(
            "Likely cause: a missing permission (bedrock-agentcore:GetDataset on r)"
        )

    def test_a_run_that_ends_for_another_reason_only_gets_the_pointer(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=2, ends_as="DID_NOT_FINISH", detail="no spans")
        make(api)
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
            "--wait",
            *FAST,
        ]
        assert run_cli(*argv) == 2
        out = capsys.readouterr().out
        assert "Likely cause" not in out and "If a permission is missing" in out

    def test_a_run_that_finishes_has_no_hint(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=2, score=0.9)
        make(api)
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
            "--rule",
            RULE_JSON,
        ]
        assert run_cli(*argv, "--wait", *FAST) == 0
        assert "permission" not in capsys.readouterr().out


# ------------------------------------------------------------------------------------ wait


CREATE_FLAGS_WITHOUT_ROLE = [
    "--service-name", "svc", "--environment", "beta",
    "--trace-log-group", "/aws/bedrock-agentcore/runtimes/agent-AbC123-DEFAULT",
]  # fmt: skip
CREATE_FLAGS = [*CREATE_FLAGS_WITHOUT_ROLE, "--execution-role-arn", ROLE]


class TestStartCreatesTheExperiment:
    def test_a_missing_experiment_is_created_and_the_run_started(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            *CREATE_FLAGS,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON) == 0
        out, err = capsys.readouterr()
        (made,) = (req for op, req in api.calls if op == "CreateExperiment")
        assert made["name"] == "new-gate" and made["experimentType"] == "DATASET"
        config = config_of(made)
        assert "dataset" not in config  # each run names its own
        (started,) = (req for op, req in api.calls if op == "StartExperimentRun")
        assert started["dataset"] == HOSTED_DATASET
        assert config["traceLogGroups"] == ["/aws/bedrock-agentcore/runtimes/agent-AbC123-DEFAULT"]
        assert config["resultsLogGroup"] == "/aws/cloudwatch/experiments/results"  # the default
        assert config["executionRoleArn"] == ROLE
        assert "[hosted run] created experiment exp-" in err and "(new-gate)" in err
        assert "started run run-" in out

    def test_the_second_start_uses_the_experiment_the_first_created(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            *CREATE_FLAGS,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON) == 0
        capsys.readouterr()
        assert run_cli(*argv, "--rule", RULE_JSON) == 0
        assert "created experiment" not in capsys.readouterr().err
        assert len([1 for op, _ in api.calls if op == "CreateExperiment"]) == 1

    # ------------------------------------------------ the results log group of an existing experiment

    _CUSTOM_GROUP = "/aws/cloudwatch/experiments/custom"

    def _start_args(self, *extra: str) -> list[str]:
        return [
            "start", "--dataset", "agentcore:ds-1@1", "--experiment", "new-gate",
            "--agent-endpoint", ARN, *CREATE_FLAGS, "--evaluators", "E1", *extra,
        ]  # fmt: skip

    def test_starting_again_without_the_flag_keeps_an_experiment_on_a_custom_group(
        self, api: FakeExperimentsApi
    ) -> None:
        # The flag has no default of its own any more: leaving it out is not "the default group",
        # so an experiment created on another group is not refused on its second start.
        assert run_cli(*self._start_args("--results-log-group", self._CUSTOM_GROUP)) == 0
        assert run_cli(*self._start_args()) == 0
        creates = [req for op, req in api.calls if op == "CreateExperiment"]
        assert len(creates) == 1
        assert config_of(creates[0])["resultsLogGroup"] == self._CUSTOM_GROUP
        assert len([1 for op, _ in api.calls if op == "StartExperimentRun"]) == 2

    def test_starting_again_with_the_same_group_named_is_fine(
        self, api: FakeExperimentsApi
    ) -> None:
        argv = self._start_args("--results-log-group", self._CUSTOM_GROUP)
        assert run_cli(*argv) == 0
        assert run_cli(*argv) == 0
        assert len([1 for op, _ in api.calls if op == "CreateExperiment"]) == 1

    def test_a_group_other_than_the_experiments_is_exit_three_and_starts_nothing(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run_cli(*self._start_args("--results-log-group", self._CUSTOM_GROUP)) == 0
        capsys.readouterr()
        started = len([1 for op, _ in api.calls if op == "StartExperimentRun"])
        other = "/aws/cloudwatch/experiments/other"
        assert run_cli(*self._start_args("--results-log-group", other)) == 3
        err = capsys.readouterr().err
        assert f"writes its results to {self._CUSTOM_GROUP}, not {other}" in err
        assert len([1 for op, _ in api.calls if op == "StartExperimentRun"]) == started

    def test_trace_log_groups_can_be_given_more_than_once_and_evaluators_go_on_the_run(
        self, api: FakeExperimentsApi
    ) -> None:
        argv = [
            "start", "--dataset", "agentcore:ds-1@1", "--experiment", "new-gate", "--agent-endpoint", ARN, *CREATE_FLAGS,
            "--trace-log-group", "aws/spans", "--evaluators", "E2,E3", "--rule", RULE_JSON,
            "--results-log-group", "/aws/cloudwatch/mine",
        ]  # fmt: skip
        assert run_cli(*argv) == 0
        (made,) = (req for op, req in api.calls if op == "CreateExperiment")
        config = config_of(made)
        assert config["traceLogGroups"][-1] == "aws/spans" and len(config["traceLogGroups"]) == 2
        assert "evaluators" not in made
        assert config["resultsLogGroup"] == "/aws/cloudwatch/mine"
        (started,) = (req for op, req in api.calls if op == "StartExperimentRun")
        assert started["evaluators"] == [
            {"evaluatorId": "E1", "ratingScale": "NUMERIC"},
            {"evaluatorId": "E2"},
            {"evaluatorId": "E3"},
        ]

    @pytest.mark.parametrize(
        ("flags", "missing"),
        [
            (["--execution-role-arn", ROLE], "--service-name, --environment, --trace-log-group"),
            (["--trace-log-group", "aws/spans"], "--service-name, --environment"),
            (["--environment", "beta"], "--service-name, --trace-log-group"),
        ],
    )
    def test_some_create_flags_without_the_rest_is_exit_three_and_calls_nothing(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        flags: list[str],
        missing: str,
    ) -> None:
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            *flags,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON) == 3
        assert missing in capsys.readouterr().err
        assert api.calls == []

    @pytest.mark.parametrize("flags", [CREATE_FLAGS, []])
    def test_a_start_needs_a_rule_or_evaluators_with_or_without_creating(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str], flags: list[str]
    ) -> None:
        make(api)
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
            *flags,
        ]
        assert run_cli(*argv) == 3
        assert "pass --rule or --evaluators: the run declares" in capsys.readouterr().err
        assert [op for op, _ in api.calls] == ["CreateExperiment"]  # only make()'s

    def test_evaluators_are_a_run_flag_and_do_not_ask_for_the_create_flags(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            "--evaluators",
            "E1",
        ]
        assert run_cli(*argv) == 3
        assert "no experiment named 'new-gate'" in capsys.readouterr().err

    def test_a_runtime_the_service_cannot_find_is_exit_three_and_starts_nothing(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.known_runtimes = set()
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            *CREATE_FLAGS,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON) == 3
        assert "TARGET_RUNTIME_NOT_FOUND" in capsys.readouterr().err
        assert [op for op, _ in api.calls if op == "StartExperimentRun"] == []

    def test_more_than_ten_evaluators_are_refused_before_anything_is_created(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        many = ",".join(f"E{i}" for i in range(2, 12))  # with the rule's E1, eleven
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            *CREATE_FLAGS,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON, "--evaluators", many) == 3
        assert "a hosted run declares at most 10 evaluators" in capsys.readouterr().err
        assert api.calls == []

    def test_without_any_create_flag_a_missing_experiment_is_still_an_error(
        self, api: FakeExperimentsApi
    ) -> None:
        assert (
            run_cli(
                "start",
                "--dataset",
                "agentcore:ds-1@1",
                "--evaluators",
                "E1",
                "--experiment",
                "new-gate",
                "--agent-endpoint",
                ARN,
            )
            == 3
        )
        assert not [1 for op, _ in api.calls if op == "CreateExperiment"]


class TestWait:
    def test_it_waits_for_a_run_started_earlier(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=3)
        exp = make(api)
        run_cli(
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
            "--rule",
            RULE_JSON,
        )
        (run,) = api.list_experiment_runs(experimentId=exp)["items"]
        capsys.readouterr()
        assert run_cli("wait", exp, run["runId"], *FAST) == 0
        assert capsys.readouterr().out.startswith("PASSED")

    def test_json_output_carries_the_result_and_the_run(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1)
        exp = make(api)
        run_id = api.start_experiment_run(
            experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS
        )["run"]["runId"]
        assert run_cli("wait", exp, run_id, "--output", "json") == 0
        body = json.loads(capsys.readouterr().out)
        assert (body["run_id"], body["status"], body["exit_code"]) == (run_id, "COMPLETED", 0)
        assert body["run"]["source"] == "HOSTED"

    def test_an_unknown_run_is_exit_three(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("wait", exp, "run-" + "0" * 26, *FAST) == 3
        assert "ResourceNotFoundException" in capsys.readouterr().err

    def test_a_run_being_stopped_is_waited_out(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1000)
        exp = make(api)
        run_id = api.start_experiment_run(
            experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS
        )["run"]["runId"]
        api.stop_experiment_run(experimentId=exp, runId=run_id, detail="enough")
        assert run_cli("wait", exp, run_id, *FAST) == 2
        out = capsys.readouterr().out
        assert out.startswith("DID NOT FINISH (STOPPED)") and "enough" in out


# ------------------------------------------------------------------------------ management


class TestRunsThatHaveNotEnded:
    """A run that is going, or being stopped, is not "did not finish": that is a verdict."""

    @pytest.mark.parametrize("status", ["RUNNING", "STOPPING"])
    def test_get_says_it_has_not_ended(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str], status: str
    ) -> None:
        api.hosted = HostedScript(polls=1000)
        exp = make(api)
        run_id = api.start_experiment_run(
            experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS
        )["run"]["runId"]
        if status == "STOPPING":
            api.stop_experiment_run(experimentId=exp, runId=run_id)  # one read left before it ends
        assert run_cli("get", exp, run_id) == 0
        first = capsys.readouterr().out.splitlines()[0]
        assert first.startswith(status) and "has not ended yet" in first
        assert "DID NOT FINISH" not in first

    def test_a_run_that_really_did_not_finish_still_says_so(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1, ends_as="DID_NOT_FINISH")
        exp = make(api)
        run_id = api.start_experiment_run(
            experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS
        )["run"]["runId"]
        api.get_experiment_run(experimentId=exp, runId=run_id)
        capsys.readouterr()
        run_cli("get", exp, run_id)
        assert capsys.readouterr().out.startswith("DID NOT FINISH (RUNNER_FAILED)")


class TestGet:
    def test_an_experiment_is_shown_with_its_agent_and_no_dataset(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("get", exp) == 0
        out = capsys.readouterr().out
        assert f"release-gate  ({exp})" in out
        assert f"target agentCoreRuntime {ARN} svc/beta" in out
        assert "dataset" not in out  # each run names its own
        # Read from experimentConfig.dataset.
        assert "results log group /aws/cloudwatch/results" in out
        assert f"execution role {ROLE}" in out
        assert "evaluators" not in out and "runs 0" in out

    def test_json_is_the_experiment_with_its_typed_config(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("get", exp, "--output", "json") == 0
        shown = json.loads(capsys.readouterr().out)
        assert shown["experimentType"] == "DATASET"
        assert "dataset" not in config_of(shown)
        assert config_of(shown)["executionRoleArn"] == ROLE
        assert not {"dataset", "resultsLogGroup", "traceLogGroups", "executionRoleArn"} & set(shown)

    def test_a_run_is_shown_verdict_first(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1)
        exp = make(api)
        run_id = api.start_experiment_run(experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS, rule={
            "source": "INLINE",
            "caseCriteria": [{"evaluator": {"evaluatorId": "E1", "threshold": {"minScore": 0.7}}}],
            "gates": [{"metric": {"passRate": {}}, "bound": {"min": 0.5}}]})["run"]["runId"]  # fmt: skip
        api.get_experiment_run(experimentId=exp, runId=run_id)
        capsys.readouterr()
        assert run_cli("get", exp, run_id) == 0
        out = capsys.readouterr().out
        assert out.splitlines()[0].startswith("PASSED")
        assert "status COMPLETED  source HOSTED" in out and "cases: 3 total, 3 passed" in out
        assert f"target agentCoreRuntime {ENDPOINT_ARN} version 1" in out
        assert "\ndataset AGENTCORE ds-1, 3 cases, version 1\n" in out
        assert "\nevaluators E1 (NUMERIC)\n" in out
        # Every gate, the implicit not-scored one first.
        assert "checks:\n  pass notScoredRate 0% (max 5%)\n  pass passRate 100% (min 50%)\n" in out

    def test_a_failed_run_shows_which_check_decided_it(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1, score=0.75)
        exp = make(api)
        run_id = api.start_experiment_run(experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS, rule={
            "source": "INLINE",
            "gates": [{"metric": {"passRate": {}}, "bound": {"min": 0.5}},
                      {"metric": {"evaluatorAverage": {"evaluatorId": "E1"}},
                       "bound": {"min": 0.8}}]})["run"]["runId"]  # fmt: skip
        api.get_experiment_run(experimentId=exp, runId=run_id)
        capsys.readouterr()
        assert run_cli("get", exp, run_id) == 0
        out = capsys.readouterr().out
        assert out.splitlines()[0].startswith("FAILED: E1 average 0.750 (required 0.800)")
        assert "  FAIL evaluatorAverage(E1) 0.750 (min 0.800), decisive" in out

    def test_json_is_the_apis_own_shape(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("get", exp, "--output", "json") == 0
        assert json.loads(capsys.readouterr().out)["experimentId"] == exp

    def test_an_unknown_experiment_is_exit_three(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run_cli("get", "exp-" + "0" * 26) == 3
        assert "ResourceNotFoundException" in capsys.readouterr().err

    def test_an_experiment_can_be_named_as_start_and_stop_allow(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("get", "release-gate") == 0
        assert f"release-gate  ({exp})" in capsys.readouterr().out

    def test_a_run_of_an_experiment_named_by_name(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1)
        exp = make(api)
        run_id = api.start_experiment_run(
            experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS
        )["run"]["runId"]
        capsys.readouterr()
        assert run_cli("get", "release-gate", run_id) == 0
        assert "source HOSTED" in capsys.readouterr().out
        sent = [req for op, req in api.calls if op == "GetExperimentRun"]
        assert sent[-1]["experimentId"] == exp  # the id the name stood for, not the name

    def test_an_unknown_name_and_an_ambiguous_name_are_usage_errors(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run_cli("get", "nope") == 3
        assert "no experiment named 'nope'" in capsys.readouterr().err
        make(
            api,
            "twin",
            target=target("a"),
        )
        make(
            api,
            "twin",
            target=target("b"),
        )
        assert run_cli("get", "twin") == 3
        assert "2 experiments are named 'twin'" in capsys.readouterr().err
        assert run_cli("get", "twin", "--service-name", "a") == 0  # --service-name narrows it


class TestList:
    def test_experiments_are_listed_newest_first_with_their_latest_outcome(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api, "first")
        make(api, "second")
        assert run_cli("list") == 0
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 2 and "second" in lines[0] and "first" in lines[1]
        assert "svc/beta" in lines[0] and "ds-1" not in lines[0]  # an experiment has no dataset

    def test_the_filters_and_the_limit_are_sent(self, api: FakeExperimentsApi) -> None:
        make(api)
        run_cli("list", "--service-name", "svc", "--limit", "7")
        sent = next(req for op, req in api.calls if op == "ListExperiments")
        assert "datasetId" not in sent
        assert (sent["targetServiceName"], sent["maxResults"]) == ("svc", 7)

    def test_there_is_no_dataset_filter_any_more(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as stopped:
            run_cli("list", "--dataset-id", "ds-1")
        assert stopped.value.code == EXIT_USAGE
        assert "unrecognized arguments: --dataset-id" in capsys.readouterr().err

    def test_there_is_no_tag_filter_any_more(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as stopped:
            run_cli("list", "--tag", "team=a")
        assert stopped.value.code == EXIT_USAGE
        assert "unrecognized arguments: --tag" in capsys.readouterr().err

    def test_the_python_api_refuses_a_tag_filter(self, api: FakeExperimentsApi) -> None:
        with pytest.raises(UsageError, match="no longer filters experiments by tag"):
            manage.list_experiments(api, tags={"team": "a"})
        assert not [op for op, _ in api.calls if op == "ListExperiments"]  # refused before asking

    def test_a_limit_stops_after_that_many_rows(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        for i in range(5):
            make(api, f"e{i}")
        assert run_cli("list", "--limit", "2") == 0
        assert len(capsys.readouterr().out.splitlines()) == 2

    def test_a_limit_applies_to_one_experiments_runs_too(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1)
        exp = make(api)
        for _ in range(4):  # each run ends on its first poll, so the next one may start
            run_id = api.start_experiment_run(
                experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS
            )["run"]["runId"]
            api.get_experiment_run(experimentId=exp, runId=run_id)
        assert run_cli("list", exp, "--limit", "2") == 0
        assert len(capsys.readouterr().out.splitlines()) == 2
        sent = [req for op, req in api.calls if op == "ListExperimentRuns"]
        assert sent[-1]["maxResults"] == 2  # asked for two, not for a page of them

    def test_nothing_to_list_says_so(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run_cli("list") == 0
        assert capsys.readouterr().out.strip() == "no experiments"

    def test_with_an_experiment_id_it_lists_that_experiments_runs(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1)
        exp = make(api)
        first = api.start_experiment_run(
            experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS
        )["run"]["runId"]
        api.get_experiment_run(experimentId=exp, runId=first)
        second = api.start_experiment_run(
            experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS
        )["run"]["runId"]
        assert run_cli("list", exp) == 0
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 2 and lines[0].startswith(second) and lines[1].startswith(first)
        assert "RUNNING" in lines[0] and "COMPLETED" in lines[1] and "HOSTED" in lines[0]
        assert " 1 " in lines[1]  # the target version the service read from the endpoint
        assert " ds-1@1 " in lines[0] and " ds-1@1 " in lines[1]  # each run's own dataset

    def test_experiment_filters_do_not_apply_to_one_experiments_runs(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("list", exp, "--service-name", "svc") == 3
        assert "does not apply to the runs" in capsys.readouterr().err

    def test_a_limit_below_one_is_refused(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run_cli("list", "--limit", "0") == 3
        assert "at least 1" in capsys.readouterr().err

    def test_a_bad_limit_is_refused_before_the_api_client_is_built(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def build(_args: object) -> object:
            raise AssertionError("the client was built for a usage error")

        monkeypatch.setattr(cli, "_build_api", build)
        assert run_cli("list", "--limit", "0") == 3
        assert "at least 1" in capsys.readouterr().err

    def test_json_lists_the_items(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        run_cli("list", "--output", "json")
        (item,) = json.loads(capsys.readouterr().out)
        assert item["name"] == "release-gate"
        assert item["experimentType"] == "DATASET"
        assert "dataset" not in config_of(item)
        assert "dataset" not in item and "executionRoleArn" not in item


class TestStop:
    def _running(self, api: FakeExperimentsApi, polls: int = 1000) -> tuple[str, str]:
        api.hosted = HostedScript(polls=polls)
        exp = make(api)
        return exp, str(
            api.start_experiment_run(
                experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS
            )["run"]["runId"]
        )

    def test_a_hosted_run_goes_to_stopping_and_the_output_says_how_to_follow_it(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp, run_id = self._running(api)
        assert run_cli("stop", exp, run_id, "--detail", "enough") == 0
        out = capsys.readouterr().out
        assert f"run {run_id} is STOPPING" in out and f"experiments wait {exp} {run_id}" in out
        sent = next(req for op, req in api.calls if op == "StopExperimentRun")
        assert sent["detail"] == "enough"

    def test_a_run_can_be_named_by_experiment_name_and_run_id(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _exp, run_id = self._running(api)
        assert run_cli("stop", "--experiment", "release-gate", "--run-id", run_id) == 0
        assert f"run {run_id} is STOPPING" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "argv",
        [
            [],  # nothing
            ["exp-" + "0" * 26],  # no run id
            ["--experiment", "release-gate"],  # no run id
            ["--run-id", "run-x"],  # no experiment
            ["exp-" + "0" * 26, "run-x", "--experiment", "release-gate", "--run-id", "run-x"],
            ["exp-" + "0" * 26, "--experiment", "release-gate", "--run-id", "run-x"],
        ],
    )
    def test_the_two_forms_are_not_mixed_or_half_given(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str], argv: list[str]
    ) -> None:
        make(api)
        before = len(api.calls)
        assert run_cli("stop", *argv) == 3
        err = capsys.readouterr().err
        assert err.startswith("error:") and "ApiError" not in err
        assert "needs a run id" in err or "go together" in err or "pass either" in err
        assert len(api.calls) == before  # refused before the service was asked anything

    def test_a_detail_over_the_api_limit_is_refused_before_the_call(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp, run_id = self._running(api)
        assert run_cli("stop", exp, run_id, "--detail", "x" * 1025) == 3
        assert "1024" in capsys.readouterr().err

    def test_stopping_a_reported_run_ends_it_at_once(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api, target=HTTPS_TARGET)
        api.put_experiment_run_results(
            experimentId=exp, runId="build-1", results=[_case()],
            run={"producer": {"kind": "SDK", "name": "x"}, "dataset": {"source": "FILE", "id": "d", "caseCount": 1},
                 "target": {"httpsEndpoint": {"url": "https://agent.example.com/invoke"}},
                 "evaluators": EVALUATORS},
        )  # fmt: skip
        assert run_cli("stop", exp, "build-1") == 0
        assert "run build-1 is DID_NOT_FINISH" in capsys.readouterr().out


class TestDelete:
    def test_yes_deletes_without_asking(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("delete", exp, "--yes") == 0
        assert f"deleted experiment {exp}" in capsys.readouterr().out
        assert api.list_experiments()["items"] == []

    def test_without_yes_and_without_a_terminal_it_refuses_and_deletes_nothing(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        exp = make(api)
        monkeypatch.setattr("sys.stdin", _Stdin(tty=False))
        assert run_cli("delete", exp) == 3
        assert "needs --yes" in capsys.readouterr().err
        assert len(api.list_experiments()["items"]) == 1

    @pytest.mark.parametrize(
        ("answer", "deleted"), [("y", True), ("YES", True), ("n", False), ("", False)]
    )
    def test_at_a_terminal_it_asks_first(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        answer: str,
        *,
        deleted: bool,
    ) -> None:
        exp = make(api)
        monkeypatch.setattr("sys.stdin", _Stdin(tty=True))
        asked: list[str] = []
        monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or answer)
        assert run_cli("delete", exp) == (0 if deleted else 1)
        assert "release-gate" in asked[0] and exp in asked[0]
        assert (len(api.list_experiments()["items"]) == 0) is deleted
        assert ("not deleted" in capsys.readouterr().err) is (not deleted)

    def test_an_experiment_that_is_not_there_is_already_deleted(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run_cli("delete", "exp-" + "0" * 26) == 0
        assert "nothing to delete" in capsys.readouterr().out
        assert not any(op == "DeleteExperiment" for op, _ in api.calls)

    @pytest.mark.parametrize("code", ["AccessDeniedException", "ValidationException"])
    def test_a_failed_lookup_is_an_error_not_nothing_to_delete(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str], code: str
    ) -> None:
        # Only "not found" means already deleted. A denied or failing lookup must not report success.
        exp = make(api)
        api.fail_next["GetExperiment"] = [ApiError(code, "no")]
        assert run_cli("delete", exp, "--yes") == 3
        captured = capsys.readouterr()
        assert code in captured.err and "nothing to delete" not in captured.out
        assert not any(op == "DeleteExperiment" for op, _ in api.calls)
        assert len(api.list_experiments()["items"]) == 1

    def test_a_name_is_refused_not_taken_for_an_experiment_that_is_already_gone(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # A mistyped name must not look like an experiment that was already deleted (exit 0),
        # and a real name must not be deleted on a guess, with --yes least of all.
        make(api)
        for name in ("release-gate", "release-gat", "exp-short"):
            assert run_cli("delete", name, "--yes") == 3
            captured = capsys.readouterr()
            assert (
                "takes an experiment id" in captured.err and "nothing to delete" not in captured.out
            )
        assert not any(op in ("DeleteExperiment", "GetExperiment") for op, _ in api.calls)
        assert len(api.list_experiments()["items"]) == 1

    def test_a_running_run_blocks_it_and_the_error_says_how_to_stop_it(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=1000)
        exp = make(api)
        api.start_experiment_run(
            experimentId=exp, target=HOSTED, dataset=HOSTED_DATASET, evaluators=EVALUATORS
        )
        assert run_cli("delete", exp, "--yes") == 3
        err = capsys.readouterr().err
        assert "EXPERIMENT_HAS_ACTIVE_RUNS" in err and "experiments stop" in err
        assert err.count("Stop its") + err.count("stop its") == 0  # the way out is said once
        assert f"experiments list {exp}" in err
        assert len(api.list_experiments()["items"]) == 1

    def test_json_output(self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]) -> None:
        exp = make(api)
        run_cli("delete", exp, "--yes", "--output", "json")
        assert json.loads(capsys.readouterr().out) == {"deleted": True, "experiment_id": exp}


_RUN_BODY: dict[str, Any] = {
    "producer": {"kind": "SDK", "name": "x"},
    "dataset": {"source": "FILE", "id": "d", "caseCount": 1},
    "target": {"httpsEndpoint": {"url": "https://agent.example.com/invoke"}},
    "evaluators": EVALUATORS,
}


def _reported_run(
    api: FakeExperimentsApi, exp: str, run_id: str = "build-1", *, ended: bool
) -> str:
    """A reported run on ``exp``: stopped (ended) or left RUNNING."""
    api.put_experiment_run_results(experimentId=exp, runId=run_id, results=[_case()], run=_RUN_BODY)
    if ended:
        api.stop_experiment_run(experimentId=exp, runId=run_id)
    return run_id


class TestDeleteRun:
    def test_yes_deletes_an_ended_run_and_leaves_the_experiment(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api, target=HTTPS_TARGET)
        run_id = _reported_run(api, exp, ended=True)
        assert run_cli("delete-run", exp, run_id, "--yes") == 0
        assert f"deleted run {run_id}" in capsys.readouterr().out
        assert api.list_experiment_runs(experimentId=exp)["items"] == []
        assert len(api.list_experiments()["items"]) == 1
        sent = next(req for op, req in api.calls if op == "DeleteExperimentRun")
        assert sent == {"experimentId": exp, "runId": run_id}

    def test_a_run_that_is_not_there_is_nothing_to_delete(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("delete-run", exp, "gone-1", "--yes") == 0
        assert "run gone-1 does not exist; nothing to delete" in capsys.readouterr().out
        assert not any(op == "DeleteExperimentRun" for op, _ in api.calls)

    def test_a_missing_experiment_is_an_error(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert run_cli("delete-run", "exp-" + "0" * 26, "r1", "--yes") == 3
        captured = capsys.readouterr()
        assert "ResourceNotFoundException" in captured.err
        assert "nothing to delete" not in captured.out
        assert not any(op == "DeleteExperimentRun" for op, _ in api.calls)

    @pytest.mark.parametrize("code", ["AccessDeniedException", "ValidationException"])
    def test_a_failed_lookup_is_an_error_not_nothing_to_delete(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str], code: str
    ) -> None:
        exp = make(api, target=HTTPS_TARGET)
        run_id = _reported_run(api, exp, ended=True)
        api.fail_next["GetExperimentRun"] = [ApiError(code, "no")]
        assert run_cli("delete-run", exp, run_id, "--yes") == 3
        captured = capsys.readouterr()
        assert code in captured.err and "nothing to delete" not in captured.out
        assert len(api.list_experiment_runs(experimentId=exp)["items"]) == 1

    def test_without_yes_and_without_a_terminal_it_refuses_and_deletes_nothing(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        exp = make(api, target=HTTPS_TARGET)
        run_id = _reported_run(api, exp, ended=True)
        monkeypatch.setattr("sys.stdin", _Stdin(tty=False))
        assert run_cli("delete-run", exp, run_id) == 3
        assert "needs --yes" in capsys.readouterr().err
        assert len(api.list_experiment_runs(experimentId=exp)["items"]) == 1

    @pytest.mark.parametrize(
        ("answer", "deleted"), [("y", True), ("YES", True), ("n", False), ("", False)]
    )
    def test_at_a_terminal_it_asks_first(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        answer: str,
        *,
        deleted: bool,
    ) -> None:
        exp = make(api, target=HTTPS_TARGET)
        run_id = _reported_run(api, exp, ended=True)
        monkeypatch.setattr("sys.stdin", _Stdin(tty=True))
        asked: list[str] = []
        monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or answer)
        assert run_cli("delete-run", exp, run_id) == (0 if deleted else 1)
        assert run_id in asked[0] and exp in asked[0]
        remaining = api.list_experiment_runs(experimentId=exp)["items"]
        assert (len(remaining) == 0) is deleted
        assert ("not deleted" in capsys.readouterr().err) is (not deleted)

    def test_a_name_is_refused_before_any_call(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        for name in ("release-gate", "exp-short"):
            assert run_cli("delete-run", name, "r1", "--yes") == 3
            assert "takes an experiment id" in capsys.readouterr().err
        assert not any(op in ("DeleteExperimentRun", "GetExperiment") for op, _ in api.calls)

    def test_an_active_run_blocks_it_and_the_error_says_how_to_stop_it(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api, target=HTTPS_TARGET)
        run_id = _reported_run(api, exp, ended=False)
        assert run_cli("delete-run", exp, run_id, "--yes") == 3
        err = capsys.readouterr().err
        assert "RUN_ACTIVE" in err and f"experiments stop {exp} {run_id}" in err
        assert len(api.list_experiment_runs(experimentId=exp)["items"]) == 1

    def test_a_large_run_may_need_the_command_repeated(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api, target=HTTPS_TARGET)
        run_id = _reported_run(api, exp, ended=True)
        api.fail_next["DeleteExperimentRun"] = [
            ApiError("ConflictException", "DELETE_IN_PROGRESS: 40 of 90 cases are left")
        ]
        assert run_cli("delete-run", exp, run_id, "--yes") == 3
        err = capsys.readouterr().err
        assert "DELETE_IN_PROGRESS" in err and "repeat the command to continue" in err

    @pytest.mark.parametrize(
        "message",
        ["a run is RUN_ACTIVE-like", "see DELETE_IN_PROGRESS docs", "x RUN_ACTIVE"],
    )
    def test_a_code_only_mentioned_mid_message_gets_no_hint(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str], message: str
    ) -> None:
        exp = make(api, target=HTTPS_TARGET)
        run_id = _reported_run(api, exp, ended=True)
        api.fail_next["DeleteExperimentRun"] = [ApiError("ConflictException", message)]
        assert run_cli("delete-run", exp, run_id, "--yes") == 3
        err = capsys.readouterr().err
        assert message in err
        assert "experiments stop" not in err and "repeat the command" not in err

    def test_json_output(self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]) -> None:
        exp = make(api, target=HTTPS_TARGET)
        run_id = _reported_run(api, exp, ended=True)
        run_cli("delete-run", exp, run_id, "--yes", "--output", "json")
        assert json.loads(capsys.readouterr().out) == {
            "deleted": True,
            "experiment_id": exp,
            "run_id": run_id,
        }
        run_cli("delete-run", exp, run_id, "--yes", "--output", "json")
        assert json.loads(capsys.readouterr().out) == {
            "deleted": False,
            "experiment_id": exp,
            "run_id": run_id,
        }


NEW_ROLE = "arn:aws:iam::111122223333:role/new-role"
NEW_RESULTS = "/aws/cloudwatch/new-results"


def _stored(api: FakeExperimentsApi, exp: str) -> dict[str, Any]:
    return dict(api.get_experiment(experimentId=exp)["experiment"])


class TestUpdate:
    def test_rename_only_sends_only_the_name(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        before = config_of(_stored(api, exp))
        assert run_cli("update", exp, "--name", "renamed") == 0
        assert "renamed" in capsys.readouterr().out
        sent = next(req for op, req in api.calls if op == "UpdateExperiment")
        assert sent == {"experimentId": exp, "name": "renamed"}
        assert _stored(api, exp)["name"] == "renamed"
        assert config_of(_stored(api, exp)) == before

    def test_an_empty_description_clears_it(self, api: FakeExperimentsApi) -> None:
        exp = make(api, description="old")
        assert _stored(api, exp)["description"] == "old"
        assert run_cli("update", exp, "--description", "") == 0
        sent = next(req for op, req in api.calls if op == "UpdateExperiment")
        assert sent == {"experimentId": exp, "description": ""}
        assert "description" not in _stored(api, exp)

    def test_a_full_config_is_sent_as_the_dataset_member(self, api: FakeExperimentsApi) -> None:
        exp = make(api)
        assert (
            run_cli(
                "update", exp, "--execution-role-arn", NEW_ROLE,
                "--results-log-group", NEW_RESULTS,
                "--trace-log-group", "/aws/spans", "--trace-log-group", "/aws/other",
            )
            == 0
        )  # fmt: skip
        sent = next(req for op, req in api.calls if op == "UpdateExperiment")
        assert sent == {
            "experimentId": exp,
            "experimentConfig": {
                "dataset": {
                    "executionRoleArn": NEW_ROLE,
                    "resultsLogGroup": NEW_RESULTS,
                    "traceLogGroups": ["/aws/spans", "/aws/other"],
                }
            },
        }
        assert config_of(_stored(api, exp))["resultsLogGroup"] == NEW_RESULTS

    def test_leaving_out_the_trace_groups_clears_them(self, api: FakeExperimentsApi) -> None:
        exp = make(api)
        assert config_of(_stored(api, exp))["traceLogGroups"]
        assert (
            run_cli(
                "update", exp, "--execution-role-arn", NEW_ROLE, "--results-log-group", NEW_RESULTS
            )
            == 0
        )
        sent = next(req for op, req in api.calls if op == "UpdateExperiment")
        assert sent["experimentConfig"] == {
            "dataset": {"executionRoleArn": NEW_ROLE, "resultsLogGroup": NEW_RESULTS}
        }
        assert "traceLogGroups" not in config_of(_stored(api, exp))

    @pytest.mark.parametrize(
        ("flags", "missing"),
        [
            (["--execution-role-arn", NEW_ROLE], "--results-log-group"),
            (["--results-log-group", NEW_RESULTS], "--execution-role-arn"),
            (["--trace-log-group", "/aws/spans"], "--execution-role-arn"),
        ],
    )
    def test_a_partial_config_names_what_is_missing(
        self,
        api: FakeExperimentsApi,
        capsys: pytest.CaptureFixture[str],
        flags: list[str],
        missing: str,
    ) -> None:
        exp = make(api)
        assert run_cli("update", exp, *flags) == 3
        err = capsys.readouterr().err
        assert missing in err and "replaces" in err
        assert not any(op == "UpdateExperiment" for op, _ in api.calls)

    def test_both_flags_are_named_when_both_are_missing(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("update", exp, "--trace-log-group", "/aws/spans") == 3
        err = capsys.readouterr().err
        assert "--execution-role-arn" in err and "--results-log-group" in err

    def test_nothing_to_update_is_a_usage_error(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        assert run_cli("update", exp) == 3
        assert "nothing to update" in capsys.readouterr().err
        assert not any(op == "UpdateExperiment" for op, _ in api.calls)

    def test_the_experiment_can_be_named(self, api: FakeExperimentsApi) -> None:
        exp = make(api)
        assert run_cli("update", "release-gate", "--name", "renamed") == 0
        sent = next(req for op, req in api.calls if op == "UpdateExperiment")
        assert sent["experimentId"] == exp
        assert run_cli("update", "release-gate", "--name", "again") == 3  # no longer called that
        assert run_cli("update", "renamed", "--service-name", "other", "--name", "x") == 3

    def test_active_runs_block_a_config_change_and_the_error_says_how_to_stop_them(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api, target=HTTPS_TARGET)
        _reported_run(api, exp, ended=False)
        args = ["--execution-role-arn", NEW_ROLE, "--results-log-group", NEW_RESULTS]
        assert run_cli("update", exp, *args) == 3
        err = capsys.readouterr().err
        assert "EXPERIMENT_HAS_ACTIVE_RUNS" in err
        assert f"experiments list {exp}" in err and f"experiments stop {exp} <runId>" in err
        assert config_of(_stored(api, exp))["resultsLogGroup"] != NEW_RESULTS

    def test_a_code_only_mentioned_mid_message_gets_no_hint(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        api.fail_next["UpdateExperiment"] = [
            ApiError("ConflictException", "see EXPERIMENT_HAS_ACTIVE_RUNS docs")
        ]
        assert run_cli("update", exp, "--name", "x") == 3
        err = capsys.readouterr().err
        assert "see EXPERIMENT_HAS_ACTIVE_RUNS docs" in err
        assert "experiments stop" not in err and "experiments list" not in err

    def test_a_rename_is_allowed_while_a_run_is_active(self, api: FakeExperimentsApi) -> None:
        exp = make(api, target=HTTPS_TARGET)
        _reported_run(api, exp, ended=False)
        assert run_cli("update", exp, "--name", "renamed") == 0

    def test_json_output_is_the_updated_experiment(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        run_cli("update", exp, "--name", "renamed", "--output", "json")
        shown = json.loads(capsys.readouterr().out)
        assert shown["experimentId"] == exp and shown["name"] == "renamed"


def _case() -> dict[str, Any]:
    return {
        "caseId": "c1",
        "executionStatus": "COMPLETED",
        "turns": [{"traceId": "0" * 32}],
        "evaluators": [{"evaluatorId": "E1", "score": 1.0}],
    }


class _Stdin:
    def __init__(self, *, tty: bool) -> None:
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


# ------------------------------------------------------------------------- shared behavior


@pytest.mark.parametrize(
    "command",
    [
        ["get", "e"],
        ["list"],
        ["wait", "e", "r"],
        ["delete", "e"],
        ["delete-run", "e", "r"],
        ["update", "e"],
    ],
)
def test_the_real_api_flags_are_accepted_by_every_command(command: list[str]) -> None:
    flags = [
        "--endpoint-url", "https://x.example.com", "--region", "us-east-1",
        "--profile", "p", "--api-service", "s", "--api-model-dir", "/m",
    ]  # fmt: skip
    args = cli.build_parser().parse_args([*command, *flags])
    assert (args.endpoint_url, args.region, args.profile) == (
        "https://x.example.com",
        "us-east-1",
        "p",
    )


@pytest.mark.parametrize("flag", [["--fake-api"], ["--stub-scores"], ["--scoring", "stub"]])
@pytest.mark.parametrize(
    "command",
    [
        ["list"],
        ["get", "x"],
        [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "x",
            "--agent-endpoint",
            "arn:aws:x",
        ],
    ],
)
def test_the_removed_dry_run_flags_are_refused_not_ignored(
    command: list[str], flag: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    # A script written for the old CLI must stop, not quietly talk to the real service without them.
    with pytest.raises(SystemExit) as stopped:
        cli.build_parser().parse_args([*command, *flag])
    assert stopped.value.code == EXIT_USAGE
    assert "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize("flag", [["--fake-api"], ["--stub-scores"], ["--scoring", "stub"]])
def test_run_refuses_the_removed_flags_before_any_call(
    flag: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []
    monkeypatch.setattr(cli, "create_client", lambda settings: calls.append(settings))
    args = ["run", "--dataset", "d", "--agent-endpoint", "https://a.example/x"]
    args += ["--service-name", "s", "--environment", "e", "--rule", RULE_JSON, *flag]
    with pytest.raises(SystemExit) as stopped:  # argparse exits on an unknown flag
        cli.main(args)
    assert stopped.value.code == EXIT_USAGE
    assert calls == []  # no client was built, so nothing reached the service


def test_the_profile_applies_to_every_command(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str | None] = []

    def fake_build(_args: Any) -> FakeExperimentsApi:
        seen.append(os.environ.get("AWS_PROFILE"))
        return FakeExperimentsApi()

    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr(cli, "_build_api", fake_build)
    run_cli("list", "--profile", "gamma")
    assert seen == ["gamma"] and "AWS_PROFILE" not in os.environ


class TestStartWithAnExecutionRole:
    def test_the_role_is_sent_when_the_experiment_is_created(self, api: FakeExperimentsApi) -> None:
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            *CREATE_FLAGS_WITHOUT_ROLE,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON, "--execution-role-arn", ROLE) == 0
        (made,) = (req for op, req in api.calls if op == "CreateExperiment")
        assert "executionRoleArn" not in made
        assert config_of(made)["executionRoleArn"] == ROLE

    def test_creating_without_the_flag_is_exit_three_and_creates_nothing(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            *CREATE_FLAGS_WITHOUT_ROLE,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON) == 3
        err = capsys.readouterr().err
        assert "needs an execution role: pass --execution-role-arn" in err
        assert not any(op in ("CreateExperiment", "StartExperimentRun") for op, _ in api.calls)

    def test_an_existing_experiment_is_used_without_the_flag(self, api: FakeExperimentsApi) -> None:
        make(api, name="new-gate")
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            *CREATE_FLAGS_WITHOUT_ROLE,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON) == 0
        assert len([1 for op, _ in api.calls if op == "CreateExperiment"]) == 1  # the setup's

    def test_the_role_alone_is_refused_rather_than_ignored(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # A run can't change the role (`experiments update` does). On an experiment that exists,
        # silently dropping the flag would let the user believe the run uses a role it does not.
        make(api)
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "release-gate",
            "--agent-endpoint",
            ARN,
        ]
        assert run_cli(*argv, "--execution-role-arn", ROLE) == 3
        assert "to create the experiment, start also needs" in capsys.readouterr().err
        assert not any(op == "StartExperimentRun" for op, _ in api.calls)

    def test_a_role_that_is_not_an_arn_is_refused_before_any_call(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        argv = [
            "start",
            "--dataset",
            "agentcore:ds-1@1",
            "--evaluators",
            "E1",
            "--experiment",
            "new-gate",
            "--agent-endpoint",
            ARN,
            *CREATE_FLAGS_WITHOUT_ROLE,
        ]
        assert run_cli(*argv, "--rule", RULE_JSON, "--execution-role-arn", "my-role") == 3
        assert "not an IAM role ARN" in capsys.readouterr().err
        assert api.calls == []

    def test_get_shows_the_role(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api, executionRoleArn=ROLE)
        assert run_cli("get", "release-gate") == 0
        assert f"execution role {ROLE}" in capsys.readouterr().out

    def test_get_shows_no_role_line_for_an_experiment_without_one(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # An experiment created before every experiment needed a role.
        del config_of(api._experiments[make(api)])["executionRoleArn"]
        assert run_cli("get", "release-gate") == 0
        assert "execution role" not in capsys.readouterr().out


# ----------------------------------------------------------------------------- exit codes


def _exit_of(argv: list[str]) -> object:
    try:
        return cli.main(argv)
    except SystemExit as stopped:
        return stopped.code


ARGUMENT_MISTAKES: dict[str, list[str]] = {
    "an unknown flag": ["run", "--nope"],
    "a missing required argument": ["run"],
    "a bad number": [
        *["run", "--dataset", "d", "--agent-endpoint", "e", "--service-name", "s"],
        *["--environment", "e", "--concurrency", "x"],
    ],
    "a bad choice": [
        *["run", "--dataset", "d", "--agent-endpoint", "e", "--service-name", "s"],
        *["--environment", "e", "--output", "xml"],
    ],
    "no command": [],
    "an unknown command": ["frobnicate"],
    "a mistake in a management command": ["get"],
    "a mistake in a hosted command": ["wait", "only-one-id"],
}


class TestExitCodes:
    @pytest.mark.parametrize("argv", list(ARGUMENT_MISTAKES.values()), ids=list(ARGUMENT_MISTAKES))
    def test_a_mistake_in_the_arguments_is_a_usage_error_not_an_unfinished_run(
        self, argv: list[str], capsys: pytest.CaptureFixture[str]
    ) -> None:
        # argparse exits 2. The CLI gives 2 to "the run did not finish", so a typo in a CI job
        # looked like a run that never ended. Every argument mistake is 3, as other bad input is.
        assert _exit_of(argv) == EXIT_USAGE != EXIT_DID_NOT_FINISH
        err = capsys.readouterr().err
        assert "error:" in err and "usage:" in err

    def test_the_message_still_names_the_command_and_the_reason(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        complete = ["run", "--dataset", "d", "--agent-endpoint", "e", "--service-name", "s"]
        _exit_of([*complete, "--environment", "e", "--nope"])
        # argparse reports leftover arguments from the root parser; the wording is unchanged.
        assert "error: unrecognized arguments: --nope" in capsys.readouterr().err

    @pytest.mark.parametrize("argv", [["--help"], ["-h"], ["run", "--help"], ["delete", "-h"]])
    def test_help_is_not_an_error(
        self, argv: list[str], capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _exit_of(argv) == 0
        assert "usage:" in capsys.readouterr().out

    def test_every_subcommand_parser_is_built_from_the_one_that_exits_3(self) -> None:
        # Subparsers copy the root parser's class. If a new command were built from plain
        # argparse, a mistake in its arguments would be exit 2 again.
        parser = cli.build_parser()
        subparsers = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        children: dict[str, argparse.ArgumentParser] = dict(subparsers.choices)
        assert set(children) == {
            "check", "run", "start", "wait", "get", "list", "stop", "delete", "delete-run", "update",
            "agentcore-runtimes", "agentcore-datasets", "agentcore-evaluators",
        }  # fmt: skip
        for name, child in children.items():
            assert type(child) is type(parser), f"{name} would exit 2 on a bad argument"
            for action in child._actions:
                if isinstance(action, argparse._SubParsersAction):
                    for verb, grandchild in action.choices.items():
                        assert type(grandchild) is type(parser), f"{name} {verb} would exit 2"


@pytest.mark.parametrize(
    ("dataset", "line"),
    [
        ({"source": "AGENTCORE", "id": "ds-1", "version": "2", "caseCount": 5},
         "dataset AGENTCORE ds-1, 5 cases, version 2"),
        ({"source": "FILE", "name": "smoke.jsonl", "caseCount": 3}, "dataset FILE smoke.jsonl, 3 cases"),
        ({"source": "OTHER"}, "dataset OTHER"),
        ({"id": "ds-1"}, "dataset ds-1"),
        ({"caseCount": 4}, "dataset 4 cases"),
    ],
)  # fmt: skip
def test_a_run_shows_the_dataset_it_named(dataset: dict[str, Any], line: str) -> None:
    # The dataset is the run's, so the run shows which one, not only its size and version.
    lines = render.run_lines({"status": "COMPLETED", "dataset": dataset})
    assert line in lines


def test_a_run_without_a_dataset_shows_no_dataset_line() -> None:
    lines = render.run_lines({"status": "COMPLETED", "dataset": {"version": None}})
    assert not any(text.startswith("dataset") for text in lines)


class TestRunDescription:
    def test_start_sends_the_description(self, api: FakeExperimentsApi) -> None:
        make(api)
        argv = [
            "start", "--evaluators", "E1", "--experiment", "release-gate", "--agent-endpoint", ARN,
            "--dataset", "agentcore:ds-1@1", "--service-name", "svc",
            "--description", "nightly: new prompt",
        ]  # fmt: skip
        assert run_cli(*argv) == 0
        sent = next(req for op, req in api.calls if op == "StartExperimentRun")
        assert sent["description"] == "nightly: new prompt"

    def test_start_with_an_invalid_description_is_exit_three_and_starts_nothing(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        argv = [
            "start", "--evaluators", "E1", "--experiment", "release-gate", "--agent-endpoint", ARN,
            "--dataset", "agentcore:ds-1@1", "--description", "d" * 1025,
        ]  # fmt: skip
        assert run_cli(*argv) == EXIT_USAGE
        assert "1025 characters" in capsys.readouterr().err
        assert not any(op == "StartExperimentRun" for op, _ in api.calls)

    def test_a_run_shows_its_description(self) -> None:
        lines = render.run_lines({"status": "COMPLETED", "description": "nightly: new prompt"})
        assert lines[1] == "description nightly: new prompt"

    def test_a_run_without_one_shows_no_description_line(self) -> None:
        lines = render.run_lines({"status": "COMPLETED", "description": None})
        assert not any(text.startswith("description") for text in lines)


class TestTargetErrorCount:
    """The run summary names its count of failed target turns ``targetError`` (it was ``agentError``).

    These build the summary by hand, with the key as the service returns it, so a renamed key in
    the SDK and the fake together cannot hide a key the service does not send.
    """

    @staticmethod
    def _cases_line(summary: dict[str, Any]) -> str:
        lines = render.run_lines({"status": "COMPLETED", "summary": summary})
        return next(line for line in lines if line.startswith("cases:"))

    def test_the_count_of_target_errors_is_shown(self) -> None:
        line = self._cases_line({"casesTotal": 5, "passed": 2, "targetError": 3})
        assert line == "cases: 5 total, 2 passed, 3 agent errors"

    def test_the_old_key_is_no_longer_read(self) -> None:
        line = self._cases_line({"casesTotal": 5, "passed": 2, "agentError": 3})
        assert line == "cases: 5 total, 2 passed"

    def test_no_errors_adds_nothing(self) -> None:
        line = self._cases_line({"casesTotal": 5, "passed": 5, "targetError": 0})
        assert line == "cases: 5 total, 5 passed"
