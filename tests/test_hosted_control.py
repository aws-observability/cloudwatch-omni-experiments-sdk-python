# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A hosted run's control: ``start_run(control=, control_endpoint=)`` and ``experiments start
--control / --control-endpoint``, then waiting on a run with a live control."""

from __future__ import annotations

import json
from typing import Any

import pytest

from omni_experiments import ApiError, UsageError, cli, start_run, wait_for_run
from omni_experiments.rules import load_rule

from .fake_api import FakeExperimentsApi, HostedScript
from .helpers import typed_create

ARN = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent-AbC123"
ENDPOINT_ARN = ARN + "/runtime-endpoint/DEFAULT"
PROD_ARN = ARN + "/runtime-endpoint/prod"
OTHER_RUNTIME = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/other-XyZ789"
DATASET = "agentcore:ds-1@1"  # the service requires a version on Start
TEMPLATE = '{"prompt": "{{turn.input}}"}'
RULE: dict[str, Any] = {
    "caseCriteria": [{"evaluator": {"evaluatorId": "E1", "threshold": {"minScore": 0.7}}}],
    "gates": [{"metric": {"passRate": {}}, "bound": {"min": 0.5}}],
}
# The run may be no worse than its control.
VS_CONTROL: dict[str, Any] = {
    "caseCriteria": RULE["caseCriteria"],
    "gates": [
        {"metric": {"passRate": {}}, "bound": {"min": 0.5}},
        {"metric": {"passRate": {}}, "bound": {"vsControl": {"minDelta": 0, "mode": "ABSOLUTE"}}},
    ],
}
FAST = ["--poll-seconds", "0.001"]


def make(api: FakeExperimentsApi) -> str:
    request: dict[str, Any] = {
        "name": "release-gate",
        "target": {
            "serviceName": "svc",
            "environment": "beta",
            "definition": {"agentCoreRuntime": {"runtimeArn": ARN}},
        },
        "resultsLogGroup": "/aws/cloudwatch/results",
        "traceLogGroups": ["/aws/bedrock-agentcore/runtimes/agent-AbC123-DEFAULT"],
    }
    return str(api.create_experiment(**typed_create(request))["experiment"]["experimentId"])


def starts(api: FakeExperimentsApi) -> list[dict[str, Any]]:
    return [req for op, req in api.calls if op == "StartExperimentRun"]


def start(api: FakeExperimentsApi, **kwargs: Any) -> Any:
    defaults: dict[str, Any] = {
        "experiment": "release-gate",
        "agent_endpoint": ENDPOINT_ARN,
        "dataset": DATASET,
        "rule": RULE,
    }
    return start_run(api, **{**defaults, **kwargs}, sleep=lambda _s: None)


def finished_run(api: FakeExperimentsApi, exp: str) -> str:
    """A PASSED run of the experiment, for a historical control."""
    run_id = str(start(api).run_id)
    wait_for_run(api, exp, run_id, poll_seconds=0.001, sleep=lambda _s: None)
    return run_id


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeExperimentsApi:
    fake = FakeExperimentsApi()
    fake.hosted = HostedScript(polls=2)

    def build(_args: object) -> FakeExperimentsApi:
        return fake

    monkeypatch.setattr(cli, "_build_api", build)
    return fake


# ------------------------------------------------------------------------- request shapes


class TestTheControlSent:
    def test_latest_passed_is_an_empty_filter(self, api: FakeExperimentsApi) -> None:
        exp = make(api)
        earlier = finished_run(api, exp)
        started = start(api, control="latest-passed", rule=VS_CONTROL)
        assert starts(api)[-1]["control"] == {"latestPassed": {}}
        assert started.run["controlRunId"] == earlier

    def test_a_run_id_is_sent_as_given(self, api: FakeExperimentsApi) -> None:
        exp = make(api)
        earlier = finished_run(api, exp)
        started = start(api, control=earlier, rule=VS_CONTROL)
        assert starts(api)[-1]["control"] == {"runId": earlier}
        assert started.run["controlRunId"] == earlier

    def test_a_control_endpoint_is_a_target_in_the_runs_own_shape(
        self, api: FakeExperimentsApi
    ) -> None:
        exp = make(api)
        started = start(api, control_endpoint=PROD_ARN, request_template=TEMPLATE, rule=VS_CONTROL)
        sent = starts(api)[-1]
        assert sent["control"] == {
            "target": {"agentCoreRuntime": {"endpointArn": PROD_ARN, "requestTemplate": TEMPLATE}}
        }
        assert sent["target"] == {
            "agentCoreRuntime": {"endpointArn": ENDPOINT_ARN, "requestTemplate": TEMPLATE}
        }
        control_id = f"{started.run_id}-control"
        assert started.run["controlRunId"] == control_id
        control = api.get_experiment_run(experimentId=exp, runId=control_id)["run"]
        assert (control["role"], control["targetRunId"]) == ("CONTROL", started.run_id)
        assert control["target"]["agentCoreRuntime"]["endpointArn"] == PROD_ARN

    def test_a_runtime_arn_as_the_control_runs_its_default_endpoint(
        self, api: FakeExperimentsApi
    ) -> None:
        make(api)
        start(api, agent_endpoint=PROD_ARN, control_endpoint=ARN)
        assert starts(api)[-1]["control"] == {
            "target": {"agentCoreRuntime": {"endpointArn": ENDPOINT_ARN}}
        }

    def test_no_control_sends_none(self, api: FakeExperimentsApi) -> None:
        make(api)
        start(api)
        assert "control" not in starts(api)[-1]


# ------------------------------------------------------------------------- refused before a call


class TestRefusedBeforeTheService:
    def test_a_control_and_a_control_endpoint_are_two_controls(
        self, api: FakeExperimentsApi
    ) -> None:
        make(api)
        with pytest.raises(UsageError, match="two controls"):
            start(api, control="latest-passed", control_endpoint=PROD_ARN)
        assert starts(api) == []

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://agent.example.com",
            "arn:aws:lambda:us-east-1:111122223333:function:agent",
            "prod",
        ],
    )
    def test_the_control_endpoint_must_be_a_runtime_arn(
        self, api: FakeExperimentsApi, endpoint: str
    ) -> None:
        make(api)
        with pytest.raises(UsageError, match=r"--control-endpoint .* not an AgentCore Runtime ARN"):
            start(api, control_endpoint=endpoint)
        assert api.calls[1:] == []  # nothing after make()

    @pytest.mark.parametrize("control", [ENDPOINT_ARN, ARN])
    def test_the_runs_own_endpoint_is_no_control(
        self, api: FakeExperimentsApi, control: str
    ) -> None:
        make(api)
        with pytest.raises(UsageError, match="the run's own endpoint"):
            start(api, control_endpoint=control)
        assert starts(api) == []

    def test_an_endpoint_of_another_runtime_is_refused(self, api: FakeExperimentsApi) -> None:
        make(api)
        with pytest.raises(UsageError, match="not an endpoint of the agent's runtime"):
            start(api, control_endpoint=OTHER_RUNTIME + "/runtime-endpoint/prod")
        assert starts(api) == []

    def test_a_rule_that_gates_on_the_control_needs_one(self, api: FakeExperimentsApi) -> None:
        with pytest.raises(UsageError, match=r"RULE_CONTROL_REQUIRED.*--control-endpoint"):
            start(api, rule=VS_CONTROL)
        assert api.calls == []  # not even a lookup

    def test_the_service_gives_the_same_answer_when_the_sdk_check_is_skipped(
        self, api: FakeExperimentsApi
    ) -> None:
        exp = make(api)
        with pytest.raises(ApiError, match="RULE_CONTROL_REQUIRED"):
            api.start_experiment_run(
                experimentId=exp,
                target={"agentCoreRuntime": {"endpointArn": ENDPOINT_ARN}},
                dataset={"source": "AGENTCORE", "id": "ds-1"},
                evaluators=[{"evaluatorId": "E1"}],
                rule=load_rule(VS_CONTROL).rule,
            )


# ------------------------------------------------------------------------- waiting


class TestWaitingOnALiveControl:
    def test_the_wait_is_on_the_run_and_sees_its_control(self, api: FakeExperimentsApi) -> None:
        exp = make(api)
        started = start(api, control_endpoint=PROD_ARN, rule=VS_CONTROL)
        polled: list[dict[str, Any]] = []
        controls: list[dict[str, Any]] = []
        result = wait_for_run(
            api,
            exp,
            started.run_id,
            poll_seconds=0.001,
            sleep=lambda _s: None,
            on_poll=polled.append,
            on_control_poll=controls.append,
        )
        assert result.run_id == started.run_id and result.role == "TARGET"
        assert result.control_run_id == f"{started.run_id}-control"
        assert result.verdict == "PASSED"
        assert {r["runId"] for r in polled} == {started.run_id}
        assert {c["runId"] for c in controls} == {result.control_run_id}
        assert controls[-1]["status"] == "COMPLETED" and "verdict" not in controls[-1]

    def test_without_on_control_poll_the_control_is_not_polled(
        self, api: FakeExperimentsApi
    ) -> None:
        exp = make(api)
        started = start(api, control_endpoint=PROD_ARN)
        wait_for_run(api, exp, started.run_id, poll_seconds=0.001, sleep=lambda _s: None)
        polled = {r["runId"] for op, r in api.calls if op == "GetExperimentRun"}
        assert polled == {started.run_id}

    def test_a_historical_control_is_not_polled(self, api: FakeExperimentsApi) -> None:
        exp = make(api)
        earlier = finished_run(api, exp)
        started = start(api, control=earlier, rule=VS_CONTROL)
        controls: list[dict[str, Any]] = []
        wait_for_run(
            api, exp, started.run_id, poll_seconds=0.001, sleep=lambda _s: None,
            on_control_poll=controls.append,
        )  # fmt: skip
        assert controls == []

    def test_waiting_on_the_control_run_returns_it_unjudged(self, api: FakeExperimentsApi) -> None:
        exp = make(api)
        started = start(api, control_endpoint=PROD_ARN, rule=VS_CONTROL)
        result = wait_for_run(
            api, exp, f"{started.run_id}-control", poll_seconds=0.001, sleep=lambda _s: None
        )
        assert (result.role, result.verdict, result.exit_code) == ("CONTROL", None, 0)

    def test_a_control_that_did_not_finish_leaves_the_run_without_a_verdict(
        self, api: FakeExperimentsApi
    ) -> None:
        exp = make(api)
        started = start(api, control_endpoint=PROD_ARN, rule=VS_CONTROL)
        control_id = f"{started.run_id}-control"
        # Stopping the control stops its target too, as the service does.
        api.stop_experiment_run(experimentId=exp, runId=control_id)
        result = wait_for_run(api, exp, started.run_id, poll_seconds=0.001, sleep=lambda _s: None)
        assert result.status == "DID_NOT_FINISH" and result.exit_code == 2


# ------------------------------------------------------------------------- the CLI


def start_argv(*extra: str) -> list[str]:
    return [
        "start",
        "--experiment",
        "release-gate",
        "--agent-endpoint",
        ENDPOINT_ARN,
        "--dataset",
        DATASET,
        "--rule",
        json.dumps(VS_CONTROL),
        *extra,
    ]


class TestStartCli:
    def test_control_endpoint_wait_shows_the_control_then_the_verdict(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        api.hosted = HostedScript(polls=4)  # the control is seen running before it ends
        make(api)
        code = cli.main(start_argv("--control-endpoint", PROD_ARN, "--wait", *FAST))
        out, err = capsys.readouterr()
        assert code == 0
        exp = api.list_experiments()["items"][0]["experimentId"]
        (run_id,) = [
            r["runId"]
            for r in api.list_experiment_runs(experimentId=exp)["items"]
            if r.get("role") != "CONTROL"
        ]
        control_id = f"{run_id}-control"
        assert f"[hosted run] its live control runs as {control_id}" in err
        assert f"[live control {control_id}] RUNNING" in err
        assert f"[hosted run] live control: run {control_id} COMPLETED, pass rate 100%" in err
        assert out.splitlines()[0].startswith("PASSED")
        assert f"control run {control_id} (live control)" in out

    def test_json_wait_carries_the_control_run(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        code = cli.main(
            start_argv("--control-endpoint", PROD_ARN, "--wait", "--output", "json", *FAST)
        )
        body = json.loads(capsys.readouterr().out)
        assert code == 0
        assert body["role"] == "TARGET" and body["control_run_id"] == f"{body['run_id']}-control"
        assert body["control_run"]["runId"] == body["control_run_id"]
        assert body["control_run"]["role"] == "CONTROL"
        assert body["run"]["runId"] == body["run_id"]

    def test_without_wait_it_names_the_control(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        assert cli.main(start_argv("--control-endpoint", PROD_ARN)) == 0
        out = capsys.readouterr().out
        assert "-control (its live control)" in out

    def test_control_latest_passed_and_a_run_id_are_sent(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        earlier = finished_run(api, exp)
        assert cli.main(start_argv("--control", "latest-passed")) == 0
        assert starts(api)[-1]["control"] == {"latestPassed": {}}
        capsys.readouterr()
        assert cli.main(start_argv("--control", earlier, "--output", "json")) == 0
        assert starts(api)[-1]["control"] == {"runId": earlier}
        assert json.loads(capsys.readouterr().out)["control_run_id"] == earlier

    def test_both_controls_are_a_usage_error(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        with pytest.raises(SystemExit) as stopped:
            cli.main(start_argv("--control", "latest-passed", "--control-endpoint", PROD_ARN))
        assert stopped.value.code == 3
        assert "not allowed with argument" in capsys.readouterr().err
        assert starts(api) == []

    def test_a_rule_that_needs_a_control_without_one_is_exit_three(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        assert cli.main(start_argv()) == 3
        assert "RULE_CONTROL_REQUIRED" in capsys.readouterr().err
        assert starts(api) == []

    def test_the_same_endpoint_is_exit_three(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        make(api)
        assert cli.main(start_argv("--control-endpoint", ARN)) == 3
        assert "the run's own endpoint" in capsys.readouterr().err

    def test_wait_on_the_control_run_points_at_its_target(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        started = start(api, control_endpoint=PROD_ARN, rule=VS_CONTROL)
        assert cli.main(["wait", exp, f"{started.run_id}-control", *FAST]) == 0
        out, err = capsys.readouterr()
        assert f"is the live control of run {started.run_id}" in err
        assert f"experiments wait {exp} {started.run_id}" in err
        assert out.startswith("COMPLETED (a live control's run")

    def test_get_shows_how_the_live_control_stands(
        self, api: FakeExperimentsApi, capsys: pytest.CaptureFixture[str]
    ) -> None:
        exp = make(api)
        started = start(api, control_endpoint=PROD_ARN, rule=VS_CONTROL)
        wait_for_run(api, exp, started.run_id, poll_seconds=0.001, sleep=lambda _s: None)
        capsys.readouterr()
        assert cli.main(["get", exp, started.run_id]) == 0
        out = capsys.readouterr().out
        assert f"control run {started.run_id}-control (live control)" in out
        assert f"live control: run {started.run_id}-control COMPLETED" in out


def test_a_reported_run_with_a_control_endpoint_points_at_start(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli.main(
        [
            "run",
            "--dataset",
            "x.jsonl",
            "--agent-endpoint",
            ENDPOINT_ARN,
            "--control-endpoint",
            PROD_ARN,
            "--service-name",
            "s",
            "--environment",
            "e",
        ]
    )
    assert code == 3
    err = capsys.readouterr().err
    assert "CONTROL_TARGET_UNSUPPORTED" in err
    assert "experiments start --control-endpoint" in err


def test_a_completed_run_whose_control_did_not_finish_exits_as_did_not_finish() -> None:
    from omni_experiments.errors import EXIT_DID_NOT_FINISH, EXIT_FAILED, EXIT_OK
    from omni_experiments.runner import exit_code_for_run

    # As the service answers a hosted run whose live control failed.
    run = {
        "status": "COMPLETED",
        "verdict": "DID_NOT_FINISH",
        "verdictReasonCode": "CONTROL_DID_NOT_FINISH",
    }
    assert exit_code_for_run(run) == EXIT_DID_NOT_FINISH
    assert exit_code_for_run({"status": "COMPLETED", "verdict": "FAILED"}) == EXIT_FAILED
    assert exit_code_for_run({"status": "COMPLETED", "verdict": "PASSED"}) == EXIT_OK
    assert exit_code_for_run({"status": "COMPLETED"}) == EXIT_OK
    assert exit_code_for_run({"status": "DID_NOT_FINISH"}) == EXIT_DID_NOT_FINISH
