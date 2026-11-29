# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hosted runs: ``start_run`` and ``wait_for_run`` against the fake API."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from omni_experiments import (
    ApiError,
    HostedCreate,
    UsageError,
    WaitEndedError,
    start_run,
    wait_for_run,
)
from omni_experiments import hosted as hosted_module
from omni_experiments.hosted import check_wait_settings

from .fake_api import FakeExperimentsApi, HostedScript
from .helpers import ROLE, config_of, typed_create

ARN = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent-AbC123"
ENDPOINT_ARN = ARN + "/runtime-endpoint/DEFAULT"
RULE = {"minPassRate": 0.5, "evaluators": [{"evaluatorId": "E1", "minScore": 0.7}]}
GROUP = "/aws/bedrock-agentcore/runtimes/agent-AbC123-DEFAULT"
DATASET = "agentcore:ds-1@1"


def target(service: str = "svc", definition: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "serviceName": service,
        "environment": "beta",
        "definition": definition or {"agentCoreRuntime": {"runtimeArn": ARN}},
    }


class Clock:
    """A clock that sleeping advances, so waiting code runs instantly."""

    def __init__(self) -> None:
        self.now = 100.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def experiment(api: FakeExperimentsApi, **overrides: Any) -> dict[str, Any]:
    request: dict[str, Any] = {
        "name": "release-gate",
        "target": target(),
        "resultsLogGroup": "/aws/cloudwatch/results",
        "traceLogGroups": ["/aws/bedrock-agentcore/runtimes/agent-AbC123-DEFAULT"],
    }
    request.update(overrides)
    made: dict[str, Any] = api.create_experiment(**typed_create(request))["experiment"]
    return made


def requests(api: FakeExperimentsApi, operation: str) -> list[dict[str, Any]]:
    return [req for op, req in api.calls if op == operation]


# ----------------------------------------------------------------------------- start_run


class TestStartRun:
    def test_it_starts_the_run_on_the_experiment_found_by_name(self) -> None:
        api = FakeExperimentsApi()
        made = experiment(api)
        started = start_run(
            api,
            dataset=DATASET,
            experiment="release-gate",
            agent_endpoint=ENDPOINT_ARN,
            evaluators=["E1"],
        )
        assert started.experiment_id == made["experimentId"]
        assert started.run_id.startswith("run-") and started.run["status"] == "RUNNING"
        (sent,) = requests(api, "StartExperimentRun")
        assert sent["experimentId"] == made["experimentId"]
        # No version: the service reads it from the endpoint when the run starts.
        assert sent["target"] == {"agentCoreRuntime": {"endpointArn": ENDPOINT_ARN}}

    def test_it_starts_the_run_on_an_experiment_id_without_listing(self) -> None:
        api = FakeExperimentsApi()
        made = experiment(api)
        start_run(
            api,
            dataset=DATASET,
            experiment=made["experimentId"],
            agent_endpoint=ARN,
            evaluators=["E1"],
        )
        assert requests(api, "ListExperiments") == []

    def test_the_optional_parts_are_sent_only_when_given(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        start_run(
            api, dataset=DATASET, experiment="release-gate", agent_endpoint=ARN, evaluators=["E1"]
        )
        (bare,) = requests(api, "StartExperimentRun")
        assert set(bare) == {"experimentId", "target", "dataset", "evaluators", "clientToken"}
        # The version as given; no name, case count or hash.
        assert bare["dataset"] == {"source": "AGENTCORE", "id": "ds-1", "version": "1"}
        assert bare["evaluators"] == [{"evaluatorId": "E1"}]
        # A runtime ARN runs the runtime's DEFAULT endpoint.
        assert bare["target"] == {"agentCoreRuntime": {"endpointArn": ENDPOINT_ARN}}

        start_run(
            api,
            dataset="agentcore:ds-1@7",
            experiment="release-gate",
            agent_endpoint=ARN,
            rule=RULE,
            metadata={"gitCommit": "abc"},
            request_template='{"prompt": "{{turn.input}}"}',
        )
        full = requests(api, "StartExperimentRun")[1]
        assert full["evaluators"] == [{"evaluatorId": "E1", "ratingScale": "NUMERIC"}]
        assert full["dataset"] == {"source": "AGENTCORE", "id": "ds-1", "version": "7"}
        assert full["metadata"] == {"gitCommit": "abc"}
        assert full["rule"]["gates"] == [{"metric": {"passRate": {}}, "bound": {"min": 0.5}}]
        assert full["target"] == {
            "agentCoreRuntime": {
                "endpointArn": ENDPOINT_ARN,
                "requestTemplate": '{"prompt": "{{turn.input}}"}',
            }
        }

    def test_a_retried_start_reuses_its_token_and_starts_one_run(self) -> None:
        api = FakeExperimentsApi()
        made = experiment(api)
        api.fail_next["StartExperimentRun"] = [ApiError("InternalServerException", "boom")]
        started = start_run(
            api,
            dataset=DATASET,
            experiment=made["experimentId"],
            agent_endpoint=ARN,
            rule=RULE,
            sleep=lambda _s: None,
        )
        tokens = {r["clientToken"] for r in requests(api, "StartExperimentRun")}
        assert len(requests(api, "StartExperimentRun")) == 2 and len(tokens) == 1
        assert [
            r["runId"] for r in api.list_experiment_runs(experimentId=made["experimentId"])["items"]
        ] == [started.run_id]

    def test_a_failed_start_says_a_run_may_exist(self) -> None:
        api = FakeExperimentsApi()
        made = experiment(api)
        api.fail_next["StartExperimentRun"] = [ApiError("InternalServerException", "boom")] * 6
        with pytest.raises(ApiError) as caught:
            start_run(
                api,
                dataset=DATASET,
                experiment=made["experimentId"],
                agent_endpoint=ARN,
                rule=RULE,
                sleep=lambda _s: None,
            )
        assert caught.value.run_note is not None
        assert f"experiments list {made['experimentId']}" in caught.value.run_note

    def test_a_refusal_is_not_reported_as_a_run_that_may_exist(self) -> None:
        api = FakeExperimentsApi()
        made = experiment(api)
        api.fail_next["StartExperimentRun"] = [ApiError("ValidationException", "no")]
        with pytest.raises(ApiError) as caught:
            start_run(
                api,
                dataset=DATASET,
                experiment=made["experimentId"],
                agent_endpoint=ARN,
                evaluators=["E1"],
            )
        assert caught.value.run_note is None

    @pytest.mark.parametrize(
        "endpoint",
        [
            "https://agent.example.com/invoke",
            "arn:aws:lambda:us-east-1:111122223333:function:agent",
            "arn:aws:bedrock-agentcore:us-east-1:111122223333:gateway/g-1",
            ARN + "/runtime-endpoint/",
            ARN + "/runtime-endpoint/a/b",
            "",
        ],
    )
    def test_only_an_agentcore_runtime_arn_can_be_hosted(self, endpoint: str) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        asked = len(api.calls)
        with pytest.raises(UsageError, match="AgentCore Runtime ARN"):
            start_run(
                api,
                dataset=DATASET,
                experiment="release-gate",
                agent_endpoint=endpoint,
                evaluators=["E1"],
            )
        assert len(api.calls) == asked  # refused before the service was asked anything

    def test_an_experiment_the_service_cannot_host_is_refused_before_starting(self) -> None:
        api = FakeExperimentsApi()
        experiment(
            api, target=target(definition={"httpsEndpoint": {"baseUrl": "https://a.example.com"}})
        )
        with pytest.raises(UsageError, match="needs an agentCoreRuntime target"):
            start_run(
                api,
                dataset=DATASET,
                experiment="release-gate",
                agent_endpoint=ARN,
                evaluators=["E1"],
            )
        assert requests(api, "StartExperimentRun") == []

    def test_an_experiment_from_before_targets_needs_a_new_name(self) -> None:
        api = FakeExperimentsApi()
        made = experiment(api, target=target(definition={"custom": {}}))
        for reference in ("release-gate", made["experimentId"]):
            with pytest.raises(UsageError, match=r"predates targets.*new --experiment name"):
                start_run(
                    api,
                    dataset=DATASET,
                    experiment=reference,
                    agent_endpoint=ARN,
                    evaluators=["E1"],
                )
        with pytest.raises(UsageError, match=r"predates targets.*new --experiment name"):
            start_run(api, dataset=DATASET, experiment="release-gate", agent_endpoint=ARN, rule=RULE,
                      create=hosted_create())  # fmt: skip
        assert requests(api, "StartExperimentRun") == []

    def test_an_endpoint_of_another_runtime_is_refused_before_starting(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        other = (
            "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/other-X/runtime-endpoint/live"
        )
        with pytest.raises(UsageError, match="not one of its endpoints"):
            start_run(
                api,
                dataset=DATASET,
                experiment="release-gate",
                agent_endpoint=other,
                evaluators=["E1"],
            )
        assert requests(api, "StartExperimentRun") == []

    def test_an_experiment_without_an_agent_is_a_usage_error_not_a_crash(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        api = FakeExperimentsApi()
        monkeypatch.setattr(
            hosted_module,
            "resolve_experiment",
            lambda *_a, **_k: {"experimentId": "exp-" + "A" * 26},
        )
        with pytest.raises(UsageError, match="has a missing target"):
            start_run(
                api,
                dataset=DATASET,
                experiment="exp-" + "A" * 26,
                agent_endpoint=ARN,
                evaluators=["E1"],
            )
        assert requests(api, "StartExperimentRun") == []

    def test_a_lower_is_better_evaluator_is_started_with_its_direction(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        lower = {
            "minPassRate": 0.5,
            "evaluators": [{"evaluatorId": "Latency", "maxScore": 2.0, "maxAverage": 1.5}],
        }
        start_run(api, dataset=DATASET, experiment="release-gate", agent_endpoint=ARN, rule=lower)
        (sent,) = requests(api, "StartExperimentRun")
        assert sent["evaluators"] == [
            {
                "evaluatorId": "Latency",
                "ratingScale": "NUMERIC",
                "scoreDirection": "LOWER_IS_BETTER",
            }
        ]
        assert sent["rule"]["gates"][-1] == {
            "metric": {"evaluatorAverage": {"evaluatorId": "Latency"}},
            "bound": {"max": 1.5},
        }

    def test_the_run_declares_the_rules_evaluators_then_the_extras(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        averaged = {
            "minPassRate": 0.5,
            "evaluators": [
                {"evaluatorId": "Builtin.Correctness", "minScore": 0.5, "minAverage": 0.6},
                {"evaluatorId": "Builtin.GoalSuccessRate", "passLabels": ["Yes"]},
            ],
        }
        started = start_run(
            api,
            dataset=DATASET,
            experiment="release-gate",
            agent_endpoint=ARN,
            rule=averaged,
            evaluators=["E3", "Builtin.Correctness"],
        )
        expected = [
            {"evaluatorId": "Builtin.Correctness", "ratingScale": "NUMERIC"},
            {"evaluatorId": "Builtin.GoalSuccessRate", "ratingScale": "CATEGORICAL"},
            {"evaluatorId": "E3"},
        ]
        (sent,) = requests(api, "StartExperimentRun")
        assert sent["evaluators"] == expected
        assert started.run["evaluators"] == expected

    def test_a_run_with_no_evaluators_is_refused_before_the_api_is_asked(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        with pytest.raises(UsageError, match="a run needs evaluators"):
            start_run(api, dataset=DATASET, experiment="release-gate", agent_endpoint=ARN)
        assert api.calls[1:] == []  # only experiment()'s create

    def test_more_than_ten_evaluators_mirror_the_services_hosted_limit(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        eleven = [f"E{i}" for i in range(1, 12)]
        with pytest.raises(UsageError, match=r"a hosted run declares at most 10 evaluators.*11"):
            start_run(
                api,
                dataset=DATASET,
                experiment="release-gate",
                agent_endpoint=ARN,
                evaluators=eleven,
            )
        assert api.calls[1:] == []
        start_run(
            api,
            dataset=DATASET,
            experiment="release-gate",
            agent_endpoint=ARN,
            evaluators=eleven[:10],
        )
        (sent,) = requests(api, "StartExperimentRun")
        assert len(sent["evaluators"]) == 10

    def test_an_unknown_name_and_an_ambiguous_name_are_usage_errors(self) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(UsageError, match="no experiment named 'release-gate'"):
            start_run(
                api,
                dataset=DATASET,
                experiment="release-gate",
                agent_endpoint=ARN,
                evaluators=["E1"],
            )
        first = experiment(api)["experimentId"]
        second = experiment(api)["experimentId"]
        with pytest.raises(UsageError, match="2 experiments are named") as caught:
            start_run(
                api,
                dataset=DATASET,
                experiment="release-gate",
                agent_endpoint=ARN,
                evaluators=["E1"],
            )
        assert first in str(caught.value) and second in str(caught.value)

    def test_the_service_name_narrows_a_name(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        other = experiment(api, target=target("other"))
        started = start_run(
            api,
            dataset=DATASET,
            experiment="release-gate",
            agent_endpoint=ARN,
            service_name="other",
            rule=RULE,
        )
        assert started.experiment_id == other["experimentId"]


# ---------------------------------------------------------------------------- wait_for_run


def hosted(api: FakeExperimentsApi, **script: Any) -> tuple[str, str]:
    api.hosted = HostedScript(**script)
    made = experiment(api)
    started = start_run(
        api, dataset=DATASET, experiment=made["experimentId"], agent_endpoint=ARN, rule=RULE
    )
    return started.experiment_id, started.run_id


def hosted_create(**overrides: Any) -> HostedCreate:
    fields: dict[str, Any] = {
        "service_name": "svc",
        "environment": "beta",
        "trace_log_groups": [GROUP],
        "evaluators": [],
        "results_log_group": "/aws/cloudwatch/results",
        "execution_role_arn": ROLE,
    }
    fields.update(overrides)
    return HostedCreate(**fields)


class TestStartCreatesTheExperiment:
    def test_a_missing_experiment_is_created_with_what_a_hosted_run_needs(self) -> None:
        api = FakeExperimentsApi()
        started = start_run(
            api,
            dataset=DATASET,
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=RULE,
            create=hosted_create(evaluators=["E2"]),
        )
        assert started.created is True
        (made,) = requests(api, "CreateExperiment")
        assert made["name"] == "new-gate"
        assert made["target"] == {
            "serviceName": "svc",
            "environment": "beta",
            "definition": {"agentCoreRuntime": {"runtimeArn": ARN}},
        }
        assert made["experimentType"] == "DATASET"
        # No dataset: each run names its own.
        assert made["experimentConfig"] == {
            "dataset": {
                "executionRoleArn": ROLE,
                "resultsLogGroup": "/aws/cloudwatch/results",
                "traceLogGroups": [GROUP],
            }
        }
        assert "evaluators" not in made  # each run declares its own
        (sent,) = requests(api, "StartExperimentRun")
        assert sent["experimentId"] == started.experiment_id
        assert sent["dataset"] == {"source": "AGENTCORE", "id": "ds-1", "version": "1"}
        # The rule's, then the create's extras (they apply to the run).
        assert [e["evaluatorId"] for e in sent["evaluators"]] == ["E1", "E2"]

    def test_the_experiment_is_looked_up_once_per_start(self) -> None:
        api = FakeExperimentsApi()
        kwargs: dict[str, Any] = {
            "experiment": "new-gate",
            "agent_endpoint": ENDPOINT_ARN,
            "rule": RULE,
            "create": hosted_create(),
        }
        start_run(api, dataset=DATASET, **kwargs)  # creates it
        assert len(requests(api, "ListExperiments")) == 1
        assert requests(api, "GetExperiment") == []  # nothing was there to fetch
        start_run(api, dataset=DATASET, **kwargs)  # finds it
        assert len(requests(api, "ListExperiments")) == 2  # one more list, not two
        assert len(requests(api, "GetExperiment")) == 1

    def test_an_experiment_that_exists_is_used_not_created_again(self) -> None:
        api = FakeExperimentsApi()
        first = start_run(
            api,
            dataset=DATASET,
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=RULE,
            create=hosted_create(),
        )
        second = start_run(
            api,
            dataset=DATASET,
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=RULE,
            create=hosted_create(),
        )
        assert (first.created, second.created) == (True, False)
        assert first.experiment_id == second.experiment_id
        assert len(requests(api, "CreateExperiment")) == 1
        assert len(requests(api, "StartExperimentRun")) == 2

    def test_runs_of_one_experiment_may_test_different_datasets(self) -> None:
        # The experiment doesn't fix a dataset, so another one is a run, not a refusal.
        api = FakeExperimentsApi()
        smoke = start_run(
            api,
            dataset="agentcore:ds-smoke@1",
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=RULE,
            create=hosted_create(),
        )
        full = start_run(
            api,
            dataset="agentcore:ds-full@2",
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=RULE,
            create=hosted_create(),
        )
        assert (smoke.created, full.created) == (True, False)
        assert smoke.experiment_id == full.experiment_id
        assert [r["dataset"] for r in requests(api, "StartExperimentRun")] == [
            {"source": "AGENTCORE", "id": "ds-smoke", "version": "1"},
            {"source": "AGENTCORE", "id": "ds-full", "version": "2"},
        ]

    def test_an_existing_experiment_is_used_whichever_evaluators_the_run_declares(self) -> None:
        api = FakeExperimentsApi()
        made = experiment(api, name="new-gate")
        other = {"minPassRate": 0.5, "evaluators": [{"evaluatorId": "E9", "minScore": 0.7}]}
        started = start_run(
            api,
            dataset=DATASET,
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=other,
            create=hosted_create(),
        )
        assert started.created is False and started.experiment_id == made["experimentId"]
        assert [e["evaluatorId"] for e in started.run["evaluators"]] == ["E9"]

    def test_too_many_evaluators_create_nothing(self) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(UsageError, match="at most 10"):
            start_run(
                api,
                dataset=DATASET,
                experiment="new-gate",
                agent_endpoint=ENDPOINT_ARN,
                rule=RULE,
                create=hosted_create(evaluators=[f"X{i}" for i in range(10)]),
            )
        assert api.calls == []

    @pytest.mark.parametrize(
        ("name", "create", "message"),
        [
            ("exp-01M66VWDGTQHR21YQ46X52AXCZ", {}, "is an experiment id"),
            ("new-gate", {"trace_log_groups": []}, "trace log groups"),
        ],
    )
    def test_bad_create_arguments_are_refused_before_anything_is_created(
        self, name: str, create: dict[str, Any], message: str
    ) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(UsageError, match=message):
            start_run(
                api,
                dataset=DATASET,
                experiment=name,
                agent_endpoint=ENDPOINT_ARN,
                rule=RULE,
                create=hosted_create(**create),
            )
        assert requests(api, "CreateExperiment") == []
        assert requests(api, "StartExperimentRun") == []

    @pytest.mark.parametrize(
        ("dataset", "message"),
        [
            ("ds-1", r"needs an AgentCore dataset, agentcore:<datasetId>"),
            ("cases.jsonl", r"needs an AgentCore dataset"),
            ("agentcore:", r"needs an AgentCore dataset"),
            ("agentcore:@3", r"needs an AgentCore dataset"),
            # The service requires a version, and the SDK doesn't pick the latest for you.
            ("agentcore:ds-1", r"needs the dataset's published version, agentcore:ds-1@<version>"),
            ("agentcore:ds-1@", r"needs the dataset's published version"),
            ("agentcore:ds-1@DRAFT", "not DRAFT"),
            ("agentcore:ds-1@draft", "not DRAFT"),
        ],
    )
    def test_a_dataset_the_service_cannot_run_is_refused_before_anything_is_created(
        self, dataset: str, message: str
    ) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(UsageError, match=message):
            start_run(
                api,
                dataset=dataset,
                experiment="new-gate",
                agent_endpoint=ENDPOINT_ARN,
                rule=RULE,
                create=hosted_create(),
            )
        assert api.calls == []

    def test_a_dataset_name_given_is_sent_and_kept_on_the_run(self) -> None:
        # The service stores the start's dataset as given: it doesn't look the name up.
        api = FakeExperimentsApi()
        started = start_run(
            api,
            dataset="agentcore:ds-1@3",
            dataset_name="golden",
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=RULE,
            create=hosted_create(),
        )
        (sent,) = requests(api, "StartExperimentRun")
        assert sent["dataset"] == {
            "source": "AGENTCORE",
            "id": "ds-1",
            "name": "golden",
            "version": "3",
        }
        assert started.run["dataset"]["name"] == "golden"
        (row,) = api.list_experiment_runs(experimentId=started.experiment_id)["items"]
        assert (row["datasetId"], row["datasetName"]) == ("ds-1", "golden")

    @pytest.mark.parametrize("name", ["", "x" * 257])
    def test_a_dataset_name_the_service_would_refuse_is_refused_before_anything_is_created(
        self, name: str
    ) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(UsageError, match="dataset name must be 1 to 256"):
            start_run(
                api,
                dataset=DATASET,
                dataset_name=name,
                experiment="new-gate",
                agent_endpoint=ENDPOINT_ARN,
                rule=RULE,
                create=hosted_create(),
            )
        assert api.calls == []

    def test_without_create_a_missing_experiment_is_still_an_error(self) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(UsageError):
            start_run(
                api, dataset=DATASET, experiment="new-gate", agent_endpoint=ENDPOINT_ARN, rule=RULE
            )
        assert requests(api, "CreateExperiment") == []


class TestStartAccessDenied:
    DENIED = (
        "User: x is not authorized to perform: bedrock-agentcore:StartBatchEvaluation on "
        "resource: arn:aws:bedrock-agentcore:us-east-1:1:dataset/ds-1"
    )

    def test_a_denied_start_says_which_permission_is_missing(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        api.fail_next["StartExperimentRun"] = [ApiError("AccessDeniedException", self.DENIED)]
        with pytest.raises(ApiError) as caught:
            start_run(
                api,
                dataset=DATASET,
                experiment="release-gate",
                agent_endpoint=ENDPOINT_ARN,
                evaluators=["E1"],
            )
        assert caught.value.hint is not None
        assert (
            "Missing permission: bedrock-agentcore:StartBatchEvaluation on arn:"
            in caught.value.hint
        )

    def test_a_role_the_service_cannot_assume_gets_the_trust_policy_hint(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        message = (
            "EXECUTION_ROLE_NOT_ASSUMABLE: the service couldn't assume executionRoleArn "
            "arn:aws:iam::111122223333:role/runner. Its trust policy must allow sts:AssumeRole"
        )
        api.fail_next["StartExperimentRun"] = [ApiError("AccessDeniedException", message)]
        with pytest.raises(ApiError) as caught:
            start_run(
                api,
                dataset=DATASET,
                experiment="release-gate",
                agent_endpoint=ENDPOINT_ARN,
                evaluators=["E1"],
            )
        assert caught.value.hint is not None
        assert "trust policy" in caught.value.hint
        assert "Missing permission" not in caught.value.hint

    def test_another_error_gets_no_hint(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        api.fail_next["StartExperimentRun"] = [ApiError("ValidationException", "bad dataset")]
        with pytest.raises(ApiError) as caught:
            start_run(
                api,
                dataset=DATASET,
                experiment="release-gate",
                agent_endpoint=ENDPOINT_ARN,
                evaluators=["E1"],
            )
        assert caught.value.hint is None


class TestWaitForRun:
    def test_it_polls_until_the_run_ends_and_returns_the_services_verdict(self) -> None:
        api, clock = FakeExperimentsApi(), Clock()
        exp, run_id = hosted(api, polls=4)
        seen: list[str] = []
        result = wait_for_run(
            api,
            exp,
            run_id,
            poll_seconds=15,
            sleep=clock.sleep,
            monotonic=clock.monotonic,
            on_poll=lambda run: seen.append(run["status"]),
        )
        assert seen == ["RUNNING", "RUNNING", "RUNNING", "COMPLETED"]
        assert clock.slept == [15, 15, 15]  # it sleeps between polls, not after the last
        assert (result.status, result.verdict, result.exit_code) == ("COMPLETED", "PASSED", 0)
        assert result.run_id == run_id and result.summary["casesTotal"] == 3
        assert result.experiment_arn is not None

    def test_a_failed_verdict_exits_one(self) -> None:
        api = FakeExperimentsApi()
        exp, run_id = hosted(api, polls=1, score=0.1)
        result = wait_for_run(api, exp, run_id, sleep=lambda _s: None)
        assert (result.verdict, result.exit_code) == ("FAILED", 1)

    def test_a_run_that_did_not_finish_exits_two_with_its_reason(self) -> None:
        api = FakeExperimentsApi()
        exp, run_id = hosted(api, polls=1, ends_as="DID_NOT_FINISH", detail="AgentCore said no")
        result = wait_for_run(api, exp, run_id, sleep=lambda _s: None)
        assert (result.status, result.status_reason, result.exit_code) == (
            "DID_NOT_FINISH",
            "RUNNER_FAILED",
            2,
        )
        assert result.status_detail == "AgentCore said no"

    def test_a_run_with_no_rule_ends_with_scores_and_no_verdict(self) -> None:
        api = FakeExperimentsApi()
        made = experiment(api)
        started = start_run(
            api,
            dataset=DATASET,
            experiment=made["experimentId"],
            agent_endpoint=ARN,
            evaluators=["E1"],
        )
        result = wait_for_run(api, started.experiment_id, started.run_id, sleep=lambda _s: None)
        assert (result.status, result.verdict, result.exit_code) == ("COMPLETED", None, 0)

    def test_stopping_is_waited_through_not_taken_for_the_end(self) -> None:
        api, clock = FakeExperimentsApi(), Clock()
        exp, run_id = hosted(api, polls=50, stopping_polls=3)
        api.stop_experiment_run(experimentId=exp, runId=run_id, detail="enough")
        seen: list[str] = []
        result = wait_for_run(
            api, exp, run_id, sleep=clock.sleep, monotonic=clock.monotonic,
            on_poll=lambda run: seen.append(run["status"]),
        )  # fmt: skip
        assert seen == ["STOPPING", "STOPPING", "STOPPING", "DID_NOT_FINISH"]
        assert (result.status_reason, result.status_detail, result.exit_code) == (
            "STOPPED",
            "enough",
            2,
        )

    def test_a_timeout_ends_the_wait_not_the_run(self) -> None:
        api, clock = FakeExperimentsApi(), Clock()
        exp, run_id = hosted(api, polls=1000)
        with pytest.raises(WaitEndedError) as caught:
            wait_for_run(
                api, exp, run_id, poll_seconds=10, timeout_seconds=35,
                sleep=clock.sleep, monotonic=clock.monotonic,
            )  # fmt: skip
        assert caught.value.exit_code == 2 and caught.value.status == "RUNNING"
        message = str(caught.value)
        assert "gave up waiting after 35 seconds" in message
        assert f"experiments wait {exp} {run_id}" in message
        assert f"experiments stop {exp} {run_id}" in message
        assert clock.now - 100.0 <= 40  # it stopped around the timeout, not far past it
        assert api.get_experiment_run(experimentId=exp, runId=run_id)["run"]["status"] == "RUNNING"
        assert not requests(api, "StopExperimentRun")  # waiting less is not stopping

    def test_a_stop_signal_ends_the_wait_without_stopping_the_run(self) -> None:
        api = FakeExperimentsApi()
        exp, run_id = hosted(api, polls=1000)
        stop = threading.Event()
        polls: list[str] = []

        def on_poll(run: dict[str, Any]) -> None:
            polls.append(run["status"])
            if len(polls) == 2:
                stop.set()  # as the CLI's signal handler does

        with pytest.raises(WaitEndedError, match="stopped waiting"):
            wait_for_run(api, exp, run_id, poll_seconds=0.001, stop=stop, on_poll=on_poll)
        assert polls == ["RUNNING", "RUNNING"]
        assert not requests(api, "StopExperimentRun")

    def test_a_stop_signal_already_set_polls_nothing(self) -> None:
        api = FakeExperimentsApi()
        exp, run_id = hosted(api, polls=5)
        stop = threading.Event()
        stop.set()
        before = len(requests(api, "GetExperimentRun"))
        with pytest.raises(WaitEndedError):
            wait_for_run(api, exp, run_id, stop=stop)
        assert len(requests(api, "GetExperimentRun")) == before

    def test_a_few_failed_polls_in_a_row_do_not_end_a_long_wait(self) -> None:
        api, clock = FakeExperimentsApi(), Clock()
        exp, run_id = hosted(api, polls=2)
        api.fail_next["GetExperimentRun"] = [ApiError("InternalServerException", "blip")] * 12
        result = wait_for_run(api, exp, run_id, sleep=clock.sleep, monotonic=clock.monotonic)
        assert result.status == "COMPLETED"

    def test_a_stop_during_a_retry_backoff_ends_the_wait_without_sleeping_through_it(self) -> None:
        # Ctrl-C sets the event while a failing poll is backing off. The backoff must listen to it,
        # or the stop is ignored for the whole backoff (0.25, 0.5, 1 and 2 s in a row).
        api = FakeExperimentsApi()
        exp, run_id = hosted(api, polls=5)
        api.fail_next["GetExperimentRun"] = [ApiError("InternalServerException", "blip")] * 20
        stop = threading.Event()
        timer = threading.Timer(0.1, stop.set)  # arrives inside the first 0.25 s backoff
        started = time.monotonic()
        timer.start()
        try:
            with pytest.raises(WaitEndedError, match="stopped waiting"):
                wait_for_run(api, exp, run_id, stop=stop, poll_seconds=30)
        finally:
            timer.cancel()
        # Heard at ~0.1 s. Sleeping through the backoff would take 3.75 s before the next check.
        assert time.monotonic() - started < 1.0
        assert len(requests(api, "GetExperimentRun")) <= 2

    @pytest.mark.parametrize(
        ("code", "failed_before"),
        [
            ("ValidationException", 0),  # not retryable: the wait would raise this error at once
            ("InternalServerException", 4),  # the fifth failure in a row, the last one allowed
        ],
    )
    def test_a_stop_that_arrives_as_a_poll_fails_ends_the_wait_not_with_the_error(
        self, code: str, failed_before: int
    ) -> None:
        # Without the check, Ctrl-C during a failing poll would exit with the API's error
        # instead of "stopped waiting", and an operator would read it as the service failing.
        api = FakeExperimentsApi()
        exp, run_id = hosted(api, polls=5)
        stop = threading.Event()
        # The first polls fail and the wait carries on; the last one fails as the stop arrives.
        api.fail_next["GetExperimentRun"] = [ApiError("InternalServerException", "blip")] * (
            failed_before * 5  # each poll is up to five attempts, all failing
        )

        class StopsOnTheLastPoll:
            def __getattr__(self, name: str) -> Any:
                return getattr(api, name)

            def get_experiment_run(self, **kwargs: Any) -> Any:
                if not api.fail_next["GetExperimentRun"]:
                    stop.set()
                    raise ApiError(code, "boom")
                return api.get_experiment_run(**kwargs)

        with pytest.raises(WaitEndedError, match="stopped waiting"):
            wait_for_run(
                StopsOnTheLastPoll(),  # type: ignore[arg-type]
                exp,
                run_id,
                stop=stop,
                poll_seconds=0.001,
                sleep=lambda _s: None,
            )
        assert len(requests(api, "GetExperimentRun")) >= failed_before * 5

    def test_polls_that_keep_failing_end_the_wait_with_the_error(self) -> None:
        api, clock = FakeExperimentsApi(), Clock()
        exp, run_id = hosted(api, polls=2)
        api.fail_next["GetExperimentRun"] = [ApiError("InternalServerException", "down")] * 100
        with pytest.raises(ApiError, match="down"):
            wait_for_run(api, exp, run_id, sleep=clock.sleep, monotonic=clock.monotonic)

    def test_an_error_that_is_not_retryable_ends_the_wait_at_once(self) -> None:
        api = FakeExperimentsApi()
        exp, _run_id = hosted(api, polls=3)
        before = len(requests(api, "GetExperimentRun"))
        with pytest.raises(ApiError) as caught:
            wait_for_run(api, exp, "run-" + "0" * 26, sleep=lambda _s: None)
        assert caught.value.code == "ResourceNotFoundException"
        # One poll, not five: a retry here would only repeat the same answer.
        assert len(requests(api, "GetExperimentRun")) - before == 1

    def test_a_missing_experiment_is_reported_before_polling(self) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(ApiError) as caught:
            wait_for_run(api, "exp-" + "0" * 26, "run-x")
        assert caught.value.code == "ResourceNotFoundException"
        assert requests(api, "GetExperimentRun") == []

    @pytest.mark.parametrize(
        ("poll", "timeout"),
        [
            (0, None),
            (-1, None),
            (15, 0),
            (15, -5),
            (float("nan"), None),  # passes a plain <= 0 test
            (float("inf"), None),  # would wait for ever between polls
            (15, float("nan")),  # the deadline would never be reached
            (15, float("inf")),
        ],
    )
    def test_nonsense_intervals_are_usage_errors(self, poll: float, timeout: float | None) -> None:
        with pytest.raises(UsageError):
            wait_for_run(FakeExperimentsApi(), "e", "r", poll_seconds=poll, timeout_seconds=timeout)

    def test_the_settings_can_be_checked_without_an_api(self) -> None:
        check_wait_settings(15, None)  # a real interval and no timeout is fine
        check_wait_settings(0.001, 5)
        with pytest.raises(UsageError, match="poll interval"):
            check_wait_settings(0, None)
        with pytest.raises(UsageError, match="wait timeout"):
            check_wait_settings(15, 0)

    def test_the_sdk_never_reports_results_or_completes_a_hosted_run(self) -> None:
        api = FakeExperimentsApi()
        api.hosted = HostedScript(polls=2)
        made = experiment(api)  # setup: the test's own CreateExperiment is not the SDK's
        setup_calls = len(api.calls)
        started = start_run(
            api, dataset=DATASET, experiment=made["experimentId"], agent_endpoint=ARN, rule=RULE
        )
        wait_for_run(api, started.experiment_id, started.run_id, sleep=lambda _s: None)
        ops = [op for op, _ in api.calls[setup_calls:]]
        # Exactly these, and no Put, Complete or Stop: the service refuses the first two on a
        # hosted run, and stopping one is the caller's choice, not the SDK's.
        assert sorted(set(ops)) == ["GetExperiment", "GetExperimentRun", "StartExperimentRun"]
        assert ops.count("StartExperimentRun") == 1


class TestTraceLogGroups:
    """The service's rule: a hosted run's experiment must have 1 to 5 trace log groups."""

    @pytest.mark.parametrize("groups", [None, [], ["/g1", "/g2", "/g3", "/g4", "/g5", "/g6"]])
    def test_an_experiment_without_the_right_number_is_refused_before_starting(
        self, groups: list[str] | None
    ) -> None:
        api = FakeExperimentsApi()
        if groups is None:
            made = experiment(api)
            del config_of(api._experiments[made["experimentId"]])["traceLogGroups"]
        else:
            made = experiment(api)
            config_of(api._experiments[made["experimentId"]])["traceLogGroups"] = groups
        with pytest.raises(UsageError, match="trace log groups") as caught:
            start_run(
                api,
                dataset=DATASET,
                experiment=made["experimentId"],
                agent_endpoint=ARN,
                evaluators=["E1"],
            )
        assert "experiments run --trace-log-group" in str(caught.value)
        assert requests(api, "StartExperimentRun") == []

    def test_five_groups_are_enough(self) -> None:
        api = FakeExperimentsApi()
        made = experiment(api, traceLogGroups=[f"/g{i}" for i in range(5)])
        assert start_run(
            api,
            dataset=DATASET,
            experiment=made["experimentId"],
            agent_endpoint=ARN,
            evaluators=["E1"],
        ).run_id

    def test_the_fake_gives_the_services_answer_when_the_sdk_check_is_skipped(self) -> None:
        api = FakeExperimentsApi()
        made = experiment(api)
        config_of(api._experiments[made["experimentId"]])["traceLogGroups"] = []
        with pytest.raises(ApiError) as caught:
            api.start_experiment_run(
                experimentId=made["experimentId"],
                target={"agentCoreRuntime": {"endpointArn": ENDPOINT_ARN}},
                dataset={"source": "AGENTCORE", "id": "ds-1"},
                evaluators=[{"evaluatorId": "E1"}],
            )
        assert (caught.value.code, caught.value.reason) == (
            "ValidationException",
            "HOSTED_TRACE_LOG_GROUPS",
        )


class TestStartWithAnExecutionRole:
    def test_the_role_is_sent_at_create_and_only_then(self) -> None:
        api = FakeExperimentsApi()
        started = start_run(
            api,
            dataset=DATASET,
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=RULE,
            create=hosted_create(execution_role_arn=ROLE),
        )
        (made,) = requests(api, "CreateExperiment")
        assert config_of(made)["executionRoleArn"] == ROLE
        assert config_of(started.experiment)["executionRoleArn"] == ROLE
        (sent,) = requests(api, "StartExperimentRun")
        assert "executionRoleArn" not in sent  # the role is the experiment's, not the run's

    def test_creating_without_a_role_is_refused_and_nothing_is_created_or_started(self) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(UsageError, match=r"needs an execution role: pass --execution-role-arn"):
            start_run(
                api,
                dataset=DATASET,
                experiment="new-gate",
                agent_endpoint=ENDPOINT_ARN,
                rule=RULE,
                create=hosted_create(execution_role_arn=None),
            )
        assert requests(api, "CreateExperiment") == []
        assert requests(api, "StartExperimentRun") == []

    def test_an_existing_experiment_is_used_without_a_role(self) -> None:
        api = FakeExperimentsApi()
        experiment(api, name="new-gate")
        started = start_run(
            api,
            dataset=DATASET,
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=RULE,
            create=hosted_create(execution_role_arn=None),
        )
        assert started.created is False

    def test_an_existing_experiment_with_the_same_role_is_used(self) -> None:
        api = FakeExperimentsApi()
        experiment(api, name="new-gate", executionRoleArn=ROLE)
        started = start_run(
            api,
            dataset=DATASET,
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=RULE,
            create=hosted_create(execution_role_arn=ROLE),
        )
        assert started.created is False
        assert len(requests(api, "CreateExperiment")) == 1  # the setup's own; start created none

    def test_an_existing_experiment_on_another_results_group_is_refused_and_nothing_starts(
        self,
    ) -> None:
        api = FakeExperimentsApi()
        experiment(api, name="new-gate", resultsLogGroup="/aws/cloudwatch/stored")
        with pytest.raises(UsageError, match=r"writes its results to /aws/cloudwatch/stored, not"):
            start_run(
                api,
                dataset=DATASET,
                experiment="new-gate",
                agent_endpoint=ENDPOINT_ARN,
                rule=RULE,
                create=hosted_create(results_log_group="/aws/cloudwatch/asked-for"),
            )
        assert requests(api, "StartExperimentRun") == []

    def test_an_existing_experiment_is_used_when_no_results_group_is_given(self) -> None:
        api = FakeExperimentsApi()
        experiment(api, name="new-gate", resultsLogGroup="/aws/cloudwatch/stored")
        started = start_run(
            api,
            dataset=DATASET,
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=RULE,
            create=hosted_create(results_log_group=None),
        )
        assert started.created is False
        assert len(requests(api, "StartExperimentRun")) == 1

    def test_a_created_experiment_uses_the_default_group_when_none_is_given(self) -> None:
        api = FakeExperimentsApi()
        start_run(
            api,
            dataset=DATASET,
            experiment="new-gate",
            agent_endpoint=ENDPOINT_ARN,
            rule=RULE,
            create=HostedCreate(
                service_name="svc",
                environment="beta",
                trace_log_groups=[GROUP],
                evaluators=[],
                execution_role_arn=ROLE,
            ),
        )
        (made,) = requests(api, "CreateExperiment")
        assert config_of(made)["resultsLogGroup"] == "/aws/cloudwatch/experiments/results"

    def test_an_existing_experiment_with_another_role_is_refused_and_nothing_starts(self) -> None:
        api = FakeExperimentsApi()
        experiment(api, name="new-gate", executionRoleArn="arn:aws:iam::111122223333:role/other")
        with pytest.raises(UsageError, match=r"runs as .*role/other"):
            start_run(
                api,
                dataset=DATASET,
                experiment="new-gate",
                agent_endpoint=ENDPOINT_ARN,
                rule=RULE,
                create=hosted_create(execution_role_arn=ROLE),
            )
        assert requests(api, "StartExperimentRun") == []

    def test_a_bad_role_arn_is_refused_before_the_service_is_asked(self) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(UsageError, match="not an IAM role ARN"):
            start_run(
                api,
                dataset=DATASET,
                experiment="new-gate",
                agent_endpoint=ENDPOINT_ARN,
                rule=RULE,
                create=hosted_create(execution_role_arn="not-an-arn"),
            )
        assert api.calls == []


class TestRunDescription:
    """A hosted run's description: checked first, sent on StartExperimentRun."""

    def test_it_is_sent_and_the_run_keeps_it(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        started = start_run(
            api,
            dataset=DATASET,
            experiment="release-gate",
            agent_endpoint=ARN,
            evaluators=["E1"],
            description="nightly: new prompt",
        )
        (sent,) = requests(api, "StartExperimentRun")
        assert sent["description"] == "nightly: new prompt"
        assert started.run["description"] == "nightly: new prompt"

    def test_an_empty_one_is_not_sent(self) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        start_run(
            api,
            dataset=DATASET,
            experiment="release-gate",
            agent_endpoint=ARN,
            evaluators=["E1"],
            description="",
        )
        (sent,) = requests(api, "StartExperimentRun")
        assert "description" not in sent

    @pytest.mark.parametrize("description", ["d" * 1025, "line one\nline two"])
    def test_an_invalid_one_is_a_usage_error_before_any_call(self, description: str) -> None:
        api = FakeExperimentsApi()
        experiment(api)
        before = len(api.calls)
        with pytest.raises(UsageError, match="description"):
            start_run(
                api,
                dataset=DATASET,
                experiment="release-gate",
                agent_endpoint=ARN,
                evaluators=["E1"],
                description=description,
            )
        assert len(api.calls) == before
