# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reported-run loop, end to end against the fake API."""

from __future__ import annotations

import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from omni_experiments import (
    AgentOutput,
    ApiError,
    Case,
    EvaluatorResult,
    TurnInput,
    UsageError,
    run_experiment,
)
from omni_experiments.agentcore import AgentCoreRuntimeInvoker
from omni_experiments.http_invoker import HttpInvoker
from omni_experiments.manage import update_experiment
from omni_experiments.runner import (
    _Api,
    _resolve_invoker,
    check_execution_role_arn,
    default_run_id,
    session_id_for,
)
from omni_experiments.types import TARGET_ERROR
from omni_experiments.wire import DEFAULT_RESULTS_LOG_GROUP

from .fake_api import FakeExperimentsApi
from .helpers import ROLE, RULE, ScriptedInvoker, config_of
from .stubs import StubEvaluator

EVALUATOR = StubEvaluator(["Builtin.Helpfulness"])
COMMON: dict[str, Any] = {
    "service_name": "support-agent",
    "environment": "beta",
    "results_log_group": "/aws/cloudwatch/experiments/results",
    "execution_role_arn": ROLE,
    "sleep": lambda _s: None,
    "env": {},  # hermetic: never pick up a CI build id from the environment running the tests
}


def run(api: FakeExperimentsApi, dataset: Path, invoker: Any, **overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        **COMMON,
        "dataset": str(dataset),
        "agent_endpoint": "https://agent.example.com/invoke",
        "api": api,
        "evaluator": EVALUATOR,
        "agent_invoker": invoker,
        "rule": RULE,
        "experiment": "pr-gate",
    }
    kwargs.update(overrides)
    return run_experiment(**kwargs)


def puts(api: FakeExperimentsApi) -> list[dict[str, Any]]:
    return [req for op, req in api.calls if op == "PutExperimentRunResults"]


def server_error(message: str = "The server failed to fulfill the request") -> ApiError:
    return ApiError("InternalServerException", message)


class CreatesThenFails(FakeExperimentsApi):
    """The service applies every put (so the first one creates the run), then answers 500."""

    def put_experiment_run_results(self, **kwargs: Any) -> dict[str, Any]:
        super().put_experiment_run_results(**kwargs)
        raise server_error()


class CompletesThenFails(FakeExperimentsApi):
    """The service completes the run, but the reply is lost: the caller sees a 500."""

    def complete_experiment_run(self, **kwargs: Any) -> dict[str, Any]:
        super().complete_experiment_run(**kwargs)
        raise server_error()


def stored_run(api: FakeExperimentsApi) -> dict[str, Any]:
    first = puts(api)[0]
    run: dict[str, Any] = api.get_experiment_run(
        experimentId=first["experimentId"], runId=first["runId"]
    )["run"]
    return run


class TestHappyPath:
    def test_a_passing_run_exits_zero_with_the_services_verdict(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        result = run(api, dataset_file, invoker)
        assert (result.exit_code, result.verdict, result.status) == (0, "PASSED", "COMPLETED")
        assert result.summary["passed"] == 3 and result.failed_cases == []
        assert result.experiment_arn and result.experiment_arn.startswith("arn:aws:cloudwatch:")

    def test_the_run_block_rides_only_on_the_first_put_and_carries_what_the_design_says(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(
            api,
            dataset_file,
            invoker,
            batch_size=2,
            run_id="build-7",
            agent_version="v3",
            metadata={"promptVersion": "7"},
        )
        sent = puts(api)
        assert len(sent) == 2 and "run" in sent[0] and "run" not in sent[1]
        block = sent[0]["run"]
        assert (
            block["producer"]["kind"] == "SDK" and block["producer"]["name"] == "omni-experiments"
        )
        # The run names the dataset it tested and the copy it used; the experiment has none.
        assert set(block["dataset"]) == {"source", "id", "name", "caseCount", "contentHash"}
        assert (block["dataset"]["source"], block["dataset"]["id"]) == ("FILE", "golden")
        assert block["dataset"]["name"] == "golden.jsonl"
        assert block["dataset"]["caseCount"] == 3
        assert block["dataset"]["contentHash"].startswith("sha256:")
        create = next(req for op, req in api.calls if op == "CreateExperiment")
        assert create["experimentType"] == "DATASET"
        assert create["experimentConfig"] == {
            "dataset": {
                "executionRoleArn": ROLE,
                "resultsLogGroup": "/aws/cloudwatch/experiments/results",
            }
        }
        assert block["rule"]["source"] == "INLINE"
        assert block["rule"]["gates"] == [{"metric": {"passRate": {}}, "bound": {"min": 0.9}}]
        assert block["target"] == {
            "httpsEndpoint": {"url": "https://agent.example.com/invoke", "version": "v3"}
        }
        assert block["metadata"] == {"promptVersion": "7"}
        assert sent[0]["runId"] == "build-7"

    def test_each_batch_has_its_own_client_token(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker, batch_size=1)
        tokens = [r["clientToken"] for r in puts(api)]
        assert len(tokens) == 3 and len(set(tokens)) == 3

    def test_every_turn_gets_its_own_trace_id_and_the_session_id_is_stable_per_case(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker, run_id="build-7")
        traces = [t for _i, _s, t in invoker.calls]
        assert len(set(traces)) == 3 and all(len(t) == 32 and t == t.lower() for t in traces)
        sessions = {i: s for i, s, _t in invoker.calls}
        assert sessions["I was charged twice"] == session_id_for("build-7", "refund-01")
        assert len(set(sessions.values())) == 3 and all(len(s) == 64 for s in sessions.values())
        reported = {item["caseId"]: item for req in puts(api) for item in req["results"]}
        assert reported["refund-01"]["turns"][0]["traceId"] in traces

    def test_the_sdk_sets_no_derived_status_or_pass_flag(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker)
        for req in puts(api):
            for item in req["results"]:
                assert not {"status", "passed"} & set(item)
                assert all(not {"passed", "threshold"} & set(e) for e in item["evaluators"])

    def test_a_failing_run_exits_one(self, api: FakeExperimentsApi, dataset_file: Path) -> None:
        bad = ScriptedInvoker(lambda _text: "irrelevant")  # does not contain the expected response
        result = run(api, dataset_file, bad)
        assert (result.exit_code, result.verdict) == (1, "FAILED")
        assert result.verdict_reason_code == "PASS_RATE_BELOW_MIN"
        assert {c.status for c in result.failed_cases} == {"FAILED"} and len(
            result.failed_cases
        ) == 3

    @pytest.mark.parametrize(
        ("control", "wire"),
        [
            ("latest-passed", {"latestPassed": {}}),
            ("exp-run-10", {"runId": "exp-run-10"}),
            ("run-0a1b2c", {"runId": "run-0a1b2c"}),  # a service-generated id is a valid control
            (None, None),
        ],
    )
    def test_control_rides_on_the_creating_put(
        self,
        api: FakeExperimentsApi,
        dataset_file: Path,
        invoker: ScriptedInvoker,
        control: str | None,
        wire: dict[str, Any] | None,
    ) -> None:
        # An earlier run that passed, for the control to name.
        first = run(api, dataset_file, invoker, run_id="base")
        if (
            wire and "runId" in wire
        ):  # a run of that id; the SDK can't name one run-, the service can
            stored = api._runs[(first.experiment_id, "base")]
            api._runs[(first.experiment_id, wire["runId"])] = {**stored, "runId": wire["runId"]}
        api.calls.clear()
        run(api, dataset_file, invoker, control=control, run_id="pr")
        assert puts(api)[0]["run"].get("control") == wire
        assert all("run" not in put for put in puts(api)[1:])

    def test_a_control_gate_needs_a_control(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        unit: dict[str, Any] = {}
        rule = {"gates": [{"metric": {"regressedCases": unit}, "bound": {"max": 3}}]}
        with pytest.raises(UsageError, match="pass control="):
            run(api, dataset_file, invoker, rule=rule, evaluators=["Builtin.Helpfulness"])
        assert api.calls == []

    def test_a_blank_control_is_a_usage_error(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        with pytest.raises(UsageError, match="latest-passed"):
            run(api, dataset_file, invoker, control=" ")

    def test_no_rule_means_scores_only_and_exit_zero(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        result = run(api, dataset_file, invoker, rule=None, evaluators=["Builtin.Helpfulness"])
        assert (result.exit_code, result.verdict, result.status) == (0, None, "COMPLETED")
        assert "run" in puts(api)[0] and "rule" not in puts(api)[0]["run"]

    def test_the_agent_endpoint_is_recorded_without_userinfo_or_query(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(
            api,
            dataset_file,
            invoker,
            agent_endpoint="https://user:secret@agent.example.com/invoke?token=abc",
        )
        recorded = puts(api)[0]["run"]["target"]["httpsEndpoint"]["url"]
        assert recorded == "https://agent.example.com/invoke" and "secret" not in json.dumps(
            api.calls, default=str
        )

    def test_cases_run_concurrently(self, api: FakeExperimentsApi, dataset_file: Path) -> None:
        barrier = threading.Barrier(
            3, timeout=5
        )  # only passes when three turns are in flight at once

        def wait_for_peers(text: str) -> str:
            barrier.wait()
            return f"answer: {text}"

        assert run(api, dataset_file, ScriptedInvoker(wait_for_peers), concurrency=3).exit_code == 0

    def test_multiple_batches_are_reported_as_cases_finish(
        self, api: FakeExperimentsApi, tmp_path: Path, invoker: ScriptedInvoker
    ) -> None:
        path = tmp_path / "five.jsonl"
        path.write_text(
            "".join(
                json.dumps({"case_id": f"c{i}", "input": f"q{i}", "expected_response": "answer"})
                + "\n"
                for i in range(5)
            )
        )
        run(api, path, invoker, batch_size=2)
        assert [len(r["results"]) for r in puts(api)] == [2, 2, 1]


class TestExperimentReuse:
    def test_runs_accumulate_under_one_experiment_and_it_is_created_once(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        first = run(api, dataset_file, invoker, run_id="build-1")
        second = run(api, dataset_file, invoker, run_id="build-2")
        assert first.experiment_id == second.experiment_id
        assert sum(1 for op, _ in api.calls if op == "CreateExperiment") == 1
        experiment = api.get_experiment(experimentId=first.experiment_id)["experiment"]
        assert experiment["runCount"] == 2

    def test_first_runs_with_the_same_key_but_different_tags_both_create_without_a_token_conflict(
        self, tagged_api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api = tagged_api
        # Simulates two first runs racing: neither sees the other's experiment when it looks.
        # The same key with different tags must not reuse one clientToken for different bodies.
        real_list = api.list_experiments
        api.list_experiments = lambda **_kw: {"items": []}  # type: ignore[method-assign]
        try:
            a = run(api, dataset_file, invoker, run_id="r-a", tags={"branch": "a"})
            b = run(api, dataset_file, invoker, run_id="r-b", tags={"branch": "b"})
        finally:
            api.list_experiments = real_list  # type: ignore[method-assign]
        assert a.experiment_id != b.experiment_id  # both created; the oldest wins on later lookups
        creates = [req for op, req in api.calls if op == "CreateExperiment"]
        assert len(creates) == 2 and creates[0]["clientToken"] != creates[1]["clientToken"]
        later = run(api, dataset_file, invoker, run_id="r-c", tags={"branch": "c"})
        assert later.experiment_id == a.experiment_id  # oldest-wins resolution still applies

    def test_the_create_token_is_stable_for_an_identical_request(
        self, tagged_api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api = tagged_api
        real_list = api.list_experiments
        api.list_experiments = lambda **_kw: {"items": []}  # type: ignore[method-assign]
        try:
            a = run(api, dataset_file, invoker, run_id="r-a", tags={"branch": "x"})
            b = run(api, dataset_file, invoker, run_id="r-b", tags={"branch": "x"})
        finally:
            api.list_experiments = real_list  # type: ignore[method-assign]
        assert a.experiment_id == b.experiment_id  # same request, same token: replayed, one create

    def test_a_ab_pair_is_two_runs_under_one_experiment_with_their_own_metadata(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        a = run(api, dataset_file, invoker, run_id="build-A", metadata={"promptVersion": "A"})
        b = run(api, dataset_file, invoker, run_id="build-B", metadata={"promptVersion": "B"})
        assert a.experiment_id == b.experiment_id
        runs = api.list_experiment_runs(experimentId=a.experiment_id)["items"]
        assert {r["runId"]: r["metadata"]["promptVersion"] for r in runs} == {
            "build-A": "A",
            "build-B": "B",
        }
        assert all(r["verdict"] == "PASSED" for r in runs)  # each run has its own verdict

    def test_the_dataset_is_part_of_the_derived_key(
        self, api: FakeExperimentsApi, dataset_file: Path, tmp_path: Path, invoker: ScriptedInvoker
    ) -> None:
        # Without --experiment, the same agent on another dataset is another experiment, and the
        # same dataset again is the same one. Each run names its dataset.
        other = tmp_path / "other.jsonl"
        other.write_text(
            json.dumps({"case_id": "x1", "input": "hi", "expected_response": "answer"}) + "\n"
        )
        a = run(api, dataset_file, invoker, experiment=None, run_id="r1")
        b = run(api, other, invoker, experiment=None, run_id="r2")
        again = run(api, dataset_file, invoker, experiment=None, run_id="r3")
        assert a.experiment_id != b.experiment_id
        assert again.experiment_id == a.experiment_id
        datasets = {
            e["experimentId"]: {
                r["datasetId"]
                for r in api.list_experiment_runs(experimentId=e["experimentId"])["items"]
            }
            for e in api.list_experiments()["items"]
        }
        assert datasets == {a.experiment_id: {"golden"}, b.experiment_id: {"other"}}

    def test_the_experiment_key_is_its_name_and_not_a_tag(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # The service can reject tags, so the lookup cannot depend on them.
        run(api, dataset_file, invoker, experiment="pr-gate")
        create = next(req for op, req in api.calls if op == "CreateExperiment")
        assert create["name"] == "pr-gate"
        assert "tags" not in create
        lookup = next(req for op, req in api.calls if op == "ListExperiments")
        assert lookup["targetServiceName"] == "support-agent"
        assert "tagFilters" not in lookup

    def test_a_derived_key_becomes_the_experiment_name(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        result = run(api, dataset_file, invoker, experiment=None)
        name = api.get_experiment(experimentId=result.experiment_id)["experiment"]["name"]
        assert name.startswith("support-agent-beta-") and len(name) < 256

    def test_tags_are_sent_only_when_given_and_the_services_refusal_is_not_hidden(
        self,
        api: FakeExperimentsApi,
        tagged_api: FakeExperimentsApi,
        dataset_file: Path,
        invoker: ScriptedInvoker,
    ) -> None:
        with pytest.raises(ApiError) as refused:
            run(api, dataset_file, invoker, tags={"branch": "fix"})
        assert refused.value.reason == "TAGS_NOT_SUPPORTED"
        assert api.list_experiments()["items"] == []  # no experiment left behind
        run(tagged_api, dataset_file, invoker, tags={"branch": "fix"})
        # The API takes tags on CreateExperiment but no longer returns them.
        (created,) = [req for op, req in tagged_api.calls if op == "CreateExperiment"]
        assert created["tags"] == {"branch": "fix"}

    def test_an_explicit_name_takes_runs_of_different_datasets(
        self, api: FakeExperimentsApi, dataset_file: Path, tmp_path: Path, invoker: ScriptedInvoker
    ) -> None:
        # The experiment doesn't fix a dataset, so a smoke set and a full set can be runs of
        # one experiment.
        other = tmp_path / "other.jsonl"
        other.write_text(
            json.dumps({"case_id": "x1", "input": "hi", "expected_response": "answer"}) + "\n"
        )
        first = run(api, dataset_file, invoker, experiment="pr-gate", run_id="r1")
        second = run(api, other, invoker, experiment="pr-gate", run_id="r2")
        assert first.experiment_id == second.experiment_id
        assert sum(1 for op, _ in api.calls if op == "CreateExperiment") == 1
        runs = api.list_experiment_runs(experimentId=first.experiment_id)["items"]
        assert {r["runId"]: (r["datasetSource"], r["datasetId"]) for r in runs} == {
            "r1": ("FILE", "golden"),
            "r2": ("FILE", "other"),
        }

    def test_an_existing_experiment_is_found_through_the_paged_items_lookup(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # The lookup reads `items` and follows nextToken; reading the pre-9e0e09c `experiments`
        # member would see nothing and create a duplicate experiment on every run.
        first = run(api, dataset_file, invoker, experiment="pr-gate", run_id="r1")
        for i in range(2, 5):
            run(api, dataset_file, invoker, experiment="pr-gate", run_id=f"r{i}")
        again = run(api, dataset_file, invoker, experiment="pr-gate", run_id="r5")
        assert again.experiment_id == first.experiment_id
        assert len(api.list_experiments()["items"]) == 1
        assert [op for op, _ in api.calls].count("CreateExperiment") == 1

    def test_the_lookup_follows_next_token_to_the_oldest_duplicate(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # Several first runs can each create an experiment for one key; the oldest wins. Force
        # one-item pages so finding it means following nextToken through `items` pages.
        first = run(api, dataset_file, invoker, experiment="pr-gate", run_id="r1")
        create = next(req for op, req in api.calls if op == "CreateExperiment")
        for i in range(2):
            api.create_experiment(**{**create, "clientToken": f"duplicate-{i}"})
        list_all = api.list_experiments
        api.list_experiments = lambda **kw: list_all(**{**kw, "maxResults": 1})  # type: ignore[method-assign]

        again = run(api, dataset_file, invoker, experiment="pr-gate", run_id="r2")

        assert again.experiment_id == first.experiment_id
        lookups = [req for op, req in api.calls if op == "ListExperiments"]
        assert any("nextToken" in req for req in lookups)

    def test_a_different_agent_gets_a_different_derived_experiment(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        a = run(
            api, dataset_file, invoker, experiment=None, agent_endpoint="https://a.example.com/x"
        )
        b = run(
            api, dataset_file, invoker, experiment=None, agent_endpoint="https://b.example.com/x"
        )
        assert a.experiment_id != b.experiment_id

    def test_each_run_of_a_reused_experiment_declares_its_own_evaluators(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        first = run(api, dataset_file, invoker, run_id="r1")
        other_rule = {
            "minPassRate": 0.5,
            "evaluators": [{"evaluatorId": "Builtin.Other", "minScore": 0.5}],
        }
        second = run(
            api,
            dataset_file,
            invoker,
            run_id="r2",
            rule=other_rule,
            evaluator=StubEvaluator(["Builtin.Other"]),
        )
        assert second.experiment_id == first.experiment_id
        assert second.verdict == "PASSED"
        blocks = [p["run"]["evaluators"] for p in puts(api) if "run" in p]
        assert blocks == [
            [{"evaluatorId": "Builtin.Helpfulness", "ratingScale": "NUMERIC"}],
            [{"evaluatorId": "Builtin.Other", "ratingScale": "NUMERIC"}],
        ]
        # Only the creating put carries the run block, and the cases name only the run's own.
        later = [p for p in puts(api) if "run" not in p]
        assert all(
            e["evaluatorId"] == "Builtin.Other"
            for p in later if p["runId"] == "r2"
            for item in p["results"] for e in item.get("evaluators", [])
        )  # fmt: skip

    def test_the_same_name_under_another_service_is_its_own_experiment(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # The lookup is scoped to the service, so two services can both call theirs pr-gate.
        a = run(api, dataset_file, invoker, run_id="r1")
        b = run(api, dataset_file, invoker, service_name="another-agent", run_id="r2")
        assert a.experiment_id != b.experiment_id

    def test_reusing_an_experiment_for_another_environment_is_refused(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker)
        with pytest.raises(UsageError, match="fixed at create"):
            run(api, dataset_file, invoker, environment="prod")

    def test_every_run_needs_evaluators(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        with pytest.raises(UsageError, match="a run needs evaluators"):
            run(api, dataset_file, invoker, rule=None)
        assert api.calls == []
        run(api, dataset_file, invoker)
        calls = len(api.calls)
        # An existing experiment has none to fall back on: the run must still declare its own.
        with pytest.raises(UsageError, match="a run needs evaluators"):
            run(api, dataset_file, invoker, rule=None, run_id="r2")
        assert len(api.calls) == calls

    def test_more_than_twenty_evaluators_are_refused_before_the_api_is_asked(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        extra = [f"E{i}" for i in range(20)]  # with the rule's, twenty-one
        with pytest.raises(UsageError, match=r"a run has 1 to 20 evaluators.*21"):
            run(api, dataset_file, invoker, evaluators=extra)
        assert api.calls == []

    def test_a_lower_is_better_rule_declares_its_direction_and_the_service_judges_by_max_score(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # The stub scores 1.0 for every answered case, above a maximum of 0.5: every case fails.
        lower = {
            "minPassRate": 0.9,
            "evaluators": [{"evaluatorId": "Builtin.Helpfulness", "maxScore": 0.5}],
        }
        result = run(api, dataset_file, invoker, rule=lower)
        (block,) = [p["run"] for p in puts(api) if "run" in p]
        assert block["evaluators"] == [
            {
                "evaluatorId": "Builtin.Helpfulness",
                "ratingScale": "NUMERIC",
                "scoreDirection": "LOWER_IS_BETTER",
            }
        ]
        assert block["rule"]["caseCriteria"] == [
            {"evaluator": {"evaluatorId": "Builtin.Helpfulness", "threshold": {"maxScore": 0.5}}}
        ]
        assert result.verdict == "FAILED"
        assert result.verdict_reason_code == "PASS_RATE_BELOW_MIN"

    def test_the_run_declares_rating_scales_from_the_rule_and_the_experiment_has_its_key_as_name(
        self, tagged_api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api = tagged_api
        result = run(api, dataset_file, invoker, tags={"branch": "fix"})
        experiment = api.get_experiment(experimentId=result.experiment_id)["experiment"]
        assert "evaluators" not in experiment
        (created,) = [req for op, req in api.calls if op == "CreateExperiment"]
        assert "evaluators" not in created
        (block,) = [p["run"] for p in puts(api) if "run" in p]
        assert block["evaluators"] == [
            {"evaluatorId": "Builtin.Helpfulness", "ratingScale": "NUMERIC"}
        ]
        assert created["tags"] == {"branch": "fix"}
        assert "tags" not in experiment
        assert experiment["name"] == "pr-gate"
        assert experiment["target"] == {
            "serviceName": "support-agent",
            "environment": "beta",
            "definition": {"httpsEndpoint": {"baseUrl": "https://agent.example.com"}},
        }


class TestAgentAndScoringFailures:
    def test_an_unreachable_agent_is_reported_without_a_trace_id_and_the_run_continues(
        self, api: FakeExperimentsApi, dataset_file: Path
    ) -> None:
        def invoke(text: str) -> str:
            return f"answer: {text}"

        class Flaky(ScriptedInvoker):
            def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
                if "twice" in turn_input:
                    return AgentOutput(
                        "",
                        trace_id,
                        TARGET_ERROR,
                        error="HTTP 503",
                        status_reason="TARGET_INVOKE_ERROR",
                    )
                return super().invoke(turn_input, session_id, trace_id)

        result = run(api, dataset_file, Flaky(invoke), rule={**RULE, "minPassRate": 0.5})
        assert result.summary["targetError"] == 1 and result.summary["passed"] == 2
        broken = next(i for r in puts(api) for i in r["results"] if i["caseId"] == "refund-01")
        assert (
            broken["statusReason"] == "TARGET_INVOKE_ERROR" and "traceId" not in broken["turns"][0]
        )
        assert [(c.case_id, c.status) for c in result.failed_cases] == [
            ("refund-01", "TARGET_ERROR")
        ]

    def test_an_invoker_that_raises_is_an_agent_error_not_a_crash(
        self, api: FakeExperimentsApi, dataset_file: Path
    ) -> None:
        def boom(_text: str) -> str:
            raise RuntimeError("kaput")

        result = run(api, dataset_file, ScriptedInvoker(boom), rule={**RULE, "minPassRate": 0.1})
        assert result.summary["targetError"] == 3
        item = puts(api)[0]["results"][0]
        assert item["statusReason"] == "TARGET_RESPONSE_INVALID" and "statusDetail" not in item

    def test_a_multi_turn_case_stops_at_the_failing_turn_and_reports_the_rest_as_not_run(
        self, api: FakeExperimentsApi, tmp_path: Path
    ) -> None:
        path = tmp_path / "multi.jsonl"
        path.write_text(
            json.dumps(
                {"case_id": "m1", "turns": [{"input": "one"}, {"input": "two"}, {"input": "three"}]}
            )
        )

        class FailsSecond(ScriptedInvoker):
            def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
                if turn_input == "two":
                    return AgentOutput("", trace_id, "TIMED_OUT", status_reason="TURN_TIME_LIMIT")
                return super().invoke(turn_input, session_id, trace_id)

        result = run(api, path, FailsSecond(), rule={**RULE, "minPassRate": 0.1})
        item = puts(api)[0]["results"][0]
        assert [t["input"] for t in item["turns"]] == ["one", "two"]
        assert all("traceId" in t for t in item["turns"])
        assert item["executionStatus"] == "TIMED_OUT" and result.summary["timedOut"] == 1

    def test_a_turns_session_is_shared_across_its_turns(
        self, api: FakeExperimentsApi, tmp_path: Path
    ) -> None:
        path = tmp_path / "multi.jsonl"
        path.write_text(
            json.dumps({"case_id": "m1", "turns": [{"input": "one"}, {"input": "two"}]})
        )
        invoker = ScriptedInvoker()
        run(api, path, invoker, rule=None, evaluators=["Builtin.Helpfulness"])
        assert (
            len({s for _i, s, _t in invoker.calls}) == 1
            and len({t for _i, _s, t in invoker.calls}) == 2
        )

    def test_an_evaluator_that_raises_makes_the_case_not_scored_not_failed(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        class Broken:
            def score(self, case: Case, outputs: list[AgentOutput]) -> list[EvaluatorResult]:
                raise ValueError("evaluate is down")

        result = run(
            api,
            dataset_file,
            invoker,
            evaluator=Broken(),
            rule={**RULE, "maxNotScoredRate": 1.0, "minPassRate": 0},
        )
        assert result.summary["notScored"] == 3 and result.summary["failed"] == 0
        entry = puts(api)[0]["results"][0]["evaluators"][0]
        assert entry["error"]["code"] == "SCORING_ERROR"

    def test_every_declared_evaluator_gets_an_entry_even_when_the_evaluator_skips_one(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(
            api,
            dataset_file,
            invoker,
            rule=None,
            evaluators=["A", "B"],
            evaluator=StubEvaluator(["A"]),
        )
        entries = {e["evaluatorId"]: e for e in puts(api)[0]["results"][0]["evaluators"]}
        assert set(entries) == {"A", "B"} and entries["B"]["error"]["code"] == "EVALUATOR_ERROR"


class TestStoppingAndErrors:
    def test_a_stop_request_reports_finished_cases_marks_the_rest_not_run_and_stops_the_run(
        self, api: FakeExperimentsApi, dataset_file: Path
    ) -> None:
        stop = threading.Event()

        class StopsAfterFirst(ScriptedInvoker):
            def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
                out = super().invoke(turn_input, session_id, trace_id)
                stop.set()  # as the CLI's SIGINT/SIGTERM handler does
                return out

        result = run(api, dataset_file, StopsAfterFirst(), concurrency=1, stop_event=stop)
        assert (result.exit_code, result.status, result.status_reason) == (
            2,
            "DID_NOT_FINISH",
            "STOPPED",
        )
        assert result.verdict == "DID_NOT_FINISH" and "stopped by the SDK" in (
            result.status_detail or ""
        )
        assert (
            result.summary["passed"] + result.summary["notRun"] == 3
            and result.summary["notRun"] == 2
        )
        reported = {i["caseId"]: i for r in puts(api) for i in r["results"]}
        assert sum(1 for i in reported.values() if i.get("statusReason") == "RUN_STOPPED") == 2
        assert [op for op, _ in api.calls][-1] == "StopExperimentRun"

    def test_stopping_before_anything_was_reported_creates_no_run(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        stop = threading.Event()
        stop.set()
        with pytest.raises(UsageError, match="no run was created"):
            run(api, dataset_file, invoker, stop_event=stop)
        assert (
            api.list_experiment_runs(
                experimentId=api.list_experiments()["items"][0]["experimentId"]
            )["items"]
            == []
        )

    def test_a_run_stopped_from_outside_is_not_retried_and_exits_two(
        self, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        class StoppedByAnotherUser(FakeExperimentsApi):
            def put_experiment_run_results(self, **kwargs: Any) -> dict[str, Any]:
                response = super().put_experiment_run_results(**kwargs)
                if (
                    kwargs.get("run") is not None
                ):  # right after the creating put, someone clicks Stop
                    self.stop_experiment_run(
                        experimentId=kwargs["experimentId"], runId=kwargs["runId"]
                    )
                return response

        api = StoppedByAnotherUser()
        result = run(api, dataset_file, invoker, batch_size=1)
        assert (result.exit_code, result.status_reason) == (2, "STOPPED")
        assert (
            sum(1 for op, _ in api.calls if op == "PutExperimentRunResults") == 2
        )  # the rejected put was not retried
        assert not any(op == "CompleteExperimentRun" for op, _ in api.calls)

    def test_retryable_errors_are_retried_with_the_same_client_token(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["PutExperimentRunResults"] = [
            ApiError("ThrottlingException", "slow down")
        ] * 2
        result = run(api, dataset_file, invoker)
        assert result.exit_code == 0
        sent = puts(api)
        assert len(sent) == 3 and len({r["clientToken"] for r in sent}) == 1

    def test_complete_is_retried_when_the_service_is_briefly_unavailable(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["CompleteExperimentRun"] = [
            ApiError("ServiceUnavailableException", "try again")
        ]
        assert run(api, dataset_file, invoker).exit_code == 0
        assert sum(1 for op, _ in api.calls if op == "CompleteExperimentRun") == 2

    def test_retries_give_up_and_the_run_is_stopped_best_effort(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["CompleteExperimentRun"] = [
            ApiError("ServiceUnavailableException", "down")
        ] * 5
        with pytest.raises(ApiError, match="ServiceUnavailable"):
            run(api, dataset_file, invoker)
        assert [op for op, _ in api.calls][-1] == "StopExperimentRun"

    def test_a_fatal_error_on_the_first_put_leaves_no_run_to_stop(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["PutExperimentRunResults"] = [
            ApiError("AccessDeniedException", "no permission")
        ]
        with pytest.raises(ApiError, match="AccessDenied") as exc:
            run(api, dataset_file, invoker)
        assert exc.value.exit_code == 3
        assert not any(op == "StopExperimentRun" for op, _ in api.calls)

    @pytest.mark.parametrize("code", ["ValidationException", "ThrottlingException"])
    def test_a_refusal_on_the_first_put_creates_nothing_so_nothing_is_stopped(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker, code: str
    ) -> None:
        api.fail_next["PutExperimentRunResults"] = [ApiError(code, "refused")] * 8  # every attempt
        with pytest.raises(ApiError, match=code) as exc:
            run(api, dataset_file, invoker)
        assert not any(op == "StopExperimentRun" for op, _ in api.calls)
        assert exc.value.run_note is None

    def test_a_server_error_is_retried_with_the_same_client_token(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["PutExperimentRunResults"] = [server_error()] * 2
        assert run(api, dataset_file, invoker).exit_code == 0
        sent = puts(api)
        assert len(sent) == 3 and len({r["clientToken"] for r in sent}) == 1

    def test_a_server_error_on_the_first_put_that_created_the_run_stops_it(
        self, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api = CreatesThenFails()
        with pytest.raises(ApiError, match="InternalServerException") as exc:
            run(api, dataset_file, invoker)
        first = puts(api)[0]
        assert stored_run(api)["status"] == "DID_NOT_FINISH"
        # Complete would mark every unreported case NOT_RUN and record a FAILED verdict.
        assert not any(op == "CompleteExperimentRun" for op, _ in api.calls)
        assert exc.value.run_note == (
            f"run {first['runId']} in experiment {first['experimentId']} "
            "was stopped (DID_NOT_FINISH)"
        )

    def test_a_server_error_on_the_first_put_that_created_nothing_is_stopped_quietly(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["PutExperimentRunResults"] = [server_error()] * 5
        with pytest.raises(ApiError, match="InternalServerException") as exc:
            run(api, dataset_file, invoker)
        assert len(puts(api)) == 5
        assert [op for op, _ in api.calls][-1] == "StopExperimentRun"  # tried, as it may exist
        assert exc.value.run_note is None  # the stop found no run, so nothing was left behind
        experiment_id = puts(api)[0]["experimentId"]
        assert api.list_experiment_runs(experimentId=experiment_id)["items"] == []

    def test_a_server_error_on_complete_that_did_complete_returns_the_real_verdict(
        self, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api = CompletesThenFails()
        result = run(api, dataset_file, invoker)
        assert (result.status, result.exit_code) == ("COMPLETED", 0)
        assert not any(op == "StopExperimentRun" for op, _ in api.calls)

    def test_a_server_error_on_complete_that_did_not_complete_stops_the_run_and_says_so(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["CompleteExperimentRun"] = [server_error()] * 5
        with pytest.raises(ApiError, match="InternalServerException") as exc:
            run(api, dataset_file, invoker)
        assert [op for op, _ in api.calls][-2:] == ["GetExperimentRun", "StopExperimentRun"]
        assert stored_run(api)["status"] == "DID_NOT_FINISH"
        assert exc.value.run_note is not None and "was stopped" in exc.value.run_note

    def test_when_the_run_cannot_be_read_back_the_original_error_is_raised_and_the_run_stopped(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["CompleteExperimentRun"] = [server_error("complete failed")] * 5
        api.fail_next["GetExperimentRun"] = [server_error("read failed")] * 5
        with pytest.raises(ApiError, match="complete failed"):
            run(api, dataset_file, invoker)
        assert [op for op, _ in api.calls][-1] == "StopExperimentRun"

    def test_a_refusal_on_complete_is_not_read_back_but_the_run_is_stopped(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["CompleteExperimentRun"] = [ApiError("ValidationException", "bad")]
        with pytest.raises(ApiError, match="ValidationException"):
            run(api, dataset_file, invoker)
        ops = [op for op, _ in api.calls]
        assert "GetExperimentRun" not in ops and ops[-1] == "StopExperimentRun"

    def test_when_the_stop_fails_too_the_note_names_the_run_that_may_still_be_running(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["CompleteExperimentRun"] = [server_error()] * 5
        api.fail_next["StopExperimentRun"] = [server_error()] * 5
        with pytest.raises(ApiError) as exc:
            run(api, dataset_file, invoker)
        first = puts(api)[0]
        assert exc.value.run_note == (
            f"run {first['runId']} in experiment {first['experimentId']} could not be stopped "
            "(InternalServerException) and may still be RUNNING; stop it with StopExperimentRun"
        )
        assert stored_run(api)["status"] == "RUNNING"

    @pytest.mark.parametrize(
        ("code", "unknown"),
        [
            ("InternalServerException", True),
            ("InternalServiceException", True),
            ("ServiceUnavailableException", True),
            ("ThrottlingException", False),
            ("ValidationException", False),
            ("AccessDeniedException", False),
            ("ConflictException", False),
        ],
    )
    def test_only_a_server_error_or_a_lost_reply_leaves_the_outcome_unknown(
        self, code: str, *, unknown: bool
    ) -> None:
        assert ApiError(code, "x").outcome_unknown is unknown

    def test_results_write_denied_exits_two_not_three(self) -> None:
        denied = ApiError(
            "AccessDeniedException", "RESULTS_WRITE_DENIED on /aws/cloudwatch/experiments/results"
        )
        assert denied.exit_code == 2 and ApiError("AccessDeniedException", "no iam").exit_code == 3
        by_reason = ApiError("AccessDeniedException", "denied", "RESULTS_WRITE_DENIED")
        assert by_reason.exit_code == 2

    @pytest.mark.parametrize(
        "code", ["ValidationException", "ConflictException", "ThrottlingException"]
    )
    def test_another_error_that_only_mentions_the_token_still_exits_three(self, code: str) -> None:
        echoed = ApiError(code, "value RESULTS_WRITE_DENIED is not allowed")
        assert echoed.exit_code == 3
        assert ApiError(code, "bad request", "RESULTS_WRITE_DENIED").exit_code == 3


def throttle() -> ApiError:
    return ApiError("ThrottlingException", "Rate exceeded")


class _FailsThenAnswers:
    """An API whose one operation raises the given errors in turn, then answers."""

    def __init__(self, errors: list[ApiError]) -> None:
        self.errors = list(errors)
        self.requests: list[dict[str, Any]] = []

    def put_experiment_run_results(self, **kwargs: Any) -> dict[str, Any]:
        self.requests.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        return {"ok": True}


class _Recorder:
    """Records each sleep and each jitter range; the jitter answers the top of its range."""

    def __init__(self) -> None:
        self.slept: list[float] = []
        self.ranges: list[tuple[float, float]] = []

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)

    def worst_case(self, low: float, high: float) -> float:
        self.ranges.append((low, high))
        return high


# The throttle backoff's ceilings: 0.5 s doubling, capped at 10 s, before each of 7 retries.
THROTTLE_CEILINGS = [0.5, 1.0, 2.0, 4.0, 8.0, 10.0, 10.0]


class TestThrottleBackoff:
    def call(self, errors: list[ApiError], recorder: _Recorder, **options: Any) -> Any:
        api = _FailsThenAnswers(errors)
        client = _Api(api, recorder.sleep, jitter=recorder.worst_case, **options)  # type: ignore[arg-type]
        return api, client

    def test_a_throttle_is_retried_eight_times_in_all_with_capped_doubling_ceilings(self) -> None:
        recorder = _Recorder()
        api, client = self.call([throttle()] * 8, recorder)
        with pytest.raises(ApiError, match="ThrottlingException"):
            client.call("put_experiment_run_results", clientToken="t")
        assert len(api.requests) == 8
        assert recorder.ranges == [(0.0, c) for c in THROTTLE_CEILINGS]
        assert recorder.slept == THROTTLE_CEILINGS  # no sleep after the last attempt

    def test_the_whole_throttle_budget_is_about_thirty_seconds_at_most(self) -> None:
        recorder = _Recorder()
        _api, client = self.call([throttle()] * 8, recorder)
        with pytest.raises(ApiError):
            client.call("put_experiment_run_results")
        assert 30.0 <= sum(recorder.slept) <= 36.0

    @pytest.mark.parametrize("seed", range(20))
    def test_each_throttle_sleep_is_drawn_from_zero_to_its_ceiling(self, seed: int) -> None:
        slept: list[float] = []
        api = _FailsThenAnswers([throttle()] * 8)
        draws = random.Random(seed)  # noqa: S311 - seeded for repeatable draws; not a secret
        client = _Api(api, slept.append, jitter=draws.uniform)  # type: ignore[arg-type]
        with pytest.raises(ApiError):
            client.call("put_experiment_run_results")
        assert len(slept) == len(THROTTLE_CEILINGS)
        assert all(0.0 <= s <= c for s, c in zip(slept, THROTTLE_CEILINGS, strict=True))

    def test_the_default_jitter_spreads_callers_throttled_together(self) -> None:
        def first_sleeps() -> list[float]:
            slept: list[float] = []
            client = _Api(_FailsThenAnswers([throttle()] * 3), slept.append)  # type: ignore[arg-type]
            client.call("put_experiment_run_results")
            return slept

        runs = [first_sleeps() for _ in range(10)]
        assert all(0.0 <= a <= 0.5 and 0.0 <= b <= 1.0 and 0.0 <= c <= 2.0 for a, b, c in runs)
        assert len({tuple(r) for r in runs}) > 1  # not in lockstep

    def test_every_retry_sends_the_same_arguments(self) -> None:
        recorder = _Recorder()
        api, client = self.call([throttle()] * 7, recorder)
        assert client.call("put_experiment_run_results", clientToken="tok", runId="r1") == {
            "ok": True
        }
        assert api.requests == [{"clientToken": "tok", "runId": "r1"}] * 8

    def test_a_429_with_another_code_is_backed_off_as_a_throttle(self) -> None:
        recorder = _Recorder()
        too_many = ApiError("TooManyRequestsException", "slow down", http_status=429)
        _api, client = self.call([too_many] * 2, recorder)
        client.call("put_experiment_run_results")
        assert recorder.ranges == [(0.0, 0.5), (0.0, 1.0)]

    def test_a_server_error_keeps_its_five_attempts_and_fixed_backoff(self) -> None:
        recorder = _Recorder()
        api, client = self.call([server_error()] * 5, recorder)
        with pytest.raises(ApiError, match="InternalServerException"):
            client.call("put_experiment_run_results")
        assert len(api.requests) == 5
        assert recorder.slept == [0.25, 0.5, 1.0, 2.0]
        assert recorder.ranges == []  # no jitter

    def test_throttles_and_server_errors_count_against_their_own_attempts(self) -> None:
        recorder = _Recorder()
        errors = [server_error()] * 4 + [throttle()] * 7
        api, client = self.call(errors, recorder)
        assert client.call("put_experiment_run_results") == {"ok": True}
        assert len(api.requests) == 12
        assert recorder.slept == [0.25, 0.5, 1.0, 2.0, *THROTTLE_CEILINGS]

    def test_a_stop_ends_a_throttled_call_without_sleeping(self) -> None:
        recorder = _Recorder()
        api = _FailsThenAnswers([throttle()] * 8)
        client = _Api(
            api,  # type: ignore[arg-type]
            recorder.sleep,
            should_stop=lambda: True,
            jitter=recorder.worst_case,
        )
        with pytest.raises(ApiError, match="ThrottlingException"):
            client.call("put_experiment_run_results")
        assert len(api.requests) == 1 and recorder.slept == []

    def test_a_non_retryable_error_is_raised_at_once(self) -> None:
        recorder = _Recorder()
        api, client = self.call([ApiError("ValidationException", "bad")], recorder)
        with pytest.raises(ApiError, match="ValidationException"):
            client.call("put_experiment_run_results")
        assert len(api.requests) == 1 and recorder.slept == []

    def test_a_throttled_put_is_retried_with_the_same_client_token_until_it_lands(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        api.fail_next["PutExperimentRunResults"] = [throttle()] * 7  # the last one allowed
        result = run(api, dataset_file, invoker)
        assert result.exit_code == 0
        sent = puts(api)
        assert len(sent) == 8 and len({r["clientToken"] for r in sent}) == 1


class TestInputsAreCheckedBeforeTheServiceIsTouched:
    def test_bad_local_input_never_calls_the_api(
        self, api: FakeExperimentsApi, tmp_path: Path, invoker: ScriptedInvoker
    ) -> None:
        dup = tmp_path / "dup.jsonl"
        dup.write_text('{"case_id": "c1", "input": "x"}\n{"case_id": "c1", "input": "y"}\n')
        with pytest.raises(UsageError, match="more than once"):
            run(api, dup, invoker)
        assert api.calls == []

    def test_an_agentcore_arn_gets_the_runtime_invoker(self) -> None:
        arn = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent/runtime-endpoint/DEFAULT"
        resolved, recorded = _resolve_invoker(arn, None)
        assert isinstance(resolved, AgentCoreRuntimeInvoker)
        assert recorded == arn

    def test_an_unknown_dataset_reference_names_the_forms_it_takes(
        self, api: FakeExperimentsApi, invoker: ScriptedInvoker
    ) -> None:
        with pytest.raises(UsageError, match="agentcore:<datasetId>"):
            run(api, Path("support-golden:3"), invoker)
        assert api.calls == []

    def test_a_custom_dataset_source_is_used_with_source_other(
        self, api: FakeExperimentsApi, invoker: ScriptedInvoker
    ) -> None:
        class Source:
            def load(self) -> list[Case]:
                return [Case("s1", (TurnInput(0, "hi", "answer"),))]

        result = run(api, Path("support-golden:3"), invoker, dataset_source=Source())
        assert result.exit_code == 0
        create = next(req for op, req in api.calls if op == "CreateExperiment")
        assert "dataset" not in config_of(create)
        dataset = puts(api)[0]["run"]["dataset"]
        assert dataset == {
            "source": "OTHER",
            "id": "support-golden",
            "version": "3",
            "caseCount": 1,
        }

    @pytest.mark.parametrize("bad", ["run-ABC", "has space", "", "x" * 129])
    def test_run_ids_the_service_would_reject_fail_locally(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker, bad: str
    ) -> None:
        with pytest.raises(UsageError):
            run(api, dataset_file, invoker, run_id=bad)
        assert api.calls == []

    def test_default_run_id_uses_the_ci_build_and_attempt_and_never_starts_with_run(self) -> None:
        assert default_run_id({"GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "2"}) == "ci-123-2"
        assert default_run_id({"CODEBUILD_BUILD_ID": "proj:abc-123"}) == "ci-proj-abc-123"
        generated = default_run_id({})
        assert generated.startswith("sdk-") and generated != default_run_id({})
        assert not default_run_id({"BUILD_ID": "run-5"}).startswith("run-")


def creates(api: FakeExperimentsApi) -> list[dict[str, Any]]:
    return [req for op, req in api.calls if op == "CreateExperiment"]


class TestTheControlIsCheckedBeforeAnyCaseRuns:
    """The service resolves the control only when the first results create the run; the SDK checks first."""

    def test_latest_passed_on_a_new_experiment_creates_nothing(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        with pytest.raises(UsageError, match=r"CONTROL_RUN_NOT_FOUND: .*doesn't exist yet"):
            run(api, dataset_file, invoker, control="latest-passed")
        assert invoker.calls == []
        assert [op for op, _ in api.calls] == ["ListExperiments"]

    def test_on_start_is_called_only_once_the_control_is_found(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        started: list[int] = []
        with pytest.raises(UsageError, match="CONTROL_RUN_NOT_FOUND"):
            run(
                api,
                dataset_file,
                invoker,
                control="latest-passed",
                on_start=lambda: started.append(1),
            )
        assert started == []
        run(api, dataset_file, invoker, run_id="base")
        run(
            api,
            dataset_file,
            invoker,
            control="base",
            run_id="pr",
            on_start=lambda: started.append(1),
        )
        assert started == [1]

    def test_latest_passed_with_no_passing_run_invokes_no_agent(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        bad = ScriptedInvoker(lambda _text: "irrelevant")
        assert run(api, dataset_file, bad, run_id="failed").verdict == "FAILED"
        api.calls.clear()
        with pytest.raises(UsageError, match=r"CONTROL_RUN_NOT_FOUND: .*none of its runs on FILE"):
            run(api, dataset_file, invoker, control="latest-passed", run_id="pr")
        assert invoker.calls == []
        assert [op for op, _ in api.calls] == [
            "ListExperiments",
            "GetExperiment",
            "ListExperimentRuns",
        ]

    def test_latest_passed_ignores_runs_on_another_dataset(
        self,
        api: FakeExperimentsApi,
        dataset_file: Path,
        invoker: ScriptedInvoker,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        other = tmp_path / "other.jsonl"
        other.write_text(dataset_file.read_text(encoding="utf-8"), encoding="utf-8")
        run(api, other, invoker, run_id="elsewhere")
        with pytest.raises(UsageError, match="CONTROL_RUN_NOT_FOUND"):
            run(api, dataset_file, invoker, control="latest-passed", run_id="pr")
        run(api, dataset_file, invoker, run_id="older")
        run(api, dataset_file, invoker, run_id="newer")
        capsys.readouterr()
        run(api, dataset_file, invoker, control="latest-passed", run_id="pr")
        assert "control: run newer (the latest that passed)" in capsys.readouterr().err

    def test_a_run_id_must_be_a_completed_run_of_the_experiment(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker, run_id="base")
        api.calls.clear()
        invoked = len(invoker.calls)
        with pytest.raises(UsageError, match=r"CONTROL_RUN_INVALID: --control nope .*no such run"):
            run(api, dataset_file, invoker, control="nope", run_id="pr")
        assert len(invoker.calls) == invoked
        assert "PutExperimentRunResults" not in [op for op, _ in api.calls]

    def test_a_run_id_on_another_dataset_is_refused(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker, tmp_path: Path
    ) -> None:
        other = tmp_path / "other.jsonl"
        other.write_text(dataset_file.read_text(encoding="utf-8"), encoding="utf-8")
        run(api, other, invoker, run_id="elsewhere")
        with pytest.raises(UsageError, match="ran on dataset FILE other, not FILE golden"):
            run(api, dataset_file, invoker, control="elsewhere", run_id="pr")

    def test_a_run_id_that_has_not_ended_is_refused(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        exp = run(api, dataset_file, invoker, run_id="base")
        api.put_experiment_run_results(
            experimentId=exp.experiment_id,
            runId="open",
            run={**puts(api)[0]["run"]},
            results=puts(api)[0]["results"][:1],
        )
        with pytest.raises(
            UsageError, match=r"--control open is a run of experiment .*, and it is RUNNING"
        ):
            run(api, dataset_file, invoker, control="open", run_id="pr")

    def test_the_control_needs_the_runs_evaluators(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker, run_id="base")
        rule = {
            "caseCriteria": [
                {"evaluator": {"evaluatorId": e, "threshold": {"minScore": 0.7}}}
                for e in ("Builtin.Helpfulness", "Builtin.Correctness")
            ],
            "gates": [
                {
                    "metric": {"evaluatorAverage": {"evaluatorId": "Builtin.Correctness"}},
                    "bound": {"vsControl": {"minDelta": 0, "mode": "ABSOLUTE"}},
                }
            ],
        }
        two = StubEvaluator(["Builtin.Helpfulness", "Builtin.Correctness"])
        with pytest.raises(
            UsageError,
            match=r"CONTROL_RUN_INVALID: --control base, whose evaluators differ from "
            r"the run's \(missing: Builtin\.Correctness; extra: none\)",
        ):
            run(api, dataset_file, invoker, evaluator=two, rule=rule, control="base", run_id="pr")
        assert [p["runId"] for p in puts(api)] == ["base"] * len(puts(api))  # nothing ran for pr

    def test_the_control_must_score_each_evaluator_on_the_runs_rating_scale(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker, run_id="base")  # Builtin.Helpfulness NUMERIC
        labels = {
            "minPassRate": 0.5,
            "evaluators": [{"evaluatorId": "Builtin.Helpfulness", "passLabels": ["Yes"]}],
        }
        with pytest.raises(
            UsageError,
            match=r"--control base, which scores Builtin\.Helpfulness as NUMERIC, not CATEGORICAL",
        ):
            run(api, dataset_file, invoker, rule=labels, control="base", run_id="pr")

    def test_latest_passed_skips_a_run_on_another_rating_scale(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        labels = {
            "minPassRate": 0.5,
            "evaluators": [{"evaluatorId": "Builtin.Helpfulness", "passLabels": ["Yes"]}],
        }
        run(api, dataset_file, invoker, rule=labels, run_id="old-labels")
        run(api, dataset_file, invoker, run_id="new-scores")  # newer, NUMERIC
        notes: list[str] = []
        run(
            api,
            dataset_file,
            invoker,
            rule=labels,
            control="latest-passed",
            run_id="pr",
            on_note=notes.append,
        )
        assert "control: run old-labels (the latest that passed)" in notes


class TestExecutionRole:
    def test_creating_an_experiment_without_a_role_is_refused_before_the_create(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # CreateExperiment needs a role; the SDK says so, naming the flag and the kwarg.
        with pytest.raises(UsageError, match=r"--execution-role-arn \(execution_role_arn= from"):
            run(api, dataset_file, invoker, execution_role_arn=None)
        assert creates(api) == []
        assert puts(api) == []

    def test_a_role_is_sent_at_create_in_the_dataset_config_and_the_experiment_keeps_it(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        result = run(api, dataset_file, invoker, execution_role_arn=ROLE)
        (made,) = creates(api)
        assert "executionRoleArn" not in made
        assert config_of(made)["executionRoleArn"] == ROLE
        stored = api.get_experiment(experimentId=result.experiment_id)["experiment"]
        assert stored["experimentType"] == "DATASET"
        assert config_of(stored)["executionRoleArn"] == ROLE

    def test_the_same_role_reuses_the_experiment_and_creates_nothing(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        first = run(api, dataset_file, invoker, run_id="a", execution_role_arn=ROLE)
        second = run(api, dataset_file, invoker, run_id="b", execution_role_arn=ROLE)
        assert first.experiment_id == second.experiment_id
        assert len(creates(api)) == 1

    def test_an_experiment_with_a_role_is_used_when_no_role_is_given(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # The role belongs to the experiment: a later run that does not name it is not a mismatch,
        # and reusing an experiment does not need one.
        first = run(api, dataset_file, invoker, run_id="a", execution_role_arn=ROLE)
        second = run(api, dataset_file, invoker, run_id="b", execution_role_arn=None)
        assert first.experiment_id == second.experiment_id
        assert len(creates(api)) == 1

    @pytest.mark.parametrize(
        ("roleless", "second_role", "message"),
        [
            (False, "arn:aws:iam::111122223333:role/other", "runs as .*role/experiments-role"),
            # An experiment from before every experiment needed a role has none.
            (True, ROLE, "has no execution role"),
        ],
    )
    def test_a_different_role_than_the_experiments_is_refused_and_no_run_is_added(
        self,
        api: FakeExperimentsApi,
        dataset_file: Path,
        invoker: ScriptedInvoker,
        roleless: bool,
        second_role: str,
        message: str,
    ) -> None:
        first = run(api, dataset_file, invoker, run_id="a", execution_role_arn=ROLE)
        if roleless:
            del config_of(api._experiments[first.experiment_id])["executionRoleArn"]
        with pytest.raises(UsageError, match=message):
            run(api, dataset_file, invoker, run_id="b", execution_role_arn=second_role)
        assert len(creates(api)) == 1
        assert len(puts(api)) == 1  # only the first run reported

    @pytest.mark.parametrize(
        "bad",
        [
            "experiments-role",
            "arn:aws:iam::111122223333:user/someone",
            "arn:aws:iam::1111:role/short-account",
            "arn:aws:iam::111122223333:role/",
            "arn:aws:s3:::bucket",
            "",
            " arn:aws:iam::111122223333:role/x",
            "arn:aws:iam::111122223333:role/x\n",  # e.g. read from a file or variable
            "arn:aws:iam::111122223333:role/x ",
            "arn:aws:iam::111122223333:role/x\t",
            "arn:aws:iam::111122223333:role/a b",
        ],
    )
    def test_something_that_is_not_a_role_arn_never_reaches_the_api(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker, bad: str
    ) -> None:
        with pytest.raises(UsageError, match="not an IAM role ARN"):
            run(api, dataset_file, invoker, execution_role_arn=bad)
        assert api.calls == []

    def test_the_longest_role_arn_the_model_allows_is_accepted_and_one_more_is_not(self) -> None:
        prefix = "arn:aws:iam::111122223333:role/"
        check_execution_role_arn(prefix + "x" * (2048 - len(prefix)))
        with pytest.raises(UsageError, match="not an IAM role ARN"):
            check_execution_role_arn(prefix + "x" * (2049 - len(prefix)))

    @pytest.mark.parametrize(
        "role",
        [
            "arn:aws:iam::111122223333:role/path/with/slashes/name",
            "arn:aws-us-gov:iam::111122223333:role/gov",
            "arn:aws-cn:iam::111122223333:role/cn",
        ],
    )
    def test_role_arns_the_model_allows_are_not_refused_locally(self, role: str) -> None:
        check_execution_role_arn(role)

    def test_a_role_in_another_account_is_the_services_refusal_not_a_crash(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        with pytest.raises(ApiError, match="must belong to the calling account"):
            run(api, dataset_file, invoker, execution_role_arn="arn:aws:iam::999999999999:role/x")
        assert not any(op == "PutExperimentRunResults" for op, _ in api.calls)


GROUP = "/aws/cloudwatch/experiments/results"
OTHER_GROUP = "/aws/cloudwatch/experiments/team-results"


class TestResultsLogGroup:
    """The results log group belongs to the experiment, like its execution role."""

    def test_a_group_other_than_the_experiments_is_refused_before_anything_runs(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        first = run(api, dataset_file, invoker, run_id="a", results_log_group=GROUP)
        turns, put_count = len(invoker.calls), len(puts(api))
        with pytest.raises(UsageError) as caught:
            run(api, dataset_file, invoker, run_id="b", results_log_group=OTHER_GROUP)
        message = str(caught.value)
        assert f"writes its results to {GROUP}, not {OTHER_GROUP}" in message
        assert "experiments update" in message
        assert "--results-log-group" in message
        # The agent was not asked anything, nothing was created and no run was reported.
        assert len(invoker.calls) == turns
        assert len(puts(api)) == put_count
        assert len(creates(api)) == 1
        assert first.experiment_id in api._experiments

    def test_a_group_left_out_uses_the_experiments_own_whatever_it_is(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # The CLI no longer fills in a default: an experiment on a custom group, run again
        # without naming it, is the ordinary case and must keep working.
        first = run(api, dataset_file, invoker, run_id="a", results_log_group=OTHER_GROUP)
        second = run(api, dataset_file, invoker, run_id="b", results_log_group=None)
        assert first.experiment_id == second.experiment_id
        assert len(creates(api)) == 1

    def test_a_group_that_differs_only_in_case_is_another_group(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # Log group names are case-sensitive: .../Results is not .../results.
        run(api, dataset_file, invoker, run_id="a", results_log_group=OTHER_GROUP)
        turns = len(invoker.calls)
        with pytest.raises(UsageError, match="writes its results to " + OTHER_GROUP):
            run(api, dataset_file, invoker, run_id="b", results_log_group=OTHER_GROUP.upper())
        assert len(invoker.calls) == turns

    def test_the_same_group_named_again_is_not_a_mismatch(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        first = run(api, dataset_file, invoker, run_id="a", results_log_group=OTHER_GROUP)
        second = run(api, dataset_file, invoker, run_id="b", results_log_group=OTHER_GROUP)
        assert first.experiment_id == second.experiment_id
        assert len(creates(api)) == 1

    def test_an_experiment_that_stores_no_group_is_not_refused(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # Nothing stored means unknown, not different: there is nothing the caller could fix.
        first = run(api, dataset_file, invoker, run_id="a", results_log_group=GROUP)
        del config_of(api._experiments[first.experiment_id])["resultsLogGroup"]
        second = run(api, dataset_file, invoker, run_id="b", results_log_group=OTHER_GROUP)
        assert second.experiment_id == first.experiment_id

    def test_a_new_experiment_uses_the_default_group_when_none_is_given(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker, results_log_group=None)
        (made,) = creates(api)
        assert config_of(made)["resultsLogGroup"] == DEFAULT_RESULTS_LOG_GROUP

    def test_a_new_experiment_uses_the_group_it_is_given(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker, results_log_group=OTHER_GROUP)
        (made,) = creates(api)
        assert config_of(made)["resultsLogGroup"] == OTHER_GROUP

    def test_a_group_changed_with_update_is_then_the_one_a_run_may_name(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        # Jay's workaround: `experiments update` first, then the run. The refusal points at it.
        first = run(api, dataset_file, invoker, run_id="a", results_log_group=GROUP)
        update_experiment(
            api,
            first.experiment_id,
            execution_role_arn=ROLE,
            results_log_group=OTHER_GROUP,
        )
        second = run(api, dataset_file, invoker, run_id="b", results_log_group=OTHER_GROUP)
        assert second.experiment_id == first.experiment_id
        with pytest.raises(UsageError, match="writes its results to " + OTHER_GROUP):
            run(api, dataset_file, invoker, run_id="c", results_log_group=GROUP)


ARN_AGENT = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent-AbC123"


def _read_timeout(invoker: Any) -> float:
    """The read timeout of the botocore client an AgentCoreRuntimeInvoker built."""
    return float(invoker._client.meta.config.read_timeout)  # the client is the thing that times out


class TestTurnTimeout:
    def test_a_runtime_agent_keeps_agentcores_300_seconds_when_none_is_given(self) -> None:
        resolved, _ = _resolve_invoker(ARN_AGENT, None)
        assert _read_timeout(resolved) == 300.0

    def test_a_runtime_agent_gets_the_timeout_asked_for(self) -> None:
        resolved, _ = _resolve_invoker(ARN_AGENT, None, 45.5)
        assert _read_timeout(resolved) == 45.5

    def test_an_http_spec_keeps_its_own_timeout_when_none_is_given(self, tmp_path: Path) -> None:
        spec = tmp_path / "agent.json"
        spec.write_text(json.dumps({"url": "https://a.example.com/x", "timeoutSeconds": 12}))
        resolved, _ = _resolve_invoker(str(spec), None)
        assert isinstance(resolved, HttpInvoker) and resolved._spec.timeout_seconds == 12.0

    def test_an_http_spec_is_overridden_by_the_timeout_asked_for(self, tmp_path: Path) -> None:
        spec = tmp_path / "agent.json"
        spec.write_text(json.dumps({"url": "https://a.example.com/x", "timeoutSeconds": 12}))
        resolved, _ = _resolve_invoker(str(spec), None, 7)
        assert isinstance(resolved, HttpInvoker)
        assert resolved._spec.timeout_seconds == 7.0
        assert resolved._spec.url == "https://a.example.com/x"  # nothing else about the spec moves

    def test_a_bare_https_url_gets_the_timeout_instead_of_the_default_sixty(self) -> None:
        resolved, _ = _resolve_invoker("https://a.example.com/x", None, 90)
        assert isinstance(resolved, HttpInvoker) and resolved._spec.timeout_seconds == 90.0

    def test_an_invoker_the_caller_built_is_never_silently_given_a_timeout(
        self, invoker: ScriptedInvoker
    ) -> None:
        with pytest.raises(UsageError, match="agent_invoker you passed"):
            _resolve_invoker(ARN_AGENT, invoker, 30)

    @pytest.mark.parametrize(
        "bad", [0, -1, 0.0, float("nan"), float("inf"), float("-inf"), True, "30", [30]]
    )
    def test_a_timeout_that_is_not_a_positive_finite_number_is_refused(self, bad: Any) -> None:
        with pytest.raises(UsageError, match="turn timeout"):
            _resolve_invoker(ARN_AGENT, None, bad)

    def test_run_experiment_refuses_a_bad_timeout_before_the_service_is_touched(
        self, api: FakeExperimentsApi, dataset_file: Path
    ) -> None:
        with pytest.raises(UsageError, match="turn timeout"):
            run(api, dataset_file, None, agent_invoker=None, turn_timeout_seconds=0)
        assert api.calls == []

    def test_a_slow_turn_times_out_at_the_limit_asked_for_not_the_specs(
        self, api: FakeExperimentsApi, dataset_file: Path, tmp_path: Path
    ) -> None:
        # End to end through run_experiment: the spec allows 50 s, the flag allows 0.3 s, and the
        # agent takes 5 s. The turn must end at the flag's limit, reported as TURN_TIME_LIMIT.
        release = threading.Event()

        class Slow(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                release.wait(5)
                body = b'{"output": "late"}'
                try:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass  # the client gave up first, as intended

            def log_message(self, format: str, *args: Any) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Slow)
        threading.Thread(
            target=lambda: server.serve_forever(poll_interval=0.01), daemon=True
        ).start()
        spec = tmp_path / "agent.json"
        spec.write_text(
            json.dumps({"url": f"http://127.0.0.1:{server.server_port}/", "timeoutSeconds": 50})
        )
        began = time.monotonic()
        try:
            result = run(
                api,
                dataset_file,
                None,
                agent_endpoint=str(spec),
                turn_timeout_seconds=0.3,
                concurrency=3,
            )
        finally:
            release.set()
            server.shutdown()
            server.server_close()
        took = time.monotonic() - began
        assert took < 4, f"the turns waited for the agent, not for the limit ({took:.1f}s)"
        reported = [i for req in puts(api) for i in req["results"]]
        assert reported and all(len(i["turns"]) == 1 for i in reported)
        assert {i["executionStatus"] for i in reported} == {"TIMED_OUT"}
        assert {i["statusReason"] for i in reported} == {"TURN_TIME_LIMIT"}
        assert result.status == "COMPLETED"


RUNTIME = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/support-AbC123"


class _RuntimeInvoker(AgentCoreRuntimeInvoker):
    """A Runtime invoker with a qualifier, answering like ScriptedInvoker without AgentCore."""

    def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
        return ScriptedInvoker().invoke(turn_input, session_id, trace_id)


class TestTargets:
    """``agent_endpoint`` becomes the experiment's target definition and the run's target."""

    def sent(self, api: FakeExperimentsApi) -> tuple[dict[str, Any], dict[str, Any]]:
        create = next(req for op, req in api.calls if op == "CreateExperiment")
        return create["target"]["definition"], puts(api)[0]["run"]["target"]

    def test_a_runtime_endpoint_arn_gives_the_runtime_and_the_endpoint(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        endpoint = RUNTIME + "/runtime-endpoint/live"
        result = run(api, dataset_file, invoker, agent_endpoint=endpoint, agent_version="12")
        definition, target = self.sent(api)
        assert definition == {"agentCoreRuntime": {"runtimeArn": RUNTIME}}
        assert target == {"agentCoreRuntime": {"endpointArn": endpoint, "version": "12"}}
        assert result.target == target  # the run's target as the service stored it

    def test_a_runtime_arn_names_the_endpoint_its_invoker_calls(
        self, api: FakeExperimentsApi, dataset_file: Path
    ) -> None:
        invoker = _RuntimeInvoker(RUNTIME, qualifier="live", client=object())
        run(api, dataset_file, invoker, agent_endpoint=RUNTIME)
        _definition, target = self.sent(api)
        assert target == {"agentCoreRuntime": {"endpointArn": RUNTIME + "/runtime-endpoint/live"}}

    def test_an_endpoint_arn_and_another_qualifier_are_refused(
        self, api: FakeExperimentsApi, dataset_file: Path
    ) -> None:
        invoker = _RuntimeInvoker(RUNTIME, qualifier="live", client=object())
        with pytest.raises(UsageError, match="names endpoint 'beta'"):
            run(api, dataset_file, invoker, agent_endpoint=RUNTIME + "/runtime-endpoint/beta")
        assert api.calls == []

    def test_an_https_agent_has_its_origin_as_base_url_and_its_url_on_the_run(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        url = "https://Agent.Example.com:8443/v1/invoke"
        run(api, dataset_file, invoker, agent_endpoint=url)
        definition, target = self.sent(api)
        assert definition == {"httpsEndpoint": {"baseUrl": "https://agent.example.com:8443"}}
        assert target == {"httpsEndpoint": {"url": url.lower()}}  # the host as recorded

    @pytest.mark.parametrize("endpoint", ["prompt-v3", "http://localhost:8080/invoke"])
    def test_anything_else_is_a_custom_target(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker, endpoint: str
    ) -> None:
        run(api, dataset_file, invoker, agent_endpoint=endpoint, agent_version="sonnet + p3")
        definition, target = self.sent(api)
        assert definition == {"custom": {}}
        assert target == {"custom": {"endpoint": endpoint, "version": "sonnet + p3"}}

    def test_a_reused_experiment_of_another_kind_is_refused_before_any_put(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker, run_id="first")  # an httpsEndpoint experiment
        with pytest.raises(UsageError, match="tests a httpsEndpoint target") as caught:
            run(api, dataset_file, invoker, run_id="second", agent_endpoint="prompt-v3")
        assert "custom" in str(caught.value) and "--experiment" in str(caught.value)
        assert [r["runId"] for r in puts(api)] == ["first"]

    def test_a_reused_experiment_for_another_runtime_is_refused(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker, run_id="first", agent_endpoint=RUNTIME)
        other = RUNTIME.replace("support-AbC123", "other-X")
        with pytest.raises(UsageError, match="not one of its endpoints"):
            run(api, dataset_file, invoker, run_id="second", agent_endpoint=other)
        assert [r["runId"] for r in puts(api)] == ["first"]

    def test_a_version_longer_than_the_api_allows_is_refused_locally(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        with pytest.raises(UsageError, match="1 to 128"):
            run(api, dataset_file, invoker, agent_version="v" * 129)
        assert api.calls == []


class TestExperimentsFromBeforeTargets:
    """An experiment that reads back with a custom target stays usable."""

    def custom_experiment(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> str:
        result = run(api, dataset_file, invoker, run_id="old", agent_endpoint="prompt-v1")
        assert api._experiments[result.experiment_id]["target"]["definition"] == {"custom": {}}
        return str(result.experiment_id)

    @pytest.mark.parametrize(
        ("endpoint", "expected"),
        [
            (RUNTIME, RUNTIME + "/runtime-endpoint/DEFAULT"),
            (RUNTIME + "/runtime-endpoint/live", RUNTIME + "/runtime-endpoint/live"),
            ("https://user:pw@agent.example.com/invoke?key=s", "https://agent.example.com/invoke"),
        ],
    )
    def test_a_run_of_any_kind_goes_in_as_custom_with_a_note(
        self,
        api: FakeExperimentsApi,
        dataset_file: Path,
        invoker: ScriptedInvoker,
        endpoint: str,
        expected: str,
    ) -> None:
        self.custom_experiment(api, dataset_file, invoker)
        notes: list[str] = []
        result = run(
            api, dataset_file, invoker, run_id="new", agent_endpoint=endpoint,
            agent_version="7", on_note=notes.append,
        )  # fmt: skip
        assert result.exit_code == 0
        sent = next(r for r in puts(api) if r["runId"] == "new")["run"]["target"]
        assert sent == {"custom": {"version": "7", "endpoint": expected}}
        assert len(notes) == 1 and "predates targets" in notes[0] and "'pr-gate'" in notes[0]
        assert "pw" not in json.dumps(api.calls, default=str)

    def test_the_note_goes_to_stderr_by_default(
        self,
        api: FakeExperimentsApi,
        dataset_file: Path,
        invoker: ScriptedInvoker,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        self.custom_experiment(api, dataset_file, invoker)
        capsys.readouterr()
        run(api, dataset_file, invoker, run_id="new", agent_endpoint=RUNTIME)
        err = capsys.readouterr().err
        assert err.count("note: experiment 'pr-gate' predates targets") == 1

    def test_a_custom_run_of_a_custom_experiment_has_no_note(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        self.custom_experiment(api, dataset_file, invoker)
        notes: list[str] = []
        run(
            api,
            dataset_file,
            invoker,
            run_id="new",
            agent_endpoint="prompt-v2",
            on_note=notes.append,
        )
        assert notes == []


class TestRunDescription:
    """A run's description: checked first, sent on the run block, kept on the run."""

    def test_it_rides_on_the_run_block_and_the_run_keeps_it(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        result = run(api, dataset_file, invoker, batch_size=2, description="prompt A: shorter")
        sent = puts(api)
        assert sent[0]["run"]["description"] == "prompt A: shorter"
        assert "run" not in sent[1]  # only the first put carries the run block
        got = api.get_experiment_run(experimentId=result.experiment_id, runId=result.run_id)
        assert got["run"]["description"] == "prompt A: shorter"
        (listed,) = api.list_experiment_runs(experimentId=result.experiment_id)["items"]
        assert listed["description"] == "prompt A: shorter"

    def test_1024_characters_are_sent_whole(
        self, api: FakeExperimentsApi, dataset_file: Path, invoker: ScriptedInvoker
    ) -> None:
        run(api, dataset_file, invoker, description="d" * 1024)
        assert puts(api)[0]["run"]["description"] == "d" * 1024

    @pytest.mark.parametrize("description", [None, ""])
    def test_without_one_none_is_sent(
        self,
        api: FakeExperimentsApi,
        dataset_file: Path,
        invoker: ScriptedInvoker,
        description: str | None,
    ) -> None:
        run(api, dataset_file, invoker, description=description)
        assert "description" not in puts(api)[0]["run"]

    @pytest.mark.parametrize(
        ("description", "message"),
        [
            ("d" * 1025, "1025 characters; the API allows 1024"),
            ("line one\nline two", "control character"),
            ("a\tb", "control character"),
            ("\u202e", "control character"),
        ],
    )
    def test_an_invalid_one_is_a_usage_error_before_any_call(
        self,
        api: FakeExperimentsApi,
        dataset_file: Path,
        invoker: ScriptedInvoker,
        description: str,
        message: str,
    ) -> None:
        with pytest.raises(UsageError, match=message):
            run(api, dataset_file, invoker, description=description)
        assert api.calls == []
