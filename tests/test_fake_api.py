# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fake API must behave like the service on the SDK path.

It follows the service (its model and its behavior): the
experiment fixes its target, and a run declares its evaluators and the dataset it tests, and names
the version of the target it tested.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from omni_experiments import ApiError, UsageError

from .fake_api import FakeExperimentsApi, HostedScript
from .helpers import ROLE, config_of

TRACE = "0123456789abcdef0123456789abcdef"
URL = "https://agent.example.com/invoke"
EVALUATORS: list[dict[str, Any]] = [{"evaluatorId": "E1", "ratingScale": "NUMERIC"}]
DATASET: dict[str, Any] = {"source": "FILE", "id": "golden", "name": "golden.jsonl"}
RUN_BLOCK: dict[str, Any] = {
    "producer": {"kind": "SDK", "name": "omni-experiments"},
    "dataset": {**DATASET, "caseCount": 2},
    "target": {"httpsEndpoint": {"url": URL}},
    "evaluators": EVALUATORS,
}


def target(definition: dict[str, Any] | None = None, service: str = "svc") -> dict[str, Any]:
    return {
        "serviceName": service,
        "environment": "beta",
        "definition": definition
        if definition is not None
        else {"httpsEndpoint": {"baseUrl": "https://agent.example.com"}},
    }


# The DATASET config's members. A test passes them as top-level overrides, and None leaves one out.
_CONFIG_MEMBERS = ("resultsLogGroup", "traceLogGroups", "executionRoleArn")


def create_request(**overrides: Any) -> dict[str, Any]:
    """A CreateExperiment request; ``resultsLogGroup=`` etc. go into the config."""
    config: dict[str, Any] = {
        "resultsLogGroup": "/aws/cloudwatch/results",
        "executionRoleArn": ROLE,
    }
    for member in _CONFIG_MEMBERS:
        if member in overrides:
            value = overrides.pop(member)
            if value is None:
                config.pop(member, None)
            else:
                config[member] = value
    request: dict[str, Any] = {
        "target": target(),
        "experimentType": "DATASET",
        "experimentConfig": {"dataset": config},
    }
    request.update(overrides)
    return request


def make_experiment(api: FakeExperimentsApi, **overrides: Any) -> str:
    return api.create_experiment(**create_request(**overrides))["experiment"]["experimentId"]


def case(case_id: str, score: float | None = 1.0, **overrides: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "caseId": case_id,
        "executionStatus": "COMPLETED",
        "turns": [{"traceId": TRACE}],
        "evaluators": [] if score is None else [{"evaluatorId": "E1", "score": score}],
    }
    item.update(overrides)
    return item


def gate(metric: str, side: str, value: float, evaluator_id: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"evaluatorId": evaluator_id} if evaluator_id else {}
    return {"metric": {metric: body}, "bound": {side: value}}


def rule(
    min_pass: float = 0.5,
    min_score: float = 0.7,
    max_not_scored: float | None = None,
    gates: list[dict[str, Any]] | None = None,
    criteria: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if gates is None:
        gates = [gate("passRate", "min", min_pass)]
        if max_not_scored is not None:
            gates.insert(0, gate("notScoredRate", "max", max_not_scored))
    if criteria is None:
        criteria = [{"evaluator": {"evaluatorId": "E1", "threshold": {"minScore": min_score}}}]
    return {"source": "INLINE", "caseCriteria": criteria, "gates": gates}


def put(
    api: FakeExperimentsApi, exp: str, run_id: str, results: list[dict[str, Any]], **kw: Any
) -> dict[str, Any]:
    kw.setdefault("run", RUN_BLOCK)
    return api.put_experiment_run_results(experimentId=exp, runId=run_id, results=results, **kw)


def code_of(exc: pytest.ExceptionInfo[ApiError]) -> tuple[str, str | None]:
    return exc.value.code, exc.value.reason


class TestExperiments:
    def test_create_is_idempotent_on_client_token_and_rejects_a_different_request(self) -> None:
        api = FakeExperimentsApi()
        kw = create_request(
            clientToken="t1", target=target(service="s"), resultsLogGroup="/aws/cloudwatch/r"
        )
        first = api.create_experiment(**kw)["experiment"]["experimentId"]
        assert api.create_experiment(**kw)["experiment"]["experimentId"] == first
        other = create_request(
            clientToken="t1", target=target(service="s"), resultsLogGroup="/aws/cloudwatch/other"
        )
        with pytest.raises(ApiError) as exc:
            api.create_experiment(**other)
        assert code_of(exc) == ("ConflictException", "CLIENT_TOKEN_REUSED")

    def test_evaluators_are_not_a_member_of_create_any_more(self) -> None:
        # botocore refuses a member the model lacks before anything is sent.
        api = FakeExperimentsApi()
        with pytest.raises(UsageError, match='Unknown parameter in input: "evaluators"'):
            make_experiment(api, evaluators=EVALUATORS)
        assert api.list_experiments()["items"] == []

    def test_an_experiment_shows_no_evaluators(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        assert "evaluators" not in api.get_experiment(experimentId=exp)["experiment"]
        assert "evaluators" not in api.list_experiments()["items"][0]

    def test_list_responses_carry_their_page_in_items(self) -> None:
        # The real API's List operations set `items`; there are no `experiments` or `runs`
        # members, so a caller that reads them silently sees nothing.
        api = FakeExperimentsApi()
        experiment_id = make_experiment(api)
        experiments = api.list_experiments()
        runs = api.list_experiment_runs(experimentId=experiment_id)
        assert set(experiments) == {"items"}
        assert set(runs) == {"items"}
        assert [e["experimentId"] for e in experiments["items"]] == [experiment_id]

    def test_list_filters_by_service_and_type_and_pages(self) -> None:
        api = FakeExperimentsApi(tags_enabled=True)
        for _ in range(3):
            make_experiment(api, tags={"team": "a"})
        make_experiment(api, tags={"team": "b"}, target=target(service="other"))
        assert len(api.list_experiments(targetServiceName="other")["items"]) == 1
        assert len(api.list_experiments(experimentType="DATASET")["items"]) == 4
        page = api.list_experiments(maxResults=2)
        assert len(page["items"]) == 2 and "nextToken" in page
        assert len(api.list_experiments(maxResults=2, nextToken=page["nextToken"])["items"]) == 2

    def test_tag_filters_are_not_a_member_and_experiments_carry_no_tags(self) -> None:
        api = FakeExperimentsApi(tags_enabled=True)
        exp = make_experiment(api, tags={"team": "a"})
        with pytest.raises(UsageError, match='Unknown parameter in input: "tagFilters"'):
            api.list_experiments(tagFilters=[{"key": "team", "value": "a"}])
        assert "tags" not in api.get_experiment(experimentId=exp)["experiment"]
        assert "tags" not in api.list_experiments()["items"][0]

    def test_target_run_count_leaves_out_live_control_runs_and_every_run_has_a_role(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")])
        assert api.get_experiment(experimentId=exp)["experiment"]["targetRunCount"] == 1
        assert api.list_experiments()["items"][0]["targetRunCount"] == 1
        assert api.get_experiment_run(experimentId=exp, runId="r1")["run"]["role"] == "TARGET"

    def test_delete_is_refused_while_a_run_is_active(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")])
        with pytest.raises(ApiError) as exc:
            api.delete_experiment(experimentId=exp)
        assert code_of(exc) == ("ConflictException", "EXPERIMENT_HAS_ACTIVE_RUNS")
        api.stop_experiment_run(experimentId=exp, runId="r1")
        assert api.delete_experiment(experimentId=exp) == {}
        with pytest.raises(ApiError) as missing:
            api.get_experiment(experimentId=exp)
        assert missing.value.code == "ResourceNotFoundException"

    def test_deleting_what_is_not_there_succeeds_with_an_empty_response(self) -> None:
        # The service answers the same for a missing, a deleted or another account's experiment.
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        assert api.delete_experiment(experimentId=exp) == {}
        assert api.delete_experiment(experimentId=exp) == {}
        assert api.delete_experiment(experimentId="exp-never-existed") == {}

    def test_delete_run_removes_an_ended_run_and_is_idempotent(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")])
        api.stop_experiment_run(experimentId=exp, runId="r1")
        assert api.delete_experiment_run(experimentId=exp, runId="r1") == {}
        assert api.list_experiment_runs(experimentId=exp)["items"] == []
        assert api.delete_experiment_run(experimentId=exp, runId="r1") == {}
        assert api.delete_experiment_run(experimentId=exp, runId="never") == {}
        assert api.get_experiment(experimentId=exp)["experiment"]["runCount"] == 0

    def test_delete_run_needs_the_experiment_and_refuses_an_active_run(self) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(ApiError) as missing:
            api.delete_experiment_run(experimentId="exp-never-existed", runId="r1")
        assert missing.value.code == "ResourceNotFoundException"
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")])
        with pytest.raises(ApiError) as active:
            api.delete_experiment_run(experimentId=exp, runId="r1")
        # The code is the message prefix; conflictType may be absent.
        assert active.value.code == "ConflictException"
        assert active.value.message.startswith("RUN_ACTIVE")

    def test_update_changes_only_what_is_given(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, name="a", description="d")
        before = api.get_experiment(experimentId=exp)["experiment"]
        after = api.update_experiment(experimentId=exp, name="b")["experiment"]
        assert after["name"] == "b" and after["description"] == "d"
        assert after["experimentConfig"] == before["experimentConfig"]
        cleared = api.update_experiment(experimentId=exp, description="")["experiment"]
        assert "description" not in cleared and cleared["name"] == "b"

    def test_update_with_nothing_is_a_validation_error(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        with pytest.raises(ApiError) as exc:
            api.update_experiment(experimentId=exp)
        assert exc.value.code == "ValidationException"
        assert exc.value.message.startswith("UPDATE_EMPTY")

    def test_update_replaces_the_config_in_full_and_validates_it(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        role = "arn:aws:iam::111122223333:role/other"
        config = {"dataset": {"executionRoleArn": role, "resultsLogGroup": "/aws/cloudwatch/r2"}}
        updated = api.update_experiment(experimentId=exp, experimentConfig=config)["experiment"]
        assert updated["experimentConfig"] == config  # the trace groups are gone
        bad = {"dataset": {"executionRoleArn": role.replace("1111", "9999"), "resultsLogGroup": "/aws/cloudwatch/r2"}}  # fmt: skip
        with pytest.raises(ApiError):
            api.update_experiment(experimentId=exp, experimentConfig=bad)
        with pytest.raises(ApiError) as mismatch:
            api.update_experiment(experimentId=exp, experimentConfig={"other": {}})
        assert "EXPERIMENT_CONFIG_MISMATCH" in mismatch.value.message

    def test_update_of_the_config_is_refused_while_a_run_is_active(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")])
        role = "arn:aws:iam::111122223333:role/other"
        config = {"dataset": {"executionRoleArn": role, "resultsLogGroup": "/aws/cloudwatch/r2"}}
        with pytest.raises(ApiError) as exc:
            api.update_experiment(experimentId=exp, experimentConfig=config)
        assert exc.value.code == "ConflictException"
        assert exc.value.message.startswith("EXPERIMENT_HAS_ACTIVE_RUNS")
        assert api.update_experiment(experimentId=exp, name="ok")["experiment"]["name"] == "ok"

    def test_list_has_no_dataset_filter_any_more(self) -> None:
        # An experiment has no dataset (each run names its own), so the model dropped datasetId.
        with pytest.raises(UsageError, match='Unknown parameter in input: "datasetId"'):
            FakeExperimentsApi().list_experiments(datasetId="golden")

    def test_the_experiment_has_no_dataset(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        stored = api.get_experiment(experimentId=exp)["experiment"]
        assert stored["experimentType"] == "DATASET"
        assert "dataset" not in config_of(stored)
        (item,) = api.list_experiments()["items"]
        assert item["experimentType"] == "DATASET"
        assert "dataset" not in config_of(item)

    def test_a_dataset_in_the_config_is_not_a_member_any_more(self) -> None:
        api = FakeExperimentsApi()
        request = create_request()
        request["experimentConfig"]["dataset"]["dataset"] = DATASET
        with pytest.raises(
            UsageError, match=r'Unknown parameter in experimentConfig\.dataset: "dataset"'
        ):
            api.create_experiment(**request)
        assert api.list_experiments()["items"] == []

    @pytest.mark.parametrize(
        "member", ["dataset", "resultsLogGroup", "traceLogGroups", "executionRoleArn"]
    )
    def test_the_old_top_level_members_are_not_members_of_create_any_more(
        self, member: str
    ) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(UsageError, match=f'Unknown parameter in input: "{member}"'):
            api.create_experiment(**{**create_request(), member: "x"})
        assert api.list_experiments()["items"] == []

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"experimentType": None}, "experimentType is required"),
            ({"experimentType": "LIVE"}, "experimentType is required"),
            ({"experimentConfig": None}, "experimentConfig is required"),
            ({"experimentConfig": {}}, "experimentConfig is required"),
            ({"experimentConfig": {"live": {}}}, "EXPERIMENT_CONFIG_MISMATCH"),
        ],
    )
    def test_create_needs_a_type_and_the_config_member_of_that_type(
        self, overrides: dict[str, Any], message: str
    ) -> None:
        api = FakeExperimentsApi()
        request = {k: v for k, v in {**create_request(), **overrides}.items() if v is not None}
        with pytest.raises(ApiError, match=message) as exc:
            api.create_experiment(**request)
        assert exc.value.code == "ValidationException"

    def test_list_refuses_an_unknown_experiment_type(self) -> None:
        with pytest.raises(ApiError, match="experimentType must be one of"):
            FakeExperimentsApi().list_experiments(experimentType="LIVE")

    @pytest.mark.parametrize(
        "group",
        ["/experiments/results", "results", "/aws/cloudwatch", "/aws/cloudwatch/has space"],
    )
    def test_the_results_log_group_must_be_a_valid_name_under_the_cloudwatch_prefix(
        self, group: str
    ) -> None:
        with pytest.raises(ApiError) as exc:
            make_experiment(FakeExperimentsApi(), resultsLogGroup=group)
        assert exc.value.code == "ValidationException"

    def test_trace_log_groups_are_limited_and_validated(self) -> None:
        api = FakeExperimentsApi()
        make_experiment(api, traceLogGroups=["/aws/spans"])
        bad_groups: list[list[str]] = [[], ["/ok"] * 11, ["has space"]]
        for bad in bad_groups:
            with pytest.raises(ApiError) as exc:
                make_experiment(api, traceLogGroups=bad)
            assert exc.value.code == "ValidationException"

    def test_tags_are_rejected_unless_the_fake_accepts_them(self) -> None:
        # The service can reject experiment tags; the fake does unless told to accept them.
        api = FakeExperimentsApi()
        with pytest.raises(ApiError) as create:
            make_experiment(api, tags={"team": "a"})
        assert code_of(create) == ("ValidationException", "TAGS_NOT_SUPPORTED")
        make_experiment(api, tags={})  # empty is not "given"
        make_experiment(FakeExperimentsApi(tags_enabled=True), tags={"team": "a"})


class TestRunCreation:
    def test_first_put_creates_the_run_and_later_puts_do_not(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        assert put(api, exp, "r1", [case("c1")])["runCreated"] is True
        assert put(api, exp, "r1", [case("c2")], run=None)["runCreated"] is False
        assert api.get_experiment_run(experimentId=exp, runId="r1")["run"]["source"] == "REPORTED"

    def test_the_creating_put_needs_run_info(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c1")], run=None)
        assert code_of(exc) == ("ValidationException", "RUN_INFO_REQUIRED")
        # A malformed first batch must not leave an empty run behind.
        assert api.list_experiment_runs(experimentId=exp)["items"] == []

    @pytest.mark.parametrize(
        "dataset", [None, {"source": "FILE", "id": "golden"}], ids=["no-dataset", "no-caseCount"]
    )
    def test_the_creating_put_needs_the_dataset_with_its_case_count(
        self, dataset: dict[str, Any] | None
    ) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        block = {k: v for k, v in {**RUN_BLOCK, "dataset": dataset}.items() if v is not None}
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c1")], run=block)
        assert code_of(exc) == ("ValidationException", "RUN_DATASET_REQUIRED")
        assert api.list_experiment_runs(experimentId=exp)["items"] == []

    @pytest.mark.parametrize(
        ("dataset", "reason"),
        [
            ({"id": "x", "caseCount": 1}, "FIELD_REQUIRED"),
            ({"source": "S3", "id": "x", "caseCount": 1}, "FIELD_INVALID"),
            ({"source": "FILE", "caseCount": 1}, "DATASET_ID_REQUIRED"),
            ({"source": "OTHER", "caseCount": 1}, "DATASET_ID_REQUIRED"),
            ({"source": "AGENTCORE", "name": "only-a-name", "caseCount": 1}, "DATASET_ID_REQUIRED"),
            ({**DATASET, "id": "", "caseCount": 1}, None),
            ({**DATASET, "name": "x" * 257, "caseCount": 1}, None),
            ({**DATASET, "caseCount": 0}, None),
            ({**DATASET, "caseCount": 100_001}, None),
            ({**DATASET, "caseCount": 1, "version": ""}, None),
            ({**DATASET, "caseCount": 1, "version": "v" * 129}, None),
            ({**DATASET, "caseCount": 1, "contentHash": "sha256:ABC"}, None),
            ({**DATASET, "caseCount": 1, "contentHash": "md5:" + "0" * 32}, None),
        ],
    )
    def test_a_malformed_run_dataset_fails_the_creating_put_and_leaves_no_run(
        self, dataset: dict[str, Any], reason: str | None
    ) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c1")], run={**RUN_BLOCK, "dataset": dataset})
        assert exc.value.code == "ValidationException"
        if reason is not None:
            assert exc.value.reason == reason
        assert api.list_experiment_runs(experimentId=exp)["items"] == []

    @pytest.mark.parametrize(
        "identity",
        [
            {"source": "FILE", "name": "golden.jsonl"},
            {"source": "OTHER", "id": "my-dataset"},
            {"source": "AGENTCORE", "id": "ds-123"},
        ],
    )
    def test_a_file_or_other_dataset_may_be_named_by_id_or_name_and_agentcore_needs_an_id(
        self, identity: dict[str, Any]
    ) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(
            api, exp, "r1", [case("c1")], run={**RUN_BLOCK, "dataset": {**identity, "caseCount": 1}}
        )

    def test_the_run_names_its_dataset_and_the_copy_it_used(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        block = {
            **RUN_BLOCK,
            "dataset": {
                **DATASET,
                "version": "v3",
                "caseCount": 2,
                "contentHash": "sha256:" + "a" * 64,
            },
        }
        put(api, exp, "r1", [case("c1")], run=block)
        run = api.get_experiment_run(experimentId=exp, runId="r1")["run"]
        assert run["dataset"] == block["dataset"]
        summary = api.list_experiment_runs(experimentId=exp)["items"][0]
        assert (
            summary["datasetSource"],
            summary["datasetId"],
            summary["datasetName"],
            summary["datasetVersion"],
        ) == ("FILE", "golden", "golden.jsonl", "v3")

    def test_runs_of_one_experiment_may_test_different_datasets(self) -> None:
        # RUN_DATASET_MISMATCH is gone: the experiment doesn't fix a dataset.
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "smoke", [case("c1")])
        full = {"source": "AGENTCORE", "id": "ds-full", "version": "2", "caseCount": 1}
        put(api, exp, "full", [case("c1")], run={**RUN_BLOCK, "dataset": full})
        by_run = {
            r["runId"]: (r.get("datasetSource"), r.get("datasetId"))
            for r in api.list_experiment_runs(experimentId=exp)["items"]
        }
        assert by_run == {"smoke": ("FILE", "golden"), "full": ("AGENTCORE", "ds-full")}

    def test_run_id_rules(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        for bad in ("run-ABC", "has space", "x" * 129):
            with pytest.raises(ApiError):
                put(api, exp, bad, [case("c1")])

    def test_a_later_put_with_different_run_details_is_a_definition_mismatch(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")])
        other = {**RUN_BLOCK, "dataset": {**DATASET, "caseCount": 3}}
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c2")], run=other)
        assert code_of(exc) == ("ConflictException", "RUN_DEFINITION_MISMATCH")
        put(api, exp, "r1", [case("c2")], run=RUN_BLOCK)  # an exact match is fine

    def test_an_ended_run_accepts_no_results(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")])
        api.complete_experiment_run(experimentId=exp, runId="r1")
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c2")], run=None)
        assert code_of(exc) == ("ConflictException", "RUN_TERMINAL")

    def test_rule_must_use_declared_evaluators_and_a_matching_rating_scale(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        undeclared = rule()
        undeclared["caseCriteria"][0]["evaluator"]["evaluatorId"] = "NOPE"
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c1")], run={**RUN_BLOCK, "rule": undeclared})
        assert code_of(exc) == ("ValidationException", "RULE_EVALUATOR_UNKNOWN")
        labels = rule()
        labels["caseCriteria"][0]["evaluator"]["threshold"] = {"passLabels": ["Yes"]}
        with pytest.raises(ApiError, match="NUMERIC") as exc:
            put(api, exp, "r2", [case("c1")], run={**RUN_BLOCK, "rule": labels})
        assert code_of(exc) == ("ValidationException", "RULE_THRESHOLD_MISMATCH")

    def test_same_client_token_replays_the_response_without_writing_again(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        first = put(api, exp, "r1", [case("c1")], clientToken="b1")
        again = put(api, exp, "r1", [case("c1")], clientToken="b1")
        assert first == again
        assert api.get_experiment_run(experimentId=exp, runId="r1")["run"]["status"] == "RUNNING"
        complete = api.complete_experiment_run(experimentId=exp, runId="r1")["run"]
        assert complete["caseRecordsWritten"] == 1  # one record, not two


class TestBatchValidation:
    def test_a_turn_needs_a_trace_id_except_not_run_and_invoke_errors(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        no_trace = case("c1", turns=[{"input": "q"}])
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [no_trace])
        assert code_of(exc) == ("ValidationException", "TRACE_ID_REQUIRED")
        timed_out = case(
            "c1",
            executionStatus="TIMED_OUT",
            statusReason="TURN_TIME_LIMIT",
            turns=[{"traceId": TRACE}, {"input": "q"}],
            evaluators=[],
        )
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [timed_out])
        assert code_of(exc) == ("ValidationException", "TRACE_ID_REQUIRED")
        invoke_error = case(
            "c2",
            executionStatus="TARGET_ERROR",
            statusReason="TARGET_INVOKE_ERROR",
            turns=[{"input": "q"}],
            evaluators=[],
        )
        not_run = case(
            "c3", executionStatus="NOT_RUN", statusReason="RUN_STOPPED", turns=[], evaluators=[]
        )
        assert put(api, exp, "r1", [invoke_error, not_run])["runCreated"] is True

    def test_one_bad_item_fails_the_whole_batch(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        bad = case("c2", turns=[{"input": "q"}])
        with pytest.raises(ApiError, match=r"results\[1\]"):
            put(api, exp, "r1", [case("c1"), bad])
        assert api.list_experiment_runs(experimentId=exp)["items"] == []

    def test_duplicate_case_and_attempt_in_a_batch_fails(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        with pytest.raises(ApiError, match="twice"):
            put(api, exp, "r1", [case("c1"), case("c1")])

    def test_status_reason_must_pair_with_the_execution_status(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        with pytest.raises(ApiError, match="not allowed"):
            put(api, exp, "r1", [case("c1", statusReason="SCORING_ERROR")])
        with pytest.raises(ApiError, match="not allowed"):
            put(api, exp, "r1", [case("c1", executionStatus="TARGET_ERROR")])

    def test_undeclared_or_repeated_evaluators_are_rejected(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c1", evaluators=[{"evaluatorId": "ZZ", "score": 1}])])
        assert code_of(exc) == ("ValidationException", "RESULT_EVALUATOR_UNKNOWN")
        assert exc.value.message == (
            "RESULT_EVALUATOR_UNKNOWN: results[0].evaluators[0].evaluatorId is 'ZZ', which the "
            "run doesn't declare"
        )
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c1", evaluators=[{"evaluatorId": "E1", "score": 1}] * 2)])
        assert code_of(exc) == ("ValidationException", "RESULT_EVALUATOR_DUPLICATE")

    def test_a_lower_attempt_is_rejected_and_a_repeat_bumps_the_revision(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1", attempt=2)])
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c1", attempt=1)], run=None)
        assert code_of(exc) == ("ConflictException", "ATTEMPT_REGRESSED")
        again = put(api, exp, "r1", [case("c1", attempt=2)], run=None)
        # A case write is its id and status: the API returns no attempt or revision.
        assert set(again["caseWrites"][0]) == {"caseId", "status"}


class TestVerdict:
    def run_with(
        self, scores: list[float | None], the_rule: dict[str, Any] | None, **block: Any
    ) -> dict[str, Any]:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        run_block = {**RUN_BLOCK, **block}
        if the_rule is not None:
            run_block["rule"] = the_rule
        put(api, exp, "r1", [case(f"c{i}", s) for i, s in enumerate(scores)], run=run_block)
        return api.complete_experiment_run(experimentId=exp, runId="r1")["run"]

    def test_pass_rate_met_passes(self) -> None:
        run = self.run_with([1.0, 1.0, 0.0], rule(min_pass=0.6), dataset=RUN_BLOCK["dataset"])
        assert run["status"] == "COMPLETED" and run["verdict"] == "PASSED"
        assert run["summary"]["passed"] == 2 and run["summary"]["failed"] == 1

    def test_pass_rate_missed_fails_with_the_decisive_check_and_a_sentence(self) -> None:
        run = self.run_with([1.0, 0.0, 0.0, 0.0], rule(min_pass=0.9))
        assert run["verdict"] == "FAILED" and run["verdictReasonCode"] == "PASS_RATE_BELOW_MIN"
        assert "pass rate 25% (required 90%)" in run["verdictReason"]
        assert [c["metric"] for c in run["checks"] if c["decisive"]] == [{"passRate": {}}]

    def test_no_rule_means_scores_only_and_no_verdict(self) -> None:
        run = self.run_with([1.0, 0.0], None)
        assert (
            run["status"] == "COMPLETED"
            and "verdict" not in run
            and "passRate" not in run["summary"]
        )
        assert run["metrics"][0]["average"] == 0.5

    def test_unscored_cases_count_against_the_not_scored_limit_before_pass_rate(self) -> None:
        run = self.run_with([1.0, None], rule(min_pass=0.1, max_not_scored=0.2))
        assert run["verdictReasonCode"] == "NOT_SCORED_RATE_ABOVE_MAX"
        assert run["summary"]["notScored"] == 1

    def test_declared_case_count_makes_unreported_cases_count_as_not_run(self) -> None:
        run = self.run_with(
            [1.0, 1.0], rule(min_pass=0.9), dataset={"source": "FILE", "id": "g", "caseCount": 4}
        )
        assert run["summary"]["casesTotal"] == 4 and run["summary"]["notRun"] == 2
        assert run["verdict"] == "FAILED"  # 2 of 4 passed: completed runs divide by casesTotal

    def test_stopping_a_run_with_a_rule_gives_did_not_finish(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")], run={**RUN_BLOCK, "rule": rule()})
        stopped = api.stop_experiment_run(experimentId=exp, runId="r1", detail="agent unreachable")[
            "run"
        ]
        assert (stopped["status"], stopped["statusReason"], stopped["verdict"]) == (
            "DID_NOT_FINISH",
            "STOPPED",
            "DID_NOT_FINISH",
        )
        assert stopped["statusDetail"] == "agent unreachable"
        assert not any(c["decisive"] for c in stopped["checks"])
        assert (
            api.stop_experiment_run(experimentId=exp, runId="r1")["run"]["status"]
            == "DID_NOT_FINISH"
        )

    def test_complete_twice_returns_the_stored_result(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")], run={**RUN_BLOCK, "rule": rule()})
        first = api.complete_experiment_run(experimentId=exp, runId="r1")["run"]
        assert api.complete_experiment_run(experimentId=exp, runId="r1")["run"] == first


class TestRunListing:
    def test_runs_are_listed_newest_first_with_their_dataset_version(self) -> None:
        clock = iter(datetime(2026, 10, 27, 12, 0, s, tzinfo=timezone.utc) for s in range(1, 100))
        api = FakeExperimentsApi(now=lambda: next(clock))
        exp = make_experiment(api)
        for run_id, version in (("a", "v1"), ("b", "v2"), ("c", "v1")):
            block = {**RUN_BLOCK, "dataset": {**DATASET, "version": version, "caseCount": 1}}
            put(api, exp, run_id, [case("c1")], run=block)
        runs = api.list_experiment_runs(experimentId=exp)["items"]
        assert [r["runId"] for r in runs] == ["c", "b", "a"]
        assert [r["datasetVersion"] for r in runs] == ["v1", "v2", "v1"]
        assert api.get_experiment(experimentId=exp)["experiment"]["runCount"] == 3


ARN = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent-AbC123"
ENDPOINT_ARN = ARN + "/runtime-endpoint/DEFAULT"
HOSTED_TARGET: dict[str, Any] = {"agentCoreRuntime": {"endpointArn": ENDPOINT_ARN}}
HOSTED_EXPERIMENT: dict[str, Any] = {
    "target": target({"agentCoreRuntime": {"runtimeArn": ARN}}),
    "traceLogGroups": ["/aws/bedrock-agentcore/runtimes/agent-AbC123-DEFAULT"],
}


HOSTED_DATASET: dict[str, Any] = {"source": "AGENTCORE", "id": "ds-1"}


def start(api: FakeExperimentsApi, exp: str, **kw: Any) -> dict[str, Any]:
    kw.setdefault("target", HOSTED_TARGET)
    kw.setdefault("dataset", HOSTED_DATASET)
    kw.setdefault("evaluators", EVALUATORS)
    run: dict[str, Any] = api.start_experiment_run(experimentId=exp, **kw)["run"]
    return run


def poll(api: FakeExperimentsApi, exp: str, run_id: str) -> dict[str, Any]:
    run: dict[str, Any] = api.get_experiment_run(experimentId=exp, runId=run_id)["run"]
    return run


class TestHostedRuns:
    """StartExperimentRun: the service runs the dataset; the caller only polls."""

    def test_a_started_run_is_hosted_running_and_has_a_service_generated_id(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        run = start(api, exp, dataset={**HOSTED_DATASET, "version": "3"}, metadata={"k": "v"})
        assert run["source"] == "HOSTED" and run["status"] == "RUNNING"
        assert run["runId"].startswith("run-") and len(run["runId"]) == 30
        # The version is the endpoint's, read when the run starts.
        assert run["target"] == {"agentCoreRuntime": {"endpointArn": ENDPOINT_ARN, "version": "1"}}
        # The dataset as the request named it; the service fills in the case count.
        assert run["dataset"] == {**HOSTED_DATASET, "version": "3", "caseCount": 3}
        assert run["metadata"] == {"k": "v"}
        assert run["batchEvaluation"]["sessionsCompleted"] == 0

    def test_it_runs_for_the_scripted_polls_with_growing_progress_then_completes(self) -> None:
        api = FakeExperimentsApi()
        api.hosted = HostedScript(polls=3, cases=6)
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        run_id = start(api, exp, rule=rule())["runId"]
        first, second, third = (poll(api, exp, run_id) for _ in range(3))
        assert (first["status"], second["status"], third["status"]) == (
            "RUNNING",
            "RUNNING",
            "COMPLETED",
        )
        assert first["batchEvaluation"]["sessionsCompleted"] == 2
        assert second["batchEvaluation"]["sessionsCompleted"] == 4
        assert third["summary"]["casesTotal"] == 6
        assert third["verdict"] == "PASSED"  # every case scored 0.9 against a 0.7 threshold
        assert poll(api, exp, run_id)["status"] == "COMPLETED"  # and it stays that way

    def test_a_low_score_gives_a_failed_verdict(self) -> None:
        api = FakeExperimentsApi()
        api.hosted = HostedScript(polls=1, score=0.1)
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        run = poll(api, exp, start(api, exp, rule=rule())["runId"])
        assert (run["status"], run["verdict"]) == ("COMPLETED", "FAILED")

    def test_a_run_the_service_cannot_finish_ends_did_not_finish_with_its_reason(self) -> None:
        api = FakeExperimentsApi()
        api.hosted = HostedScript(polls=1, ends_as="DID_NOT_FINISH", detail="AgentCore refused")
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        run = poll(api, exp, start(api, exp, rule=rule())["runId"])
        assert (run["status"], run["statusReason"], run["statusDetail"]) == (
            "DID_NOT_FINISH",
            "RUNNER_FAILED",
            "AgentCore refused",
        )
        assert run["verdict"] == "DID_NOT_FINISH"

    def test_stopping_goes_through_stopping_and_ends_stopped_with_the_detail(self) -> None:
        api = FakeExperimentsApi()
        api.hosted = HostedScript(polls=10)
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        run_id = start(api, exp)["runId"]
        stopped = api.stop_experiment_run(experimentId=exp, runId=run_id, detail="enough")["run"]
        assert stopped["status"] == "STOPPING"
        assert poll(api, exp, run_id)["status"] == "STOPPING"  # AgentCore takes a poll to stop
        ended = poll(api, exp, run_id)
        assert (ended["status"], ended["statusReason"], ended["statusDetail"]) == (
            "DID_NOT_FINISH",
            "STOPPED",
            "enough",
        )

    def test_stopping_a_finished_run_changes_nothing(self) -> None:
        api = FakeExperimentsApi()
        api.hosted = HostedScript(polls=1)
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        run_id = start(api, exp)["runId"]
        poll(api, exp, run_id)
        assert (
            api.stop_experiment_run(experimentId=exp, runId=run_id)["run"]["status"] == "COMPLETED"
        )

    def test_an_active_hosted_run_blocks_deleting_its_experiment(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        start(api, exp)
        with pytest.raises(ApiError) as caught:
            api.delete_experiment(experimentId=exp)
        assert code_of(caught) == ("ConflictException", "EXPERIMENT_HAS_ACTIVE_RUNS")

    def test_the_sdk_path_operations_are_refused_on_a_hosted_run(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        run_id = start(api, exp)["runId"]
        with pytest.raises(ApiError) as put_caught:
            api.put_experiment_run_results(
                experimentId=exp, runId=run_id, results=[case("c1")], run=RUN_BLOCK
            )
        assert code_of(put_caught) == ("ConflictException", "RUN_SOURCE_NOT_SUPPORTED")
        with pytest.raises(ApiError) as complete_caught:
            api.complete_experiment_run(experimentId=exp, runId=run_id)
        assert code_of(complete_caught) == ("ConflictException", "RUN_SOURCE_NOT_SUPPORTED")

    def test_the_same_token_returns_the_same_run_and_a_changed_request_is_refused(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        first = start(api, exp, clientToken="tok")
        assert start(api, exp, clientToken="tok")["runId"] == first["runId"]
        with pytest.raises(ApiError) as caught:
            start(api, exp, clientToken="tok", dataset={**HOSTED_DATASET, "version": "2"})
        assert code_of(caught) == ("ConflictException", "CLIENT_TOKEN_REUSED")
        assert len(api.list_experiment_runs(experimentId=exp)["items"]) == 1

    def test_only_an_agentcore_runtime_experiment_can_be_hosted(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **{**HOSTED_EXPERIMENT, "target": target()})
        with pytest.raises(ApiError) as caught:
            start(api, exp)
        assert code_of(caught) == ("ValidationException", "TARGET_MISMATCH")

    @pytest.mark.parametrize(
        ("dataset", "reason"),
        [
            (DATASET, "HOSTED_DATASET_UNSUPPORTED"),  # a FILE dataset
            ({"source": "OTHER", "id": "x"}, "HOSTED_DATASET_UNSUPPORTED"),
            ({"source": "AGENTCORE"}, "DATASET_ID_REQUIRED"),
            ({"id": "ds-1"}, "FIELD_REQUIRED"),
            ({**HOSTED_DATASET, "version": "DRAFT"}, "HOSTED_DATASET_DRAFT"),
            ({**HOSTED_DATASET, "version": "draft"}, "HOSTED_DATASET_DRAFT"),
            ({**HOSTED_DATASET, "caseCount": 3}, "HOSTED_DATASET_OUTPUT_ONLY"),
            ({**HOSTED_DATASET, "contentHash": "sha256:" + "a" * 64}, "HOSTED_DATASET_OUTPUT_ONLY"),
            ({**HOSTED_DATASET, "version": ""}, None),
            ({**HOSTED_DATASET, "version": "9" * 129}, None),
            ({**HOSTED_DATASET, "name": ""}, None),
            ({**HOSTED_DATASET, "name": "x" * 257}, None),
        ],
    )
    def test_the_run_names_a_published_agentcore_dataset_and_nothing_the_service_fills_in(
        self, dataset: dict[str, Any], reason: str | None
    ) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        with pytest.raises(ApiError) as caught:
            start(api, exp, dataset=dataset)
        assert caught.value.code == "ValidationException"
        if reason is not None:
            assert caught.value.reason == reason
        assert api.list_experiment_runs(experimentId=exp)["items"] == []

    def test_the_dataset_is_required_and_dataset_version_is_gone(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        with pytest.raises(ApiError) as caught:
            api.start_experiment_run(experimentId=exp, target=HOSTED_TARGET, evaluators=EVALUATORS)
        assert code_of(caught) == ("ValidationException", "FIELD_REQUIRED")
        with pytest.raises(UsageError, match='Unknown parameter in input: "datasetVersion"'):
            start(api, exp, datasetVersion="3")
        assert api.list_experiment_runs(experimentId=exp)["items"] == []

    def test_a_name_given_on_start_is_stored_and_returned(self) -> None:
        # The service keeps the start's dataset as given; it doesn't look the name up.
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        run = start(api, exp, dataset={**HOSTED_DATASET, "name": "golden"})
        assert run["dataset"]["name"] == "golden"
        assert poll(api, exp, run["runId"])["dataset"]["name"] == "golden"
        (row,) = api.list_experiment_runs(experimentId=exp)["items"]
        assert (row["datasetSource"], row["datasetId"], row["datasetName"]) == (
            "AGENTCORE",
            "ds-1",
            "golden",
        )
        unnamed = start(api, exp)
        assert "name" not in unnamed["dataset"]

    def test_runs_of_one_experiment_may_run_different_datasets(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        start(api, exp, dataset={"source": "AGENTCORE", "id": "ds-smoke"})
        start(api, exp, dataset={"source": "AGENTCORE", "id": "ds-full", "version": "4"})
        rows = api.list_experiment_runs(experimentId=exp)["items"]
        assert sorted((r["datasetId"], r["datasetVersion"]) for r in rows) == [
            ("ds-full", "4"),
            ("ds-smoke", "1"),
        ]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"target": {"agentCoreRuntime": {"endpointArn": ""}}},
            {"target": {"agentCoreRuntime": {"endpointArn": "a" * 2049}}},
            {"target": {}},
            {"rule": rule(criteria=[{"evaluator": {"evaluatorId": "Nope", "threshold": {}}}])},
        ],
    )
    def test_a_request_the_service_would_refuse_is_refused(self, kwargs: dict[str, Any]) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        with pytest.raises(ApiError) as caught:
            start(api, exp, **kwargs)
        assert caught.value.code == "ValidationException"
        assert api.list_experiment_runs(experimentId=exp)["items"] == []

    def test_an_unknown_experiment_is_not_found(self) -> None:
        with pytest.raises(ApiError) as caught:
            start(FakeExperimentsApi(), "exp-" + "0" * 26)
        assert caught.value.code == "ResourceNotFoundException"

    def test_a_hosted_run_is_listed_with_its_source(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        run_id = start(api, exp)["runId"]
        (row,) = api.list_experiment_runs(experimentId=exp)["items"]
        assert (row["runId"], row["source"], row["status"]) == (run_id, "HOSTED", "RUNNING")


class TestExecutionRole:
    ROLE = ROLE

    def create(self, api: FakeExperimentsApi, **overrides: Any) -> dict[str, Any]:
        request = create_request(target=target({"custom": {}}))
        config_of(request).update(overrides)
        made: dict[str, Any] = api.create_experiment(**request)["experiment"]
        return made

    def test_the_role_is_required(self) -> None:
        api = FakeExperimentsApi()
        request = create_request()
        del config_of(request)["executionRoleArn"]
        with pytest.raises(
            ApiError, match=r"experimentConfig\.dataset\.executionRoleArn"
        ) as caught:
            api.create_experiment(**request)
        assert code_of(caught) == ("ValidationException", "EXECUTION_ROLE_REQUIRED")
        assert api.list_experiments()["items"] == []

    def test_the_role_comes_back_in_the_dataset_config(self) -> None:
        api = FakeExperimentsApi()
        made = self.create(api, executionRoleArn=self.ROLE)
        got = api.get_experiment(experimentId=made["experimentId"])["experiment"]
        assert "executionRoleArn" not in got
        assert (
            config_of(made)["executionRoleArn"] == config_of(got)["executionRoleArn"] == self.ROLE
        )

    @pytest.mark.parametrize(
        ("role", "message"),
        [
            ("arn:aws:iam::111122223333:user/u", "must be an IAM role ARN"),
            ("role/short", "characters"),
            ("arn:aws:iam::111122223333:role/experiments-role\n", "must be an IAM role ARN"),
            ("arn:aws:iam::111122223333:role/experiments-role ", "must be an IAM role ARN"),
            ("arn:aws:iam::999999999999:role/other-account", "must belong to the calling account"),
            ("arn:aws:iam::111122223333:role/" + "x" * 2048, "characters"),
        ],
    )
    def test_a_role_the_model_or_the_service_would_refuse_is_refused(
        self, role: str, message: str
    ) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(ApiError, match=message) as caught:
            self.create(api, executionRoleArn=role)
        assert caught.value.code == "ValidationException"
        assert api.list_experiments()["items"] == []

    def test_a_listed_experiment_shows_the_role(self) -> None:
        api = FakeExperimentsApi()
        self.create(api, executionRoleArn=self.ROLE)
        (item,) = api.list_experiments()["items"]
        assert config_of(item).get("executionRoleArn") == self.ROLE


class TestTargets:
    """The experiment's target definition and each run's target, of the same kind."""

    @pytest.mark.parametrize(
        "definition",
        [
            {"agentCoreRuntime": {"runtimeArn": ARN}},
            {"lambda": {"functionArn": "arn:aws:lambda:us-east-1:111122223333:function:agent"}},
            {"httpsEndpoint": {"baseUrl": "https://agent.example.com:8443"}},
            {"custom": {}},
        ],
    )
    def test_each_kind_of_definition_is_accepted_and_returned(
        self, definition: dict[str, Any]
    ) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, target=target(definition))
        got = api.get_experiment(experimentId=exp)["experiment"]["target"]
        assert got == target(definition)

    @pytest.mark.parametrize(
        "definition",
        [
            {"agentCoreRuntime": {"runtimeArn": ENDPOINT_ARN}},  # an endpoint, not the runtime
            {"lambda": {"functionArn": "arn:aws:lambda:us-east-1:111122223333:function:f:live"}},
            {"httpsEndpoint": {"baseUrl": "http://agent.example.com"}},
            {"httpsEndpoint": {"baseUrl": "https://user:pw@agent.example.com"}},
            {"httpsEndpoint": {"baseUrl": "https://agent.example.com?x=1"}},
            {"httpsEndpoint": {"baseUrl": "https://agent.example.com#top"}},
            {"custom": {"anything": 1}},
            {},
            {"custom": {}, "httpsEndpoint": {"baseUrl": "https://agent.example.com"}},
        ],
    )
    def test_a_definition_the_service_would_refuse_is_refused(
        self, definition: dict[str, Any]
    ) -> None:
        api = FakeExperimentsApi()
        with pytest.raises(ApiError) as caught:
            make_experiment(api, target=target(definition))
        assert caught.value.code == "ValidationException"
        assert api.list_experiments()["items"] == []

    def test_a_run_of_another_kind_is_a_target_mismatch(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        block = {**RUN_BLOCK, "target": {"custom": {"version": "v1"}}}
        with pytest.raises(ApiError) as caught:
            put(api, exp, "r1", [case("c1")], run=block)
        assert code_of(caught) == ("ValidationException", "TARGET_MISMATCH")

    @pytest.mark.parametrize(
        ("endpoint_arn", "accepted"),
        [
            (ARN + "/runtime-endpoint/live", True),
            (ARN + "/runtime-endpoint/", False),
            (ARN + "/runtime-endpoint/a/b", False),
            (ARN + "X/runtime-endpoint/live", False),
            (ARN, False),
        ],
    )
    def test_a_runtime_endpoint_must_belong_to_the_experiments_runtime(
        self, endpoint_arn: str, accepted: bool
    ) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        block = {**RUN_BLOCK, "target": {"agentCoreRuntime": {"endpointArn": endpoint_arn}}}
        if accepted:
            assert put(api, exp, "r1", [case("c1")], run=block)["runCreated"] is True
            return
        with pytest.raises(ApiError) as caught:
            put(api, exp, "r1", [case("c1")], run=block)
        assert code_of(caught) == ("ValidationException", "TARGET_MISMATCH")
        with pytest.raises(ApiError) as hosted:
            start(api, exp, target=block["target"])
        assert code_of(hosted) == ("ValidationException", "TARGET_MISMATCH")

    @pytest.mark.parametrize(
        ("definition", "stored"),
        [
            ({"httpsEndpoint": {"baseUrl": "https://agent.example.com"}}, {"httpsEndpoint": {}}),
            ({"lambda": {"functionArn": "arn:aws:lambda:us-east-1:111122223333:function:f"}},
             {"lambda": {}}),
            ({"custom": {}}, {"custom": {}}),
        ],
    )  # fmt: skip
    def test_an_omitted_target_is_an_empty_one_of_the_experiments_kind(
        self, definition: dict[str, Any], stored: dict[str, Any]
    ) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, target=target(definition))
        block = {k: v for k, v in RUN_BLOCK.items() if k != "target"}
        put(api, exp, "r1", [case("c1")], run=block)
        assert api.get_experiment_run(experimentId=exp, runId="r1")["run"]["target"] == stored
        # The same omission on a later put is the same run, not a definition mismatch.
        assert put(api, exp, "r1", [case("c2")], run=block)["runCreated"] is False

    def test_an_agentcore_runtime_experiment_requires_the_target(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        block = {k: v for k, v in RUN_BLOCK.items() if k != "target"}
        with pytest.raises(ApiError) as caught:
            put(api, exp, "r1", [case("c1")], run=block)
        assert code_of(caught) == ("ValidationException", "TARGET_REQUIRED")

    def test_a_reported_https_run_may_not_carry_auth(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        auth: dict[str, Any] = {"none": {}}
        block = {**RUN_BLOCK, "target": {"httpsEndpoint": {"url": URL, "auth": auth}}}
        with pytest.raises(ApiError) as caught:
            put(api, exp, "r1", [case("c1")], run=block)
        assert code_of(caught) == ("ValidationException", "HTTPS_AUTH_NOT_ALLOWED")

    def test_userinfo_query_and_fragment_are_stripped_before_storing(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        with_userinfo = "https://user:pw@agent.example.com:8443/invoke?key=s#frag"
        block = {**RUN_BLOCK, "target": {"httpsEndpoint": {"url": with_userinfo, "version": "b7"}}}
        put(api, exp, "r1", [case("c1")], run=block)
        run = api.get_experiment_run(experimentId=exp, runId="r1")["run"]
        assert run["target"] == {
            "httpsEndpoint": {"url": "https://agent.example.com:8443/invoke", "version": "b7"}
        }
        custom = make_experiment(api, target=target({"custom": {}}))
        put(api, custom, "r1", [case("c1")], run={**RUN_BLOCK, "target": {"custom": {
            "endpoint": with_userinfo}}})  # fmt: skip
        stored = api.get_experiment_run(experimentId=custom, runId="r1")["run"]["target"]
        assert stored == {"custom": {"endpoint": "https://agent.example.com:8443/invoke"}}
        plain = {"custom": {"endpoint": "prompt-v3?not a url"}}
        put(api, custom, "r2", [case("c1")], run={**RUN_BLOCK, "target": plain})
        assert api.get_experiment_run(experimentId=custom, runId="r2")["run"]["target"] == plain

    def test_the_target_version_is_on_the_run_summary(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "v", [case("c1")], run={**RUN_BLOCK, "target": {"httpsEndpoint": {
            "url": URL, "version": "build-7"}}})  # fmt: skip
        put(api, exp, "none", [case("c1")])
        rows = {r["runId"]: r for r in api.list_experiment_runs(experimentId=exp)["items"]}
        assert rows["v"]["targetVersion"] == "build-7"
        assert "targetVersion" not in rows["none"]

    def test_a_hosted_run_takes_an_agentcore_runtime_only_and_ignores_an_input_version(
        self,
    ) -> None:
        api = FakeExperimentsApi()
        https = make_experiment(api, **{**HOSTED_EXPERIMENT, "target": target()})
        with pytest.raises(ApiError) as caught:
            start(api, https, target={"httpsEndpoint": {"url": URL}})
        assert code_of(caught) == ("ValidationException", "HOSTED_TARGET_UNSUPPORTED")
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        api.hosted = HostedScript(target_version="7")
        sent = {"agentCoreRuntime": {"endpointArn": ENDPOINT_ARN, "version": "99",
                                     "requestTemplate": '{"prompt": "{{turn.input}}"}'}}  # fmt: skip
        run = start(api, exp, target=sent)
        assert run["target"]["agentCoreRuntime"] == {
            "endpointArn": ENDPOINT_ARN,
            "requestTemplate": '{"prompt": "{{turn.input}}"}',
            "version": "7",
        }
        (row,) = api.list_experiment_runs(experimentId=exp)["items"]
        assert row["targetVersion"] == "7"


class TestGates:
    """Case criteria decide each case; gates, in order, decide the run."""

    def run_with(
        self, scores: list[float | None], the_rule: dict[str, Any], evaluators: Any = None
    ) -> dict[str, Any]:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        block = {**RUN_BLOCK, "rule": the_rule, "evaluators": evaluators or EVALUATORS}
        put(api, exp, "r1", [case(f"c{i}", s) for i, s in enumerate(scores)], run=block)
        return api.complete_experiment_run(experimentId=exp, runId="r1")["run"]

    def test_the_implicit_not_scored_gate_comes_first_and_every_gate_is_reported(self) -> None:
        run = self.run_with([1.0, None], rule(min_pass=0.9))
        assert [(c["metric"], c["bound"], c["passed"], c["decisive"]) for c in run["checks"]] == [
            ({"notScoredRate": {}}, {"max": 0.05}, False, True),
            ({"passRate": {}}, {"min": 0.9}, False, False),
        ]
        assert run["verdictReasonCode"] == "NOT_SCORED_RATE_ABOVE_MAX"

    def test_an_explicit_not_scored_gate_is_checked_where_it_is_listed(self) -> None:
        gates = [gate("passRate", "min", 0.9), gate("notScoredRate", "max", 0.2)]
        run = self.run_with([1.0, None], rule(gates=gates))
        assert [next(iter(c["metric"])) for c in run["checks"]] == ["passRate", "notScoredRate"]
        assert run["verdictReasonCode"] == "PASS_RATE_BELOW_MIN"

    def test_an_average_gate_fails_with_its_own_reason(self) -> None:
        gates = [gate("passRate", "min", 0.5), gate("evaluatorAverage", "min", 0.9, "E1")]
        run = self.run_with([1.0, 0.75], rule(gates=gates))
        assert run["verdictReasonCode"] == "AVERAGE_BELOW_MIN"
        decisive = next(c for c in run["checks"] if c["decisive"])
        assert decisive["metric"] == {"evaluatorAverage": {"evaluatorId": "E1"}}
        assert decisive["observed"] == 0.875

    def test_with_no_criteria_every_case_that_ran_passes(self) -> None:
        run = self.run_with([0.0, None], rule(criteria=[], gates=[gate("passRate", "min", 1.0)]))
        assert run["summary"]["passed"] == 2 and run["summary"]["passRate"] == 1.0
        assert run["verdict"] == "PASSED"

    def test_the_pass_rate_is_reported_without_a_pass_rate_gate(self) -> None:
        run = self.run_with([1.0, 0.0], rule(gates=[gate("notScoredRate", "max", 0.5)]))
        assert run["summary"]["passRate"] == 0.5 and run["verdict"] == "PASSED"

    def test_only_the_criteria_evaluators_decide_whether_a_case_is_scored(self) -> None:
        evaluators = [{"evaluatorId": "E1", "ratingScale": "NUMERIC"}, {"evaluatorId": "E2"}]
        run = self.run_with([1.0, 1.0], rule(min_pass=1.0), evaluators)  # E2 never scored
        assert run["summary"]["notScored"] == 0 and run["verdict"] == "PASSED"

    @pytest.mark.parametrize(
        ("the_rule", "reason"),
        [
            (rule(gates=[gate("passRate", "max", 0.5)]), "RULE_BOUND_INVALID"),
            (rule(gates=[gate("notScoredRate", "min", 0.5)]), "RULE_BOUND_INVALID"),
            (rule(gates=[gate("evaluatorAverage", "max", 0.5, "E1")]), "RULE_BOUND_INVALID"),
            (rule(gates=[gate("passRate", "min", 0.5)] * 2), "RULE_GATE_DUPLICATE"),
            (rule(gates=[gate("evaluatorAverage", "min", 0.5, "E9")]), "RULE_EVALUATOR_UNKNOWN"),
            (
                rule(gates=[gate("evaluatorAverage", "min", 0.5, "E2")]),
                "RULE_MIN_AVERAGE_NOT_NUMERIC",
            ),
            (
                rule(
                    criteria=[{"evaluator": {"evaluatorId": "E1", "threshold": {"minScore": 1}}}]
                    * 2
                ),
                "RULE_EVALUATOR_DUPLICATE",
            ),
            (rule(gates=[]), None),
            (rule(gates=[gate("passRate", "min", 1.5)]), None),
        ],
    )
    def test_a_rule_the_service_would_refuse_is_refused(
        self, the_rule: dict[str, Any], reason: str | None
    ) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        evaluators = [*EVALUATORS, {"evaluatorId": "E2"}]
        with pytest.raises(ApiError) as caught:
            put(
                api,
                exp,
                "r1",
                [case("c1")],
                run={**RUN_BLOCK, "rule": the_rule, "evaluators": evaluators},
            )
        assert code_of(caught) == ("ValidationException", reason)


class TestRunEvaluators:
    """Each run declares its evaluators; the experiment no longer does."""

    def test_a_reported_run_declares_them_on_the_creating_call(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        block = {k: v for k, v in RUN_BLOCK.items() if k != "evaluators"}
        # Checked before the cases, so a missing list is reported as such.
        bad_case = case("c1", evaluators=[{"evaluatorId": "E9", "score": 1}])
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [bad_case], run=block)
        assert code_of(exc) == ("ValidationException", "EVALUATOR_COUNT")
        assert exc.value.message == "EVALUATOR_COUNT: run.evaluators has 1 to 20 evaluators"
        assert api.list_experiment_runs(experimentId=exp)["items"] == []
        put(api, exp, "r1", [case("c1")])
        run = api.get_experiment_run(experimentId=exp, runId="r1")["run"]
        assert run["evaluators"] == EVALUATORS

    @pytest.mark.parametrize(
        ("evaluators", "reason", "message"),
        [
            ([], "EVALUATOR_COUNT", "EVALUATOR_COUNT: run.evaluators has 1 to 20 evaluators"),
            (
                [{"evaluatorId": f"E{i}"} for i in range(21)],
                "EVALUATOR_COUNT",
                "EVALUATOR_COUNT: run.evaluators has 1 to 20 evaluators",
            ),
            (
                [{"evaluatorId": "E1"}, {"evaluatorId": "E1"}],
                "EVALUATOR_DUPLICATE",
                "EVALUATOR_DUPLICATE: run.evaluators[1] declares evaluator 'E1' more than once",
            ),
            (
                [{"evaluatorId": "E1", "level": "CASE"}],
                "FIELD_INVALID",
                "FIELD_INVALID: run.evaluators[0].level is not a valid value",
            ),
            (
                [{"evaluatorId": "E1", "ratingScale": "BINARY"}],
                "FIELD_INVALID",
                "FIELD_INVALID: run.evaluators[0].ratingScale is not a valid value",
            ),
            (
                [{"evaluatorId": ""}],
                "FIELD_REQUIRED",
                "FIELD_REQUIRED: run.evaluators[0].evaluatorId is required",
            ),
        ],
    )
    def test_a_list_the_service_would_refuse_is_refused(
        self, evaluators: list[dict[str, Any]], reason: str, message: str
    ) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        with pytest.raises(ApiError) as exc:
            put(
                api,
                exp,
                "r1",
                [case("c1", evaluators=[])],
                run={**RUN_BLOCK, "evaluators": evaluators},
            )
        assert code_of(exc) == ("ValidationException", reason)
        assert exc.value.message == message

    def test_twenty_evaluators_are_enough_for_a_reported_run(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        many = [{"evaluatorId": f"E{i}"} for i in range(1, 21)]
        assert put(api, exp, "r1", [case("c1")], run={**RUN_BLOCK, "evaluators": many})[
            "runCreated"
        ]

    @pytest.mark.parametrize(
        ("field_rule", "path"),
        [
            (rule(), "caseCriteria[0].evaluator"),
            (
                rule(criteria=[], gates=[gate("evaluatorAverage", "min", 0.5, "NOPE")]),
                "gates[0].metric.evaluatorAverage",
            ),
        ],
    )
    def test_the_rule_may_name_only_the_runs_evaluators(
        self, field_rule: dict[str, Any], path: str
    ) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        named = field_rule["caseCriteria"][0]["evaluator"] if field_rule["caseCriteria"] else None
        if named is not None:
            named["evaluatorId"] = "NOPE"
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c1")], run={**RUN_BLOCK, "rule": field_rule})
        assert code_of(exc) == ("ValidationException", "RULE_EVALUATOR_UNKNOWN")
        assert exc.value.message == (
            f"RULE_EVALUATOR_UNKNOWN: run.rule.{path} names evaluator 'NOPE', which is not one "
            "of the run's evaluators"
        )
        hosted = make_experiment(api, **HOSTED_EXPERIMENT)
        with pytest.raises(ApiError) as exc:
            start(api, hosted, rule=field_rule)
        assert exc.value.message.startswith(f"RULE_EVALUATOR_UNKNOWN: rule.{path} names")

    def test_an_average_needs_the_runs_evaluator_to_be_numeric(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        averaged = rule(criteria=[], gates=[gate("evaluatorAverage", "min", 0.5, "E1")])
        block = {**RUN_BLOCK, "rule": averaged, "evaluators": [{"evaluatorId": "E1"}]}
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c1")], run=block)
        assert code_of(exc) == ("ValidationException", "RULE_MIN_AVERAGE_NOT_NUMERIC")
        assert exc.value.message == (
            "RULE_MIN_AVERAGE_NOT_NUMERIC: run.rule.gates[0].metric.evaluatorAverage gates on an "
            "average, which only an evaluator whose ratingScale is NUMERIC has ('E1')"
        )

    def test_later_calls_are_checked_against_the_stored_runs_evaluators(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")])
        e2 = case("c2", evaluators=[{"evaluatorId": "E2", "score": 1}])
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [e2], run=None)
        assert code_of(exc) == ("ValidationException", "RESULT_EVALUATOR_UNKNOWN")

    def test_a_resent_run_block_must_repeat_the_evaluators_exactly(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")])
        put(api, exp, "r1", [case("c2")], run=RUN_BLOCK)  # identical: fine
        for evaluators in ([{"evaluatorId": "E1"}], [*EVALUATORS, {"evaluatorId": "E2"}], None):
            block = {**RUN_BLOCK, "evaluators": evaluators}
            with pytest.raises(ApiError) as exc:
                put(api, exp, "r1", [case("c3")], run=block)
            assert code_of(exc) == ("ConflictException", "RUN_DEFINITION_MISMATCH")
            assert (
                exc.value.message == "run differs from the details stored when the run was created"
            )

    def test_runs_of_one_experiment_are_scored_by_their_own_evaluators(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        both = [*EVALUATORS, {"evaluatorId": "E2", "ratingScale": "NUMERIC"}]
        scored = [{"evaluatorId": "E1", "score": 1.0}, {"evaluatorId": "E2", "score": 0.5}]
        put(api, exp, "one", [case("c1")])
        put(api, exp, "two", [case("c1", evaluators=scored)], run={**RUN_BLOCK, "evaluators": both})
        one = api.complete_experiment_run(experimentId=exp, runId="one")["run"]
        two = api.complete_experiment_run(experimentId=exp, runId="two")["run"]
        assert [m["evaluatorId"] for m in one["metrics"]] == ["E1"]
        assert [m["evaluatorId"] for m in two["metrics"]] == ["E1", "E2"]

    def test_a_hosted_run_declares_them_on_start_at_most_ten(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        with pytest.raises(ApiError) as exc:
            start(api, exp, evaluators=None)
        assert exc.value.message == "EVALUATOR_COUNT: evaluators has 1 to 20 evaluators"
        eleven = [{"evaluatorId": f"E{i}"} for i in range(1, 12)]
        with pytest.raises(ApiError) as exc:
            start(api, exp, evaluators=eleven)
        assert code_of(exc) == ("ValidationException", "HOSTED_EVALUATOR_COUNT")
        assert (
            exc.value.message
            == "HOSTED_EVALUATOR_COUNT: a hosted run declares at most 10 evaluators"
        )
        run = start(api, exp, evaluators=eleven[:10])
        assert [e["evaluatorId"] for e in run["evaluators"]] == [f"E{i}" for i in range(1, 11)]
        api.hosted = HostedScript(polls=1, cases=1)
        ended = poll(api, exp, run["runId"])
        assert ended["evaluators"] == run["evaluators"]
        assert len(ended["metrics"]) == 10


class TestRuntimeCheck:
    """CreateExperiment checks an agentCoreRuntime target's runtime (TARGET_RUNTIME_NOT_FOUND)."""

    OTHER_ACCOUNT = "arn:aws:bedrock-agentcore:us-east-1:444455556666:runtime/agent-AbC123"

    def test_by_default_every_well_formed_runtime_exists(self) -> None:
        api = FakeExperimentsApi()
        assert make_experiment(api, **HOSTED_EXPERIMENT)

    def test_a_runtime_that_is_not_there_is_refused_and_nothing_is_created(self) -> None:
        api = FakeExperimentsApi()
        api.known_runtimes = set()
        with pytest.raises(ApiError) as exc:
            make_experiment(api, **HOSTED_EXPERIMENT)
        assert code_of(exc) == ("ValidationException", "TARGET_RUNTIME_NOT_FOUND")
        assert exc.value.message.startswith(
            f"TARGET_RUNTIME_NOT_FOUND: target.definition.agentCoreRuntime.runtimeArn names {ARN}, "
            "which AgentCore doesn't have in this account and Region: "
        )
        assert api.list_experiments()["items"] == []
        api.known_runtimes = {ARN}
        assert make_experiment(api, **HOSTED_EXPERIMENT)

    def test_a_runtime_of_that_id_with_another_arn_is_refused(self) -> None:
        api = FakeExperimentsApi()
        api.known_runtimes = {ARN}
        other = {
            **HOSTED_EXPERIMENT,
            "target": target({"agentCoreRuntime": {"runtimeArn": self.OTHER_ACCOUNT}}),
        }
        with pytest.raises(ApiError) as exc:
            make_experiment(api, **other)
        assert code_of(exc) == ("ValidationException", "TARGET_RUNTIME_NOT_FOUND")
        assert f"has a different ARN, {ARN}" in exc.value.message

    def test_other_targets_and_a_replay_are_not_checked(self) -> None:
        api = FakeExperimentsApi()
        api.known_runtimes = set()
        assert make_experiment(api)  # httpsEndpoint
        assert make_experiment(api, target=target({"custom": {}}))
        api.known_runtimes = None
        first = make_experiment(api, clientToken="t", **HOSTED_EXPERIMENT)
        api.known_runtimes = set()
        assert make_experiment(api, clientToken="t", **HOSTED_EXPERIMENT) == first


class TestRunDescription:
    """A run's description: kept, listed, part of a reported run's definition, validated."""

    def test_a_reported_runs_description_is_kept_listed_and_part_of_its_definition(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        described = {**RUN_BLOCK, "description": "prompt A"}
        put(api, exp, "r1", [case("c1")], run=described)
        assert api.get_experiment_run(experimentId=exp, runId="r1")["run"]["description"] == (
            "prompt A"
        )
        (summary,) = api.list_experiment_runs(experimentId=exp)["items"]
        assert summary["description"] == "prompt A"
        put(api, exp, "r1", [case("c2")], run=described)  # repeated exactly: accepted
        for other in ({**RUN_BLOCK, "description": "prompt B"}, RUN_BLOCK):
            with pytest.raises(ApiError) as exc:
                put(api, exp, "r1", [case("c3")], run=other)
            assert code_of(exc) == ("ConflictException", "RUN_DEFINITION_MISMATCH")

    def test_a_run_without_one_has_none(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        put(api, exp, "r1", [case("c1")])
        assert "description" not in api.get_experiment_run(experimentId=exp, runId="r1")["run"]
        (summary,) = api.list_experiment_runs(experimentId=exp)["items"]
        assert "description" not in summary

    def test_a_hosted_runs_description_is_kept_and_listed(self) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api, **HOSTED_EXPERIMENT)
        run = start(api, exp, description="nightly")
        assert run["description"] == "nightly"
        (summary,) = api.list_experiment_runs(experimentId=exp)["items"]
        assert summary["description"] == "nightly"

    @pytest.mark.parametrize("description", ["d" * 1025, "a\nb", "a\tb", "\u202e"])
    def test_an_invalid_one_is_a_validation_error_and_creates_no_run(
        self, description: str
    ) -> None:
        api = FakeExperimentsApi()
        exp = make_experiment(api)
        with pytest.raises(ApiError) as exc:
            put(api, exp, "r1", [case("c1")], run={**RUN_BLOCK, "description": description})
        assert exc.value.code == "ValidationException" and "run.description" in exc.value.message
        assert api.list_experiment_runs(experimentId=exp)["items"] == []
        hosted = make_experiment(api, **{**HOSTED_EXPERIMENT, "name": "hosted"})
        with pytest.raises(ApiError) as exc:
            start(api, hosted, description=description)
        assert exc.value.code == "ValidationException" and "description" in exc.value.message
        assert api.list_experiment_runs(experimentId=hosted)["items"] == []
