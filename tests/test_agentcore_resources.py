# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``experiments agentcore-runtimes / agentcore-datasets / agentcore-evaluators`` and the reader."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pytest

from omni_experiments import agentcore_resources as resources
from omni_experiments import cli
from omni_experiments.errors import ApiError, UsageError

WHEN = datetime(2026, 11, 17, 1, 0, tzinfo=timezone.utc)
RUNTIME_ID = "support_agent-AbCdE12345"
RUNTIME_ARN = f"arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/{RUNTIME_ID}"
DATASET_ID = "smoke-XyZ9876543"


class FakeClientError(Exception):
    """Shaped like botocore's ClientError: the reply under ``response``."""

    def __init__(self, response: dict[str, Any]) -> None:
        super().__init__(response["Error"]["Message"])
        self.response = response


def _client_error(code: str, message: str, operation: str) -> FakeClientError:
    del operation  # the real error names it; the reader doesn't use it
    return FakeClientError({"Error": {"Code": code, "Message": message}})


class FakeControl:
    """The ``bedrock-agentcore-control`` calls the reader makes, over fixed data."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.runtimes = [
            {"agentRuntimeId": f"agent{i}-0000000000", "agentRuntimeName": f"agent{i}",
             "agentRuntimeArn": f"arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent{i}-0000000000",
             "agentRuntimeVersion": "1", "status": "READY", "lastUpdatedAt": WHEN}
            for i in range(150)
        ] + [
            {"agentRuntimeId": RUNTIME_ID, "agentRuntimeName": "support_agent",
             "agentRuntimeArn": RUNTIME_ARN, "agentRuntimeVersion": "7", "status": "READY",
             "lastUpdatedAt": WHEN},
        ]  # fmt: skip
        self.datasets = [
            {"datasetId": DATASET_ID, "datasetName": "smoke", "status": "ACTIVE",
             "exampleCount": 3, "updatedAt": WHEN,
             "datasetArn": f"arn:aws:bedrock-agentcore:us-east-1:111122223333:dataset/{DATASET_ID}"},
            {"datasetId": "dup-1111111111", "datasetName": "dup", "status": "ACTIVE", "exampleCount": 1},
            {"datasetId": "dup-2222222222", "datasetName": "dup", "status": "ACTIVE", "exampleCount": 1},
        ]  # fmt: skip
        self.evaluators = [
            {"evaluatorId": "Builtin.Helpfulness", "evaluatorName": "Builtin.Helpfulness",
             "evaluatorType": "Builtin", "level": "TRACE", "status": "ACTIVE"},
            {"evaluatorId": "tone-1234567890", "evaluatorName": "tone", "evaluatorType": "Custom",
             "level": "SESSION", "status": "ACTIVE"},
        ]  # fmt: skip

    def _page(self, items: list[Any], key: str, params: dict[str, Any]) -> dict[str, Any]:
        start = int(params.get("nextToken") or 0)
        end = start + params["maxResults"]
        page: dict[str, Any] = {key: items[start:end], "ResponseMetadata": {"HTTPStatusCode": 200}}
        if end < len(items):
            page["nextToken"] = str(end)
        return page

    def list_agent_runtimes(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("list_agent_runtimes", params))
        return self._page(self.runtimes, "agentRuntimes", params)

    def get_agent_runtime(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("get_agent_runtime", params))
        for runtime in self.runtimes:
            if runtime["agentRuntimeId"] == params["agentRuntimeId"]:
                return {**runtime, "roleArn": "arn:aws:iam::111122223333:role/agent"}
        # AgentCore answers an unknown runtime id with a denial, not a not-found.
        raise _client_error(
            "AccessDeniedException",
            "User: arn:aws:sts::111122223333:assumed-role/Dev/me is not authorized to perform: "
            "bedrock-agentcore:GetAgentRuntime",
            "GetAgentRuntime",
        )

    def list_agent_runtime_endpoints(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("list_agent_runtime_endpoints", params))
        endpoints = [
            {"name": "DEFAULT", "status": "READY", "liveVersion": "7"},
            {"name": "canary", "status": "READY", "liveVersion": "8"},
        ]
        return self._page(endpoints, "runtimeEndpoints", params)

    def list_datasets(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("list_datasets", params))
        return self._page(self.datasets, "datasets", params)

    def get_dataset(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("get_dataset", params))
        for dataset in self.datasets:
            if dataset["datasetId"] == params["datasetId"]:
                return {
                    **dataset,
                    "datasetVersion": params.get("datasetVersion", "DRAFT"),
                    "downloadUrl": "https://example.com/presigned?X-Amz-Signature=secret",
                    "downloadUrlExpiresAt": WHEN,
                }
        raise _client_error(
            "ResourceNotFoundException", "The specified dataset does not exist.", "GetDataset"
        )

    def list_dataset_versions(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("list_dataset_versions", params))
        versions = [
            {"datasetVersion": "2", "exampleCount": 3, "createdAt": WHEN},
            {"datasetVersion": "10", "exampleCount": 3, "createdAt": WHEN},
        ]
        return self._page(versions, "versions", params)

    def list_dataset_examples(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("list_dataset_examples", params))
        examples = [
            {"scenario_id": f"case-{i}", "turns": [{"input": "hi\x1b[31m"}]} for i in range(5)
        ]
        return self._page(examples, "examples", params)

    def list_evaluators(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("list_evaluators", params))
        return self._page(self.evaluators, "evaluators", params)

    def get_evaluator(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("get_evaluator", params))
        for evaluator in self.evaluators:
            if evaluator["evaluatorId"] == params["evaluatorId"]:
                return {**evaluator, "evaluatorArn": f"arn:aws:bedrock-agentcore:::evaluator/{evaluator['evaluatorId']}",
                        "evaluatorConfig": {"llmAsAJudge": {"instructions": "rate it"}}}  # fmt: skip
        raise _client_error("ResourceNotFoundException", "Evaluator not found", "GetEvaluator")


@pytest.fixture
def fake() -> FakeControl:
    return FakeControl()


@pytest.fixture
def reader(fake: FakeControl) -> resources.AgentCoreResources:
    return resources.AgentCoreResources(fake)


@pytest.fixture
def run_cli(
    fake: FakeControl, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Any:
    seen: dict[str, Any] = {}

    def client(region: str, profile: str | None = None) -> FakeControl:
        seen.update(region=region, profile=profile)
        return fake

    monkeypatch.setattr(resources, "control_client", client)
    monkeypatch.delenv(cli.ENV_REGION, raising=False)

    def run(*argv: str) -> tuple[int, str, str]:
        code = cli.main(list(argv))
        out, err = capsys.readouterr()
        return code, out, err

    run.seen = seen  # type: ignore[attr-defined]
    return run


# ------------------------------------------------------------------ the reader


def test_lists_page_until_the_end(reader: resources.AgentCoreResources, fake: FakeControl) -> None:
    assert len(reader.list_runtimes()) == 151
    assert [c[1].get("nextToken") for c in fake.calls] == [None, "100"]


def test_a_limit_stops_paging_and_asks_for_no_more_than_it_needs(
    reader: resources.AgentCoreResources, fake: FakeControl
) -> None:
    assert len(reader.list_runtimes(limit=5)) == 5
    assert fake.calls == [("list_agent_runtimes", {"maxResults": 5})]


def test_a_runtime_is_found_by_id_with_its_endpoints(reader: resources.AgentCoreResources) -> None:
    runtime = reader.get_runtime(RUNTIME_ID)
    assert runtime["agentRuntimeName"] == "support_agent"
    assert [e["name"] for e in runtime["endpoints"]] == ["DEFAULT", "canary"]


@pytest.mark.parametrize("reference", [RUNTIME_ARN, f"{RUNTIME_ARN}/runtime-endpoint/DEFAULT"])
def test_a_runtime_or_endpoint_arn_names_the_runtime(
    reader: resources.AgentCoreResources, reference: str
) -> None:
    assert reader.get_runtime(reference)["agentRuntimeId"] == RUNTIME_ID


def test_a_runtime_is_found_by_name_though_agentcore_denies_the_unknown_id(
    reader: resources.AgentCoreResources,
) -> None:
    assert reader.get_runtime("support_agent")["agentRuntimeId"] == RUNTIME_ID


def test_an_unknown_runtime_is_not_found_not_a_missing_permission(
    reader: resources.AgentCoreResources,
) -> None:
    with pytest.raises(UsageError, match="no runtime with the id or name 'nope'"):
        reader.get_runtime("nope")


def test_a_denial_stands_when_the_caller_cannot_list_either(
    reader: resources.AgentCoreResources, fake: FakeControl, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(**_params: Any) -> None:
        raise _client_error(
            "AccessDeniedException",
            "not authorized to perform: bedrock-agentcore:ListAgentRuntimes",
            "ListAgentRuntimes",
        )

    monkeypatch.setattr(fake, "list_agent_runtimes", denied)
    with pytest.raises(ApiError) as caught:
        reader.get_runtime("support_agent")
    assert caught.value.code == "AccessDeniedException"
    assert caught.value.hint == "your credentials need bedrock-agentcore:GetAgentRuntime"


def test_a_dataset_is_found_by_name_and_its_download_link_is_dropped(
    reader: resources.AgentCoreResources,
) -> None:
    dataset = reader.get_dataset("smoke")
    assert dataset["datasetId"] == DATASET_ID
    assert "downloadUrl" not in dataset
    assert "downloadUrlExpiresAt" not in dataset
    assert resources.latest_version(dataset) == "10"


def test_a_dataset_version_is_passed_through(
    reader: resources.AgentCoreResources, fake: FakeControl
) -> None:
    assert reader.get_dataset(DATASET_ID, "2")["datasetVersion"] == "2"
    assert ("get_dataset", {"datasetId": DATASET_ID, "datasetVersion": "2"}) in fake.calls


def test_a_name_two_datasets_share_asks_for_the_id(reader: resources.AgentCoreResources) -> None:
    with pytest.raises(
        UsageError, match="2 datasets are named 'dup'; use the id: dup-1111111111, dup-2222222222"
    ):
        reader.get_dataset("dup")


def test_an_unknown_dataset_is_a_usage_error(reader: resources.AgentCoreResources) -> None:
    with pytest.raises(UsageError, match="no dataset with the id or name 'missing'"):
        reader.get_dataset("missing")


def test_evaluators_filter_by_type_whatever_the_case(reader: resources.AgentCoreResources) -> None:
    assert [e["evaluatorId"] for e in reader.list_evaluators(kind="custom")] == ["tone-1234567890"]
    assert [e["evaluatorId"] for e in reader.list_evaluators(kind="Builtin")] == [
        "Builtin.Helpfulness"
    ]


def test_an_evaluator_is_found_by_name(reader: resources.AgentCoreResources) -> None:
    assert reader.get_evaluator("tone")["evaluatorId"] == "tone-1234567890"


def test_an_old_botocore_without_the_operation_says_to_upgrade() -> None:
    with pytest.raises(UsageError, match="no AgentCore list_datasets; upgrade it"):
        resources.AgentCoreResources(object()).list_datasets()


def test_an_unreachable_agentcore_is_named_as_such(
    reader: resources.AgentCoreResources, fake: FakeControl, monkeypatch: pytest.MonkeyPatch
) -> None:
    class EndpointConnectionError(Exception):
        pass

    def unreachable(**_params: Any) -> None:
        raise EndpointConnectionError("Could not connect")

    monkeypatch.setattr(fake, "list_datasets", unreachable)
    with pytest.raises(ApiError, match="could not reach AgentCore"):
        reader.list_datasets()


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        (RUNTIME_ARN, RUNTIME_ID),
        (f"{RUNTIME_ARN}/runtime-endpoint/canary", RUNTIME_ID),
        ("support_agent", "support_agent"),
    ],
)
def test_runtime_id_of(reference: str, expected: str) -> None:
    assert resources.runtime_id_of(reference) == expected


# ------------------------------------------------------------------ the CLI


def test_runtimes_list_prints_one_row_each(run_cli: Any) -> None:
    code, out, _ = run_cli("agentcore-runtimes", "list", "--limit", "2")
    assert code == 0
    assert out.splitlines()[0].startswith("agent0-0000000000")
    assert len(out.splitlines()) == 2


def test_runtimes_get_shows_the_flags_a_run_takes(run_cli: Any) -> None:
    code, out, _ = run_cli("agentcore-runtimes", "get", "support_agent")
    assert code == 0
    assert f"--agent-endpoint {RUNTIME_ARN}" in out
    assert "--agent-qualifier canary" in out
    assert "--service-name support_agent.DEFAULT, support_agent.canary" in out


def test_datasets_get_shows_the_reference_a_run_takes_and_examples_safely(run_cli: Any) -> None:
    code, out, _ = run_cli("agentcore-datasets", "get", "smoke", "--examples", "2")
    assert code == 0
    assert f"--dataset agentcore:{DATASET_ID}@10" in out
    assert "examples (2 shown):" in out
    assert "\x1b" not in out
    assert "presigned" not in out


def test_datasets_get_json_carries_the_examples_and_no_download_link(run_cli: Any) -> None:
    code, out, _ = run_cli(
        "agentcore-datasets", "get", DATASET_ID, "--examples", "--output", "json"
    )
    assert code == 0
    dataset = json.loads(out)
    assert len(dataset["examples"]) == 5
    assert "downloadUrl" not in dataset


def test_evaluators_get_shows_how_to_name_it_in_a_run(run_cli: Any) -> None:
    code, out, _ = run_cli("agentcore-evaluators", "get", "Builtin.Helpfulness")
    assert code == 0
    assert '"instructions": "rate it"' in out
    assert "--evaluators Builtin.Helpfulness" in out


def test_evaluators_list_json(run_cli: Any) -> None:
    code, out, _ = run_cli("agentcore-evaluators", "list", "--type", "Custom", "--output", "json")
    assert code == 0
    assert [e["evaluatorId"] for e in json.loads(out)] == ["tone-1234567890"]


def test_a_failure_prints_the_error_and_exits_3(run_cli: Any) -> None:
    code, _, err = run_cli("agentcore-datasets", "get", "missing")
    assert code == 3
    assert err.startswith("error: no dataset with the id or name 'missing'")


@pytest.mark.parametrize("flag", ["--limit", "--examples"])
def test_counts_below_one_are_usage_errors(run_cli: Any, flag: str) -> None:
    command = "list" if flag == "--limit" else "get"
    argv = ["agentcore-datasets", command, *([DATASET_ID] if command == "get" else []), flag, "0"]
    code, _, err = run_cli(*argv)
    assert code == 3
    assert f"{flag} must be at least 1" in err


def test_the_region_flag_wins_then_the_environment(
    run_cli: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_cli("agentcore-datasets", "list", "--region", "eu-west-1", "--profile", "dev")
    assert run_cli.seen == {"region": "eu-west-1", "profile": "dev"}
    monkeypatch.setenv(cli.ENV_REGION, "ap-southeast-2")
    run_cli("agentcore-datasets", "list")
    assert run_cli.seen["region"] == "ap-southeast-2"


def test_an_action_is_required(run_cli: Any) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["agentcore-datasets"])
    assert exit_info.value.code == 3


@pytest.mark.parametrize(
    ("word", "hint"),
    [
        ("agentcore-runtimes", "did you mean `experiments agentcore-runtimes list`?"),
        ("my-experiment", "`experiments list` shows the ids"),
    ],
)
def test_list_with_a_non_id_says_what_it_takes_before_any_call(
    capsys: pytest.CaptureFixture[str], word: str, hint: str
) -> None:
    assert cli.main(["list", word]) == 3
    err = capsys.readouterr().err
    assert f"list takes an experiment id (exp-...) to list its runs, not '{word}'" in err
    assert hint in err
