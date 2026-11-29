# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SDK against the real service model.

The unit tests prove the SDK matches the fake API. This proves the fake, and so the SDK, matches
the service model. It catches a change in the API that the fake has not followed.

Runs against botocore's own CloudWatch Omni model (``cloudwatchomni``). To check a newer model
before botocore ships it, set ``OMNI_EXPERIMENTS_MODEL_DIR`` to a directory laid out for
botocore, ``<dir>/cloudwatchomni/<version>/service-2.json``; it is read first. Skipped if botocore
is missing.
"""

from __future__ import annotations

import copy
import importlib.util
import os
from typing import TYPE_CHECKING, Any

import pytest

from omni_experiments import (
    ClientSettings,
    create_client,
    run_experiment,
    start_run,
    wait_for_run,
)

from .fake_api import FakeExperimentsApi, HostedScript
from .helpers import ROLE, RULE, ScriptedInvoker, config_of, typed_create
from .stubs import StubEvaluator

if TYPE_CHECKING:
    from pathlib import Path

MODEL_DIR = os.environ.get("OMNI_EXPERIMENTS_MODEL_DIR") or None

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("botocore") is None, reason="needs botocore"
)

OPERATIONS = (
    "create_experiment",
    "get_experiment",
    "delete_experiment",
    "list_experiments",
    "get_experiment_run",
    "list_experiment_runs",
    "put_experiment_run_results",
    "complete_experiment_run",
    "stop_experiment_run",
    "start_experiment_run",
    "delete_experiment_run",
    "update_experiment",
)


class _Recorder(FakeExperimentsApi):
    """A fake that remembers every request and response, per operation."""

    def __init__(self) -> None:
        super().__init__(tags_enabled=True)  # checks the tags shape against the model too
        self.requests: dict[str, list[dict[str, Any]]] = {}
        self.responses: dict[str, list[dict[str, Any]]] = {}

    def __getattribute__(self, name: str) -> Any:
        attr = super().__getattribute__(name)
        if name not in OPERATIONS:
            return attr

        def recorded(**kwargs: Any) -> dict[str, Any]:
            self.requests.setdefault(name, []).append(copy.deepcopy(kwargs))
            response: dict[str, Any] = attr(**kwargs)
            self.responses.setdefault(name, []).append(copy.deepcopy(response))
            return response

        return recorded


def _problems(value: Any, shape: Any, path: str, out: list[str]) -> None:
    """Members the model does not define, and required members that are missing."""
    kind = shape.type_name
    if kind == "structure" and isinstance(value, dict):
        for key, item in value.items():
            if key not in shape.members:
                out.append(f"{path}.{key}: not in the model")
            else:
                _problems(item, shape.members[key], f"{path}.{key}", out)
        out.extend(
            f"{path}.{r}: required, missing" for r in shape.required_members if r not in value
        )
    elif kind == "list" and isinstance(value, list):
        for i, item in enumerate(value[:3]):
            _problems(item, shape.member, f"{path}[{i}]", out)
    elif kind == "map" and isinstance(value, dict):
        for key, item in list(value.items())[:3]:
            _problems(item, shape.value, f"{path}{{{key}}}", out)


def test_every_request_and_fake_response_fits_the_real_model(dataset_file: Path) -> None:
    validate = pytest.importorskip("botocore.validate")
    api_client = create_client(
        ClientSettings(
            service="cloudwatchomni",
            region="us-east-1",
            endpoint_url="http://localhost:1",
            model_dir=MODEL_DIR,
        )
    )
    model = api_client._client.meta.service_model

    api = _Recorder()
    common: dict[str, Any] = {
        "dataset": str(dataset_file),
        "agent_endpoint": "https://agent.example.com/invoke",
        "service_name": "support-agent",
        "environment": "beta",
        "api": api,
        "evaluator": StubEvaluator(["Builtin.Helpfulness"]),
        "rule": RULE,
        "experiment": "conformance",
        "tags": {"team": "t"},
        "metadata": {"k": "v"},
        "trace_log_groups": ["/aws/spans"],
        "results_log_group": "/aws/cloudwatch/experiments/results",
        "execution_role_arn": ROLE,
        "sleep": lambda _s: None,
        "env": {},
    }
    run_experiment(run_id="passing", agent_invoker=ScriptedInvoker(), **common)
    run_experiment(run_id="failing", agent_invoker=ScriptedInvoker(lambda _t: "no match"), **common)
    # A custom target, an API-form rule with every metric, and a target version.
    native_rule: dict[str, Any] = {
        "caseCriteria": [
            {"evaluator": {"evaluatorId": "Builtin.Helpfulness", "threshold": {"minScore": 0.5}}}
        ],
        "gates": [
            {"metric": {"passRate": {}}, "bound": {"min": 0.5}},
            {"metric": {"notScoredRate": {}}, "bound": {"max": 0.1}},
            {"metric": {"evaluatorAverage": {"evaluatorId": "Builtin.Helpfulness"}},
             "bound": {"min": 0.5}},
        ],
    }  # fmt: skip
    custom: dict[str, Any] = {
        **common,
        "agent_endpoint": "prompt-v3",
        "experiment": "conformance-custom",
        "rule": native_rule,
        "agent_version": "sonnet + prompt-v3",
    }
    run_experiment(run_id="custom", agent_invoker=ScriptedInvoker(), **custom)
    experiment_id = next(
        e["experimentId"] for e in api.list_experiments()["items"] if e["name"] == "conformance"
    )
    api.get_experiment(experimentId=experiment_id)
    api.list_experiments(experimentType="DATASET")
    api.list_experiment_runs(experimentId=experiment_id)
    api.get_experiment_run(experimentId=experiment_id, runId="passing")
    api.stop_experiment_run(experimentId=experiment_id, runId="passing")
    api.update_experiment(experimentId=experiment_id, name="renamed", description="")
    api.update_experiment(
        experimentId=experiment_id,
        experimentConfig={
            "dataset": {
                "executionRoleArn": ROLE,
                "resultsLogGroup": "/aws/cloudwatch/experiments/r2",
            }
        },
    )
    api.delete_experiment_run(experimentId=experiment_id, runId="passing")
    _hosted_run(api)
    api.delete_experiment(experimentId=experiment_id)

    found: list[str] = []
    for operation in OPERATIONS:
        shapes = model.operation_model("".join(p.capitalize() for p in operation.split("_")))
        for request in api.requests.get(operation, []):
            report = validate.ParamValidator().validate(request, shapes.input_shape)
            if report.has_errors():
                found += [
                    f"{operation} request: {line}" for line in report.generate_report().splitlines()
                ]
            problems: list[str] = []
            _problems(request, shapes.input_shape, "request", problems)
            found += [f"{operation}: {p}" for p in problems]
        for response in api.responses.get(operation, []):
            problems = []
            _problems(response, shapes.output_shape, "response", problems)
            found += [f"{operation}: {p}" for p in problems]

    assert not found, "the SDK or the fake disagrees with the service model:\n" + "\n".join(
        sorted(set(found))
    )


def _hosted_run(api: _Recorder) -> None:
    """A hosted run, start to finish, plus one stopped, with every optional field set."""
    api.hosted = HostedScript(polls=2, stopping_polls=1)
    arn = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/agent-AbC123"
    made = api.create_experiment(
        **typed_create(
            {
                "name": "hosted-conformance",
                "target": {
                    "serviceName": "svc",
                    "environment": "beta",
                    "definition": {"agentCoreRuntime": {"runtimeArn": arn}},
                },
                "resultsLogGroup": "/aws/cloudwatch/experiments/results",
                "traceLogGroups": ["/aws/bedrock-agentcore/runtimes/agent-AbC123-DEFAULT"],
            }
        )
    )["experiment"]
    started = start_run(
        api,
        experiment=made["experimentId"],
        agent_endpoint=arn,
        dataset="agentcore:ds-1@3",
        rule=RULE,
        metadata={"gitCommit": "abc"},
        request_template='{"prompt": "{{turn.input}}"}',
    )
    wait_for_run(api, started.experiment_id, started.run_id, sleep=lambda _s: None)
    second = start_run(
        api,
        experiment=made["experimentId"],
        agent_endpoint=arn,
        dataset="agentcore:ds-2@1",  # another dataset, in the same experiment
        evaluators=["Builtin.Helpfulness"],
    )
    api.list_experiment_runs(experimentId=made["experimentId"])
    api.stop_experiment_run(experimentId=second.experiment_id, runId=second.run_id, detail="x")
    wait_for_run(api, second.experiment_id, second.run_id, sleep=lambda _s: None)


def test_a_dataset_experiment_with_its_role_fits_the_real_model() -> None:
    validate = pytest.importorskip("botocore.validate")
    api_client = create_client(
        ClientSettings(
            service="cloudwatchomni",
            region="us-east-1",
            endpoint_url="http://localhost:1",
            model_dir=MODEL_DIR,
        )
    )
    model = api_client._client.meta.service_model
    create = model.operation_model("CreateExperiment")
    if "experimentConfig" not in create.input_shape.members:
        pytest.skip("this model predates experimentType and experimentConfig")

    api = _Recorder()
    request = typed_create(
        {
            "name": "role-conformance",
            "target": {"serviceName": "svc", "environment": "beta", "definition": {"custom": {}}},
            "resultsLogGroup": "/aws/cloudwatch/experiments/results",
            "traceLogGroups": ["/aws/spans"],
            "executionRoleArn": ROLE,
        }
    )
    made = api.create_experiment(**request)["experiment"]
    api.get_experiment(experimentId=made["experimentId"])
    api.list_experiments()

    found: list[str] = []
    for operation in ("create_experiment", "get_experiment", "list_experiments"):
        shapes = model.operation_model("".join(p.capitalize() for p in operation.split("_")))
        for sent in api.requests[operation]:
            report = validate.ParamValidator().validate(sent, shapes.input_shape)
            if report.has_errors():
                found += report.generate_report().splitlines()
            _problems(sent, shapes.input_shape, "request", found)
        for received in api.responses[operation]:
            _problems(received, shapes.output_shape, "response", found)
    assert not found, "\n".join(sorted(set(found)))
    assert (
        config_of(api.responses["create_experiment"][0]["experiment"])["executionRoleArn"] == ROLE
    )
    (item,) = api.responses["list_experiments"][0]["items"]
    assert item["experimentType"] == "DATASET"
    assert config_of(item)["executionRoleArn"] == ROLE
