# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``experiments run`` end to end: the agent is called, scored by AgentCore, and reported."""

from __future__ import annotations

from pathlib import Path

import pytest

from .conftest import Cli, Live

RULE = str(Path(__file__).parent.parent / "examples" / "rules" / "pr.json")


def test_the_api_is_reachable(experiments: Cli) -> None:
    code, listed = experiments("list", "--limit", "1")
    assert code == 0
    assert isinstance(listed, list)


def test_a_runtime_agent_run_completes_with_a_verdict(
    experiments: Cli, live: Live, name: str
) -> None:
    code, result = experiments(
        "run",
        "--experiment", name,
        "--dataset", live.dataset,
        "--agent-endpoint", live.runtime_arn,
        "--service-name", live.service_name,
        "--environment", "integ",
        "--execution-role-arn", live.execution_role_arn,
        "--rule", RULE,
        "--metadata", "suite=tests_integ",
    )  # fmt: skip
    assert result, f"exit {code} with no result"
    experiments.remember(result["experiment_id"])
    assert result["status"] == "COMPLETED", result
    assert result["verdict"] in ("PASSED", "FAILED")
    assert code == (0 if result["verdict"] == "PASSED" else 1)

    code, run = experiments("get", result["experiment_id"], result["run_id"])
    assert code in (0, 1)
    assert run["metadata"] == {"suite": "tests_integ"}
    # The run names its dataset; the experiment has none.
    assert (run["dataset"]["source"], run["dataset"]["id"]) == ("AGENTCORE", live.dataset_id)

    code, experiment = experiments("get", result["experiment_id"])
    assert code == 0
    assert "dataset" not in experiment["experimentConfig"]["dataset"]
    code, runs = experiments("list", result["experiment_id"])
    assert code == 0
    assert [(r["datasetSource"], r["datasetId"]) for r in runs] == [("AGENTCORE", live.dataset_id)]


def test_an_http_agent_run_completes(experiments: Cli, live: Live, name: str) -> None:
    spec = live.http_spec
    if not spec:
        pytest.skip("set OMNI_INTEG_HTTP_SPEC to an HTTP agent spec file to run this")
    assert spec is not None
    code, result = experiments(
        "run",
        "--experiment", name,
        "--dataset", live.dataset,
        "--agent-endpoint", spec,
        "--service-name", live.service_name,
        "--environment", "integ",
        "--execution-role-arn", live.execution_role_arn,
        "--rule", RULE,
        "--agentcore-region", live.region,
        "--concurrency", "1",
    )  # fmt: skip
    assert result, f"exit {code} with no result"
    experiments.remember(result["experiment_id"])
    assert result["status"] == "COMPLETED", result
    assert code in (0, 1)


def test_delete_refuses_a_name(experiments: Cli, name: str) -> None:
    code, _ = experiments("delete", name, "--yes")
    assert code == 3
