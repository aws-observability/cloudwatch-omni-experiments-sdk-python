# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``experiments start --wait`` end to end. Costs evaluator calls for every session the agent has
in its trace log groups, so it also needs ``OMNI_INTEG_HOSTED=1``."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from .conftest import Cli, Live

RULE = str(Path(__file__).parent.parent / "examples" / "rules" / "pr.json")

pytestmark = pytest.mark.skipif(
    os.environ.get("OMNI_INTEG_HOSTED") != "1",
    reason="hosted runs score every session in the trace log groups; set OMNI_INTEG_HOSTED=1",
)


def test_a_hosted_run_creates_the_experiment_and_ends_with_a_verdict(
    experiments: Cli, live: Live, name: str
) -> None:
    code, result = experiments(
        "start",
        "--experiment", name,
        "--agent-endpoint", live.runtime_arn,
        "--dataset", live.dataset,  # every start names its dataset
        "--service-name", live.service_name,
        "--environment", "integ",
        "--execution-role-arn", live.execution_role_arn,
        "--trace-log-group", "aws/spans",
        "--trace-log-group", f"/aws/bedrock-agentcore/runtimes/{live.runtime_id}-DEFAULT",
        "--rule", RULE,
        "--wait", "--timeout-seconds", "1800",
    )  # fmt: skip
    assert result, f"exit {code} with no result"
    experiments.remember(result["experiment_id"])
    assert result["status"] == "COMPLETED", result
    assert code == (0 if result["verdict"] == "PASSED" else 1)
