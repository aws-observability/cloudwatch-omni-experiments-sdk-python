# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live tests against the real Experiments API and AgentCore. Opt-in: see TESTING.md.

Every test is skipped unless the environment names an Experiments endpoint and an agent to
test. Each test makes its own experiment, with a unique name, and deletes it at the end.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from omni_experiments import cli

REQUIRED = (
    "OMNI_INTEG_ENDPOINT_URL",
    "OMNI_INTEG_RUNTIME_ARN",
    "OMNI_INTEG_DATASET",
    "OMNI_INTEG_SERVICE_NAME",
    "OMNI_INTEG_EXECUTION_ROLE_ARN",
)


@dataclass(frozen=True)
class Live:
    endpoint_url: str
    region: str
    model_dir: str | None
    runtime_arn: str
    dataset: str  # agentcore:<datasetId>@<version>
    service_name: str
    execution_role_arn: str  # creating an experiment needs one
    http_spec: str | None

    @property
    def api_flags(self) -> list[str]:
        flags = ["--endpoint-url", self.endpoint_url, "--region", self.region]
        if self.model_dir:  # else botocore's own model
            flags += ["--api-model-dir", self.model_dir]
        return flags

    @property
    def dataset_id(self) -> str:
        return self.dataset.removeprefix("agentcore:").split("@", 1)[0]

    @property
    def runtime_id(self) -> str:
        return self.runtime_arn.rsplit("/", 1)[-1]


@pytest.fixture(scope="session")
def live() -> Live:
    missing = [name for name in REQUIRED if not os.environ.get(name)]
    if missing:
        pytest.skip(f"live tests need {', '.join(missing)} (see TESTING.md)")
    return Live(
        endpoint_url=os.environ["OMNI_INTEG_ENDPOINT_URL"],
        region=os.environ.get("OMNI_INTEG_REGION", "us-east-1"),
        model_dir=os.environ.get("OMNI_INTEG_MODEL_DIR"),
        runtime_arn=os.environ["OMNI_INTEG_RUNTIME_ARN"],
        dataset=os.environ["OMNI_INTEG_DATASET"],
        service_name=os.environ["OMNI_INTEG_SERVICE_NAME"],
        execution_role_arn=os.environ["OMNI_INTEG_EXECUTION_ROLE_ARN"],
        http_spec=os.environ.get("OMNI_INTEG_HTTP_SPEC"),
    )


@dataclass
class Cli:
    """Runs ``experiments`` in-process with the live API flags and ``--output json``."""

    live: Live
    capsys: pytest.CaptureFixture[str]
    created: list[str] = field(default_factory=list)

    def __call__(self, *args: str) -> tuple[int, Any]:
        self.capsys.readouterr()
        code = cli.main([*args, *self.live.api_flags, "--output", "json"])
        out = self.capsys.readouterr().out
        return code, json.loads(out) if out.strip() else None

    def remember(self, experiment_id: str) -> None:
        if experiment_id not in self.created:
            self.created.append(experiment_id)


@pytest.fixture
def experiments(live: Live, capsys: pytest.CaptureFixture[str]) -> Iterator[Cli]:
    runner = Cli(live, capsys)
    yield runner
    for experiment_id in runner.created:
        runner("delete", experiment_id, "--yes")


@pytest.fixture
def name() -> str:
    """A unique experiment name, so runs from different machines never share one."""
    return f"integ-{uuid.uuid4().hex[:12]}"
