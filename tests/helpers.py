# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared test helpers. (Not conftest: tests import these, and importing from conftest is fragile.)"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from omni_experiments import AgentOutput
from omni_experiments.types import COMPLETED

if TYPE_CHECKING:
    from collections.abc import Callable

# The execution role every test experiment is created with: CreateExperiment requires one.
ROLE = "arn:aws:iam::111122223333:role/experiments-role"
RESULTS_LOG_GROUP = "/aws/cloudwatch/experiments/results"


_CONFIG_MEMBERS = ("resultsLogGroup", "traceLogGroups", "executionRoleArn")


def typed_create(request: dict[str, Any]) -> dict[str, Any]:
    """A CreateExperiment request from one written flat (``resultsLogGroup=``, ``traceLogGroups=``...).

    The DATASET config's members move into ``experimentConfig.dataset``; the role defaults to
    :data:`ROLE`, and a member given as None is left out.
    """
    flat = dict(request)
    config: dict[str, Any] = {"executionRoleArn": ROLE}
    for member in _CONFIG_MEMBERS:
        if member in flat:
            config[member] = flat.pop(member)
    config = {k: v for k, v in config.items() if v is not None}
    return {**flat, "experimentType": "DATASET", "experimentConfig": {"dataset": config}}


def config_of(experiment: dict[str, Any]) -> dict[str, Any]:
    """An experiment's (or a CreateExperiment request's) DATASET configuration."""
    config: dict[str, Any] = experiment["experimentConfig"]["dataset"]
    return config


RULE = {
    "name": "pr",
    "minPassRate": 0.9,
    "evaluators": [{"evaluatorId": "Builtin.Helpfulness", "minScore": 0.7}],
}


class ScriptedInvoker:
    """An AgentInvoker that answers from a function of the turn input; records every call."""

    def __init__(self, fn: Callable[[str], str] | None = None) -> None:
        self._fn = fn or (lambda text: f"answer: {text}")
        self.calls: list[tuple[str, str, str]] = []

    def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput:
        self.calls.append((turn_input, session_id, trace_id))
        return AgentOutput(
            output_text=self._fn(turn_input), trace_id=trace_id, status=COMPLETED, latency_ms=5
        )
