# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-memory types the run loop passes between providers.

These map onto the API's ``ExperimentCaseResult`` wire shape (see ``wire.py``); they do
not redefine it. The SDK never sets the derived ``case.status`` or ``passed``: the
service owns those.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from datetime import datetime

JsonDict = dict[str, Any]

# Execution statuses a producer may report (API CaseExecutionStatus).
COMPLETED = "COMPLETED"
TARGET_ERROR = "TARGET_ERROR"
TIMED_OUT = "TIMED_OUT"
NOT_RUN = "NOT_RUN"


@dataclass(frozen=True)
class TurnInput:
    """One user turn of a case."""

    index: int
    input: str
    expected_response: str | None = None


@dataclass(frozen=True)
class Case:
    """One dataset case: a session of one or more turns."""

    case_id: str
    turns: tuple[TurnInput, ...]
    ordinal: int | None = None
    assertions: tuple[str, ...] = ()
    expected_trajectory: tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentOutput:
    """The agent's answer to one turn.

    AgentCore's own ``AgentInvokerOutput`` has only ``agent_output``, so it carries no
    trace id. The run loop mints ``trace_id`` per turn and the invoker sends it.
    """

    output_text: str
    trace_id: str
    status: str = COMPLETED
    latency_ms: int | None = None
    error: str | None = None
    # CaseStatusReason the invoker wants reported (for example TARGET_INVOKE_ERROR).
    status_reason: str | None = None


@dataclass(frozen=True)
class EvaluatorResult:
    """A raw score for one evaluator. The SDK never sets ``passed`` or ``threshold``."""

    evaluator_id: str
    score: float | None = None
    label: str | None = None
    explanation: str | None = None
    aggregation: str = "MIN"
    units_scored: int | None = None
    units_errored: int | None = None
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class TurnRecord:
    """What happened on one turn, as reported in ``CaseTurn``."""

    trace_id: str | None = None
    latency_ms: int | None = None
    input: str | None = None
    expected_response: str | None = None
    output: str | None = None


@dataclass
class CaseResult:
    """One assembled case, ready to be turned into an ``ExperimentCaseResult``."""

    case: Case
    execution_status: str
    session_id: str | None = None
    status_reason: str | None = None
    status_detail: str | None = None
    turns: list[TurnRecord] = field(default_factory=lambda: list[TurnRecord]())
    evaluators: list[EvaluatorResult] = field(default_factory=lambda: list[EvaluatorResult]())
    started_at: datetime | None = None
    completed_at: datetime | None = None


@dataclass(frozen=True)
class FailedCase:
    """A case the service did not mark as passing, for terminal output only."""

    case_id: str
    status: str
    status_reason: str | None = None


@dataclass(frozen=True)
class RunResult:
    """The outcome of a run. The service is authoritative for verdict and summary."""

    experiment_id: str
    experiment_arn: str | None
    run_id: str
    status: str
    exit_code: int
    verdict: str | None = None
    verdict_reason_code: str | None = None
    verdict_reason: str | None = None
    status_reason: str | None = None
    status_detail: str | None = None
    summary: JsonDict = field(default_factory=lambda: JsonDict())
    checks: list[JsonDict] = field(default_factory=lambda: list[JsonDict]())
    failed_cases: list[FailedCase] = field(default_factory=lambda: list[FailedCase]())
    # The run's target as the service stored it (TargetConfig: one member, such as
    # ``{"agentCoreRuntime": {"endpointArn": ..., "version": ...}}``).
    target: JsonDict | None = None
    # Reserved; always None in this version.
    link: str | None = None
    # The run it was compared with: the historical run, or a live control's run.
    control_run_id: str | None = None
    # TARGET, or CONTROL for a live control's run (compared with, never judged).
    role: str | None = None
