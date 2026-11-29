# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider interfaces: where cases come from, how the agent is called, how cases are scored.

These shapes are stable. Other connectors (third-party datasets and evaluators) can slot in behind
them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Iterable

    from omni_experiments.types import AgentOutput, Case, CaseResult, EvaluatorResult


class DatasetSource(Protocol):
    def load(self) -> Iterable[Case]: ...


class AgentInvoker(Protocol):
    """The SDK's own invoker interface, modeled on AgentCore's ``AgentInvokerFn``.

    ``trace_id`` is minted per turn by the run loop (a 32-hex W3C trace id). Built-in
    invokers send it to the agent so the agent's spans carry it.
    """

    def invoke(self, turn_input: str, session_id: str, trace_id: str) -> AgentOutput: ...


class Evaluator(Protocol):
    """Scores one case. The service, not the evaluator, decides pass or fail."""

    def score(self, case: Case, outputs: list[AgentOutput]) -> list[EvaluatorResult]: ...


class CaseEngine(Protocol):
    """Runs and scores a run's cases, handing each finished one to ``report``.

    The run loop owns the experiment, the run, reporting and completion; an engine owns how
    cases are executed and scored. :class:`omni_experiments.agentcore.AgentCoreEngine` runs them
    through AgentCore's on-demand dataset runner and scores them with AgentCore Evaluate.

    Returns the cases it did not report because ``stop`` was set; the run loop reports those
    as ``NOT_RUN`` and stops the run.
    """

    def execute(
        self,
        cases: list[Case],
        *,
        run_id: str,
        invoker: AgentInvoker,
        evaluator_ids: list[str],
        report: Callable[[CaseResult], None],
        stop: threading.Event,
    ) -> list[Case]: ...
