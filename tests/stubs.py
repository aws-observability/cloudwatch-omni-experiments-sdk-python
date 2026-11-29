# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stub providers for dry runs and tests. These do not call AgentCore.

The real evaluator wraps AgentCore ``Evaluate`` and is not part of
this build yet. :class:`StubEvaluator` is deterministic so a dry run exercises the whole
loop: invoke, score, report, verdict.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omni_experiments.types import AgentOutput, Case, EvaluatorResult

if TYPE_CHECKING:
    from collections.abc import Sequence


class StubEvaluator:
    """Scores 1.0 when every turn produced output and matches ``expected_response`` (when given), else 0.0.

    Emits a ``score`` for every evaluator id, and a ``label`` of ``Yes``/``No`` as well so
    that both numeric and categorical rules can be exercised.
    """

    def __init__(self, evaluator_ids: Sequence[str]) -> None:
        self._ids = list(evaluator_ids)

    def score(self, case: Case, outputs: list[AgentOutput]) -> list[EvaluatorResult]:
        ok = len(outputs) == len(case.turns) and all(
            out.output_text.strip() != ""
            and (
                turn.expected_response is None
                or turn.expected_response.strip().lower() in out.output_text.lower()
            )
            for turn, out in zip(case.turns, outputs, strict=True)
        )
        return [
            EvaluatorResult(
                evaluator_id=evaluator_id,
                score=1.0 if ok else 0.0,
                label="Yes" if ok else "No",
                explanation="stub evaluator: output present and contains the expected response",
            )
            for evaluator_id in self._ids
        ]
