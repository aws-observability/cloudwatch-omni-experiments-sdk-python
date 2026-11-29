# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether a historical control matches a run (omni_experiments.control_match)."""

from __future__ import annotations

from typing import Any

from omni_experiments.control_match import mismatch, same_dataset

DATASET = {"source": "AGENTCORE", "id": "ds-1", "name": None, "version": "3"}
EVALUATORS = [
    {"evaluatorId": "quality", "ratingScale": "NUMERIC"},
    {"evaluatorId": "tone", "ratingScale": "CATEGORICAL"},
]


def control(**changes: Any) -> dict[str, Any]:
    run: dict[str, Any] = {"dataset": dict(DATASET), "evaluators": [dict(e) for e in EVALUATORS]}
    run.update(changes)
    return run


def test_a_control_on_the_same_dataset_version_and_evaluators_matches() -> None:
    assert mismatch(control(), DATASET, EVALUATORS) is None
    # In any order.
    assert mismatch(control(evaluators=EVALUATORS[::-1]), DATASET, EVALUATORS) is None


def test_another_dataset_or_version_does_not() -> None:
    other = control(dataset={**DATASET, "id": "ds-2"})
    assert (
        mismatch(other, DATASET, EVALUATORS)
        == "which ran on dataset AGENTCORE ds-2, not AGENTCORE ds-1"
    )
    older = control(dataset={**DATASET, "version": "2"})
    assert mismatch(older, DATASET, EVALUATORS) == (
        "which ran on dataset version 2, not 3; a control must be on the run's dataset version"
    )
    # No version matches only no version.
    assert "version none, not 3" in str(
        mismatch(control(dataset={**DATASET, "version": None}), DATASET, EVALUATORS)
    )


def test_without_ids_the_name_decides_and_the_source_always_does() -> None:
    a: dict[str, Any] = {"source": "FILE", "id": None, "name": "smoke"}
    assert same_dataset(a, {**a})
    assert not same_dataset(a, {**a, "name": "full"})
    assert not same_dataset(a, {**a, "source": "OTHER"})
    assert not same_dataset({**a, "id": "x"}, a)


def test_the_evaluator_sets_must_be_equal() -> None:
    fewer = control(evaluators=EVALUATORS[:1])
    assert mismatch(fewer, DATASET, EVALUATORS) == (
        "whose evaluators differ from the run's (missing: tone; extra: none); a control must have "
        "the same evaluators"
    )
    more = control(evaluators=[*EVALUATORS, {"evaluatorId": "latency"}])
    assert "(missing: none; extra: latency)" in str(mismatch(more, DATASET, EVALUATORS))


def test_a_shared_evaluator_on_another_scale_does_not_match_and_an_absent_scale_matches_any() -> (
    None
):
    numeric_tone = control(
        evaluators=[EVALUATORS[0], {"evaluatorId": "tone", "ratingScale": "NUMERIC"}]
    )
    assert mismatch(numeric_tone, DATASET, EVALUATORS) == (
        "which scores tone as NUMERIC, not CATEGORICAL; a control must use the run's rating scales"
    )
    unscaled = control(evaluators=[{"evaluatorId": "quality"}, {"evaluatorId": "tone"}])
    assert mismatch(unscaled, DATASET, EVALUATORS) is None
    assert (
        mismatch(control(), DATASET, [{"evaluatorId": "quality"}, {"evaluatorId": "tone"}]) is None
    )
