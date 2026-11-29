# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether a historical control matches a run, as the Experiments service checks it.

A control named by run id, or found as the latest run that passed, must match the run it is
compared with, or its cases can't be compared case by case:

- the same dataset: the same source and id, or, when neither has an id, the same name;
- at the same version, no version matching only no version;
- the same evaluator ids, in any order;
- each evaluator both declare on the same rating scale, a scale absent on either side matching any.

``experiments run`` checks this before any case runs (:func:`omni_experiments.runner.check_control`),
and local mode applies it as the service does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from omni_experiments.types import JsonDict


def run_dataset(run: JsonDict) -> JsonDict:
    """A run's dataset as ``{source, id, name, version}``, from a run (``dataset``) or a run summary."""
    if isinstance(run.get("dataset"), dict):
        return {k: run["dataset"].get(k) for k in ("source", "id", "name", "version")}
    return {
        "source": run.get("datasetSource"),
        "id": run.get("datasetId"),
        "name": run.get("datasetName"),
        "version": run.get("datasetVersion"),
    }


def same_dataset(a: JsonDict, b: JsonDict) -> bool:
    """The same source and id, or, when neither has an id, the same name. Versions aren't compared."""
    if a.get("source") != b.get("source"):
        return False
    if a.get("id") is not None or b.get("id") is not None:
        return bool(a.get("id") == b.get("id"))
    return bool(a.get("name") == b.get("name"))


def dataset_label(dataset: JsonDict) -> str:
    return f"{dataset.get('source') or '?'} {dataset.get('id') or dataset.get('name') or '?'}"


def _ids(values: list[str]) -> str:
    return ", ".join(values) or "none"


def mismatch(control: JsonDict, dataset: JsonDict, evaluators: list[JsonDict]) -> str | None:
    """Why ``control`` (a run with its ``dataset`` and ``evaluators``) can't be the control of a run
    on ``dataset`` with ``evaluators``, in the service's words after "is <runId>, "; None if it can.
    """
    found = run_dataset(control)
    if not same_dataset(found, dataset):
        return f"which ran on dataset {dataset_label(found)}, not {dataset_label(dataset)}"
    if found.get("version") != dataset.get("version"):
        return (
            f"which ran on dataset version {found.get('version') or 'none'}, not "
            f"{dataset.get('version') or 'none'}; a control must be on the run's dataset version"
        )
    theirs: list[Any] = control.get("evaluators") or []
    run_scales = {e["evaluatorId"]: e.get("ratingScale") for e in evaluators}
    control_scales = {e.get("evaluatorId"): e.get("ratingScale") for e in theirs}
    missing = sorted(set(run_scales) - set(control_scales))
    extra = sorted(str(e) for e in set(control_scales) - set(run_scales))
    if missing or extra:
        return (
            f"whose evaluators differ from the run's (missing: {_ids(missing)}; extra: "
            f"{_ids(extra)}); a control must have the same evaluators"
        )
    for evaluator_id in sorted(run_scales):
        ours, other = run_scales[evaluator_id], control_scales.get(evaluator_id)
        if ours and other and ours != other:
            return (
                f"which scores {evaluator_id} as {other}, not {ours}; a control must use the "
                "run's rating scales"
            )
    return None
