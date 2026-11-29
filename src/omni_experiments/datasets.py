# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local dataset loading: JSONL and CSV.

Case ids are validated up front: a bad or duplicate id fails with
exit 3 before the first batch, not mid-run.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omni_experiments.errors import UsageError
from omni_experiments.types import Case, JsonDict, TurnInput

# API CaseId: ^[a-zA-Z0-9_.:/-]+$, 1..256 characters.
_CASE_ID = re.compile(r"^[a-zA-Z0-9_.:/-]+$")
_CASE_ID_MAX = 256
_LOCAL_SUFFIXES = (".jsonl", ".csv")
# Where a JSONL record's case id is read from, in order. The CloudWatch Omni extension's dataset
# examples (AGENTCORE_EVALUATION_PREDEFINED_V1) name it scenario_id, and also carry an exampleId.
_CASE_ID_FIELDS = ("case_id", "scenario_id", "exampleId")


@dataclass(frozen=True)
class DatasetInfo:
    """A dataset as a run uses it: which dataset (source, id, name) and the copy that ran.

    Each run declares the dataset it tests (``ExperimentRunDataset``); the experiment doesn't fix
    one, so runs of one experiment may test different datasets.
    """

    source: str  # AGENTCORE | FILE | OTHER
    id: str | None
    name: str | None
    version: str | None
    case_count: int
    content_hash: str | None

    def to_run_wire(self) -> JsonDict:
        """The ``run.dataset`` of PutExperimentRunResults: the dataset and the copy this run used."""
        wire: JsonDict = {"source": self.source}
        if self.id:
            wire["id"] = self.id
        if self.name:
            wire["name"] = self.name
        if self.version:
            wire["version"] = self.version
        wire["caseCount"] = self.case_count
        if self.content_hash:
            wire["contentHash"] = self.content_hash
        return wire

    @property
    def identity(self) -> tuple[str, str | None, str | None]:
        """What makes two datasets the same one (not the version or size)."""
        return (self.source, self.id, self.name)


@dataclass(frozen=True)
class LoadedDataset:
    cases: list[Case]
    info: DatasetInfo


def is_local_dataset(reference: str) -> bool:
    """True when ``reference`` names a local .jsonl/.csv file rather than an AgentCore id."""
    return reference.lower().endswith(_LOCAL_SUFFIXES)


def validate_case_ids(case_ids: list[str]) -> None:
    seen: set[str] = set()
    for case_id in case_ids:
        if not case_id or len(case_id) > _CASE_ID_MAX or not _CASE_ID.match(case_id):
            raise UsageError(
                f"case_id {case_id!r} is invalid: use 1-{_CASE_ID_MAX} characters from "
                "letters, digits and _ . : / -"
            )
        if case_id in seen:
            raise UsageError(f"case_id {case_id!r} appears more than once in the dataset")
        seen.add(case_id)


def load_local_dataset(path: str | Path, dataset_id: str | None = None) -> LoadedDataset:
    """Load a JSONL or CSV file.

    ``dataset.id`` defaults to the file name without its extension and ``dataset.name`` to the
    file name. Case-level comparison joins runs on the dataset id, so two runs of the same file
    only compare when the id matches. Pass ``dataset_id`` to set it explicitly.
    """
    file = Path(path)
    if not file.is_file():
        raise UsageError(f"dataset file {str(path)!r} does not exist")
    data = file.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UsageError(f"dataset file {file.name!r} is not valid UTF-8: {exc}") from exc
    if file.suffix.lower() == ".jsonl":
        cases = _parse_jsonl(text, file.name)
    elif file.suffix.lower() == ".csv":
        cases = _parse_csv(text, file.name)
    else:
        raise UsageError(f"dataset file {file.name!r} must end in .jsonl or .csv")
    if not cases:
        raise UsageError(f"dataset file {file.name!r} has no cases")
    validate_case_ids([case.case_id for case in cases])
    info = DatasetInfo(
        source="FILE",
        id=dataset_id or file.stem,
        name=file.name,
        version=None,
        case_count=len(cases),
        content_hash="sha256:" + hashlib.sha256(data).hexdigest(),
    )
    return LoadedDataset(cases=cases, info=info)


def _string_list(value: Any, where: str, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise UsageError(f"{where}: {field} must be a list of strings")
    return tuple(value)


def _parse_jsonl(text: str, name: str) -> list[Case]:
    cases: list[Case] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{name} line {number}"
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise UsageError(f"{where}: not valid JSON: {exc}") from exc
        if not isinstance(record, dict):
            raise UsageError(f"{where}: each line must be a JSON object")
        cases.append(_case_from_record(record, where, ordinal=len(cases)))
    return cases


def _case_from_record(record: JsonDict, where: str, ordinal: int) -> Case:
    # The first of the id fields the record has. An empty or malformed one is not skipped for the
    # next: it fails here or in validate_case_ids, as a bad case_id does.
    case_id = next(
        (record[field] for field in _CASE_ID_FIELDS if record.get(field) is not None), None
    )
    if not isinstance(case_id, str):
        raise UsageError(f"{where}: case_id is required (or scenario_id, or exampleId)")
    turns: list[TurnInput] = []
    if "turns" in record:
        raw_turns = record["turns"]
        if not isinstance(raw_turns, list) or not raw_turns:
            raise UsageError(f"{where}: turns must be a non-empty list")
        for index, raw in enumerate(raw_turns):
            if not isinstance(raw, dict) or not isinstance(raw.get("input"), str):
                raise UsageError(f"{where}: turns[{index}].input is required")
            expected = raw.get("expected_response")
            turns.append(
                TurnInput(index, raw["input"], expected if isinstance(expected, str) else None)
            )
    elif isinstance(record.get("input"), str):
        expected = record.get("expected_response")
        turns.append(TurnInput(0, record["input"], expected if isinstance(expected, str) else None))
    else:
        raise UsageError(f"{where}: input (or turns) is required")
    return Case(
        case_id=case_id,
        turns=tuple(turns),
        ordinal=ordinal,
        assertions=_string_list(record.get("assertions"), where, "assertions"),
        expected_trajectory=_string_list(
            record.get("expected_trajectory"), where, "expected_trajectory"
        ),
    )


def _parse_csv(text: str, name: str) -> list[Case]:
    reader = csv.DictReader(io.StringIO(text))
    if (
        reader.fieldnames is None
        or "case_id" not in reader.fieldnames
        or "input" not in reader.fieldnames
    ):
        raise UsageError(f"{name}: a CSV dataset needs case_id and input columns")
    cases: list[Case] = []
    for number, row in enumerate(reader, start=2):
        where = f"{name} line {number}"
        record: JsonDict = {"case_id": row.get("case_id"), "input": row.get("input")}
        if row.get("expected_response"):
            record["expected_response"] = row["expected_response"]
        cases.append(_case_from_record(record, where, ordinal=len(cases)))
    return cases
