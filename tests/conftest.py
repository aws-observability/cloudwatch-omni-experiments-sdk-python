# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from .fake_api import FakeExperimentsApi
from .helpers import ScriptedInvoker

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _api_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts from the same API environment: nothing set.

    A developer's own OMNI_EXPERIMENTS_* settings must not leak into the tests.
    """
    for name in (
        "OMNI_EXPERIMENTS_ENDPOINT_URL",
        "OMNI_EXPERIMENTS_REGION",
        "OMNI_EXPERIMENTS_MODEL_DIR",
        "OMNI_EXPERIMENTS_MODE",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def api() -> FakeExperimentsApi:
    return FakeExperimentsApi()


@pytest.fixture
def tagged_api() -> FakeExperimentsApi:
    """A fake that accepts experiment tags; by default it rejects them, as the service can."""
    return FakeExperimentsApi(tags_enabled=True)


@pytest.fixture
def invoker() -> ScriptedInvoker:
    return ScriptedInvoker()


@pytest.fixture
def dataset_file(tmp_path: Path) -> Path:
    path = tmp_path / "golden.jsonl"
    rows = [
        {"case_id": "refund-01", "input": "I was charged twice", "expected_response": "answer"},
        {"case_id": "refund-02", "input": "Where is my order", "expected_response": "answer"},
        {"case_id": "refund-03", "input": "Cancel my subscription", "expected_response": "answer"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path
