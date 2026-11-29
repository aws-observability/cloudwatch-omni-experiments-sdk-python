# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The files under examples/ load, and the docs' relative links resolve.

The docs point readers at these files, so a change to a rule, spec or dataset format that breaks
an example fails here instead of in a reader's first run.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from omni_experiments.datasets import load_local_dataset
from omni_experiments.http_invoker import load_http_agent_spec
from omni_experiments.rules import load_rule

ROOT = Path(__file__).parent.parent
EXAMPLES = ROOT / "examples"
_LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def _name(path: Path) -> str:
    return path.name


def _relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def _files(folder: str, pattern: str) -> list[Path]:
    found = sorted((EXAMPLES / folder).glob(pattern))
    assert found, f"no {pattern} files in examples/{folder}"
    return found


@pytest.mark.parametrize("path", _files("rules", "*.json"), ids=_name)
def test_example_rules_load(path: Path) -> None:
    assert load_rule(path).evaluator_ids


@pytest.mark.parametrize("path", _files("agents", "*.json"), ids=_name)
def test_example_agent_specs_load(path: Path) -> None:
    assert load_http_agent_spec(path).url.startswith("https://")


@pytest.mark.parametrize("path", _files("datasets", "*.*"), ids=_name)
def test_example_datasets_load(path: Path) -> None:
    assert load_local_dataset(path).cases


def test_the_python_example_imports() -> None:
    spec = importlib.util.spec_from_file_location("python_api_example", EXAMPLES / "python_api.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.main)


def _docs() -> list[Path]:
    return sorted([*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")], key=_relative)


@pytest.mark.parametrize("doc", _docs(), ids=_relative)
def test_relative_links_resolve(doc: Path) -> None:
    text = re.sub(r"```.*?```", "", doc.read_text(encoding="utf-8"), flags=re.DOTALL)
    broken = [
        target
        for target in _LINK.findall(text)
        if "://" not in target and not (doc.parent / target).exists()
    ]
    assert not broken, f"{doc.relative_to(ROOT)} links to missing files: {broken}"
