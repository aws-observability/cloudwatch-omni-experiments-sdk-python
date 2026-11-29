# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every source file carries the Apache-2.0 header, and the license files are at the root.

The header goes in the first lines (after a shebang, if there is one), so a file copied out of the
repository still says what license it's under.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SPDX = "SPDX-License-Identifier: Apache-2.0"
HEADER_LINES = 5


def _sources() -> list[Path]:
    python = [
        path
        for top in ("src", "tests", "tests_integ", "scripts", "examples")
        for path in (ROOT / top).rglob("*.py")
    ]
    shell = [ROOT / "install", ROOT / "examples" / "ci-gate.sh", *(ROOT / "scripts").glob("*.sh")]
    return sorted({*python, *shell})


def _name(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


@pytest.mark.parametrize("path", _sources(), ids=_name)
def test_the_file_has_the_license_header(path: Path) -> None:
    head = path.read_text(encoding="utf-8").splitlines()[:HEADER_LINES]
    assert any(SPDX in line for line in head), (
        f"{_name(path)} has no '{SPDX}' in its first {HEADER_LINES} lines"
    )


@pytest.mark.parametrize("name", ["LICENSE", "NOTICE"])
def test_the_license_file_is_at_the_root(name: str) -> None:
    assert (ROOT / name).is_file(), f"{name} is missing from the repository root"
