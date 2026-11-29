# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep text that comes from outside from acting on a terminal or on a CI log.

The CLI prints text it did not write: the service's error messages, a run's ``statusDetail`` and
verdict reason, experiment names other people chose, and anything a library puts in an exception.
Printed raw, such text can do two things.

* **Act on a terminal.** An escape sequence can clear a line, move the cursor up, recolour text or
  retitle the window, so a ``FAILED`` verdict can be made to read ``PASSED``. Carriage return and
  backspace overwrite what is already on the line. Bidirectional controls reorder it.
* **Start a line of its own in a CI log.** GitHub Actions, Azure Pipelines and TeamCity act on a
  line that begins ``::``, ``##vso[`` or ``##teamcity[``, so a newline inside a value lets the
  rest of it be read as a command.

Two defences, one for each. :func:`escape` makes the text safe where the CLI shows a value, and
:func:`protect` wraps ``stdout`` and ``stderr`` so that nothing, whatever its source, can reach
them as a control character. Neither touches ``--output json``: ``json.dumps`` already escapes
every control and non-ASCII character, and the data there should be what the service sent.

A control character is shown as ``\\x1b`` (or ``\\u202e``), so what it was stays visible. Text that
already contains a literal ``\\x1b`` reads the same, which is the price of not hiding anything.
"""

from __future__ import annotations

import contextlib
import dataclasses
import sys
import unicodedata
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from collections.abc import Iterator

# Format characters that reorder or hide text (bidirectional marks, embeddings, overrides and
# isolates) and the Unicode line and paragraph separators, which some viewers treat as a newline.
# Other format characters, such as the zero-width joiner inside an emoji sequence, are left alone.
_UNSAFE_FORMAT = frozenset(
    [0x061C, 0x200E, 0x200F, 0x2028, 0x2029, *range(0x202A, 0x202F), *range(0x2066, 0x206A)]
)
_KEPT_ON_A_STREAM = "\n\t"


def _is_unsafe(char: str, *, keep: str) -> bool:
    if char in keep:
        return False
    return unicodedata.category(char) == "Cc" or ord(char) in _UNSAFE_FORMAT


_LATIN1_MAX = 0xFF


def _shown(char: str) -> str:
    code = ord(char)
    return f"\\x{code:02x}" if code <= _LATIN1_MAX else f"\\u{code:04x}"


def escape(text: str, *, keep: str = "") -> str:
    """``text`` with every control character written out (``\\x1b``, ``\\n``, ``\\u202e``).

    Newline and tab are written out too, so the result is one line; pass ``keep="\\n"`` to leave
    a newline alone. Characters that need no escaping are returned unchanged.
    """
    if all(not _is_unsafe(c, keep=keep) for c in text):
        return text
    return "".join(_shown(c) if _is_unsafe(c, keep=keep) else c for c in text)


def safe(value: Any) -> Any:
    """``value`` with the text in it made safe to show: strings, and those held in lists, tuples,
    dicts (values only) and dataclasses. Anything else is returned as it is.
    """
    if isinstance(value, str):
        return escape(value)
    if isinstance(value, list):
        return [safe(v) for v in value]
    if isinstance(value, tuple):
        return tuple(safe(v) for v in value)
    if isinstance(value, dict):
        return {k: safe(v) for k, v in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.replace(
            value, **{f.name: safe(getattr(value, f.name)) for f in dataclasses.fields(value)}
        )
    return value


class _SafeStream:
    """A text stream that writes out every control character except newline and tab.

    It works one character at a time, so an escape sequence split across two writes is still
    caught, and it passes everything else (``flush``, ``isatty``, ``fileno``, ``buffer``)
    through, so the terminal checks the rest of the program makes see the real stream.
    """

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream

    def write(self, text: str) -> int:
        self._stream.write(escape(text, keep=_KEPT_ON_A_STREAM))
        return len(text)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


@contextlib.contextmanager
def protect() -> Iterator[None]:
    """Wrap ``sys.stdout`` and ``sys.stderr`` for the duration, then put them back."""
    out, err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _SafeStream(out), _SafeStream(err)  # type: ignore[assignment]
    try:
        yield
    finally:
        sys.stdout, sys.stderr = out, err
